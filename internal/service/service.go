// Package service holds the product de-duplication business logic: embedding a
// product, finding similar ones, and deciding whether an insert is allowed. It
// is transport-agnostic — it knows nothing about HTTP.
package service

import (
	"context"
	"errors"
	"fmt"

	"github.com/NuzzleTeamSpace/product-dedup/internal/embeddings"
	"github.com/NuzzleTeamSpace/product-dedup/internal/persistence"
	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
)

const (
	// defaultThreshold is the cosine similarity above which two products are
	// treated as duplicates when the caller doesn't specify one.
	defaultThreshold = 0.85
	maxMatches       = 5
)

// Error kinds returned by the deduplicator. The transport layer matches on
// these (via errors.Is) to choose an HTTP status without knowing the business
// logic.
var (
	ErrEmbed  = errors.New("embedding failed")
	ErrLookup = errors.New("similarity lookup failed")
	ErrInsert = errors.New("insert failed")
)

// Storer is the persistence behavior the deduplicator depends on.
// *persistence.Store satisfies it in production; tests substitute a fake.
type Storer interface {
	FindByContentHash(ctx context.Context, hash string) (persistence.Match, bool, error)
	FindSimilarByVector(ctx context.Context, vec []float32, threshold float64, limit int, category string) ([]persistence.Match, error)
	Insert(ctx context.Context, p product.Product, vec []float32) (int, error)
}

// Deduplicator performs duplicate detection backed by an embedding provider and
// a vector store.
type Deduplicator struct {
	store    Storer
	embedder embeddings.Embedder
}

// New returns a Deduplicator wired to the given store and embedder.
func New(s Storer, e embeddings.Embedder) *Deduplicator {
	return &Deduplicator{store: s, embedder: e}
}

// CheckResult is the outcome of a duplicate check.
type CheckResult struct {
	Threshold float64             // the effective threshold used (after defaulting)
	Matches   []persistence.Match // similar products, most-similar first
}

// Check embeds the product and returns existing products similar to it at or
// above the (possibly defaulted) threshold, without storing anything. When the
// product's category is non-empty, the search is pre-filtered to that category.
func (d *Deduplicator) Check(ctx context.Context, p product.Product, threshold *float64) (CheckResult, error) {
	eff := thresholdOrDefault(threshold)
	_, matches, err := d.embedAndFind(ctx, p, eff)
	if err != nil {
		return CheckResult{}, err
	}
	return CheckResult{Threshold: eff, Matches: matches}, nil
}

// CreateResult is the outcome of a create attempt. When Created is false,
// Conflicts holds the similar products that blocked the insert.
type CreateResult struct {
	Created   bool
	ID        int
	Conflicts []persistence.Match
}

// Create stores the product unless a duplicate already exists, in which case it
// returns the conflicting matches without inserting. A non-empty category on the
// product also pre-filters the semantic search.
//
// Exact (normalized-text) duplicates are handled cheaply and atomically: a fast
// content-hash lookup short-circuits before embedding, and the UNIQUE content
// hash on insert closes the check-then-insert race (a lost race surfaces as
// persistence.ErrDuplicate, mapped to a conflict). Near-duplicates are caught by
// the (best-effort, non-atomic) cosine search.
func (d *Deduplicator) Create(ctx context.Context, p product.Product, threshold *float64) (CreateResult, error) {
	hash := product.Hash(p.Title, p.Description)

	// Fast path: an exact duplicate needs no embedding or vector search.
	if existing, found, err := d.store.FindByContentHash(ctx, hash); err != nil {
		return CreateResult{}, fmt.Errorf("%w: %v", ErrLookup, err)
	} else if found {
		return CreateResult{Conflicts: []persistence.Match{existing}}, nil
	}

	eff := thresholdOrDefault(threshold)
	vec, matches, err := d.embedAndFind(ctx, p, eff)
	if err != nil {
		return CreateResult{}, err
	}
	if len(matches) > 0 {
		return CreateResult{Conflicts: matches}, nil
	}

	id, err := d.store.Insert(ctx, p, vec)
	if errors.Is(err, persistence.ErrDuplicate) {
		// A concurrent identical insert won the race; report it as a conflict.
		existing, found, ferr := d.store.FindByContentHash(ctx, hash)
		if ferr == nil && found {
			return CreateResult{Conflicts: []persistence.Match{existing}}, nil
		}
		return CreateResult{}, nil // still a conflict (Created stays false)
	}
	if err != nil {
		return CreateResult{}, fmt.Errorf("%w: %v", ErrInsert, err)
	}
	return CreateResult{Created: true, ID: id}, nil
}

// embedAndFind embeds the product once (from its title+description) and returns
// both the vector (for a possible insert) and the products similar to it,
// optionally pre-filtered to the product's category.
func (d *Deduplicator) embedAndFind(ctx context.Context, p product.Product, threshold float64) ([]float32, []persistence.Match, error) {
	vecs, err := d.embedder.Embed(ctx, []string{product.EmbedText(p.Title, p.Description)})
	if err != nil {
		return nil, nil, fmt.Errorf("%w: %v", ErrEmbed, err)
	}
	vec := vecs[0]

	matches, err := d.store.FindSimilarByVector(ctx, vec, threshold, maxMatches, p.Category)
	if err != nil {
		return nil, nil, fmt.Errorf("%w: %v", ErrLookup, err)
	}
	return vec, matches, nil
}

// thresholdOrDefault resolves the optional per-request threshold, falling back
// to defaultThreshold when it is absent or non-positive.
func thresholdOrDefault(threshold *float64) float64 {
	if threshold == nil || *threshold <= 0 {
		return defaultThreshold
	}
	return *threshold
}
