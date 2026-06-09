// Package persistence provides Postgres + pgvector storage for products:
// schema migration, cosine-similarity search, and writes.
package persistence

import (
	"context"
	"errors"
	"fmt"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/pgvector/pgvector-go"
	pgxvec "github.com/pgvector/pgvector-go/pgx"

	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
)

// ErrDuplicate is returned by Insert when a product with the same content hash
// already exists (the exact-duplicate UNIQUE constraint rejected the insert).
var ErrDuplicate = errors.New("duplicate product")

// Store wraps a Postgres connection pool and the product queries.
type Store struct {
	pool *pgxpool.Pool
}

// New connects to Postgres and ensures the schema exists, creating the
// embedding column with the given dimension (which must match the embedding
// model). Every pooled connection registers the pgvector types so that
// pgvector.Vector values round-trip transparently.
func New(ctx context.Context, dsn string, embeddingDim int) (*Store, error) {
	// Bootstrap on a throwaway connection: the AfterConnect hook below calls
	// RegisterTypes, which needs the `vector` type to already exist, but the
	// extension is created by migrate. Run migrate first, without the hook.
	conn, err := pgx.Connect(ctx, dsn)
	if err != nil {
		return nil, fmt.Errorf("connect (bootstrap): %w", err)
	}
	if err := migrate(ctx, conn, embeddingDim); err != nil {
		conn.Close(ctx)
		return nil, err
	}
	conn.Close(ctx)

	cfg, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		return nil, fmt.Errorf("parse dsn: %w", err)
	}
	cfg.AfterConnect = func(ctx context.Context, conn *pgx.Conn) error {
		return pgxvec.RegisterTypes(ctx, conn)
	}

	pool, err := pgxpool.NewWithConfig(ctx, cfg)
	if err != nil {
		return nil, fmt.Errorf("connect: %w", err)
	}
	if err := pool.Ping(ctx); err != nil {
		pool.Close()
		return nil, fmt.Errorf("ping: %w", err)
	}
	return &Store{pool: pool}, nil
}

// Close releases the connection pool.
func (s *Store) Close() { s.pool.Close() }

// migrate creates the products table, the pgvector extension and the HNSW
// cosine index used for semantic similarity search. The embedding column is
// sized to embeddingDim. It is safe to run repeatedly. (Changing the dimension
// on an existing database requires recreating the table — `docker compose down
// -v` — since CREATE TABLE IF NOT EXISTS won't alter an existing column.)
func migrate(ctx context.Context, conn *pgx.Conn, embeddingDim int) error {
	schema := fmt.Sprintf(`
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS products (
    id          SERIAL PRIMARY KEY,
    title       TEXT NOT NULL,
    category    TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    embedding   vector(%d),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Idempotently add columns introduced after the table was first created.
ALTER TABLE products ADD COLUMN IF NOT EXISTS category TEXT NOT NULL DEFAULT '';
-- content_hash backs the exact-duplicate guard. Pre-existing rows stay NULL
-- (Postgres allows multiple NULLs under a UNIQUE index) until re-seeded.
ALTER TABLE products ADD COLUMN IF NOT EXISTS content_hash TEXT;

CREATE INDEX IF NOT EXISTS products_embedding_hnsw
    ON products USING hnsw (embedding vector_cosine_ops);
CREATE UNIQUE INDEX IF NOT EXISTS products_content_hash_key
    ON products (content_hash);
`, embeddingDim)
	if _, err := conn.Exec(ctx, schema); err != nil {
		return fmt.Errorf("migrate: %w", err)
	}
	return nil
}

// Match is a stored product together with its cosine similarity to a query
// product (1.0 == identical direction, lower == less similar).
type Match struct {
	product.Product
	Score float64 `json:"score"`
}

// FindSimilarByVector returns stored products whose cosine similarity to the
// query embedding meets or exceeds threshold, ordered most-similar first and
// capped at limit rows. Cosine similarity is computed as 1 - cosine distance
// (the <=> operator).
//
// With no category, it uses the HNSW index over the whole catalog (approximate
// nearest-neighbor). With a category, it pre-filters to that category in a
// MATERIALIZED CTE and then does an EXACT nearest-neighbor scan over the subset.
// This deliberately bypasses HNSW for filtered queries: HNSW would post-filter a
// fixed pool of globally-nearest neighbors and can under-return — or miss
// matches entirely — for a rare category. The per-category subset is small, so
// the exact scan is cheap and, unlike the index, complete.
func (s *Store) FindSimilarByVector(ctx context.Context, vec []float32, threshold float64, limit int, category string) ([]Match, error) {
	q := pgvector.NewVector(vec)

	var query string
	var args []any
	if category == "" {
		query = `
SELECT id, title, category, description, 1 - (embedding <=> $1) AS score
FROM products
WHERE embedding IS NOT NULL AND 1 - (embedding <=> $1) >= $2
ORDER BY embedding <=> $1 ASC
LIMIT $3;`
		args = []any{q, threshold, limit}
	} else {
		query = `
WITH candidates AS MATERIALIZED (
    SELECT id, title, category, description, embedding
    FROM products
    WHERE category = $4 AND embedding IS NOT NULL
)
SELECT id, title, category, description, 1 - (embedding <=> $1) AS score
FROM candidates
WHERE 1 - (embedding <=> $1) >= $2
ORDER BY embedding <=> $1 ASC
LIMIT $3;`
		args = []any{q, threshold, limit, category}
	}

	rows, err := s.pool.Query(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("find similar: %w", err)
	}
	defer rows.Close()

	var matches []Match
	for rows.Next() {
		var m Match
		if err := rows.Scan(&m.ID, &m.Title, &m.Category, &m.Description, &m.Score); err != nil {
			return nil, fmt.Errorf("scan match: %w", err)
		}
		matches = append(matches, m)
	}
	return matches, rows.Err()
}

// FindByContentHash returns the product whose normalized content hash matches
// (an exact duplicate), if one exists. The returned Match has Score 1.0.
func (s *Store) FindByContentHash(ctx context.Context, hash string) (Match, bool, error) {
	const query = `SELECT id, title, category, description FROM products WHERE content_hash = $1 LIMIT 1;`
	var m Match
	err := s.pool.QueryRow(ctx, query, hash).Scan(&m.ID, &m.Title, &m.Category, &m.Description)
	if errors.Is(err, pgx.ErrNoRows) {
		return Match{}, false, nil
	}
	if err != nil {
		return Match{}, false, fmt.Errorf("find by content hash: %w", err)
	}
	m.Score = 1.0
	return m, true, nil
}

// Insert stores a new product (with its category, embedding, and content hash)
// and returns its generated id. The product's ID field is ignored; the database
// assigns one. If a product with the same content hash already exists, the
// UNIQUE constraint rejects the insert and Insert returns ErrDuplicate — this
// makes the exact-duplicate check atomic, closing the check-then-insert race.
func (s *Store) Insert(ctx context.Context, p product.Product, vec []float32) (int, error) {
	const query = `
INSERT INTO products (title, category, description, embedding, content_hash)
VALUES ($1, $2, $3, $4, $5)
ON CONFLICT (content_hash) DO NOTHING
RETURNING id;`
	var id int
	err := s.pool.QueryRow(ctx, query,
		p.Title, p.Category, p.Description, pgvector.NewVector(vec), product.Hash(p.Title, p.Description),
	).Scan(&id)
	if errors.Is(err, pgx.ErrNoRows) {
		// ON CONFLICT DO NOTHING returned no row → an exact duplicate exists.
		return 0, ErrDuplicate
	}
	if err != nil {
		return 0, fmt.Errorf("insert: %w", err)
	}
	return id, nil
}

// Seed upserts the given products (with their embeddings) by id and realigns
// the id sequence so that subsequent inserts don't collide. vectors must be
// aligned 1:1 with products. It is idempotent.
func (s *Store) Seed(ctx context.Context, products []product.Product, vectors [][]float32) (int, error) {
	if len(products) != len(vectors) {
		return 0, fmt.Errorf("seed: %d products but %d vectors", len(products), len(vectors))
	}

	batch := &pgx.Batch{}
	for i, p := range products {
		batch.Queue(
			`INSERT INTO products (id, title, category, description, embedding, content_hash) VALUES ($1, $2, $3, $4, $5, $6)
			 ON CONFLICT (id) DO UPDATE SET title = EXCLUDED.title, category = EXCLUDED.category, description = EXCLUDED.description, embedding = EXCLUDED.embedding, content_hash = EXCLUDED.content_hash`,
			p.ID, p.Title, p.Category, p.Description, pgvector.NewVector(vectors[i]), product.Hash(p.Title, p.Description),
		)
	}
	br := s.pool.SendBatch(ctx, batch)
	for range products {
		if _, err := br.Exec(); err != nil {
			br.Close()
			return 0, fmt.Errorf("seed insert: %w", err)
		}
	}
	if err := br.Close(); err != nil {
		return 0, fmt.Errorf("seed batch: %w", err)
	}

	// Move the sequence past the highest seeded id.
	if _, err := s.pool.Exec(ctx,
		`SELECT setval(pg_get_serial_sequence('products', 'id'), COALESCE((SELECT MAX(id) FROM products), 1))`,
	); err != nil {
		return 0, fmt.Errorf("reset sequence: %w", err)
	}
	return len(products), nil
}
