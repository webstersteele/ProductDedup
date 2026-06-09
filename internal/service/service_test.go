package service_test

import (
	"context"
	"errors"
	"testing"

	"github.com/NuzzleTeamSpace/product-dedup/internal/persistence"
	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
	"github.com/NuzzleTeamSpace/product-dedup/internal/service"
)

// --- fakes -----------------------------------------------------------------

// fakeStore implements service.Storer with per-test behavior and call tracking.
type fakeStore struct {
	findByHashFn  func(hash string) (persistence.Match, bool, error)
	findSimilarFn func(vec []float32, threshold float64, limit int, category string) ([]persistence.Match, error)
	insertFn      func(p product.Product, vec []float32) (int, error)

	insertCalls  int
	gotThreshold float64
	gotCategory  string
}

func newFakeStore() *fakeStore {
	return &fakeStore{
		findByHashFn:  func(string) (persistence.Match, bool, error) { return persistence.Match{}, false, nil },
		findSimilarFn: func([]float32, float64, int, string) ([]persistence.Match, error) { return nil, nil },
		insertFn:      func(product.Product, []float32) (int, error) { return 1, nil },
	}
}

func (f *fakeStore) FindByContentHash(_ context.Context, hash string) (persistence.Match, bool, error) {
	return f.findByHashFn(hash)
}

func (f *fakeStore) FindSimilarByVector(_ context.Context, vec []float32, threshold float64, limit int, category string) ([]persistence.Match, error) {
	f.gotThreshold = threshold
	f.gotCategory = category
	return f.findSimilarFn(vec, threshold, limit, category)
}

func (f *fakeStore) Insert(_ context.Context, p product.Product, vec []float32) (int, error) {
	f.insertCalls++
	return f.insertFn(p, vec)
}

// fakeEmbedder implements embeddings.Embedder.
type fakeEmbedder struct {
	vec   []float32
	err   error
	calls int
}

func (f *fakeEmbedder) Embed(_ context.Context, inputs []string) ([][]float32, error) {
	f.calls++
	if f.err != nil {
		return nil, f.err
	}
	out := make([][]float32, len(inputs))
	for i := range out {
		out[i] = f.vec
	}
	return out, nil
}

func newFakeEmbedder() *fakeEmbedder { return &fakeEmbedder{vec: []float32{0.1, 0.2, 0.3}} }

func sampleProduct() product.Product {
	return product.Product{Title: "Apple iPhone 15 Pro", Category: "MOBILE_DEVICES", Description: "A17 Pro titanium"}
}

func match(id int, title string) persistence.Match {
	return persistence.Match{Product: product.Product{ID: id, Title: title}, Score: 0.95}
}

// --- Check -----------------------------------------------------------------

// TestCheck_ReturnsMatches: a similar product exists -> Check reports it with
// the effective (defaulted) threshold, after embedding once.
func TestCheck_ReturnsMatches(t *testing.T) {
	st := newFakeStore()
	st.findSimilarFn = func([]float32, float64, int, string) ([]persistence.Match, error) {
		return []persistence.Match{match(2, "iPhone 15 Pro (256 GB)")}, nil
	}
	emb := newFakeEmbedder()

	res, err := service.New(st, emb).Check(context.Background(), sampleProduct(), nil)
	if err != nil {
		t.Fatalf("Check: %v", err)
	}
	if len(res.Matches) != 1 {
		t.Fatalf("matches = %d, want 1", len(res.Matches))
	}
	if res.Threshold != 0.85 {
		t.Errorf("threshold = %v, want default 0.85", res.Threshold)
	}
	if emb.calls != 1 {
		t.Errorf("embed calls = %d, want 1", emb.calls)
	}
}

// TestCheck_NoMatches: nothing similar -> empty result, no error.
func TestCheck_NoMatches(t *testing.T) {
	res, err := service.New(newFakeStore(), newFakeEmbedder()).Check(context.Background(), sampleProduct(), nil)
	if err != nil {
		t.Fatalf("Check: %v", err)
	}
	if len(res.Matches) != 0 {
		t.Errorf("matches = %d, want 0", len(res.Matches))
	}
}

// TestCheck_PassesThresholdAndCategory: an explicit threshold and the product's
// category are forwarded to the store query.
func TestCheck_PassesThresholdAndCategory(t *testing.T) {
	st := newFakeStore()
	emb := newFakeEmbedder()
	thr := 0.92

	if _, err := service.New(st, emb).Check(context.Background(), sampleProduct(), &thr); err != nil {
		t.Fatalf("Check: %v", err)
	}
	if st.gotThreshold != 0.92 {
		t.Errorf("store threshold = %v, want 0.92", st.gotThreshold)
	}
	if st.gotCategory != "MOBILE_DEVICES" {
		t.Errorf("store category = %q, want MOBILE_DEVICES", st.gotCategory)
	}
}

// TestCheck_EmbedError: an embedding failure surfaces as ErrEmbed.
func TestCheck_EmbedError(t *testing.T) {
	emb := newFakeEmbedder()
	emb.err = errors.New("provider down")

	_, err := service.New(newFakeStore(), emb).Check(context.Background(), sampleProduct(), nil)
	if !errors.Is(err, service.ErrEmbed) {
		t.Fatalf("err = %v, want ErrEmbed", err)
	}
}

// TestCheck_LookupError: a store lookup failure surfaces as ErrLookup.
func TestCheck_LookupError(t *testing.T) {
	st := newFakeStore()
	st.findSimilarFn = func([]float32, float64, int, string) ([]persistence.Match, error) {
		return nil, errors.New("db down")
	}
	_, err := service.New(st, newFakeEmbedder()).Check(context.Background(), sampleProduct(), nil)
	if !errors.Is(err, service.ErrLookup) {
		t.Fatalf("err = %v, want ErrLookup", err)
	}
}

// --- Create ----------------------------------------------------------------

// TestCreate_Inserts: no existing duplicate -> the product is inserted and the
// generated id is returned.
func TestCreate_Inserts(t *testing.T) {
	st := newFakeStore()
	st.insertFn = func(product.Product, []float32) (int, error) { return 42, nil }
	emb := newFakeEmbedder()

	res, err := service.New(st, emb).Create(context.Background(), sampleProduct(), nil)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if !res.Created || res.ID != 42 {
		t.Fatalf("res = %+v, want Created id=42", res)
	}
	if st.insertCalls != 1 {
		t.Errorf("insert calls = %d, want 1", st.insertCalls)
	}
}

// TestCreate_ExactDuplicateFastPath: an exact (content-hash) duplicate is
// reported as a conflict WITHOUT embedding or inserting.
func TestCreate_ExactDuplicateFastPath(t *testing.T) {
	st := newFakeStore()
	st.findByHashFn = func(string) (persistence.Match, bool, error) {
		return match(7, "existing"), true, nil
	}
	emb := newFakeEmbedder()

	res, err := service.New(st, emb).Create(context.Background(), sampleProduct(), nil)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if res.Created {
		t.Errorf("Created = true, want false (conflict)")
	}
	if len(res.Conflicts) != 1 || res.Conflicts[0].ID != 7 {
		t.Errorf("conflicts = %+v, want the existing id=7", res.Conflicts)
	}
	if emb.calls != 0 {
		t.Errorf("embed calls = %d, want 0 (fast path skips embedding)", emb.calls)
	}
	if st.insertCalls != 0 {
		t.Errorf("insert calls = %d, want 0", st.insertCalls)
	}
}

// TestCreate_SemanticConflict: no exact match, but a near-duplicate is found ->
// conflict, no insert.
func TestCreate_SemanticConflict(t *testing.T) {
	st := newFakeStore()
	st.findSimilarFn = func([]float32, float64, int, string) ([]persistence.Match, error) {
		return []persistence.Match{match(5, "similar")}, nil
	}

	res, err := service.New(st, newFakeEmbedder()).Create(context.Background(), sampleProduct(), nil)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if res.Created {
		t.Errorf("Created = true, want false")
	}
	if len(res.Conflicts) != 1 {
		t.Errorf("conflicts = %d, want 1", len(res.Conflicts))
	}
	if st.insertCalls != 0 {
		t.Errorf("insert calls = %d, want 0", st.insertCalls)
	}
}

// TestCreate_RaceLostMapsToConflict: a concurrent identical insert makes Insert
// return ErrDuplicate; Create re-fetches and reports it as a conflict, not an
// error.
func TestCreate_RaceLostMapsToConflict(t *testing.T) {
	st := newFakeStore()
	hashCalls := 0
	st.findByHashFn = func(string) (persistence.Match, bool, error) {
		hashCalls++
		if hashCalls == 1 {
			return persistence.Match{}, false, nil // fast path: not yet present
		}
		return match(9, "won-the-race"), true, nil // re-fetch after the lost race
	}
	st.insertFn = func(product.Product, []float32) (int, error) { return 0, persistence.ErrDuplicate }

	res, err := service.New(st, newFakeEmbedder()).Create(context.Background(), sampleProduct(), nil)
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	if res.Created {
		t.Errorf("Created = true, want false")
	}
	if len(res.Conflicts) != 1 || res.Conflicts[0].ID != 9 {
		t.Errorf("conflicts = %+v, want id=9", res.Conflicts)
	}
}

// TestCreate_InsertError: a non-duplicate insert failure surfaces as ErrInsert.
func TestCreate_InsertError(t *testing.T) {
	st := newFakeStore()
	st.insertFn = func(product.Product, []float32) (int, error) { return 0, errors.New("disk full") }

	_, err := service.New(st, newFakeEmbedder()).Create(context.Background(), sampleProduct(), nil)
	if !errors.Is(err, service.ErrInsert) {
		t.Fatalf("err = %v, want ErrInsert", err)
	}
}

// TestCreate_FastPathLookupError: a content-hash lookup failure surfaces as
// ErrLookup (before any embedding).
func TestCreate_FastPathLookupError(t *testing.T) {
	st := newFakeStore()
	st.findByHashFn = func(string) (persistence.Match, bool, error) {
		return persistence.Match{}, false, errors.New("db down")
	}
	emb := newFakeEmbedder()

	_, err := service.New(st, emb).Create(context.Background(), sampleProduct(), nil)
	if !errors.Is(err, service.ErrLookup) {
		t.Fatalf("err = %v, want ErrLookup", err)
	}
	if emb.calls != 0 {
		t.Errorf("embed calls = %d, want 0", emb.calls)
	}
}

// TestCreate_EmbedError: an embedding failure during create surfaces as ErrEmbed.
func TestCreate_EmbedError(t *testing.T) {
	emb := newFakeEmbedder()
	emb.err = errors.New("provider down")

	_, err := service.New(newFakeStore(), emb).Create(context.Background(), sampleProduct(), nil)
	if !errors.Is(err, service.ErrEmbed) {
		t.Fatalf("err = %v, want ErrEmbed", err)
	}
}
