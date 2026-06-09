package main

// End-to-end tests for the database seeding flow (CSV -> embeddings -> pgvector
// upsert). Lives next to the seed orchestration in main.go. The happy-path test
// is gated behind E2E=1 and uses the real DB + embedding model; the error-path
// test needs no infra. Run the live one with:
//
//	E2E=1 go test -p 1 -run TestSeed .

import (
	"context"
	"os"
	"testing"

	"github.com/jackc/pgx/v5"

	"github.com/NuzzleTeamSpace/product-dedup/internal/config"
	"github.com/NuzzleTeamSpace/product-dedup/internal/embeddings"
	"github.com/NuzzleTeamSpace/product-dedup/internal/persistence"
	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
)

// liveSeedEnv returns a live store + embedder, or skips when E2E isn't requested
// or the infra is unavailable.
func liveSeedEnv(t *testing.T) (*persistence.Store, embeddings.Embedder) {
	t.Helper()
	if os.Getenv("E2E") == "" {
		t.Skip("set E2E=1 to run the seeding end-to-end test (requires Postgres + the embedding model)")
	}
	ctx := context.Background()

	emb, err := embeddings.New(embeddings.Config{
		Provider:  config.EmbeddingProvider(),
		Model:     config.EmbeddingModel(),
		OpenAIKey: config.OpenAIAPIKey(),
		OllamaURL: config.OllamaURL(),
	})
	if err != nil {
		t.Skipf("embedder unavailable: %v", err)
	}
	if _, err := emb.Embed(ctx, []string{"probe"}); err != nil {
		t.Skipf("embedding model unavailable (provider=%s): %v", config.EmbeddingProvider(), err)
	}

	st, err := persistence.New(ctx, config.DatabaseURL(), config.EmbeddingDim())
	if err != nil {
		t.Skipf("database unavailable: %v", err)
	}
	t.Cleanup(st.Close)
	return st, emb
}

func countProducts(t *testing.T, ctx context.Context) int {
	t.Helper()
	conn, err := pgx.Connect(ctx, config.DatabaseURL())
	if err != nil {
		t.Fatalf("count connect: %v", err)
	}
	defer conn.Close(ctx)
	var n int
	if err := conn.QueryRow(ctx, "SELECT count(*) FROM products").Scan(&n); err != nil {
		t.Fatalf("count: %v", err)
	}
	return n
}

func truncateProducts(t *testing.T, ctx context.Context) {
	t.Helper()
	conn, err := pgx.Connect(ctx, config.DatabaseURL())
	if err != nil {
		t.Fatalf("truncate connect: %v", err)
	}
	defer conn.Close(ctx)
	if _, err := conn.Exec(ctx, "TRUNCATE products RESTART IDENTITY"); err != nil {
		t.Fatalf("truncate: %v", err)
	}
}

// TestSeed_HappyPath_EmbedsAndStores
// End-to-end seeding: loads a small CSV, embeds each product with the real
// model, and upserts via Store.Seed. Verifies the exact row count lands in the
// DB and that a seeded product is retrievable by vector similarity (score ~1.0
// against its own embedding).
func TestSeed_HappyPath_EmbedsAndStores(t *testing.T) {
	st, emb := liveSeedEnv(t)
	ctx := context.Background()
	truncateProducts(t, ctx)

	products, err := product.LoadCSV("testdata/seed_sample.csv")
	if err != nil {
		t.Fatalf("load csv: %v", err)
	}
	if len(products) == 0 {
		t.Fatal("sample CSV is empty")
	}

	vectors, err := embedProducts(ctx, emb, products)
	if err != nil {
		t.Fatalf("embed products: %v", err)
	}

	n, err := st.Seed(ctx, products, vectors)
	if err != nil {
		t.Fatalf("seed: %v", err)
	}
	if n != len(products) {
		t.Errorf("seeded %d, want %d", n, len(products))
	}
	if got := countProducts(t, ctx); got != len(products) {
		t.Errorf("db holds %d rows, want %d", got, len(products))
	}

	// The first product must be retrievable by similarity to its own vector.
	matches, err := st.FindSimilarByVector(ctx, vectors[0], 0.5, 3, "")
	if err != nil {
		t.Fatalf("find similar: %v", err)
	}
	if len(matches) == 0 || matches[0].Title != products[0].Title {
		t.Fatalf("expected to retrieve %q, got %+v", products[0].Title, matches)
	}
	if matches[0].Score < 0.99 {
		t.Errorf("self-similarity score = %.3f, want ~1.0", matches[0].Score)
	}
}

// TestSeed_ErrorPath_MissingCSV
// Error path for seeding: a non-existent CSV path makes seed() fail at the load
// step (before any DB or embedding work), so it returns an error rather than
// panicking. Needs no live infra (the nil store/embedder are never reached).
func TestSeed_ErrorPath_MissingCSV(t *testing.T) {
	if err := seed(context.Background(), nil, nil, "testdata/does_not_exist.csv"); err == nil {
		t.Fatal("expected an error for a missing CSV, got nil")
	}
}
