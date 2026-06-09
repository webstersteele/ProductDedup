// Command product-dedup runs the product de-duplication service: an HTTP API
// (default) or a one-shot CSV seeder, selected with -mode.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"time"

	"github.com/NuzzleTeamSpace/product-dedup/internal/api"
	"github.com/NuzzleTeamSpace/product-dedup/internal/config"
	"github.com/NuzzleTeamSpace/product-dedup/internal/embeddings"
	"github.com/NuzzleTeamSpace/product-dedup/internal/persistence"
	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
	"github.com/NuzzleTeamSpace/product-dedup/internal/service"
	"github.com/NuzzleTeamSpace/product-dedup/spec"
)

const (
	// embedSeedBatch is the max number of products sent to the embeddings API
	// per request when seeding, to stay well within request size limits.
	embedSeedBatch = 100

	// requestTimeout bounds the total time a single HTTP request may spend
	// (embedding + DB). It must comfortably exceed embedding latency, including
	// a cold local model load.
	requestTimeout = 60 * time.Second
)

func main() {
	mode := flag.String("mode", "serve", "run mode: serve (default) | seed")
	csvPath := flag.String("csv", "data/products.csv", "path to the products CSV file (seed mode)")
	flag.Parse()

	ctx := context.Background()

	emb, err := embeddings.New(embeddings.Config{
		Provider:  config.EmbeddingProvider(),
		Model:     config.EmbeddingModel(),
		OpenAIKey: config.OpenAIAPIKey(),
		OllamaURL: config.OllamaURL(),
	})
	if err != nil {
		log.Fatalf("embeddings: %v", err)
	}
	// Fail fast on a model/dimension mismatch rather than on every later insert.
	if err := ensureEmbeddingDim(ctx, emb, config.EmbeddingDim()); err != nil {
		log.Fatalf("embeddings: %v", err)
	}

	st, err := persistence.New(ctx, config.DatabaseURL(), config.EmbeddingDim())
	if err != nil {
		log.Fatalf("store: %v", err)
	}
	defer st.Close()

	switch *mode {
	case "serve":
		if err := serve(st, emb); err != nil {
			log.Fatalf("serve: %v", err)
		}
	case "seed":
		if err := seed(ctx, st, emb, *csvPath); err != nil {
			log.Fatalf("seed: %v", err)
		}
	default:
		log.Fatalf("unknown mode %q (want serve or seed)", *mode)
	}
}

// serve runs the HTTP API, also exposing the OpenAPI spec at /openapi.json.
func serve(st *persistence.Store, emb embeddings.Embedder) error {
	svc := service.New(st, emb)

	// Wrap the API handler so the OpenAPI spec is served alongside it. The
	// "/" pattern is a fallback; the more specific "/openapi.json" wins.
	mux := http.NewServeMux()
	mux.Handle("/", api.New(svc).Handler())
	mux.HandleFunc("GET /openapi.json", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if _, err := w.Write(spec.JSON); err != nil {
			log.Printf("serve: write openapi spec: %v", err)
		}
	})

	srv := &http.Server{
		Addr:    ":" + config.Port(),
		Handler: withTimeout(requestTimeout, mux),
		// ReadHeaderTimeout guards against slow-header clients. We deliberately
		// do NOT set WriteTimeout: it bounds the whole handler, and an embedding
		// call (especially a cold local model) can exceed a short deadline and
		// truncate the response. Total request time is instead bounded by the
		// per-request context (withTimeout), which also cancels the in-flight
		// embedding/DB work.
		ReadHeaderTimeout: 10 * time.Second,
	}

	log.Printf("listening on %s", srv.Addr)
	return srv.ListenAndServe()
}

// withTimeout bounds each request's total handler time via a context deadline,
// which propagates cancellation to the embedding and database calls.
func withTimeout(d time.Duration, h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), d)
		defer cancel()
		h.ServeHTTP(w, r.WithContext(ctx))
	})
}

// ensureEmbeddingDim probes the embedder once and verifies its output dimension
// matches want (the configured dimension and the products.embedding column),
// so a misconfiguration fails at startup with a clear message instead of on
// every insert.
func ensureEmbeddingDim(ctx context.Context, emb embeddings.Embedder, want int) error {
	vecs, err := emb.Embed(ctx, []string{"dimension probe"})
	if err != nil {
		return fmt.Errorf("dimension probe failed: %w", err)
	}
	if got := len(vecs[0]); got != want {
		return fmt.Errorf("model emits %d-dim vectors but EMBEDDING_DIM/column is %d; set EMBEDDING_DIM=%d (and recreate the DB if it already exists)", got, want, got)
	}
	return nil
}

// seed embeds and loads the products from the CSV into the database.
func seed(ctx context.Context, st *persistence.Store, emb embeddings.Embedder, csvPath string) error {
	products, err := product.LoadCSV(csvPath)
	if err != nil {
		return err
	}

	vectors, err := embedProducts(ctx, emb, products)
	if err != nil {
		return err
	}

	n, err := st.Seed(ctx, products, vectors)
	if err != nil {
		return err
	}
	log.Printf("seeded %d products from %s", n, csvPath)
	return nil
}

// embedProducts embeds every product (title+description) in chunks, returning
// vectors aligned 1:1 with products.
func embedProducts(ctx context.Context, emb embeddings.Embedder, products []product.Product) ([][]float32, error) {
	vectors := make([][]float32, 0, len(products))
	for start := 0; start < len(products); start += embedSeedBatch {
		end := min(start+embedSeedBatch, len(products))

		texts := make([]string, 0, end-start)
		for _, p := range products[start:end] {
			texts = append(texts, product.EmbedText(p.Title, p.Description))
		}

		vecs, err := emb.Embed(ctx, texts)
		if err != nil {
			return nil, err
		}
		vectors = append(vectors, vecs...)
	}
	return vectors, nil
}
