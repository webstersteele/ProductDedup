package api_test

// End-to-end HTTP tests for the API, driving the real stack (controller ->
// service -> pgvector + live embedding model) through the generated typed
// client. Gated behind E2E=1; skips if Postgres or the embedding provider is
// unavailable. Run with:
//
//	E2E=1 go test -p 1 -run TestE2E ./internal/api/
//
// NOTE: each test resets (TRUNCATEs) the products table for isolation, so don't
// point these at a database whose catalog you want to keep.

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/jackc/pgx/v5"

	"github.com/NuzzleTeamSpace/product-dedup/client"
	"github.com/NuzzleTeamSpace/product-dedup/internal/api"
	"github.com/NuzzleTeamSpace/product-dedup/internal/config"
	"github.com/NuzzleTeamSpace/product-dedup/internal/embeddings"
	"github.com/NuzzleTeamSpace/product-dedup/internal/persistence"
	"github.com/NuzzleTeamSpace/product-dedup/internal/service"
)

// newE2E spins up a live server backed by the real DB + embedding model against
// a freshly-truncated products table, returning a typed client and the base URL
// (the URL is only needed for /healthCheck, which isn't part of the spec).
func newE2E(t *testing.T) (*client.ClientWithResponses, string) {
	t.Helper()
	if os.Getenv("E2E") == "" {
		t.Skip("set E2E=1 to run end-to-end tests (requires Postgres + the embedding model)")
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
	truncateProducts(t, ctx)

	srv := httptest.NewServer(api.New(service.New(st, emb)).Handler())
	t.Cleanup(srv.Close)

	c, err := client.NewClientWithResponses(srv.URL)
	if err != nil {
		t.Fatalf("new client: %v", err)
	}
	return c, srv.URL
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

// TestE2E_HealthCheck_OK
// Happy path for GET /healthCheck: the liveness endpoint returns 200 and
// {"status":"ok"}. (Not part of the OpenAPI spec, so it isn't on the typed
// client — a plain GET is used.)
func TestE2E_HealthCheck_OK(t *testing.T) {
	_, baseURL := newE2E(t)

	resp, err := http.Get(baseURL + "/healthCheck")
	if err != nil {
		t.Fatalf("request: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var body map[string]string
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if body["status"] != "ok" {
		t.Errorf("body = %v, want status=ok", body)
	}
}

// TestE2E_CheckProduct_NoDuplicate
// Happy path for POST /products/check with an empty catalog: the incoming
// product is embedded and compared against pgvector, and since nothing similar
// exists the typed response is duplicate=false with no matches.
func TestE2E_CheckProduct_NoDuplicate(t *testing.T) {
	c, _ := newE2E(t)

	category := client.WEARABLES
	description := "multisport GPS smartwatch"
	resp, err := c.CheckProductWithResponse(context.Background(), client.CheckProductJSONRequestBody{
		Title:       "Garmin Fenix 7 Watch",
		Category:    &category,
		Description: &description,
	})
	if err != nil {
		t.Fatalf("check: %v", err)
	}
	if resp.StatusCode() != http.StatusOK || resp.JSON200 == nil {
		t.Fatalf("status = %d, want 200 with body", resp.StatusCode())
	}
	if resp.JSON200.Duplicate == nil || *resp.JSON200.Duplicate {
		t.Errorf("duplicate = %v, want false", resp.JSON200.Duplicate)
	}
	if resp.JSON200.Matches == nil || len(*resp.JSON200.Matches) != 0 {
		t.Errorf("matches = %v, want 0", resp.JSON200.Matches)
	}
}

// TestE2E_CheckProduct_FindsRewordedDuplicate
// Happy path for POST /products/check when a semantically-equivalent product
// already exists: we insert one via POST /products, then check a reworded
// variant. Expects duplicate=true with the stored product in the matches —
// proving semantic matching end-to-end (real embed -> store -> cosine).
func TestE2E_CheckProduct_FindsRewordedDuplicate(t *testing.T) {
	c, _ := newE2E(t)
	ctx := context.Background()

	category := client.MOBILEDEVICES
	storedDesc := "A17 Pro titanium, 256GB"
	created, err := c.CreateProductWithResponse(ctx, client.CreateProductJSONRequestBody{
		Title:       "Apple iPhone 15 Pro 256GB",
		Category:    &category,
		Description: &storedDesc,
	})
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	if created.StatusCode() != http.StatusCreated {
		t.Fatalf("seed create status = %d, want 201", created.StatusCode())
	}

	rewordedDesc := "titanium A17 Pro, 256 gigabytes"
	resp, err := c.CheckProductWithResponse(ctx, client.CheckProductJSONRequestBody{
		Title:       "iPhone 15 Pro by Apple, 256 GB",
		Category:    &category,
		Description: &rewordedDesc,
	})
	if err != nil {
		t.Fatalf("check: %v", err)
	}
	if resp.StatusCode() != http.StatusOK || resp.JSON200 == nil {
		t.Fatalf("status = %d, want 200 with body", resp.StatusCode())
	}
	if resp.JSON200.Duplicate == nil || !*resp.JSON200.Duplicate {
		t.Errorf("duplicate = %v, want true", resp.JSON200.Duplicate)
	}
	if resp.JSON200.Matches == nil || len(*resp.JSON200.Matches) == 0 {
		t.Errorf("matches = 0, want >=1")
	}
}

// TestE2E_CheckProduct_InvalidInput
// Error paths for POST /products/check: a missing title and an out-of-enum
// category (sent via the typed client), plus malformed JSON and an unknown
// field (sent via the client's raw-body variant). Each returns a typed 400.
func TestE2E_CheckProduct_InvalidInput(t *testing.T) {
	c, _ := newE2E(t)
	ctx := context.Background()

	t.Run("missing title", func(t *testing.T) {
		category := client.AUDIO
		resp, err := c.CheckProductWithResponse(ctx, client.CheckProductJSONRequestBody{Category: &category})
		if err != nil {
			t.Fatalf("request error: %v", err)
		}
		if resp.StatusCode() != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode())
		}
		if resp.JSON400 == nil {
			t.Errorf("expected a typed 400 error body, got none")
		}
	})
	t.Run("unknown category", func(t *testing.T) {
		category := client.Category("GADGETS")
		resp, err := c.CheckProductWithResponse(ctx, client.CheckProductJSONRequestBody{Title: "x", Category: &category})
		if err != nil {
			t.Fatalf("request error: %v", err)
		}
		if resp.StatusCode() != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode())
		}
		if resp.JSON400 == nil {
			t.Errorf("expected a typed 400 error body, got none")
		}
	})
	t.Run("malformed json", func(t *testing.T) {
		resp, err := c.CheckProductWithBodyWithResponse(ctx, "application/json", strings.NewReader(`{"title":`))
		if err != nil {
			t.Fatalf("request error: %v", err)
		}
		if resp.StatusCode() != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode())
		}
		if resp.JSON400 == nil {
			t.Errorf("expected a typed 400 error body, got none")
		}
	})
	t.Run("unknown field", func(t *testing.T) {
		resp, err := c.CheckProductWithBodyWithResponse(ctx, "application/json", strings.NewReader(`{"title":"x","bogus":1}`))
		if err != nil {
			t.Fatalf("request error: %v", err)
		}
		if resp.StatusCode() != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode())
		}
		if resp.JSON400 == nil {
			t.Errorf("expected a typed 400 error body, got none")
		}
	})
}

// TestE2E_CreateProduct_Inserts
// Happy path for POST /products: into an empty catalog the product is embedded
// and stored, returning a typed 201 with a generated id.
func TestE2E_CreateProduct_Inserts(t *testing.T) {
	c, _ := newE2E(t)

	category := client.AUDIO
	description := "wireless noise cancelling headphones"
	resp, err := c.CreateProductWithResponse(context.Background(), client.CreateProductJSONRequestBody{
		Title:       "Bose QuietComfort Ultra",
		Category:    &category,
		Description: &description,
	})
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	if resp.StatusCode() != http.StatusCreated || resp.JSON201 == nil {
		t.Fatalf("status = %d, want 201 with body", resp.StatusCode())
	}
	if resp.JSON201.Id == nil {
		t.Errorf("expected an id, got none")
	}
}

// TestE2E_CreateProduct_ConflictOnDuplicate
// Behavior path for POST /products when a similar product already exists: the
// first insert succeeds (201); a reworded near-duplicate is refused with a typed
// 409 carrying the conflicting product under "similar", and is not inserted.
func TestE2E_CreateProduct_ConflictOnDuplicate(t *testing.T) {
	c, _ := newE2E(t)
	ctx := context.Background()

	category := client.AUDIO
	firstDesc := "wireless noise cancelling, 30h battery"
	first, err := c.CreateProductWithResponse(ctx, client.CreateProductJSONRequestBody{
		Title:       "Sony WH-1000XM5 Headphones",
		Category:    &category,
		Description: &firstDesc,
	})
	if err != nil {
		t.Fatalf("first create: %v", err)
	}
	if first.StatusCode() != http.StatusCreated {
		t.Fatalf("first create status = %d, want 201", first.StatusCode())
	}

	dupDesc := "over-ear ANC headphones by Sony, 30 hour battery"
	dup, err := c.CreateProductWithResponse(ctx, client.CreateProductJSONRequestBody{
		Title:       "Sony WH-1000XM5 wireless noise cancelling headphones",
		Category:    &category,
		Description: &dupDesc,
	})
	if err != nil {
		t.Fatalf("duplicate create: %v", err)
	}
	if dup.StatusCode() != http.StatusConflict || dup.JSON409 == nil {
		t.Fatalf("status = %d, want 409 with body", dup.StatusCode())
	}
	if dup.JSON409.Similar == nil || len(*dup.JSON409.Similar) == 0 {
		t.Errorf("expected >=1 similar, got %v", dup.JSON409.Similar)
	}
}

// TestE2E_CreateProduct_ExactDuplicate
// The exact-duplicate guard: submitting the byte-identical product twice. The
// first insert succeeds (201); the second is caught by the content-hash path and
// refused with 409 — without relying on the cosine threshold.
func TestE2E_CreateProduct_ExactDuplicate(t *testing.T) {
	c, _ := newE2E(t)
	ctx := context.Background()

	category := client.GAMING
	description := "handheld console with OLED screen and dock"
	body := client.CreateProductJSONRequestBody{
		Title:       "Nintendo Switch OLED",
		Category:    &category,
		Description: &description,
	}

	first, err := c.CreateProductWithResponse(ctx, body)
	if err != nil {
		t.Fatalf("first create: %v", err)
	}
	if first.StatusCode() != http.StatusCreated {
		t.Fatalf("first create status = %d, want 201", first.StatusCode())
	}

	again, err := c.CreateProductWithResponse(ctx, body)
	if err != nil {
		t.Fatalf("second create: %v", err)
	}
	if again.StatusCode() != http.StatusConflict || again.JSON409 == nil {
		t.Fatalf("status = %d, want 409 with body", again.StatusCode())
	}
	if again.JSON409.Similar == nil || len(*again.JSON409.Similar) == 0 {
		t.Errorf("expected the existing product under similar, got %v", again.JSON409.Similar)
	}
}

// TestE2E_CreateProduct_InvalidInput
// Error paths for POST /products: a missing title and an invalid category (typed
// client), plus malformed JSON (raw-body variant). Each returns a typed 400 and
// stores nothing.
func TestE2E_CreateProduct_InvalidInput(t *testing.T) {
	c, _ := newE2E(t)
	ctx := context.Background()

	t.Run("missing title", func(t *testing.T) {
		description := "no title here"
		resp, err := c.CreateProductWithResponse(ctx, client.CreateProductJSONRequestBody{Description: &description})
		if err != nil {
			t.Fatalf("request error: %v", err)
		}
		if resp.StatusCode() != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode())
		}
		if resp.JSON400 == nil {
			t.Errorf("expected a typed 400 error body, got none")
		}
	})
	t.Run("unknown category", func(t *testing.T) {
		category := client.Category("NOPE")
		resp, err := c.CreateProductWithResponse(ctx, client.CreateProductJSONRequestBody{Title: "x", Category: &category})
		if err != nil {
			t.Fatalf("request error: %v", err)
		}
		if resp.StatusCode() != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode())
		}
		if resp.JSON400 == nil {
			t.Errorf("expected a typed 400 error body, got none")
		}
	})
	t.Run("malformed json", func(t *testing.T) {
		resp, err := c.CreateProductWithBodyWithResponse(ctx, "application/json", strings.NewReader(`{"title":`))
		if err != nil {
			t.Fatalf("request error: %v", err)
		}
		if resp.StatusCode() != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode())
		}
		if resp.JSON400 == nil {
			t.Errorf("expected a typed 400 error body, got none")
		}
	})
}
