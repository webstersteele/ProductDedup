package client_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/NuzzleTeamSpace/product-dedup/client"
)

// stubServer stands in for a running product-dedup API so the generated client
// can be exercised without a database or OpenAI key. Real integration tests
// would point client.NewClientWithResponses at an actual server URL instead.
func stubServer(t *testing.T) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()

	mux.HandleFunc("POST /products/check", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_ = json.NewEncoder(w).Encode(client.CheckResponse{
			Duplicate: ptr(true),
			Threshold: ptr(0.85),
			Matches: &[]client.Match{
				{Id: ptr(2), Title: ptr("iPhone 15 Pro (256 GB)"), Score: ptr(0.93)},
			},
		})
	})

	mux.HandleFunc("POST /products", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusConflict)
		_ = json.NewEncoder(w).Encode(client.ConflictResponse{
			Similar: &[]client.Match{{Id: ptr(5), Score: ptr(0.91)}},
		})
	})

	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts
}

func TestCheckProduct(t *testing.T) {
	ts := stubServer(t)

	c, err := client.NewClientWithResponses(ts.URL)
	if err != nil {
		t.Fatalf("new client: %v", err)
	}

	resp, err := c.CheckProductWithResponse(context.Background(), client.CheckProductJSONRequestBody{
		Title:       "Apple iPhone 15 Pro 256 GB",
		Description: ptr("A17 Pro titanium, 256 gigabytes of storage"),
	})
	if err != nil {
		t.Fatalf("check: %v", err)
	}
	if resp.StatusCode() != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode())
	}
	if resp.JSON200 == nil || resp.JSON200.Duplicate == nil || !*resp.JSON200.Duplicate {
		t.Fatalf("expected duplicate=true, got %+v", resp.JSON200)
	}
	if resp.JSON200.Matches == nil || len(*resp.JSON200.Matches) != 1 {
		t.Fatalf("expected 1 match, got %+v", resp.JSON200.Matches)
	}
}

func TestCreateProductConflict(t *testing.T) {
	ts := stubServer(t)

	c, err := client.NewClientWithResponses(ts.URL)
	if err != nil {
		t.Fatalf("new client: %v", err)
	}

	resp, err := c.CreateProductWithResponse(context.Background(), client.CreateProductJSONRequestBody{
		Title: "iPhone 15 Pro",
	})
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	if resp.StatusCode() != http.StatusConflict {
		t.Fatalf("status = %d, want 409", resp.StatusCode())
	}
	if resp.JSON409 == nil || resp.JSON409.Similar == nil || len(*resp.JSON409.Similar) != 1 {
		t.Fatalf("expected 1 conflicting match, got %+v", resp.JSON409)
	}
}

func ptr[T any](v T) *T { return &v }
