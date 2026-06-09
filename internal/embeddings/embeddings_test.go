package embeddings

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestOllamaEmbed verifies the Ollama client builds the right request and parses
// the /api/embed response shape, using an httptest stub (no live Ollama).
func TestOllamaEmbed(t *testing.T) {
	var gotReq ollamaRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/embed" {
			t.Errorf("path = %q, want /api/embed", r.URL.Path)
		}
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &gotReq)
		_ = json.NewEncoder(w).Encode(ollamaResponse{
			Embeddings: [][]float32{{0.1, 0.2, 0.3}, {0.4, 0.5, 0.6}},
		})
	}))
	defer srv.Close()

	c := NewOllama(srv.URL, "nomic-embed-text")
	out, err := c.Embed(context.Background(), []string{"a", "b"})
	if err != nil {
		t.Fatalf("embed: %v", err)
	}
	if gotReq.Model != "nomic-embed-text" || len(gotReq.Input) != 2 {
		t.Errorf("request = %+v", gotReq)
	}
	if len(out) != 2 || len(out[0]) != 3 || out[1][2] != 0.6 {
		t.Fatalf("unexpected embeddings: %+v", out)
	}
}

func TestOllamaEmbedError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_ = json.NewEncoder(w).Encode(ollamaResponse{Error: "model not found"})
	}))
	defer srv.Close()

	c := NewOllama(srv.URL, "missing")
	if _, err := c.Embed(context.Background(), []string{"a"}); err == nil {
		t.Fatal("expected error, got nil")
	}
}

func TestNewFactory(t *testing.T) {
	if _, err := New(Config{Provider: ProviderOllama, Model: "nomic-embed-text"}); err != nil {
		t.Errorf("ollama: %v", err)
	}
	if _, err := New(Config{Provider: ProviderOpenAI, Model: "m"}); err == nil {
		t.Error("openai without key should error")
	}
	if _, err := New(Config{Provider: ProviderOpenAI, Model: "m", OpenAIKey: "sk-x"}); err != nil {
		t.Errorf("openai with key: %v", err)
	}
	if _, err := New(Config{Provider: "bogus"}); err == nil {
		t.Error("unknown provider should error")
	}
}
