// Package embeddings turns product text into vectors for semantic duplicate
// detection. It supports multiple providers behind a single Embedder interface:
// OpenAI (hosted, paid) and Ollama (local, free).
package embeddings

import (
	"context"
	"fmt"
)

// Provider identifiers accepted by New.
const (
	ProviderOpenAI = "openai"
	ProviderOllama = "ollama"
)

// Embedder turns a batch of texts into one vector each, in input order.
type Embedder interface {
	Embed(ctx context.Context, inputs []string) ([][]float32, error)
}

// Config selects and configures an embedding provider. Using a struct (rather
// than positional string args) keeps the fields named at the call site.
type Config struct {
	Provider  string // ProviderOllama (default) or ProviderOpenAI
	Model     string // provider-specific model name
	OpenAIKey string // required when Provider is ProviderOpenAI
	OllamaURL string // base URL when Provider is ProviderOllama
}

// New builds an Embedder for the configured provider.
//
//   - ProviderOllama: local, free; talks to Config.OllamaURL.
//   - ProviderOpenAI: hosted; requires Config.OpenAIKey.
func New(cfg Config) (Embedder, error) {
	switch cfg.Provider {
	case ProviderOllama:
		return NewOllama(cfg.OllamaURL, cfg.Model), nil
	case ProviderOpenAI:
		if cfg.OpenAIKey == "" {
			return nil, fmt.Errorf("embeddings: OPENAI_API_KEY is required for the %q provider", ProviderOpenAI)
		}
		return NewOpenAI(cfg.OpenAIKey, cfg.Model), nil
	default:
		return nil, fmt.Errorf("embeddings: unknown provider %q (want %q or %q)", cfg.Provider, ProviderOllama, ProviderOpenAI)
	}
}
