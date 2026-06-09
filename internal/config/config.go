// Package config reads the service's configuration from environment variables,
// with local-development defaults.
package config

import (
	"os"
	"strconv"

	"github.com/NuzzleTeamSpace/product-dedup/internal/embeddings"
)

// DatabaseURL returns the Postgres DSN from the environment, falling back to a
// local development default that matches docker-compose.yml.
func DatabaseURL() string {
	if v := os.Getenv("DATABASE_URL"); v != "" {
		return v
	}
	return "postgres://postgres:postgres@localhost:5432/dedup?sslmode=disable"
}

// Port returns the HTTP port from the environment, defaulting to 8080.
func Port() string {
	if v := os.Getenv("PORT"); v != "" {
		return v
	}
	return "8080"
}

// EmbeddingProvider selects the embeddings backend: ollama (local, free,
// default) or openai (hosted, paid).
func EmbeddingProvider() string {
	if v := os.Getenv("EMBEDDING_PROVIDER"); v != "" {
		return v
	}
	return embeddings.ProviderOllama
}

// OpenAIAPIKey returns the OpenAI API key (only used when EMBEDDING_PROVIDER is
// "openai").
func OpenAIAPIKey() string {
	return os.Getenv("OPENAI_API_KEY")
}

// OllamaURL returns the base URL of the local Ollama server.
func OllamaURL() string {
	if v := os.Getenv("OLLAMA_URL"); v != "" {
		return v
	}
	return "http://localhost:11434"
}

// EmbeddingModel returns the embedding model, defaulting per provider
// (nomic-embed-text for ollama, text-embedding-3-small for openai).
func EmbeddingModel() string {
	if v := os.Getenv("EMBEDDING_MODEL"); v != "" {
		return v
	}
	if EmbeddingProvider() == embeddings.ProviderOpenAI {
		return "text-embedding-3-small"
	}
	return "nomic-embed-text"
}

// EmbeddingDim returns the embedding dimension, which MUST match the chosen
// model and the products.embedding column. Defaults per provider's default
// model (768 for nomic-embed-text, 1536 for text-embedding-3-small). Override
// with EMBEDDING_DIM when using a different model.
func EmbeddingDim() int {
	if v := os.Getenv("EMBEDDING_DIM"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	if EmbeddingProvider() == embeddings.ProviderOpenAI {
		return 1536
	}
	return 768
}
