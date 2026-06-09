package embeddings

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const defaultOllamaURL = "http://localhost:11434"

// OllamaClient calls a local Ollama server's embeddings API (/api/embed). It
// requires no API key and runs entirely on the host.
type OllamaClient struct {
	baseURL string
	model   string
	http    *http.Client
}

// NewOllama returns an Ollama-backed Embedder. An empty baseURL defaults to
// http://localhost:11434.
func NewOllama(baseURL, model string) *OllamaClient {
	if baseURL == "" {
		baseURL = defaultOllamaURL
	}
	return &OllamaClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		model:   model,
		// Local models can be slow to load on first use; allow generous time.
		http: &http.Client{Timeout: 120 * time.Second},
	}
}

type ollamaRequest struct {
	Model string   `json:"model"`
	Input []string `json:"input"`
}

type ollamaResponse struct {
	Embeddings [][]float32 `json:"embeddings"`
	Error      string      `json:"error"`
}

// Embed returns one embedding vector per input string, in input order, in a
// single batched request.
func (c *OllamaClient) Embed(ctx context.Context, inputs []string) ([][]float32, error) {
	if len(inputs) == 0 {
		return nil, nil
	}

	body, err := json.Marshal(ollamaRequest{Model: c.model, Input: inputs})
	if err != nil {
		return nil, fmt.Errorf("embeddings: marshal request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/api/embed", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("embeddings: new request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.http.Do(req)
	if err != nil {
		return nil, fmt.Errorf("embeddings: request failed (is ollama running at %s?): %w", c.baseURL, err)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("embeddings: read response: %w", err)
	}

	var parsed ollamaResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, fmt.Errorf("embeddings: decode response (status %d): %w", resp.StatusCode, err)
	}
	if resp.StatusCode != http.StatusOK || parsed.Error != "" {
		msg := parsed.Error
		if msg == "" {
			msg = string(raw)
		}
		return nil, fmt.Errorf("embeddings: ollama error (status %d): %s", resp.StatusCode, msg)
	}
	if len(parsed.Embeddings) != len(inputs) {
		return nil, fmt.Errorf("embeddings: expected %d embeddings, got %d", len(inputs), len(parsed.Embeddings))
	}
	return parsed.Embeddings, nil
}
