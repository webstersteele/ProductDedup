# product-dedup

A product de-duplication **service** in Go + Postgres. You `POST` a new product
(title + description) and it tells you whether a similar product already exists
in the catalog, using **semantic** search: text embeddings stored in
Postgres via [`pgvector`](https://github.com/pgvector/pgvector).

Embeddings come from a pluggable provider — **Ollama** (local, free, default) or
**OpenAI** (hosted) — selected with `EMBEDDING_PROVIDER`.

## How it works

Each product is embedded once as `title + "\n" + description` and stored in a
`vector(N)` column (N = the model's dimension; 768 for the default
`nomic-embed-text`, 1536 for OpenAI `text-embedding-3-small`). An incoming
product is embedded the same way and compared by **cosine similarity**:

```
score = 1 - (stored_embedding <=> query_embedding)   -- 1.0 == identical
```

Products scoring at or above the threshold (default `0.85`, overridable per
request) are returned as matches, most-similar first. This default was picked by 
evaluating dedup quality across 40 hand-written test cases. I performed a threshold sweep
across these test cases, measuring precision, recall and F1. See [Evaluating dedup quality](#evaluating-dedup-quality) for 
more information and instructions to run the evaluator yourself. 

## Layout

```
product-dedup/
  main.go            Entry point; -mode=serve (default) | seed
  internal/api/      HTTP handlers
  internal/embeddings/ Pluggable embedder: Ollama (local) + OpenAI
  internal/persistence/ pgvector access + cosine query + schema migration (dto.go)
  internal/product/  Product model + CSV loader + EmbedText
  internal/config/   Env-based configuration
  internal/openapi/  Generated model types (oapi-codegen, models only)
  spec/              openapi.json (single source of truth) + embed
  client/            Generated typed HTTP client, for use in tests
  eval_test.go       Dedup-quality eval: cosine threshold sweep (precision/recall/F1)
  testdata/          Labeled eval pairs + cached embeddings
  data/products.csv  Sample catalog: 1024 products (id,title,category,description) across 16 categories
  docker-compose.yml Local Postgres 16 + pgvector
```

## OpenAPI codegen

`spec/openapi.json` is the single source of truth. The server embeds it
(serving it at `GET /openapi.json`) and [oapi-codegen](https://github.com/oapi-codegen/oapi-codegen)
generates two things from it:

- `internal/openapi/types.gen.go` — **models only** (request/response types) for
  the server side.
- `client/client.gen.go` — a **typed HTTP client** (`ClientWithResponses`) used
  in tests; see `client/client_test.go` for an example driving it against an
  `httptest` server.

oapi-codegen is pinned as a Go tool dependency. Regenerate after editing the
spec:

```sh
go generate ./...
```

## Run it

By default embeddings run **locally via Ollama** (free, no API key):

```sh
# 0. Start a local embedding model (default provider)
ollama serve            # if not already running
ollama pull nomic-embed-text

# 1. Start Postgres + pgvector
docker compose up -d

# 2. Embed + seed the catalog from the CSV
go run . -mode=seed

# 3. Start the API (listens on :8080; serve is the default mode)
go run .
```

To use OpenAI instead:

```sh
export EMBEDDING_PROVIDER=openai
export OPENAI_API_KEY=sk-...
# (defaults: text-embedding-3-small, EMBEDDING_DIM=1536)
```

Config via env vars (see `.env.example`):
- `EMBEDDING_PROVIDER` — `ollama` (default) or `openai`
- `OLLAMA_URL` (default `http://localhost:11434`)
- `OPENAI_API_KEY` (required only when provider is `openai`)
- `EMBEDDING_MODEL` (default per provider: `nomic-embed-text` / `text-embedding-3-small`)
- `EMBEDDING_DIM` — must match the model & the `vector(N)` column (default 768 / 1536).
  Changing it on an existing DB needs `docker compose down -v` + re-seed.
- `DATABASE_URL` (default `postgres://postgres:postgres@localhost:5432/dedup?sslmode=disable`)
- `PORT` (default `8080`)

## API

### `POST /products/check`
Reports duplicates without storing anything.

```sh
curl -X POST localhost:8080/products/check -H 'Content-Type: application/json' \
  -d '{"title":"Apple iPhone 15 Pro 256 GB","description":"A17 Pro titanium, 256 gigabytes of storage"}'
```
```json
{
  "duplicate": true,
  "threshold": 0.85,
  "matches": [
    {"id": 2, "title": "iPhone 15 Pro (256 GB)", "description": "...", "score": 0.93}
  ]
}
```

Optional `"threshold": 0.9` in the body tightens/loosens matching.

Optionally pass a `"category"` from the fixed enum (`ELECTRONICS`, `COMPUTERS`,
`MOBILE_DEVICES`, `AUDIO`, `GAMING`, `PHOTOGRAPHY`, `WEARABLES`,
`HOME_APPLIANCES`, `ACCESSORIES`, `CLOTHING`, `BEAUTY`, `GROCERY`, `TOYS`,
`SPORTS_OUTDOORS`, `BOOKS_MEDIA`, `OTHER`). When supplied, the similarity search
is **heuristically pre-filtered** to that category (an unknown value is
rejected with `400`). On `POST /products` the category is also stored with the
product.

### `POST /products`
Inserts a product — unless a similar one already exists, in which case it
returns `409 Conflict` with the conflicting matches instead of inserting.

Exact (normalized-text) duplicates are caught cheaply and **atomically**: a
content-hash lookup short-circuits before embedding, and a `UNIQUE` constraint
on that hash makes the check-then-insert race impossible (a lost race surfaces
as a `409`). Near-duplicates are caught by the (best-effort) cosine search.

```json
// 201 Created
{"id": 21}

// 409 Conflict
{"similar": [{"id": 5, "title": "...", "score": 0.91}]}
```

### `GET /healthCheck`
Liveness check → `{"status":"ok"}`.

## Evaluating dedup quality

`eval_test.go` measures how well cosine similarity separates true duplicates
from non-duplicates and sweeps the decision threshold (precision / recall / F1).
The labeled set lives in `testdata/eval_pairs.csv` (~40 hand-picked pairs:
reworded duplicates, hard same-category negatives, and easy cross-category
negatives).

It is DB-free on purpose: cosine is a deterministic function of the vectors and
pgvector's `<=>` is exactly `1 - cosine`, so scores here match production
(computed over float32, matching pgvector's `float4` storage). It does *not*
capture retrieval effects (whole-catalog ranking, top-K, HNSW approximation) —
that needs the full pipeline against Postgres.

Embeddings are cached in `testdata/eval_vectors.json` (keyed by a hash of the
normalized embed text). **Commit that file** so the eval runs in CI without any
provider. Populate/refresh it once (via the configured provider) whenever the
labeled set changes:

```sh
# default provider (local Ollama):
go test -run TestDedupQuality -v .
# or via OpenAI:
EMBEDDING_PROVIDER=openai OPENAI_API_KEY=sk-... go test -run TestDedupQuality -v .
```

If the cache is incomplete and the provider is unavailable, the test skips. The
sweep table is the deliverable — use it to justify / re-pick the `0.85`
threshold. (Vectors are provider-specific; regenerate the cache if you switch.)

## Tuning duplicate detection

- **Threshold**: raise it to only flag very close matches, lower it to catch
  looser ones. Pass per-request via the `threshold` field. Cosine similarity on
  embeddings sits high, so meaningful values are roughly `0.8`–`0.95`.
- **Model**: change `EMBEDDING_MODEL` (and the column dimension) to trade
  quality vs. cost.
- **Index**: an HNSW cosine index on `embedding` is created automatically and
  speeds up unfiltered similarity search as the catalog grows.
- **Category search is exact**: when a `category` is supplied, the query
  pre-filters to that category and does an *exact* nearest-neighbor scan over
  the (small) subset, bypassing HNSW. HNSW would otherwise post-filter a fixed
  candidate pool and could miss in-category matches for a rare category.
