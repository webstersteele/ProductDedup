# product-dedup

A product de-duplication service in Go + Postgres. POST a new product
(title + description) and it tells you whether a similar product already exists
in the catalog, using semantic search.

Embeddings come from a pluggable provider, Ollama (local, free, default) or
OpenAI (hosted), selected with EMBEDDING_PROVIDER.

## How it works

Each product is embedded once as title + "\n" + description and stored in a
vector(N) column (N is the model's dimension; 768 for the default
nomic-embed-text, 1536 for OpenAI text-embedding-3-small). An incoming product
is embedded the same way and compared by cosine similarity:

    score = 1 - (stored_embedding <=> query_embedding)   // 1.0 means identical

Products scoring at or above the threshold (default 0.85, overridable per
request) are returned as matches, most-similar first. This default was picked by
evaluating dedup quality across 40 hand-written test cases. I performed a
threshold sweep across these test cases, measuring precision, recall and F1. 

## Architectural decisions

 - **pgvector cosine similarity** used instead of lexical/trigram matching, so reworded or paraphrased product are still caught.
 - **Normalization** lightwright before embedding. This could be improved in the future by adding thing like unit normalization.
 - **Embeddings** provider is a single interface, allowing pluggable providers underneath.
 - **0.85 Threshold** was chosen with a precision/recall/F1 sweep over a hand-labelled eval set.
 - **Exact-duplicate Guard** content hash of the normalized text with a UNIQUE constraint and INSERT ... ON CONFLICT makes concurrent exact-duplicate inserts atomic. Near-duplicate inserts remains best effort and would be a future area of improvement.
 - **Category** is an optional, pre-filter heuristic with a exact nearest-neighbour scan over the subset. This was added for latency reasons as the product catalogue scales. It doesn't affect accuracy on a clean catelog but introduces recall risk of mis-labelled categorized data. 
 - **Single binary** with a -mode flag which can be used to `serve` or `seed`.

## Next Steps

- Poduction readiness steps, like authorization and better liveness checks that ping the database