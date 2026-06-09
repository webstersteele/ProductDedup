package main_test

// Dedup-quality evaluation. It measures how well cosine similarity over the
// product embeddings separates true duplicates from non-duplicates, and sweeps
// the decision threshold to report precision/recall/F1.
//
// It is deliberately DB-free: cosine similarity is a deterministic function of
// the two vectors and pgvector's `<=>` is exactly 1 - cosine, so the score is
// reproduced faithfully here (computed over float32 vectors, matching
// pgvector's float4 storage). What this does NOT capture is retrieval behavior
// (whole-catalog ranking, top-K, HNSW approximation) — that needs the full
// pipeline against Postgres.
//
// Embeddings are cached in testdata/eval_vectors.json (keyed by a hash of the
// normalized embed text). Commit that file so the eval runs in CI with no API
// key. Run once with OPENAI_API_KEY set to populate/extend it when the labeled
// set changes:
//
//	OPENAI_API_KEY=sk-... go test -run TestDedupQuality -v .

import (
	"context"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"sort"
	"strconv"
	"testing"

	"github.com/NuzzleTeamSpace/product-dedup/internal/config"
	"github.com/NuzzleTeamSpace/product-dedup/internal/embeddings"
	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
)

const (
	pairsPath   = "testdata/eval_pairs.csv"
	vectorsPath = "testdata/eval_vectors.json"
)

type evalPair struct {
	aText, bText string
	duplicate    bool
}

func TestDedupQuality(t *testing.T) {
	pairs := loadPairs(t)
	vecs := ensureVectors(t, pairs)

	type scored struct {
		sim float64
		dup bool
	}
	scores := make([]scored, 0, len(pairs))
	var sumPos, sumNeg float64
	var nPos, nNeg int
	for _, p := range pairs {
		sim := cosine(vecs[vecKey(p.aText)], vecs[vecKey(p.bText)])
		scores = append(scores, scored{sim: sim, dup: p.duplicate})
		if p.duplicate {
			sumPos += sim
			nPos++
		} else {
			sumNeg += sim
			nNeg++
		}
	}
	meanPos, meanNeg := sumPos/float64(nPos), sumNeg/float64(nNeg)

	t.Logf("pairs=%d (dup=%d, non-dup=%d) | mean cosine: dup=%.3f non-dup=%.3f",
		len(pairs), nPos, nNeg, meanPos, meanNeg)
	t.Logf("threshold  precision  recall      f1   (TP FP FN TN)")

	var bestF1, bestT float64
	var defPrec, defRec, defF1 float64
	for ti := 70; ti <= 95; ti++ {
		thr := float64(ti) / 100
		var tp, fp, fn, tn int
		for _, s := range scores {
			switch pred := s.sim >= thr; {
			case pred && s.dup:
				tp++
			case pred && !s.dup:
				fp++
			case !pred && s.dup:
				fn++
			default:
				tn++
			}
		}
		prec, rec := safeDiv(tp, tp+fp), safeDiv(tp, tp+fn)
		f1 := 0.0
		if prec+rec > 0 {
			f1 = 2 * prec * rec / (prec + rec)
		}
		t.Logf("  %.2f       %.3f     %.3f   %.3f   (%2d %2d %2d %2d)", thr, prec, rec, f1, tp, fp, fn, tn)
		if f1 > bestF1 {
			bestF1, bestT = f1, thr
		}
		if ti == 85 {
			defPrec, defRec, defF1 = prec, rec, f1
		}
	}
	t.Logf("default 0.85 -> precision=%.3f recall=%.3f f1=%.3f", defPrec, defRec, defF1)
	t.Logf("best F1      -> %.3f at threshold %.2f", bestF1, bestT)

	// Sanity floors. The sweep table above is the real deliverable (use it to
	// pick the operating threshold); these just guard against a broken eval set
	// or a mis-wired embedding model.
	if meanPos <= meanNeg {
		t.Errorf("embeddings not discriminative: mean dup cosine %.3f <= non-dup %.3f", meanPos, meanNeg)
	}
	if bestF1 < 0.6 {
		t.Errorf("best F1 %.3f below sanity floor 0.6 — check the eval set or embedding model", bestF1)
	}
}

// loadPairs reads the labeled CSV and precomputes each side's embed text.
func loadPairs(t *testing.T) []evalPair {
	t.Helper()
	f, err := os.Open(pairsPath)
	if err != nil {
		t.Fatalf("open pairs: %v", err)
	}
	defer f.Close()

	r := csv.NewReader(f)
	r.FieldsPerRecord = 7
	rows, err := r.ReadAll()
	if err != nil {
		t.Fatalf("read pairs: %v", err)
	}
	if len(rows) < 2 {
		t.Fatal("eval set is empty")
	}

	pairs := make([]evalPair, 0, len(rows)-1)
	for i, row := range rows[1:] {
		dup, err := strconv.ParseBool(row[6])
		if err != nil {
			t.Fatalf("row %d: bad duplicate value %q: %v", i+2, row[6], err)
		}
		pairs = append(pairs, evalPair{
			aText:     product.EmbedText(row[0], row[1]),
			bText:     product.EmbedText(row[3], row[4]),
			duplicate: dup,
		})
	}
	return pairs
}

// ensureVectors returns embeddings for every text in the pairs, loading from
// the on-disk cache and only calling the configured provider for cache misses
// (then persisting them). If anything is missing and no provider is available,
// the test is skipped.
func ensureVectors(t *testing.T, pairs []evalPair) map[string][]float32 {
	t.Helper()
	cache := loadCache(t)

	need := map[string]struct{}{}
	for _, p := range pairs {
		need[p.aText] = struct{}{}
		need[p.bText] = struct{}{}
	}
	var missing []string
	for text := range need {
		if _, ok := cache[vecKey(text)]; !ok {
			missing = append(missing, text)
		}
	}
	if len(missing) == 0 {
		return cache
	}
	sort.Strings(missing) // deterministic request order

	emb, err := embeddings.New(embeddings.Config{
		Provider:  config.EmbeddingProvider(),
		Model:     config.EmbeddingModel(),
		OpenAIKey: config.OpenAIAPIKey(),
		OllamaURL: config.OllamaURL(),
	})
	if err != nil {
		t.Skipf("%d embeddings missing from %s and no provider available: %v", len(missing), vectorsPath, err)
	}

	vecs, err := emb.Embed(context.Background(), missing)
	if err != nil {
		t.Skipf("%d embeddings missing and provider %q unavailable: %v", len(missing), config.EmbeddingProvider(), err)
	}
	for i, text := range missing {
		cache[vecKey(text)] = vecs[i]
	}
	saveCache(t, cache)
	t.Logf("embedded %d new texts via %q; %s now holds %d vectors (commit it)",
		len(missing), config.EmbeddingProvider(), vectorsPath, len(cache))
	return cache
}

func loadCache(t *testing.T) map[string][]float32 {
	t.Helper()
	b, err := os.ReadFile(vectorsPath)
	if err != nil {
		if os.IsNotExist(err) {
			return map[string][]float32{}
		}
		t.Fatalf("read vector cache: %v", err)
	}
	cache := map[string][]float32{}
	if err := json.Unmarshal(b, &cache); err != nil {
		t.Fatalf("parse vector cache: %v", err)
	}
	return cache
}

func saveCache(t *testing.T, cache map[string][]float32) {
	t.Helper()
	b, err := json.MarshalIndent(cache, "", " ")
	if err != nil {
		t.Fatalf("marshal vector cache: %v", err)
	}
	if err := os.WriteFile(vectorsPath, b, 0o644); err != nil {
		t.Fatalf("write vector cache: %v", err)
	}
}

// vecKey is the cache key for a piece of embed text.
func vecKey(text string) string {
	sum := sha256.Sum256([]byte(text))
	return hex.EncodeToString(sum[:])
}

// cosine returns cosine similarity over float32 vectors (pgvector stores
// float4, so we keep the inputs at that precision to match production scores).
func cosine(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func safeDiv(num, den int) float64 {
	if den == 0 {
		return 0
	}
	return float64(num) / float64(den)
}
