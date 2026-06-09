// Package product defines the catalog product model, CSV loading, and the text
// normalization used to build embedding input.
package product

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"

	"golang.org/x/text/unicode/norm"
)

// Product is a single catalog entry loaded from the source CSV.
type Product struct {
	ID          int    `json:"id"`
	Title       string `json:"title"`
	Category    string `json:"category"`
	Description string `json:"description"`
}

// EmbedText returns the canonical text used to embed a product. Both the title
// and description are normalized first so that the same representation is
// produced at index time (seeding/insert) and query time, making vectors
// comparable regardless of superficial input differences.
func EmbedText(title, description string) string {
	title = Normalize(title)
	description = Normalize(description)
	if description == "" {
		return title
	}
	return title + "\n" + description
}

// Hash returns a stable content hash of a product's normalized embed text. Two
// products that normalize to the same text (e.g. case/whitespace/punctuation
// variants) share a hash, which backs the exact-duplicate UNIQUE constraint.
func Hash(title, description string) string {
	sum := sha256.Sum256([]byte(EmbedText(title, description)))
	return hex.EncodeToString(sum[:])
}

// punctReplacer standardizes a few common punctuation variants that Unicode
// normalization leaves untouched (curly quotes and long dashes).
var punctReplacer = strings.NewReplacer(
	"‘", "'", "’", "'", // ‘ ’ -> '
	"“", `"`, "”", `"`, // “ ” -> "
	"–", "-", "—", "-", // – — -> -
)

// Normalize cleans text before embedding. It is intentionally lightweight — the
// goal is consistent, comparable inputs, not exhaustive cleansing:
//   - Unicode NFKC normalization (character standardization: folds
//     compatibility variants like full-width chars and non-breaking spaces)
//   - standardizes common smart-quote / dash variants
//   - lowercases
//   - trims and collapses runs of whitespace to single spaces
//
// Further steps (stop-word/diacritic removal, unit normalization, etc.) could
// be layered on here.
func Normalize(s string) string {
	s = norm.NFKC.String(s)
	s = punctReplacer.Replace(s)
	s = strings.ToLower(s)
	s = strings.Join(strings.Fields(s), " ")
	return s
}
