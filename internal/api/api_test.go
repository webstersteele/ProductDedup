package api

import (
	"net/http/httptest"
	"testing"

	"github.com/NuzzleTeamSpace/product-dedup/client"
	"github.com/NuzzleTeamSpace/product-dedup/internal/openapi"
	"github.com/NuzzleTeamSpace/product-dedup/internal/persistence"
	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
)

// These tests confirm the openapi response types the handlers emit decode
// cleanly via the generated client's parsers — i.e. the server and client
// halves of the generated code agree on the wire format.

func sampleMatches() []persistence.Match {
	return []persistence.Match{
		{Product: product.Product{ID: 2, Title: "iPhone 15 Pro (256 GB)", Category: "MOBILE_DEVICES", Description: "..."}, Score: 0.93},
	}
}

func TestCheckResponseWire(t *testing.T) {
	matches := sampleMatches()
	rec := httptest.NewRecorder()
	writeJSON(rec, 200, openapi.CheckResponse{
		Duplicate: ptr(len(matches) > 0),
		Threshold: ptr(0.85),
		Matches:   ptr(toMatches(matches)),
	})

	parsed, err := client.ParseCheckProductResponse(rec.Result())
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if parsed.JSON200 == nil {
		t.Fatalf("JSON200 nil (status %d)", parsed.StatusCode())
	}
	if parsed.JSON200.Duplicate == nil || !*parsed.JSON200.Duplicate {
		t.Errorf("duplicate = %v, want true", parsed.JSON200.Duplicate)
	}
	if parsed.JSON200.Matches == nil || len(*parsed.JSON200.Matches) != 1 {
		t.Fatalf("matches = %+v, want 1", parsed.JSON200.Matches)
	}
	got := (*parsed.JSON200.Matches)[0]
	if got.Score == nil || *got.Score != 0.93 {
		t.Errorf("score = %v, want 0.93", got.Score)
	}
	if got.Category == nil || *got.Category != client.MOBILEDEVICES {
		t.Errorf("category = %v, want MOBILE_DEVICES", got.Category)
	}
}

func TestCreateResponseWire(t *testing.T) {
	rec := httptest.NewRecorder()
	writeJSON(rec, 201, openapi.CreateResponse{Id: ptr(21)})

	parsed, err := client.ParseCreateProductResponse(rec.Result())
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if parsed.JSON201 == nil || parsed.JSON201.Id == nil || *parsed.JSON201.Id != 21 {
		t.Fatalf("JSON201 = %+v, want id 21", parsed.JSON201)
	}
}

func TestConflictResponseWire(t *testing.T) {
	rec := httptest.NewRecorder()
	writeJSON(rec, 409, openapi.ConflictResponse{Similar: ptr(toMatches(sampleMatches()))})

	parsed, err := client.ParseCreateProductResponse(rec.Result())
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if parsed.JSON409 == nil || parsed.JSON409.Similar == nil || len(*parsed.JSON409.Similar) != 1 {
		t.Fatalf("JSON409 = %+v, want 1 similar", parsed.JSON409)
	}
}
