// Package api is the HTTP transport layer (controller): it decodes requests,
// delegates to the service for business logic, and encodes responses. It holds
// no business logic of its own.
package api

import (
	"encoding/json"
	"errors"
	"log"
	"net/http"
	"strings"

	"github.com/NuzzleTeamSpace/product-dedup/internal/openapi"
	"github.com/NuzzleTeamSpace/product-dedup/internal/persistence"
	"github.com/NuzzleTeamSpace/product-dedup/internal/product"
	"github.com/NuzzleTeamSpace/product-dedup/internal/service"
)

// Controller holds the controller's dependency: the business-logic service.
type Controller struct {
	svc *service.Deduplicator
}

func New(svc *service.Deduplicator) *Controller { return &Controller{svc: svc} }

// Handler returns the router with all routes registered.
func (c *Controller) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthCheck", c.healthCheck)
	mux.HandleFunc("POST /products/check", c.checkProduct)
	mux.HandleFunc("POST /products", c.createProduct)
	return mux
}

func (c *Controller) healthCheck(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

// checkProduct reports whether a similar product already exists, without
// storing the incoming product.
func (c *Controller) checkProduct(w http.ResponseWriter, r *http.Request) {
	p, threshold, ok := decodeProduct(w, r)
	if !ok {
		return
	}

	res, err := c.svc.Check(r.Context(), p, threshold)
	if err != nil {
		writeServiceError(w, err)
		return
	}

	writeJSON(w, http.StatusOK, openapi.CheckResponse{
		Duplicate: ptr(len(res.Matches) > 0),
		Threshold: ptr(res.Threshold),
		Matches:   ptr(toMatches(res.Matches)),
	})
}

// createProduct stores a product. If a similar one already exists it refuses
// with 409 and returns the conflicting matches instead of inserting.
func (c *Controller) createProduct(w http.ResponseWriter, r *http.Request) {
	p, threshold, ok := decodeProduct(w, r)
	if !ok {
		return
	}

	res, err := c.svc.Create(r.Context(), p, threshold)
	if err != nil {
		writeServiceError(w, err)
		return
	}
	if !res.Created {
		writeJSON(w, http.StatusConflict, openapi.ConflictResponse{Similar: ptr(toMatches(res.Conflicts))})
		return
	}
	writeJSON(w, http.StatusCreated, openapi.CreateResponse{Id: ptr(res.ID)})
}

// decodeProduct parses and validates the request body, returning a domain
// product and the optional threshold. Validation failures are a transport
// concern (400) and are written directly to w.
func decodeProduct(w http.ResponseWriter, r *http.Request) (product.Product, *float64, bool) {
	var req openapi.ProductRequest
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON body")
		return product.Product{}, nil, false
	}

	title := strings.TrimSpace(req.Title)
	if title == "" {
		writeError(w, http.StatusBadRequest, "title is required")
		return product.Product{}, nil, false
	}
	if req.Category != nil && !req.Category.Valid() {
		writeError(w, http.StatusBadRequest, "invalid category")
		return product.Product{}, nil, false
	}

	p := product.Product{
		Title:       title,
		Category:    derefCategory(req.Category),
		Description: strings.TrimSpace(derefString(req.Description)),
	}
	return p, req.Threshold, true
}

func derefString(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}

func derefCategory(c *openapi.Category) string {
	if c == nil {
		return ""
	}
	return string(*c)
}

// toMatches converts internal store matches into the generated wire type.
func toMatches(matches []persistence.Match) []openapi.Match {
	out := make([]openapi.Match, 0, len(matches))
	for _, m := range matches {
		wire := openapi.Match{
			Id:          ptr(m.ID),
			Title:       ptr(m.Title),
			Description: ptr(m.Description),
			Score:       ptr(m.Score),
		}
		if m.Category != "" {
			wire.Category = ptr(openapi.Category(m.Category))
		}
		out = append(out, wire)
	}
	return out
}

// writeServiceError maps a service error kind onto the matching HTTP status.
// The full (wrapped) error is logged server-side; the client gets a short,
// non-leaky message.
func writeServiceError(w http.ResponseWriter, err error) {
	log.Printf("api: request failed: %v", err)
	switch {
	case errors.Is(err, service.ErrEmbed):
		writeError(w, http.StatusBadGateway, "embedding failed")
	case errors.Is(err, service.ErrInsert):
		writeError(w, http.StatusInternalServerError, "insert failed")
	case errors.Is(err, service.ErrLookup):
		writeError(w, http.StatusInternalServerError, "lookup failed")
	default:
		writeError(w, http.StatusInternalServerError, "internal error")
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		// The status/headers are already sent, so we can't change the response;
		// log it rather than swallow it (usually a client disconnect).
		log.Printf("api: encode response: %v", err)
	}
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, openapi.Error{Error: ptr(msg)})
}

func ptr[T any](v T) *T { return &v }
