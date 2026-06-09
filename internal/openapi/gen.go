// Package openapi contains the model types generated from spec/openapi.json by
// oapi-codegen. Only the types are generated here (no server boilerplate); the
// HTTP handlers in internal/api can use these as the canonical request/response
// shapes.
package openapi

//go:generate go tool oapi-codegen -config config.yaml ../../spec/openapi.json
