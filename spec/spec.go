// Package spec holds the OpenAPI document for the product-dedup API. It is the
// single source of truth: the server serves it at /openapi.json, and
// oapi-codegen generates the server types (internal/openapi) and the test
// client (client) from the same file.
package spec

import _ "embed"

// JSON is the raw OpenAPI 3.0 document.
//
//go:embed openapi.json
var JSON []byte
