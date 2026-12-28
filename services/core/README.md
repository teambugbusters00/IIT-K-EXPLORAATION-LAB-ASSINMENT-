# VAIDH Core (Render / Neon)
Core is one independent FastAPI service. It provides PDF ingestion, source/NER navigation, version-aware claims, review routing, failure diagnostics and scoped file transport for the other VAIDH services. No dataset is included in this directory or Docker image.

## Local run
```sh
pip install -r requirements.txt
# Install system tesseract and eng/hin language data (Debian: tesseract-ocr-eng tesseract-ocr-hin).
export VAIDH_DATA_BACKEND=local DATA_ROOT=/absolute/path/to/Applied_AI_Student_Pack
export VAIDH_TOKEN_SCOPES='{"<sha256-of-A-secret>":["matter-a"],"<sha256-of-B-secret>":["matter-b"]}'
uvicorn app:app --host 127.0.0.1 --port 10000 --workers 1 --no-access-log
```
Use cryptographically random long bearer tokens, never place a service token in client JS or browser state. Create hashes offline (e.g. Python hashlib.sha256(token.encode()).hexdigest()) and store raw secrets only in trusted server-side config. Distinct tokens for each matter; scope "public" for corpus access. The public corpus is shared legal material, but transport is authenticated. All routes other than health deny missing/invalid tokens. Tokens are static until rotated/restarted; not a replacement for individual user authentication and lifecycle management. Deploy a trusted application gateway that authenticates users before selecting matter-specific tokens.

## Explicit Neon setup
Set `DATABASE_URL` to a Neon PostgreSQL URL with `sslmode=verify-full`; this is mandatory for certificate/hostname verification. Set `VAIDH_BLOB_KEY` to a random 32-byte hex AES-GCM key; preserve this separately from the DB. Both are sensitive environment secrets. Set `VAIDH_TOKEN_SCOPES` as above. Do not set local mode on Render.

With approval and distinct dedicated Neon project/role:
```sh
python manage.py migrate
python manage.py seed --data-root /absolute/path/to/Applied_AI_Student_Pack
```
Migration creates only the vaidh_core namespace/tables; do not run against unrelated database without approval. Seed reads the approved runtime allowlist from original manifests and validates exact SHA-256, encrypts all blobs (including catalog metadata) before database transmission, and is immutable and idempotent on exact matches. All 14 runtime files include shared source PDFs, shared corpus and authorized matter inputs (five PDFs, one transcript). Evaluation/reference answer files and training splits are deliberately not uploaded. Keep seed source files off public GitHub. The optional ingest endpoint requires matching matter scope PLUS "ingest" scope, and allows only manifest-known path+hash; it cannot upload arbitrary files or override existing immutable versions. Database metadata includes opaque path/scope/digest and generic review routing metadata. Application AES-GCM encryption authenticates scope/path/digest with each ciphertext. Neon database credentials should be scoped to this service; no browser direct access. Seed is an explicit operator action, not a service startup action.

Run Docker on Render; one Uvicorn worker, bounded concurrency. No persistent Render disk required; private PDF bytes are read in memory and OCR raster scratch files are deleted in a temporary directory. Diagnostic failures are sanitized and no access logs (query strings) are emitted. Do not use HTTP outside localhost; Render HTTPS is required. This is a prototype service; no claim of audited production security.

## API
Bearer token required for all except `GET /healthz` (no sensitive details). `{matter}` is matter-a or matter-b, matching the token; public file scope requires public token.
- GET /v1/{matter}/documents
- GET /v1/{matter}/documents/{doc_id}?version=v1 (optional)
- GET /v1/{matter}/documents/{doc_id}/pdf or /page (PDF/PNG response)
- GET /v1/{matter}/reference-page?path=...&page=31
- GET /v1/{matter}/duplicates
- POST /v1/{matter}/compare {"version":"v2"} (pass version on each request, no shared global active state)
- POST /v1/{matter}/invoice {"version":"v2","query":"..."}
- POST /v1/{matter}/claims/check {"claim":"...","source":{"doc_id":"...","offset_start":0,"offset_end":100}}
- GET /v1/{matter}/reviews and POST /v1/{matter}/reviews/{id}/ack
- GET /v1/{matter}/diagnostics
- GET /v1/{scope}/files?path=... (raw bytes; allowed manifest runtime files only)
- POST /v1/{scope}/files?path=... (raw bytes; also ingest scope, checksum required)
Version-bearing IDs, e.g. `matter-a-response@v1`, remain immutable after v2 selection. Source offsets and exact text are extracted from the actual documents, not reference labels. The client must handle human-review decisions and avoid presenting party assertions as facts.

## Validation
```sh
DATA_ROOT=/absolute/path/to/Applied_AI_Student_Pack python -m unittest discover -s tests -v
```
Local integration suite exercises original data; no fixture/mock corpus. Database migration and cloud connectivity must be tested separately on an authorized dedicated Neon instance. No mock cloud success claims.

## Private meeting integration
After seeding the runtime corpus, import the exact Client A span boundaries and surrounding context from the local pack:
```sh
python manage.py seed-meeting-spans --data-root /absolute/path/Applied_AI_Student_Pack
```
This inserts an additional immutable AES-GCM encrypted blob scoped to matter-a, path `derived/matter-a-meeting-spans-v1.json`; no DB migration is necessary. The export function strips all labels, split and annotation-origin fields, and checks exact source offsets, source SHA-256, and context against the original transcript. No derived data is included with code. The existing raw file route cannot access this derived path. The operator can alternatively insert the export using the existing schema and identical AAD envelope; use `src.meeting_runtime.export_spans(LocalStore(root))` for the bytes. Only actual matter-A source spans are included, not all evaluation or training data.

Set server-only `VAIDH_MEETING_URL` to the exact HTTPS Render service origin (no path) and `VAIDH_MEETING_KEY` to the meeting inference service key (minimum 32 characters). The request sends only text and surrounding context in batches of at most 16; no raw metadata, labels, or auth token are sent to browser. POST /v1/matter-a/meeting-minutes uses the pretrained classifier's actual returned roles, validates cardinality/roles/confidence and builds source-grounded minutes. GET /v1/matter-a/meeting-spans exposes unlabeled span text/context and offsets to matter-A authenticated callers only. Neither route is available to matter B or public tokens. No minutes are persisted. Failed inference returns an error, never placeholder roles.

For hosted Neon, set `VAIDH_DATA_BACKEND=neon` (defaults to the verified HTTPS SQL transport), or explicitly set `VAIDH_NEON_TRANSPORT=http`. This transport uses Neon HTTPS with system trust roots, verified hostname, TLS 1.2+, no redirects, and only an explicit runtime SQL allowlist with bound parameters. The encrypted bytea fields are transmitted as base64. Each runtime statement is atomic; no cross-statement transaction is implied. The SQL URL still requires `sslmode=verify-full`; no insecure fallback is attempted. Operator migrations use `VAIDH_NEON_TRANSPORT=tcp` and verified PostgreSQL TLS, or an explicitly authorized HTTPS SQL migration client. Never disable certificate validation.
