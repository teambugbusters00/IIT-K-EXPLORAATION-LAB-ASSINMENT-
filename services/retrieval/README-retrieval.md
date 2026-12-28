# VAIDH standalone real retrieval service
This serves the exact supplied public legal corpus (244 records, 1,000,000 words, 6,452 passages), original BM25 and frozen quantized all-MiniLM-L6-v2 embeddings, source-grounded answer/graph, and both trained passage rerankers. Client documents, meeting transcripts and private matter records are not loaded by this service. Its secure index bundle remains outside the public repository.

**Local real-data verification:** 30/30 query-method tests (10 questions × sparse/dense/hybrid) retained exact original top-20 passage rankings and all evaluation metrics; exact source offsets and source slices checked. 10/10 extractive answer outputs, 3/3 graph outputs, and 20/20 trained reranker candidate rankings matched original implementation; maximum reranker score difference 1.7e-16. Sparse Recall@5/MRR@5 .95/.88333; dense 1/.86667; hybrid 1/.80833. Mean 16.70 ms, median 17.21 ms over 30 HTTP test requests; peak process RSS 143.36 MiB. Stress test of 64 maximum-length hybrid requests with four concurrent clients passed; largest source payload 142,439 bytes and peak RSS 211.20 MiB. These are local CPU measurements, not Render results. Verify real cold start and cgroup peak after deployment. Reranker training annotations are proposed, not independently student-reviewed.

## Offline preparation, outside public repository
From repository root with original local prerequisites and the private data/model cache:
```sh
PYTHONPATH=. python services/retrieval/export_retrieval.py --data /private/Applied_AI_Student_Pack --model /private/minilm --cache /private/cache --out /private/retrieval-bundle
PYTHONPATH=. python services/retrieval/export_rank_model.py --bundle /private/retrieval-bundle --trusted-local-submission-zip /private/VAIDH_Submission_DRAFT.zip
```
The exporter requires the previously computed exact MiniLM cache and the complete public legal corpus. The second command converts both original trusted local logistic checkpoints to safe numeric data in SQLite; no pickle at serving time. The graph is exported from the same evaluated source-linked implementation. Generated bundle contains precisely `index.sqlite`, `embeddings.npy`, `manifest.json` (~33 MiB). Do not commit it or any supplied private matter/assignment files.

## Explicit encrypted seed into user's existing authorized Neon instance
Supply the secret `DATABASE_URL` securely and the independent `VAIDH_RETRIEVAL_BLOB_KEY` (random 32 bytes, standard base64). Never paste credentials into code, terminal logs or GitHub. Review the contents before running exactly one:
```sh
cd services/retrieval
pip install -r requirements-retrieval.txt
# PostgreSQL TCP with sslmode=verify-full and system trust root:
python bundle_bootstrap.py seed --bundle /private/retrieval-bundle --confirm-public-only
# OR native Node 20+ HTTPS Neon SQL seed:
node seed_http.mjs --bundle /private/retrieval-bundle --confirm-public-only
```
Only the dedicated `vaidh_retrieval_blobs` schema is used. Each file is AES-256-GCM encrypted in 1 MiB chunks with unique nonce and authenticated generation, filename, sequence, size and SHA256. A staged generation is activated atomically after all chunks have been written; prior generations are retained for safe in-progress reads. Failed seed must not replace active data. SQL metadata includes checksums and sizes, never raw legal text. Only the three allowed files are restored; all hashes, coverage and model hashes are checked before readiness.

## Render free service (one worker)
Root directory: `services/retrieval`. Build command:
```sh
pip install -r requirements-retrieval.txt && python fetch_assets.py
```
The fetcher downloads only public MiniLM model and tokenizer from Hugging Face and requires their exact pinned SHA-256 content. No private corpus is downloaded from GitHub. Start command:
```sh
uvicorn retrieval_service:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --limit-concurrency 4 --no-access-log
```
Set secret env vars `DATABASE_URL`, `VAIDH_RETRIEVAL_BLOB_KEY` (same key as seed), and `VAIDH_RETRIEVAL_KEY` (separate ≥32 character random bearer key). Default transport is verified TLS PostgreSQL TCP. If direct TCP is unavailable, explicitly set `VAIDH_RETRIEVAL_DB_TRANSPORT=http` (alias `VAIDH_NEON_TRANSPORT=http`) for secure Neon HTTPS SQL restore. No persistent disk: bundle is reconstructed in a temporary 0700 directory with 0600 files and removed on graceful shutdown. Startup refuses malformed or unavailable data; no fake fallback.

Server-side client uses header `Authorization: Bearer <service-key>` (never expose browser-side). Only health is public:
- `GET /health` readiness.
- `GET /v1/coverage` verified corpus metadata.
- `POST /v1/search` example body `{"query":"disputed contract","method":"hybrid","filters":{},"k":5}`; filters court, document_type, decision_date_from, decision_date_to; k ≤20.
- `POST /v1/answer` same body, returns results, answer, citations, limiting_evidence, abstained.
- `POST /v1/graph` same body, results, examined_paths, record_ids, graph_added, matching_rule.
- `POST /v1/rerank/word_only` or `/v1/rerank/word_char` same body; fixed top-20 hybrid pool, trained scoring, explicit proposed annotation status.
- `GET /v1/source/{doc_id}` exact original public record only.
A shared service key does not replace end-user/matter authorization on the core service. Never submit private matter text to this service; derived nonidentifying legal issue questions only.

## Local tests
```sh
python -m unittest -v test_bootstrap test_retrieval_service
```
Five synthetic tests passed including AES round trip, wrong-key/tampered/reordered rejection, path allowlist, auth, filters and checksums. The separate local legal-data verification above is not synthetic. No database write or deployment is made by these tests. The authorized owner must explicitly seed and verify the live service.
