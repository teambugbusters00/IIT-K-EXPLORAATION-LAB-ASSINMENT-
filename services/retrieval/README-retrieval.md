# VAIDH standalone retrieval service (not a deployment)
This is an alternative runtime for the exact locally evaluated public corpus. The current full engine was measured at roughly 769 MiB RSS with MiniLM, exceeding a 512 MB free instance. The standalone path removes corpus-wide Python strings, sklearn, SciPy, PyTorch, and Streamlit from the serving process; it stores exact precomputed BM25 postings and source data in SQLite, and memory-maps the original pretrained embeddings. It uses the same model/token limit, hybrid RRF and source offsets. Actual memory/quality still require a real-data benchmark before deployment. Three synthetic tests passed (source/filters/rank, hash mismatch rejection, HTTP bearer authentication). They do not establish legal-corpus quality or ONNX memory.

## Offline preparation (not on Render)
Run from the repository root; the service lives under services/retrieval. Preserve the local assignment pack and existing exact cached MiniLM vectors outside the repository. Install the original local prerequisites and these service requirements. Run:

```sh
PYTHONPATH=. python services/retrieval/export_retrieval.py --data /private/Applied_AI_Student_Pack --model /private/minilm --cache /private/cache --out /private/retrieval-bundle
```

The exporter checks the previously computed embedding cache fingerprint, requires the ONNX backend and all 244 public legal records, and exports only public-corpus data. Never publish the output to a public repo or share it externally without authorization. The student pack, client matters, evaluation materials, and meeting transcripts remain local. The model directory contains only pretrained checkpoint files. Bundle delivery is separately necessary: free Render services lack persistent disks, and GitHub publication is not a secure way to supply private data. No automatic external upload is implemented.

## Serving
```sh
cd services/retrieval
pip install -r requirements-retrieval.txt
# Supply VAIDH_RETRIEVAL_KEY via a secret store; at least 32 random characters.
# Supply VAIDH_RETRIEVAL_BUNDLE and VAIDH_DENSE_MODEL as mounted paths.
uvicorn retrieval_service:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --limit-concurrency 4 --no-access-log
```

Send `Authorization: Bearer <server-secret>` from the server-side frontend, never client JavaScript. Health endpoint is public and reports only readiness; all other endpoints require the key. `POST /v1/search` body: `{"query":"disputed contract", "method":"hybrid","filters":{},"k":5}`. `GET /v1/coverage` and `GET /v1/source/{doc_id}` are also supported. No private document or petition path is accepted.

Graph, claims, private document pages, minutes, reranking, and user/matter authorization remain separate existing local functions. Do not call this endpoint with private case text; only derived, nonidentifying legal issue questions. In particular, a shared server key is service authentication, not client identity authorization.

## Validation still needed
- Repeat all ten exact queries and filters in the full original engine versus the standalone API, comparing ranks, sources, offsets and metrics; compare scores with tolerances appropriate for float32 accumulation.
- Run with the actual local ONNX checkpoint and full cache in a 512 MB constrained environment, measuring cgroup memory peak and process RSS through startup, repeated query, 20-result source response, and concurrent burst. Host memory accounting includes mapped pages and cache; 9.5 MiB embeddings alone is not total memory.
- Require a meaningful safety margin below the limit, not merely one successful request. If unsafe, keep real legal retrieval local or use a larger justified instance with user approval; do not silently substitute a tiny dataset or mock.
- No Render deployment, paid resources or external uploads performed.
