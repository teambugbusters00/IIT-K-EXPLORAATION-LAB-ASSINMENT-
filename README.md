# VAIDH — source-grounded legal research workspace

Independent Applied AI Developer assessment prototype for Exploration Lab, IIT Kanpur. Not a production legal service or legal advice. The supplied corpus and client exercise are assessment material. A party's claim is not proof of payment.

## Run locally (CPU, no account or paid API)

1. Obtain the original assignment pack from the lab. Extract it **outside this repository**. Do not publish the supplied data, client documents, meeting transcripts, review files, model caches or private reports.
2. Python 3.11/3.12. Install Tesseract 5 plus English and Hindi language packs (e.g. Ubuntu `sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin`; this is a reviewer-side setup command).
3. Set up the environment and external locations:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-pretrained.txt
export VAIDH_DATA_ROOT=/absolute/path/Applied_AI_Student_Pack
export DATA_ROOT="$VAIDH_DATA_ROOT"
export VAIDH_ARTIFACTS_ROOT=/absolute/path/vaidh-local-artifacts
mkdir -p "$VAIDH_ARTIFACTS_ROOT"
```
On Windows PowerShell: use `.venv\Scripts\Activate.ps1` and set environment variables using `$env:VAIDH_DATA_ROOT = "C:\path\Applied_AI_Student_Pack"`. Keep paths outside the repo.

Download the compact pretrained MiniLM ONNX assets to a private model folder once (no data sent to Hugging Face):

```bash
mkdir -p /absolute/path/private/minilm
curl -L https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json -o /absolute/path/private/minilm/tokenizer.json
curl -L https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model_quint8_avx2.onnx -o /absolute/path/private/minilm/model.onnx
export VAIDH_MEETING_ENCODER_DIR=/absolute/path/private/minilm
```
Tested asset SHA256: model.onnx `b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21`; tokenizer.json `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`. Quantized AVX2 model needs supported CPU. If not available, use the explicit lexical fallback and report it. The encoder is frozen; a trainable 48-unit residual nonlinear bottleneck adapter and 12-class head update parameters.

## Reproduce evaluation (private output directory)

```bash
python scripts/eval_documents.py --data-root "$VAIDH_DATA_ROOT" --output "$VAIDH_ARTIFACTS_ROOT/document_metrics.json"
python scripts/eval_search.py --data "$VAIDH_DATA_ROOT" --out "$VAIDH_ARTIFACTS_ROOT/search/evaluation.json"
python scripts/train_reranker.py --data-root "$VAIDH_DATA_ROOT" --out "$VAIDH_ARTIFACTS_ROOT/rank" --generate-only
# Student: inspect all proposed rows in the Label Review tab / private JSONL or CSV.
# Only after reading each passage, confirm or correct its label and rationale.
python scripts/train_reranker.py --data-root "$VAIDH_DATA_ROOT" --out "$VAIDH_ARTIFACTS_ROOT/rank" --allow-proposed
# The above is explicitly PROVISIONAL. Final checked-label training after human review:
# python scripts/train_reranker.py --data-root "$VAIDH_DATA_ROOT" --out "$VAIDH_ARTIFACTS_ROOT/rank" --pairs "$VAIDH_ARTIFACTS_ROOT/rank/reviewed_pairs.jsonl"
python scripts/train_meetings.py --data-root "$VAIDH_DATA_ROOT" --artifacts-dir "$VAIDH_ARTIFACTS_ROOT/meetings-pretrained" --encoder-dir "$VAIDH_MEETING_ENCODER_DIR"
python -m unittest discover -s tests -v
python scripts/smoke_ui.py
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Optional pretrained search (first full corpus encoding takes several minutes on CPU, then use external cache):

```bash
export VAIDH_DENSE_MODEL="$VAIDH_MEETING_ENCODER_DIR"
export VAIDH_DENSE_CACHE=/absolute/path/private/index-cache
python scripts/eval_search.py --data "$VAIDH_DATA_ROOT" --dense-model "$VAIDH_DENSE_MODEL" --out "$VAIDH_ARTIFACTS_ROOT/search-pretrained/evaluation.json"
python scripts/train_reranker.py --data-root "$VAIDH_DATA_ROOT" --evaluate-frozen "$VAIDH_ARTIFACTS_ROOT/rank" --dense-model "$VAIDH_DENSE_MODEL" --out "$VAIDH_ARTIFACTS_ROOT/rank-pretrained"
```
Keep the frozen reranker and candidate pool comparisons paired by retrieval backend. Both LSA and genuine pretrained MiniLM runs were measured. MiniLM 244 records/1M words/6452 chunks; dense recall/MRR 1.000/.867, hybrid 1.000/.808; both frozen rerankers achieved 1.000/.933 provisionally. The first index took 623.805 seconds on CPU; reuse the external cache. LSA remains the no-model fallback; keep metrics labeled by backend.

Reset demonstration by closing browser session and removing only the private `review.sqlite` audit log after confirming no review records are needed. No supplied files are modified. Artifact generation, including student-reviewed candidate pairs, is intentionally local so assessors with the pack can reproduce.

## Design

- Document registry: SHA-256 source verification, physical-page extraction, EN/HI OCR with explicit missing-language failure, regex entities and offsets, immutable doc ID/version pairs and matter allowlist. Only requested pages are extracted. Open statute reference pages without expanding extraction scope.
- Public legal search: 244 supplied records / 1M words; exact source offsets and stable IDs; BM25, dense LSA or optional MiniLM, reciprocal-rank fusion. Court/date/type constraints, Q10 derived from client petition. Extractive answer with citations/heuristic qualification, not a generated legal ruling.
- Small graph: supported source edges; comparison on Q01/Q03/Q09 with fixed settings. Null filters preserve statute eligibility; explicit court/date filters exclude incompatible records.
- Reranker: 72 *proposed* pairs, 18 questions and 18 whole train families; 14 train / 4 held-out, 56/16 pairs; logistic ranking features and controlled added-character-feature ablation. Hyperparameters selected on held-out MRR@5; frozen models evaluated on identical retrieved top-20 pools. Student verification **required** before final training.
- Claims: dynamic extraction from exact evidence; attribution and date/amount checks, missing dates remain missing, no claim of real-world payment. A/B scope checked before read or cache; old version remains readable with newer-version notice.
- Meeting role model: pretrained MiniLM encoder + contextual trainable adapter and head, source-linked 12-role predictions and conservative minutes, no public_eval training. Alternative clearly marked fallback available. Model confidence is not calibrated and minutes must be reviewed.
- Human review: missing, unsupported, contradictory or superseded source routes to HUMAN_REVIEW; source-backed assertions remain explicitly unverified. Local scoped SQLite queue with immutable opaque source refs and pending/reviewed state. Optional PostgreSQL adapter sends strictly aggregate synthetic route/state counts only, disabled by default. No private text or user records are sent. Neon provisioning intentionally deferred; this core app does not depend on it.

## Optional Capacitor Android companion

The assignment's primary app is **Streamlit on a CPU computer**, not native Python inference on Android. `mobile/` is an optional Capacitor/Vite launcher for the local workspace on a trusted private network. It validates local HTTP(S) addresses, opens the workspace, and stores no data. Build with `cd mobile && npm install && npm run build`. For a native build add the corresponding Capacitor platform and Android SDK, run `npx cap add android`, `npx cap sync android`, then build in Android Studio. The mobile shell is not a production deployment or APK. For LAN demo, bind Python to a trusted private LAN only; never expose the unauthenticated assessment app to the Internet.

## Assignment deliverables and limitations

- Actual aggregate results are documented in `report.pdf` and `results.json` when included. Raw source artifacts, private transcripts, model caches, and full predictions remain outside the public repo.
- Candidate relevance labels have not been certified by the student. The provisional run is not a completed independently checked Task 3 submission. Student must review each row, then re-run both configurations. Negative results are honestly reported.
- Dataset-specific rules and small evaluation size limit generalization; citation/graph results are retrieval leads, not legal advice. The lexical dense baseline is not an independently pretrained semantic model. Graph links may not improve the metrics. The mobile launcher is optional and not a native AI engine.
- Libraries and pretrained models are reused as described above. AI assistance was used in implementation and proposed annotation generation; student should review all code, verify labels and be ready to explain results. Handwritten answers must be authored personally from real artifacts. Demo outline in `DEMO.md`.
