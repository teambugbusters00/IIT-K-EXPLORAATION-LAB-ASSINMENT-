# VAIDH — source-grounded legal research workspace

## ⚠️ LIVE HOSTING — WAKE THE FREE RENDER APIs FIRST

The web frontend is deployed on **Vercel**, with three **Render free-tier** Python APIs and **Neon PostgreSQL + Auth**. Free services may sleep when idle. If the app is slow or an API times out, click each health endpoint below and wait until it returns `ok` or `ready`, then try the app again.

1. **[CLICK TO WAKE CORE API](https://vaidh-core-vijay.onrender.com/healthz)** — OCR/document evidence, claims, scoped Neon access.
2. **[CLICK TO WAKE RETRIEVAL API](https://vaidh-retrieval-vijay.onrender.com/health)** — BM25, pretrained MiniLM, hybrid, graph and reranking.
3. **[CLICK TO WAKE MEETING API](https://vaidh-meeting-vijay.onrender.com/health)** — actual trained semantic-role adapter.

Health endpoints expose readiness only, never private case content. If a health response is pending, give the free service time to wake and retry once.

# 📱 APP DOWNLOAD — YOU CAN TRY IT

**[⬇ DOWNLOAD VAIDH ANDROID DEBUG APK](https://raw.githubusercontent.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/vaidh-android-download/VAIDH-Android-debug.apk)**

[Android source and build instructions](https://github.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/tree/vaidh-capacitor-live) · [Successful GitHub Actions build](https://github.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/actions/runs/52347382370)

The downloaded APK is the actual verified debug build (SHA-256: `609793c9ef5b7ca73487f219801c54a14c1cd746dd63b24e38b97a5c127e5efc`). The durable binary is stored on the separate distribution branch, not a short-lived Actions artifact. Install only if you trust the source. Physical-device testing has not been independently completed; this is not a Play Store release. It opens the real production site in a browser-managed Android tab. Web releases appear on the next launch or refresh without reinstalling; native changes require a new APK. No separate native OTA updater is claimed.

# 🌐 WEB APP — YOU CAN TRY IT

**[OPEN LIVE VAIDH WEB APP](https://vaidh-legal-workbench.vercel.app)**

Sign up with email and a strong password, verify email, then sign in. Public signup does not grant access to private client matters; only an authorized verified account can retrieve that matter's records. No confidential dataset, credentials, or reviewer documents are published in this repository. The required offline assignment implementation below remains usable without an account or paid API using the original supplied pack.

## System architecture

```mermaid
flowchart LR
  U[Reviewer or authorized user] --> W[Vercel mobile-first web UI]
  A[Capacitor Android launcher] --> W
  W --> N[Neon Auth: verified email]
  W --> G[Vercel API gateway]
  N --> G
  G --> C[Render Core API]
  G --> R[Render Retrieval API]
  C --> M[Render Meeting API]
  C --> DB[(Neon encrypted runtime data)]
  R --> DB
  R --> B[BM25 sparse]
  R --> D[MiniLM dense]
  B --> H[Hybrid reciprocal rank fusion]
  D --> H
  H --> P[Provisional trained rerankers]
  H --> X[Source-backed graph]
  M --> T[MiniLM role classification adapter]
  G --> W
  W --> E[Evidence map, versions, opposing evidence and review]
```

The hosted application is an optional extension of the CPU-only local assessment. Render services are deliberately separate to keep memory usage within the individual free instance limits. The gateway verifies authentication and matter scope before dispatching an operation. Core and retrieval use restricted encrypted database records; the meeting service receives only authorized transcript spans through server-to-server calls.

## How the legal research flow works

```mermaid
sequenceDiagram
  actor User
  participant UI as Vercel UI
  participant GW as Authenticated gateway
  participant R as Retrieval service
  participant N as Neon
  User->>UI: Ask a legal question and select retrieval mode
  UI->>GW: Query, selected mode, filters, verified session
  GW->>GW: Validate identity and permissions
  alt Adaptive selected
    GW->>GW: Choose sparse, dense, hybrid or supported graph route
  end
  GW->>R: Scoped request with validated filters
  R->>N: Read encrypted index at startup as needed
  R->>R: Retrieve, rerank and select exact source passages
  R-->>GW: Ranked evidence and citations
  GW-->>UI: Results plus adaptive decision (if selected)
  UI-->>User: Supporting and limiting evidence - review if uncertain
```

## Document, review and privacy workflow

```mermaid
flowchart TD
  F[Supplied PDF or authorized document] --> O[Native extraction or OCR]
  O --> I[SHA-256 duplicate and document version registry]
  I --> V1[Original version retained]
  I --> V2[Corrected version retained]
  V1 --> Q[Check payment claim with exact source]
  V2 --> Q
  Q --> S{Source sufficient and current?}
  S -->|Yes| P[Show attributed party assertion with citation]
  S -->|No or conflicting| H[Human review or abstention]
  B[Verified client authorization] --> I
  B --> Q
  B --> M[Scoped meeting predictions and minutes]
```

## Deployment source branches

| Component | Source | Live readiness |
|---|---|---|
| Local reproducible app and evaluation | `main` | Run with original supplied pack |
| Vercel web and authenticated gateway, Adaptive v1 | [render-frontend](https://github.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/tree/render-frontend) | [Web app](https://vaidh-legal-workbench.vercel.app) |
| Core | [render-core-service](https://github.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/tree/render-core-service) | [Health](https://vaidh-core-vijay.onrender.com/healthz) |
| Retrieval | [render-retrieval-service](https://github.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/tree/render-retrieval-service) | [Health](https://vaidh-retrieval-vijay.onrender.com/health) |
| Meeting | [render-meeting-service](https://github.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/tree/render-meeting-service) | [Health](https://vaidh-meeting-vijay.onrender.com/health) |
| Android launcher / distribution | [Source](https://github.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/tree/vaidh-capacitor-live), [APK](https://raw.githubusercontent.com/teambugbusters00/IIT-K-EXPLORAATION-LAB-ASSINMENT-/vaidh-android-download/VAIDH-Android-debug.apk) | Opens the production web app |

## Features and results

- Document Desk: PDF extraction, English/Hindi OCR, entity extraction, exact original-page citations, duplicate detection and document versioning.
- Research: 244 records, about 1M words, 6,452 passages. BM25, MiniLM, hybrid and source-backed graph; two provisional trained rerankers. Optional Adaptive mode selects a real backend method using query cues; no measured accuracy/latency gain claimed.
- Evidence Review: dynamic payment assertions, versions, source-linked evidence, conservative human review. Nine supplied claim checks passed in the local evaluation.
- Meeting Minutes: twelve semantic roles; trained adapter improved macro-F1 from 0.0743 to 0.7073 on 337 held-out spans. Actual Client A predictions and matter isolation verified previously.
- Mobile web: evidence map, opposing counsel evidence, visual timeline, review reasons, session-only Audit Replay; no public disclosure of private material.
- Post-submission health check: frontend, script and all three APIs returned HTTP 200; unauthenticated search/documents/minutes returned 401. The latest Render deployments are live. Authenticated Adaptive end-to-end remains to be exercised on an authorized account.
- Limitations: 72 AI-proposed relevance labels require human review; provisional reranking scores are not final validated training results. Graph benchmark did not improve; tested partial sorting did not improve speed. All work remains an assessment prototype, not legal advice.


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
- Human review: missing, unsupported, contradictory or superseded source routes to HUMAN_REVIEW; source-backed assertions remain explicitly unverified. Local scoped SQLite queue with immutable opaque source refs and pending/reviewed state. Optional PostgreSQL adapter sends strictly aggregate synthetic route/state counts only, disabled by default. No private text or user records are sent. The original local app does not depend on Neon; the optional hosted split-service extension uses Neon with encrypted scoped runtime data.

## Optional Capacitor Android companion

The assignment's primary app is **Streamlit on a CPU computer**, not native Python inference on Android. `mobile/` is an optional Capacitor/Vite launcher for the local workspace on a trusted private network. It validates local HTTP(S) addresses, opens the workspace, and stores no data. Build with `cd mobile && npm install && npm run build`. For a native build add the corresponding Capacitor platform and Android SDK, run `npx cap add android`, `npx cap sync android`, then build in Android Studio. This local-network launcher is the original assignment companion; the separate hosted Android APK and its production web-update behavior are linked above. For LAN demo, bind Python to a trusted private LAN only; never expose the unauthenticated assessment app to the Internet.

## Assignment deliverables and limitations

- Actual aggregate results are documented in `report.pdf` and `results.json` when included. Raw source artifacts, private transcripts, model caches, and full predictions remain outside the public repo.
- Candidate relevance labels have not been certified by the student. The provisional run is not a completed independently checked Task 3 submission. Student must review each row, then re-run both configurations. Negative results are honestly reported.
- Dataset-specific rules and small evaluation size limit generalization; citation/graph results are retrieval leads, not legal advice. The lexical dense baseline is not an independently pretrained semantic model. Graph links may not improve the metrics. The mobile launcher is optional and not a native AI engine.
- Libraries and pretrained models are reused as described above. AI assistance was used in implementation and proposed annotation generation; student should review all code, verify labels and be ready to explain results. Handwritten answers must be authored personally from real artifacts. Demo outline in `DEMO.md`.
