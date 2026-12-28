# VAIDH web workbench
Vercel project root: `services/web`. Build: `npm run build` (syntax validation); output: `public`; Node function `api/vaidh.js`. Local: `npm start`; tests: `npm test`.

Set these server-side environment variables in the deployment dashboard, not browser code:
- VAIDH_CORE_URL: defaults to https://vaidh-core-vijay.onrender.com.
- VAIDH_CORE_TOKEN_A / VAIDH_CORE_TOKEN_B: separate tokens limited to respective matter and public scope, no ingest.
- VAIDH_RETRIEVAL_URL: HTTPS Render service origin; VAIDH_RETRIEVAL_KEY: public-corpus-only service token.

Managed Neon authentication requires verified signed JWTs and server-side matter selection. All upstream routes are fixed; arbitrary proxying or matter override isn't supported. No data persists in browser storage. The service responds with errors when configuration or upstream is unavailable. Meeting minutes are available only to matter A. Review acknowledgement writes only through the core API. Do not expose access codes or token secrets in source, screenshots, or logs. Use a high-entropy access code; deployment platform rate limiting and stricter institutional authentication are recommended for production.

The frontend reads actual data from the services; archived metrics are not presented as current deployment results. The app uses public corpus search, answer, graph, word-only and word+character reranking. Source passage offsets and document versions are displayed as returned by the services. Legal conclusions require human verification.

## Managed registration and login
Set NEON_AUTH_BASE_URL to the branch Auth URL, VAIDH_EMAIL_MATTERS to a server-only JSON object mapping authorized email IDs to matter-a or matter-b. Enable verification at signup using verification code, allow the deployed origin, and configure production SMTP. Registration uses a server-side password-strength check and Neon managed registration, no invite. The client uses @neon/auth for verification, sign-in and token retrieval; the gateway validates EdDSA against issuer/audience origin and JWKS, emailVerified, authenticated role, and mapping. Unmapped authenticated users receive no evidence. Legacy invitation sessions are rejected. Direct Neon API password policies remain controlled by the managed service; app-side requirements do not change those settings. Build npm run build creates public/bundle.js. 

## Query-adaptive retrieval (opt-in)
Adaptive-v1 is a deterministic request-time policy, not a trained classifier. It dispatches to the deployed BM25, pretrained dense MiniLM, hybrid RRF, or source-backed contract graph endpoints. Graph search is restricted to the existing installed link set; lexical citation cues select sparse, conceptual questions select dense, ambiguous wording defaults hybrid. Explicit Graph uses hybrid graph; grounded answers stay within the passage-answer endpoint; rerankers keep their fixed hybrid candidate pool. All existing end-user authentication, matter authorization and public-corpus filters remain. Router behavior is covered by synthetic route/unit tests; no improvement in accuracy or latency is claimed without a separately labeled held-out evaluation.
