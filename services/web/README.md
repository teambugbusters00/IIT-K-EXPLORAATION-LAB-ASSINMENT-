# VAIDH web workbench
Vercel project root: `services/web`. Build: `npm run build` (syntax validation); output: `public`; Node function `api/vaidh.js`. Local: `npm start`; tests: `npm test`.

Set these server-side environment variables in the deployment dashboard, not browser code:
- VAIDH_ACCESS_A_HASH / VAIDH_ACCESS_B_HASH: SHA256 hex of two independently generated random access codes (minimum 24 characters; use 32 random bytes). Never reuse as API tokens.
- VAIDH_SESSION_SECRET: independent random signing secret (minimum 32 characters).
- VAIDH_CORE_URL: defaults to https://vaidh-core-vijay.onrender.com.
- VAIDH_CORE_TOKEN_A / VAIDH_CORE_TOKEN_B: separate tokens limited to respective matter and public scope, no ingest.
- VAIDH_RETRIEVAL_URL: HTTPS Render service origin; VAIDH_RETRIEVAL_KEY: public-corpus-only service token.

Session lasts 8 hours, signed, HttpOnly, Secure, SameSite Strict, with server side matter selection. All upstream routes are fixed; arbitrary proxying or matter override isn't supported. No data persists in browser storage. The service responds with errors when configuration or upstream is unavailable. Meeting minutes are available only to matter A. Review acknowledgement writes only through the core API. Do not expose access codes or token secrets in source, screenshots, or logs. Use a high-entropy access code; deployment platform rate limiting and stricter institutional authentication are recommended for production.

The frontend reads actual data from the services; archived metrics are not presented as current deployment results. The app uses public corpus search, answer, graph, word-only and word+character reranking. Source passage offsets and document versions are displayed as returned by the services. Legal conclusions require human verification.
