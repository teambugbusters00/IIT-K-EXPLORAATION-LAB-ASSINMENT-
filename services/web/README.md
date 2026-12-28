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

## Persistent account enrollment

Set `VAIDH_AUTH_DATABASE_URL` to the restricted Neon auth-role connection string (HTTPS SQL endpoint used server-side). The initial invitation code binds a unique email to its preassigned matter and can be used only once, enforced by unique constraints. Subsequent login accepts only email and password. No email verification or password reset flow is provided. Passwords are salted scrypt hashes, never plaintext.

Migration (admin-run separately; no automatic DDL from the app):
```sql
CREATE SCHEMA IF NOT EXISTS vaidh_auth;
CREATE TABLE vaidh_auth.accounts(email text PRIMARY KEY, password_salt text NOT NULL, password_hash text NOT NULL, matter text UNIQUE NOT NULL CHECK(matter IN ('matter-a','matter-b')), created_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE vaidh_auth.attempts(bucket text PRIMARY KEY, count int NOT NULL, window_start timestamptz NOT NULL);
```
Grant the application role USAGE on the schema, SELECT/INSERT on accounts and SELECT/INSERT/UPDATE on attempts only. Rate-limited counters use keyed hashes, not plaintext email/IP. Rotate the session secret if existing invite-issued sessions must be revoked immediately.
