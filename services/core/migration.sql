CREATE SCHEMA IF NOT EXISTS vaidh_core;
REVOKE ALL ON SCHEMA vaidh_core FROM PUBLIC;
CREATE TABLE IF NOT EXISTS vaidh_core.blobs(
  scope text NOT NULL CHECK(scope IN ('internal','public','matter-a','matter-b')),
  path text NOT NULL,
  digest text NOT NULL CHECK(digest ~ '^[a-f0-9]{64}$'),
  nonce bytea NOT NULL CHECK(octet_length(nonce)=12),
  payload bytea NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY(scope,path)
);
REVOKE ALL ON ALL TABLES IN SCHEMA vaidh_core FROM PUBLIC;
CREATE TABLE IF NOT EXISTS vaidh_core.reviews (
  id text PRIMARY KEY, matter text NOT NULL CHECK (matter IN ('matter-a','matter-b')),
  route text NOT NULL, reason text NOT NULL, source_ref text NOT NULL,
  state text NOT NULL, created timestamptz NOT NULL DEFAULT now()
);
REVOKE ALL ON ALL TABLES IN SCHEMA vaidh_core FROM PUBLIC;
