"""Private file store. No external writes except explicit migration/import/upload."""
import os, json, hashlib, re, secrets
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
from contextlib import contextmanager
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from .documents import Documents, SourceError
from datetime import datetime, timezone
import fitz

META = {"data/document_manifest.json","data/required_inputs.json","file_manifest.json"}
PUBLIC = {"data/clean_corpus/documents.jsonl"}
SCOPES = {"matter-a","matter-b","public"}
MAX_FILE = 32 * 1024 * 1024

def digest(data): return hashlib.sha256(data).hexdigest()

def path_check(path):
    if not isinstance(path,str) or not path or len(path)>500 or not re.fullmatch(r"[A-Za-z0-9._/-]+",path) or path.startswith("/") or any(p in {"",".",".."} for p in path.split("/")):
        raise PermissionError("Invalid source identifier")
    return path

class Catalog:
    def __init__(self, manifest, required, files):
        self.manifest, self.required = manifest, required
        sha = {r["path"]:r["sha256"] for r in files["files"]}
        self.paths = {}
        for row in manifest["public_raw_documents"]:
            self.paths[row["path"]] = ("public", row["sha256"])
        for row in manifest["private_matter_documents"]:
            self.paths[row["path"]] = (row["matter_id"], row["sha256"])
        self.paths[required["corpus"]["path"]] = ("public",sha[required["corpus"]["path"]])
        # Only the runtime private client transcript; training/evaluation files never exposed.
        for row in manifest["meeting_documents"]:
            if row.get("matter_id") in {"matter-a","matter-b"}:
                self.paths[row["path"]] = (row["matter_id"],row["sha256"])

    def permit(self,scope,path):
        path_check(path)
        if scope not in SCOPES or path not in self.paths or self.paths[path][0] != scope:
            raise PermissionError("Source not allowed for scope")
        return self.paths[path][1]

class LocalStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.catalog = Catalog(*(json.loads(self._raw(p)) for p in ["data/document_manifest.json","data/required_inputs.json","file_manifest.json"]))
    def _raw(self,path):
        path_check(path)
        p=(self.root/path).resolve()
        if not p.is_relative_to(self.root) or not p.is_file(): raise SourceError("Source unavailable")
        return p.read_bytes()
    def get(self,scope,path):
        expected=self.catalog.permit(scope,path); data=self._raw(path)
        if digest(data)!=expected: raise SourceError("Source checksum mismatch")
        return data
    def put(self,scope,path,data):
        raise PermissionError("Local source pack is read-only")

class NeonStore:
    """Schema-isolated, authenticated encrypted source blobs. URL has mandatory verified TLS."""
    def __init__(self,url,key,*,local_test=False):
        self.url=url
        if not re.fullmatch(r"[0-9a-fA-F]{64}",key): raise ValueError("VAIDH_BLOB_KEY must be 32-byte hex")
        self.aead=AESGCM(bytes.fromhex(key))
        if not local_test:
            from .neon_http import validate_neon_url
            validate_neon_url(url)
        self.transport=os.environ.get("VAIDH_NEON_TRANSPORT", "http" if os.environ.get("VAIDH_DATA_BACKEND")=="neon" else "tcp")
        if self.transport not in {"http","tcp"}: raise ValueError("Invalid Neon transport")
        if local_test: self.transport="tcp"
        if self.transport=="http":
            from .neon_http import NeonHTTP
            self.http=NeonHTTP(url)
        else:
            import psycopg
            self.psycopg=psycopg
        self.conn_opts={"connect_timeout":8}
    @contextmanager
    def con(self):
        if self.transport=="http":
            # Neon HTTP runtime statements are each atomic; no multi-statement transaction implied.
            yield self.http
        else:
            with self.psycopg.connect(self.url,**self.conn_opts) as c:
                yield c
    def migrate(self):
        if self.transport!="tcp": raise SourceError("Migration requires explicit TCP operator transport")
        with self.con() as c:
            c.execute((Path(__file__).parent.parent/"migration.sql").read_text())
    def health(self):
        with self.con() as c: return c.execute("SELECT 1").fetchone()[0]==1
    def _aad(self,scope,path,sha):
        return json.dumps([scope,path,sha],separators=(",",":")).encode()
    def _get(self,scope,path,expected=None):
        with self.con() as c:
            row=c.execute("SELECT digest,nonce,payload FROM vaidh_core.blobs WHERE scope=%s AND path=%s",(scope,path)).fetchone()
        if row is None: raise SourceError("Source unavailable")
        sha,nonce,cipher=row
        try: data=self.aead.decrypt(bytes(nonce),bytes(cipher),self._aad(scope,path,sha))
        except Exception: raise SourceError("Encrypted source authentication failed") from None
        if digest(data)!=sha or (expected and sha!=expected): raise SourceError("Source checksum mismatch")
        return data
    def load_catalog(self):
        self.catalog=Catalog(*(json.loads(self._get("internal",p)) for p in ["data/document_manifest.json","data/required_inputs.json","file_manifest.json"]))
        return self.catalog
    def get(self,scope,path):
        expected=self.catalog.permit(scope,path)
        return self._get(scope,path,expected)
    def _put(self,scope,path,data,sha):
        if len(data)>MAX_FILE or digest(data)!=sha: raise SourceError("File size or checksum invalid")
        nonce=secrets.token_bytes(12); cipher=self.aead.encrypt(nonce,data,self._aad(scope,path,sha))
        with self.con() as c:
            row=c.execute("INSERT INTO vaidh_core.blobs(scope,path,digest,nonce,payload) VALUES(%s,%s,%s,%s,%s) ON CONFLICT(scope,path) DO NOTHING RETURNING digest",(scope,path,sha,nonce,cipher)).fetchone()
            if not row:
                prior=c.execute("SELECT digest FROM vaidh_core.blobs WHERE scope=%s AND path=%s",(scope,path)).fetchone()
                if prior[0]!=sha: raise SourceError("Immutable source conflict; new version requires a new path")
        return {"sha256":sha,"status":"created" if row else "already_present"}
    def put(self,scope,path,data):
        expected=self.catalog.permit(scope,path)
        return self._put(scope,path,data,expected)
    def seed(self,root):
        local=LocalStore(root)
        for p in META:
            data=local._raw(p); self._put("internal",p,data,digest(data))
        self.load_catalog()
        return [self.put(scope,p,local.get(scope,p)) for p,(scope,_) in self.catalog.paths.items()]

class StoreDocuments(Documents):
    def __init__(self,store):
        # Reuse original extraction/checker logic without writing private data to disk.
        self.store=store
        self.root=Path("/nonexistent-vaidh-data")
        manifest,required=store.catalog.manifest,store.catalog.required
        self._init_manifest(manifest,required)
    def _read_bytes(self,row):
        return self.store.get(row.get("scope","public"),row["path"])
    def _load_corpus(self):
        if self._corpus is None:
            self._corpus={d["document_id"]:d for d in map(json.loads,self.store.get("public","data/clean_corpus/documents.jsonl").splitlines())}
        return self._corpus
    def duplicate_check(self):
        row=self._docs["statute-contract-source-hi@download-snapshot"]
        hashes=[digest(self.store.get("public",p)) for p in row["aliases"]]
        return {"hashes":hashes,"duplicate":len(set(hashes))==1}
