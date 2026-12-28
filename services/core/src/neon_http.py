"""Verified TLS Neon HTTPS SQL transport, restricted to known runtime statements."""
from urllib.parse import urlparse, parse_qs
from urllib.request import Request, build_opener, HTTPSHandler, HTTPRedirectHandler, ProxyHandler
import ssl, base64, json
from .documents import SourceError

MAX_RESPONSE=70*1024*1024

# Explicit allowlist only; never transform arbitrary SQL or concatenate parameters.
STATEMENTS={
    "SELECT 1": ("SELECT 1 AS n",("n",)),
    "SELECT digest,nonce,payload FROM vaidh_core.blobs WHERE scope=%s AND path=%s":
        ("SELECT digest,encode(nonce,'base64') AS nonce,encode(payload,'base64') AS payload FROM vaidh_core.blobs WHERE scope=$1 AND path=$2",("digest","nonce","payload")),
    "INSERT INTO vaidh_core.blobs(scope,path,digest,nonce,payload) VALUES(%s,%s,%s,%s,%s) ON CONFLICT(scope,path) DO NOTHING RETURNING digest":
        ("INSERT INTO vaidh_core.blobs(scope,path,digest,nonce,payload) VALUES($1,$2,$3,decode($4,'base64'),decode($5,'base64')) ON CONFLICT(scope,path) DO NOTHING RETURNING digest",("digest",)),
    "SELECT digest FROM vaidh_core.blobs WHERE scope=%s AND path=%s":
        ("SELECT digest FROM vaidh_core.blobs WHERE scope=$1 AND path=$2",("digest",)),
    "INSERT INTO vaidh_core.reviews(id,matter,route,reason,source_ref,state) VALUES(%s,%s,%s,%s,%s,%s)":
        ("INSERT INTO vaidh_core.reviews(id,matter,route,reason,source_ref,state) VALUES($1,$2,$3,$4,$5,$6)",()),
    "SELECT id,matter,route,reason,source_ref,state,created FROM vaidh_core.reviews WHERE matter=%s ORDER BY created DESC":
        ("SELECT id,matter,route,reason,source_ref,state,created FROM vaidh_core.reviews WHERE matter=$1 ORDER BY created DESC",("id","matter","route","reason","source_ref","state","created")),
    "UPDATE vaidh_core.reviews SET state='reviewed' WHERE matter=%s AND id=%s AND state='pending'":
        ("UPDATE vaidh_core.reviews SET state='reviewed' WHERE matter=$1 AND id=$2 AND state='pending' RETURNING id",("id",)),
}

def validate_neon_url(url):
    p=urlparse(url)
    if p.scheme not in {"postgres","postgresql"} or not p.hostname or not p.hostname.endswith(".neon.tech") or p.port not in (None,5432) or not p.username or not p.password or p.fragment:
        raise ValueError("Expected Neon PostgreSQL URL")
    if parse_qs(p.query).get("sslmode")!=["verify-full"]:
        raise ValueError("Neon URL requires sslmode=verify-full")
    return p

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**kw): return None

class Result:
    def __init__(self,rows,rowcount):
        self.rows=rows;self.rowcount=rowcount;self.index=0
    def fetchone(self):
        if self.index>=len(self.rows): return None
        row=self.rows[self.index];self.index+=1;return row
    def fetchall(self):
        rows=self.rows[self.index:];self.index=len(self.rows);return rows

class NeonHTTP:
    def __init__(self,url):
        p=validate_neon_url(url)
        self.url=url;self.endpoint="https://"+p.hostname+"/sql"
        # Real system trust roots, hostname verification, TLS >=1.2; no redirects or proxies.
        tls=ssl.create_default_context()
        tls.minimum_version=ssl.TLSVersion.TLSv1_2
        self.opener=build_opener(ProxyHandler({}),HTTPSHandler(context=tls),NoRedirect())
    def execute(self,sql,params=()):
        if sql not in STATEMENTS or len(params)!=sql.count("%s"): raise SourceError("Unsupported runtime SQL")
        query,cols=STATEMENTS[sql]
        values=[base64.b64encode(v).decode() if isinstance(v,bytes) else v for v in params]
        if any(not isinstance(v,(str,int,float,bool,type(None))) for v in values): raise SourceError("Invalid SQL parameter")
        req=Request(self.endpoint,data=json.dumps({"query":query,"params":values},separators=(",",":")).encode(),
                    headers={"Neon-Connection-String":self.url,"Content-Type":"application/json"},method="POST")
        try:
            with self.opener.open(req,timeout=45) as response:
                raw=response.read(MAX_RESPONSE+1)
            if len(raw)>MAX_RESPONSE: raise ValueError("response size")
            result=json.loads(raw)
            src=result["rows"]
            if not isinstance(src,list): raise ValueError("rows shape")
            rows=[]
            for row in src:
                values=[row[k] for k in cols]
                if cols==("digest","nonce","payload"):
                    for i in (1,2): values[i]=base64.b64decode("".join(values[i].split()),validate=True)
                elif cols==("n",): values[0]=int(values[0])
                rows.append(tuple(values))
            rowcount=int(result["rowCount"]) if result.get("rowCount") is not None else len(rows)
            # UPDATE has a RETURNING id: rely on actual returned rows for acknowledgement.
            if sql.startswith("UPDATE "): rowcount=len(rows)
            return Result(rows,rowcount)
        except Exception:
            raise SourceError("Neon database unavailable or invalid response") from None
