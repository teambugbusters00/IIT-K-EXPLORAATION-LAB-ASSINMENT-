"""VAIDH Core HTTP service, local or encrypted Neon sources."""
import hashlib, hmac, json, os, logging, tempfile, uuid
from pathlib import Path
from datetime import datetime, timezone
from fastapi import FastAPI, Depends, HTTPException, Request, Header
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from src.store import LocalStore, NeonStore, StoreDocuments, MAX_FILE
from src.documents import SourceError
from src.review import review_route, ReviewQueue

LOG=logging.getLogger("vaidh.core")
SCOPES={"public","matter-a","matter-b","ingest"}
MATTERS={"matter-a","matter-b"}
def parse_tokens(raw):
    if not raw: raise ValueError("VAIDH_TOKEN_SCOPES required")
    result=json.loads(raw)
    if not isinstance(result,dict) or not result: raise ValueError("Token scopes required")
    for digest, scopes in result.items():
        if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest) or not isinstance(scopes,list) or not scopes or not set(scopes)<=SCOPES:
            raise ValueError("Invalid token digest or scopes")
    return result

class NeonReviews:
    def __init__(self,store): self.store=store
    def add(self,matter,result,source_ref=""):
        rid=uuid.uuid4().hex
        ref=hashlib.sha256(str(source_ref).encode()).hexdigest()[:16]
        with self.store.con() as c:
            c.execute("INSERT INTO vaidh_core.reviews(id,matter,route,reason,source_ref,state) VALUES(%s,%s,%s,%s,%s,%s)",(rid,matter,result["route"],json.dumps(result["reasons"]),ref,"pending" if result["route"]=="HUMAN_REVIEW" else "source_supported"))
        return rid
    def list(self,matter):
        with self.store.con() as c:
            rows=c.execute("SELECT id,matter,route,reason,source_ref,state,created FROM vaidh_core.reviews WHERE matter=%s ORDER BY created DESC",(matter,)).fetchall()
        return [dict(zip(["id","matter","route","reason","source_ref","state","created"],r)) for r in rows]
    def acknowledge(self,matter,rid):
        with self.store.con() as c:
            if not c.execute("UPDATE vaidh_core.reviews SET state='reviewed' WHERE matter=%s AND id=%s AND state='pending'",(matter,rid)).rowcount:
                raise PermissionError("Review unavailable")

class Compare(BaseModel):
    version:str=Field(default="v1",pattern=r"^v[12]$")
class Invoice(BaseModel):
    query:str=Field(default="",max_length=2000)
    version:str=Field(default="v1",pattern=r"^v[12]$")
class Claim(BaseModel):
    claim:str=Field(min_length=1,max_length=2000)
    source:dict|str
    conflict:bool=False
    missing:bool=False
    outdated:bool=False

def create_app(store=None,tokens=None,reviews=None,meeting_predict=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.tokens=tokens if tokens is not None else parse_tokens(os.environ.get("VAIDH_TOKEN_SCOPES"))
        backend=store
        if backend is None:
            if os.environ.get("VAIDH_DATA_BACKEND")=="local":
                backend=LocalStore(os.environ["DATA_ROOT"])
            else:
                backend=NeonStore(os.environ["DATABASE_URL"],os.environ["VAIDH_BLOB_KEY"])
                backend.load_catalog()
        app.state.store=backend
        app.state.reviews=reviews if reviews is not None else NeonReviews(backend) if isinstance(backend,NeonStore) else ReviewQueue(os.environ.get("VAIDH_REVIEW_DB",str(Path(tempfile.gettempdir())/"vaidh-local-reviews.sqlite")))
        yield

    app=FastAPI(title="VAIDH Core",docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
    @app.middleware("http")
    async def privacy(request,call_next):
        try:
            response=await call_next(request)
        except Exception:
            LOG.warning("Core request failed",exc_info=False)
            response=JSONResponse(status_code=503,content={"detail":"Service unavailable"})
        response.headers["Cache-Control"]="no-store, private"
        response.headers["X-Content-Type-Options"]="nosniff"
        return response
    @app.exception_handler(PermissionError)
    async def denied(req,exc):
        return JSONResponse(status_code=404,content={"detail":"Source unavailable for selected scope"})
    @app.exception_handler(SourceError)
    async def source_error(req,exc):
        return JSONResponse(status_code=422,content={"detail":"Source invalid, unavailable, or unreadable"})
    def authorize(request:Request, authorization:str=Header(default="")):
        if not authorization.startswith("Bearer ") or len(authorization)>1024:
            raise HTTPException(401,"Authentication required")
        token=authorization[7:]; candidate=hashlib.sha256(token.encode()).hexdigest()
        scopes=next((set(v) for k,v in request.app.state.tokens.items() if hmac.compare_digest(k,candidate)),None)
        if scopes is None: raise HTTPException(401,"Authentication required")
        return scopes
    def scoped(matter:str, scopes=Depends(authorize)):
        if matter not in SCOPES or matter not in scopes:
            raise HTTPException(404,"Scope unavailable")
        return matter
    def matter_only(matter=Depends(scoped)):
        if matter not in MATTERS: raise HTTPException(404,"Scope unavailable")
        return matter
    def docs(request:Request):
        return StoreDocuments(request.app.state.store)

    @app.get("/healthz")
    def health(request:Request):
        backend=request.app.state.store
        if isinstance(backend,NeonStore):
            try: backend.health()
            except Exception: return JSONResponse(status_code=503,content={"status":"unavailable"})
        return {"status":"ok","service":"core","backend":"neon" if isinstance(backend,NeonStore) else "local"}
    @app.get("/v1/{matter}/files")
    def get_file(path:str,request:Request,matter=Depends(scoped)):
        return Response(request.app.state.store.get(matter,path),media_type="application/octet-stream")
    @app.post("/v1/{matter}/files")
    async def put_file(path:str,request:Request,matter=Depends(scoped),scopes=Depends(authorize)):
        if "ingest" not in scopes: raise HTTPException(403,"Ingest permission required")
        body=bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>MAX_FILE: raise HTTPException(413,"File too large")
            body.extend(chunk)
        return request.app.state.store.put(matter,path,bytes(body))
    @app.get("/v1/{matter}/documents")
    def list_documents(matter=Depends(matter_only),d=Depends(docs)):
        return d.list(matter)
    @app.get("/v1/{matter}/documents/{doc_id}")
    def get_document(doc_id:str,version:str|None=None,matter=Depends(matter_only),d=Depends(docs)):
        return d.get(doc_id,matter,version)
    @app.get("/v1/{matter}/documents/{doc_id}/pdf")
    def get_pdf(doc_id:str,version:str|None=None,matter=Depends(matter_only),d=Depends(docs)):
        return Response(d.source_bytes(doc_id,matter,version),media_type="application/pdf")
    @app.get("/v1/{matter}/documents/{doc_id}/page")
    def get_page(doc_id:str,version:str|None=None,matter=Depends(matter_only),d=Depends(docs)):
        return Response(d.page_image(doc_id,matter,version),media_type="image/png")
    @app.get("/v1/{matter}/reference-page")
    def reference_page(path:str,page:int,matter=Depends(matter_only),d=Depends(docs)):
        return Response(d.reference_page(path,page,matter),media_type="image/png")
    @app.get("/v1/{matter}/duplicates")
    def duplicates(matter=Depends(matter_only),d=Depends(docs)):
        return d.duplicate_check()
    @app.post("/v1/{matter}/compare")
    def compare(body:Compare,matter=Depends(matter_only),d=Depends(docs)):
        return d.compare(matter,body.version)
    @app.post("/v1/{matter}/invoice")
    def invoice(body:Invoice,matter=Depends(matter_only),d=Depends(docs)):
        return d.ask_invoice(matter,body.query,body.version)
    @app.post("/v1/{matter}/claims/check")
    def claim(body:Claim,request:Request,matter=Depends(matter_only),d=Depends(docs)):
        result=d.check_claim(body.claim,matter,body.source)
        route=review_route(result["status"],evidence_count=int(result.get("source") is not None),conflict=body.conflict,missing=body.missing,outdated=body.outdated)
        # A new version never overwrites old citation. Force stale source review regardless of client hint.
        source=body.source if isinstance(body.source,dict) else {"doc_id":body.source}
        try:
            row=d._resolve(source,matter)
            old=any(x["document_id"]==row["document_id"] and x["version_id"]>row["version_id"] for x in d.list(matter))
            if old: route=review_route(result["status"],evidence_count=int(result.get("source") is not None),conflict=body.conflict,missing=body.missing,outdated=True)
        except (SourceError,PermissionError): pass
        rid=request.app.state.reviews.add(matter,route,source.get("doc_id",source.get("document_id","")))
        return {**result,"review":route,"review_id":rid}
    @app.get("/v1/{matter}/reviews")
    def list_reviews(request:Request,matter=Depends(matter_only)):
        return request.app.state.reviews.list(matter)
    @app.post("/v1/{matter}/reviews/{review_id}/ack")
    def ack_review(review_id:str,request:Request,matter=Depends(matter_only)):
        request.app.state.reviews.acknowledge(matter,review_id)
        return {"status":"reviewed"}
    @app.get("/v1/{matter}/meeting-spans")
    def meeting_spans(request:Request,matter=Depends(matter_only)):
        if matter!="matter-a": raise HTTPException(404,"Meeting unavailable")
        from src.meeting_runtime import get_spans
        return get_spans(request.app.state.store)
    @app.post("/v1/{matter}/meeting-minutes")
    def meeting_minutes(request:Request,matter=Depends(matter_only)):
        if matter!="matter-a": raise HTTPException(404,"Meeting unavailable")
        from src.meeting_runtime import get_spans,predict_minutes
        data=get_spans(request.app.state.store)
        return predict_minutes(data,meeting_predict) if meeting_predict else predict_minutes(data)

    @app.get("/v1/{matter}/diagnostics")
    def diagnostics(matter=Depends(matter_only),d=Depends(docs)):
        return d.simulate_failure()
    return app

app=create_app()
