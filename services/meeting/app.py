"""Stateless VAIDH pretrained meeting-role inference. No corpus, labels, or transcript storage."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import hmac
import threading
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
import onnxruntime as ort
ort.disable_telemetry_events()
from tokenizers import Tokenizer
from fastapi import FastAPI, Request, HTTPException

BASE=Path(__file__).resolve().parent
LABELS=("OTHER","FACT","LEGAL_REFERENCE","LEGAL_INTERPRETATION","DOCUMENT_STATUS","ACTION_ITEM","DECISION","RECOMMENDATION","OPEN_QUESTION","RISK","SCHEDULED_EVENT","DEADLINE")
ENCODER="sentence-transformers/all-MiniLM-L6-v2; frozen ONNX pretrained encoder"
MAX_ROWS=64
MAX_BODY=512*1024
LOCK=threading.Lock()
ENGINE=None
KEY=None

class Model:
    def __init__(self, assets):
        self.tokenizer=Tokenizer.from_file(str(assets/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=0,pad_token="[PAD]")
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=1
        opts.inter_op_num_threads=1
        opts.enable_cpu_mem_arena=False
        opts.enable_mem_pattern=False
        self.session=ort.InferenceSession(str(assets/"model.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
        self.inputs={x.name for x in self.session.get_inputs()}
        with np.load(assets/"meeting_head.npz",allow_pickle=False) as head:
            self.head={key:head[key].astype(np.float32) for key in ("w1","b1","w2","b2","skip")}
        assert self.head["w1"].shape==(768,48)
    def encode(self,texts):
        result=[]
        for idx in range(0,len(texts),8):
            enc=self.tokenizer.encode_batch(texts[idx:idx+8])
            ids=np.asarray([e.ids for e in enc],dtype=np.int64)
            mask=np.asarray([e.attention_mask for e in enc],dtype=np.int64)
            inputs={"input_ids":ids,"attention_mask":mask,"token_type_ids":np.asarray([e.type_ids for e in enc],dtype=np.int64)}
            raw=self.session.run(None,{k:v for k,v in inputs.items() if k in self.inputs})[0]
            em=(raw*mask[:,:,None]).sum(axis=1)/mask.sum(axis=1,keepdims=True).clip(1) if raw.ndim==3 else raw
            em=em.astype(np.float32)
            result.append(em/np.linalg.norm(em,axis=1,keepdims=True).clip(1e-12))
        return np.concatenate(result)
    def predict(self,rows):
        current=[r["text"] for r in rows]
        context=[r["context"] for r in rows]
        unique=list(dict.fromkeys(current+context))
        em=self.encode(unique)
        index={s:i for i,s in enumerate(unique)}
        x=np.hstack([em[[index[s] for s in current]],em[[index[s] for s in context]]]).astype(np.float32)
        h=self.head
        logits=np.tanh(x@h["w1"]+h["b1"])@h["w2"]+x@h["skip"]+h["b2"]
        e=np.exp(logits-logits.max(axis=1,keepdims=True)); p=e/e.sum(axis=1,keepdims=True)
        return [{"role":LABELS[int(row.argmax())],"confidence":float(row.max())} for row in p]

@asynccontextmanager
async def lifespan(app):
    global KEY,ENGINE
    KEY=os.environ.get("VAIDH_SERVICE_KEY","")
    if len(KEY)<32: raise RuntimeError("VAIDH_SERVICE_KEY must be at least 32 characters")
    ENGINE=Model(Path(os.environ.get("VAIDH_ASSETS",str(BASE/"assets"))))
    yield
    ENGINE=None
app=FastAPI(title="VAIDH meeting inference",lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
@app.get("/health")
async def health():
    if ENGINE is None: raise HTTPException(503,"Model unavailable")
    return {"status":"ready","encoder":ENCODER,"labels":len(LABELS)}

@app.post("/v1/roles")
async def roles(req:Request):
    # Authenticate before reading potentially sensitive request payload.
    auth=req.headers.get("authorization","")
    if not hmac.compare_digest(auth.encode(),("Bearer "+KEY).encode()):
        raise HTTPException(401,"Unauthorized")
    parts=[]; count=0
    async for part in req.stream():
        count+=len(part)
        if count>MAX_BODY: raise HTTPException(413,"Request too large")
        parts.append(part)
    import json
    try:
        body=json.loads(b"".join(parts)); rows=body["rows"]
        if type(rows) is not list or not 1<=len(rows)<=MAX_ROWS: raise ValueError()
        if any(type(r) is not dict or set(r)!={"text","context"} or any(type(r[k]) is not str or not 1<=len(r[k])<=4096 for k in ("text","context")) for r in rows):
            raise ValueError()
    except (ValueError,TypeError,KeyError,UnicodeDecodeError):
        raise HTTPException(422,"Expected 1–64 rows with text and context strings (1–4096 chars)")
    # One request at a time; stateless, no body logging, caching or persistence.
    if not LOCK.acquire(blocking=False): raise HTTPException(503,"Model busy; retry shortly")
    try:
        from starlette.concurrency import run_in_threadpool
        return {"predictions":await run_in_threadpool(ENGINE.predict,rows),"encoder":ENCODER}
    except Exception:
        raise HTTPException(503,"Model inference unavailable")
    finally:
        LOCK.release()
