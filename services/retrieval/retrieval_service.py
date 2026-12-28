"""Standalone public-corpus VAIDH API. One worker, one inference at a time."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import hmac
import json
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

TOKEN_RE = re.compile(r"(?u)\b\w+(?:['’]\w+)?\b")
METADATA_KEYS = ("court","decision_date","document_type","language","original_pdf",
                 "original_page_map_available","case_family_id","text_sha256","page_map",
                 "provenance","metadata_status")
MODEL_NAME = "pretrained all-MiniLM-L6-v2 via quantized ONNX, 384D mean-pooled vectors; token limit 256 (long chunks truncated)"

class MiniLM:
    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(Path(model_dir) / "model.onnx"),
                                            sess_options=opts,providers=["CPUExecutionProvider"])
        self.inputs={x.name for x in self.session.get_inputs()}
    def query(self, text):
        token = self.tokenizer.encode(text)
        mask = np.asarray([token.attention_mask],dtype=np.int64)
        args={"input_ids":np.asarray([token.ids],dtype=np.int64),
              "attention_mask":mask,"token_type_ids":np.asarray([token.type_ids],dtype=np.int64)}
        raw=self.session.run(None,{k:v for k,v in args.items() if k in self.inputs})[0]
        vec=((raw*mask[:,:,None]).sum(axis=1)/mask.sum(axis=1,keepdims=True).clip(1) if raw.ndim==3 else raw).astype(np.float32)
        norm=np.linalg.norm(vec,axis=1,keepdims=True)
        return (vec/np.where(norm<np.finfo(np.float32).eps*10,1,norm))[0]

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as fp:
        for block in iter(lambda:fp.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

class Retrieval:
    def __init__(self, bundle, model_dir, encoder_factory=MiniLM):
        bundle, model_dir=Path(bundle),Path(model_dir)
        self.manifest=json.loads((bundle/'manifest.json').read_text())
        if self.manifest.get('scope')!='public_legal_only' or self.manifest.get('format')!=1:
            raise ValueError('Unsupported or non-public bundle')
        for name in ('model.onnx','tokenizer.json'):
            if sha_file(model_dir/name)!=self.manifest['model_hashes'][name]:
                raise ValueError('Encoder mismatch: '+name)
        for name in ('index.sqlite','embeddings.npy'):
            if sha_file(bundle/name)!=self.manifest['bundle_hashes'][name]:
                raise ValueError('Index mismatch: '+name)
        self.db=sqlite3.connect((bundle/'index.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',
                                uri=True, check_same_thread=False)
        self.db.execute('PRAGMA query_only=ON')
        self.db.execute('PRAGMA cache_size=-1024')
        self.emb=np.load(bundle/'embeddings.npy',mmap_mode='r',allow_pickle=False)
        if self.emb.shape!=(self.manifest['coverage']['passages'],384) or self.emb.dtype!=np.float32:
            raise ValueError('Unexpected embedding shape or type')
        self.stop=frozenset(self.manifest['stop'])
        self.encoder=encoder_factory(model_dir)
        self.lock=threading.Lock()
    def _eligible(self,filters):
        clauses=[]; vals=[]
        for key,col,op in [('court','court','='),('document_type','document_type','='),
                           ('decision_date_from','decision_date','>='),('decision_date_to','decision_date','<=')]:
            x=filters.get(key)
            if x is not None:
                clauses.append(f"d.{col} {op} ?" + (" COLLATE NOCASE" if key=="court" else ""))
                vals.append(x)
        q='SELECT p.i FROM passages p JOIN documents d USING(doc_id)'
        if clauses:q+=' WHERE '+' AND '.join(clauses)
        return np.fromiter((r[0] for r in self.db.execute(q+' ORDER BY p.i',vals)),dtype=np.int64)
    def _sparse(self,query):
        counts=Counter(m.group().lower() for m in TOKEN_RE.finditer(query) if m.group().lower() not in self.stop)
        scores=np.zeros(len(self.emb),dtype=np.float32)
        # CountVectorizer sorted CSR indexes by vocabulary column.
        # Terms are sorted alphabetically by original vocabulary index for exact summation order.
        for word,count in sorted(counts.items()):
            item=self.db.execute('SELECT indices,weights FROM postings WHERE token=?',(word,)).fetchone()
            if item:
                idx=np.frombuffer(item[0],dtype='<i4')
                w=np.frombuffer(item[1],dtype='<f4')
                scores[idx]+=w*np.float32(count)
        return scores
    def _dense(self,query):
        return self.emb@self.encoder.query(query)
    @staticmethod
    def _top(scores, eligible,k):
        return eligible[np.lexsort((eligible,-scores[eligible]))[:k]]
    def _result(self,i,score):
        did,start,end,text,meta,title=self.db.execute(
            'SELECT p.doc_id,p.start,p.end,p.text,d.metadata,d.title FROM passages p JOIN documents d USING(doc_id) WHERE p.i=?',(int(i),)).fetchone()
        d=json.loads(meta)
        pages=[p['page'] for p in d.get('page_map',[]) if min(end,p['offset_end'])>max(start,p['offset_start'])]
        return {'doc_id':did,'document_id':did,'title':title,'text':text,'start':start,'end':end,'offset_start':start,'offset_end':end,
                'score':float(score),'passage_id':f'{did}:{start}:{end}','case_family_id':d['case_family_id'],
                'text_sha256':d['text_sha256'],'document_type':d['document_type'],'pages':pages,'metadata':d,'scope':'public'}
    def search(self,query,method,filters,k):
        with self.lock:
            eligible=self._eligible(filters or {})
            if not len(eligible) or not query.strip():return []
            if method in ('sparse','hybrid'):s=self._sparse(query)
            if method in ('dense','hybrid'):d=self._dense(query)
            if method=='sparse':return [self._result(i,s[i]) for i in self._top(s,eligible,k)]
            if method=='dense':return [self._result(i,d[i]) for i in self._top(d,eligible,k)]
            depth=min(max(k,150),len(eligible)); fused=defaultdict(float)
            for ranking in (self._top(s,eligible,depth),self._top(d,eligible,depth)):
                for rank,i in enumerate(ranking,1):fused[int(i)]+=1/(60+rank)
            return [self._result(i,fused[i]) for i in sorted(fused,key=lambda i:(-fused[i],i))[:k]]
    def source(self,doc_id):
        with self.lock:
            row=self.db.execute('SELECT source FROM documents WHERE doc_id=?',(doc_id,)).fetchone()
        if not row:raise KeyError(doc_id)
        return json.loads(row[0])

class SearchRequest(BaseModel):
    query: str=Field(max_length=2000)
    method: str='hybrid'
    filters: dict[str,str|None]=Field(default_factory=dict)
    k: int=Field(default=5,ge=1,le=20)

def create_app():
    @asynccontextmanager
    async def life(app):
        key=os.environ.get('VAIDH_RETRIEVAL_KEY','')
        if len(key)<32: raise RuntimeError('VAIDH_RETRIEVAL_KEY must contain at least 32 characters')
        app.state.key=key
        app.state.retrieval=Retrieval(os.environ['VAIDH_RETRIEVAL_BUNDLE'],os.environ['VAIDH_DENSE_MODEL'])
        yield
        app.state.retrieval.db.close()
    app=FastAPI(lifespan=life,docs_url=None,redoc_url=None,openapi_url=None)
    def authenticate(auth):
        if not auth or not hmac.compare_digest(auth.encode(),('Bearer '+app.state.key).encode()):
            raise HTTPException(401,'Unauthorized')
    @app.get('/health')
    def health():
        return {'status':'ready'}
    @app.post('/v1/search')
    def search(request:SearchRequest,authorization:str|None=Header(default=None)):
        authenticate(authorization)
        if request.method not in ('sparse','dense','hybrid'):raise HTTPException(400,'Unknown search method')
        if set(request.filters)-{'court','document_type','decision_date_from','decision_date_to'}:
            raise HTTPException(400,'Unknown filter')
        return {'results':app.state.retrieval.search(request.query,request.method,request.filters,request.k)}
    @app.get('/v1/coverage')
    def coverage(authorization:str|None=Header(default=None)):
        authenticate(authorization)
        return app.state.retrieval.manifest['coverage']
    @app.get('/v1/source/{doc_id}')
    def source(doc_id:str,authorization:str|None=Header(default=None)):
        authenticate(authorization)
        try:return app.state.retrieval.source(doc_id)
        except KeyError:raise HTTPException(404,'Not a public source')
    return app
app=create_app()
