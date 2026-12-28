"""Standalone public-corpus VAIDH API. One worker, one inference at a time."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import hmac
import json
import re
import sqlite3
import shutil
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
        self.lock=threading.RLock()
        self.rerankers={}
        if self.manifest.get('rerank_models'):
            from rank_model import FrozenReranker
            for model in self.manifest['rerank_models']:
                if model not in ('word_only','word_char'):raise ValueError('Unknown reranker checkpoint')
                row=self.db.execute('SELECT config FROM rerank_models WHERE name=?',(model,)).fetchone()
                if not row:raise ValueError('Missing reranker checkpoint')
                self.rerankers[model]=FrozenReranker(json.loads(row[0]))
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
    def _tokens(self,text):
        return [m.group().lower() for m in TOKEN_RE.finditer(text) if m.group().lower() not in self.stop]

    def graph_search(self,query,method,filters,k):
        graph=self.manifest.get('graph')
        if not graph:raise ValueError('Source-backed graph not installed')
        with self.lock:
            initial=self.search(query,method,filters,max(k,20))
            paths=[];extra=[];seen=set()
            matches=set(re.findall(r'(?i)\b(?:sections?|sec\.?|s\.)\s*(7[0-5])\b',query))
            starting={r['doc_id'] for r in initial}
            eligible=set(self._eligible(filters or {}).tolist())
            for edge in graph['edges']:
                if edge['from'] not in starting:continue
                if not matches or edge['to'].split('-')[-1] not in matches:continue
                st_edge=next((x for x in graph['edges'] if x['from']=='statute-contract-extract' and x['to']==edge['to']),None)
                if not st_edge:continue
                ev=st_edge['evidence']
                candidates=[r for r in self.db.execute('SELECT i,start,end FROM passages WHERE doc_id=? ORDER BY i',(ev['doc_id'],)) if r[0] in eligible]
                allowed=bool(candidates)
                path={'nodes':[edge['from'],edge['to'],'statute-contract-extract'],
                      'evidence':[edge['evidence'],ev] if edge is not st_edge else [ev],
                      'admitted':allowed,'reason':'Shared source meets active filters' if allowed else 'Linked statute has missing court/date or disallowed type; excluded'}
                paths.append(path)
                if not allowed:continue
                start,end=ev['start'],ev['end']
                best=max(candidates,key=lambda r:max(0,min(end,r[2])-max(start,r[1])))[0]
                if best not in seen:extra.append(self._result(best,0.04));seen.add(best)
            if extra:
                ids={r['passage_id'] for r in extra};results=(extra+[r for r in initial if r['passage_id'] not in ids])[:k]
            else:results=initial[:k]
            return {'results':results,'examined_paths':paths,'record_ids':graph['record_ids'],'graph_added':len(extra),
                    'matching_rule':'exact cited section plus explicit statute name near mention; apply active filters before retrieving'}

    def answer(self,query,results):
        q=set(self._tokens(query)); evidence=[]; used=set(); limiting=[]
        for r in results:
            if r['scope']!='public':continue
            if r['doc_id'] in used:continue
            candidates=[]
            # Sentence-level verbatim extracts; retain exact offsets and never generate legal facts.
            for m in re.finditer(r'[^.!?\n]+(?:[.!?]+|\n|$)',r['text']):
                body=m.group().strip(); t=set(self._tokens(body)); n=len(q&t)
                if len(body)>65 and n>=2:
                    match_score=n/(max(len(t),1)**0.35)
                    qualifying=bool(re.search(r'(?i)\b(?:however|unless|except|but|not|only|subject to|cannot|provided that|whereas)\b',body))
                    candidates.append((match_score,m,body,qualifying))
            if not candidates:continue
            def citation(m,body):
                start=r['start']+m.start()+len(m.group())-len(m.group().lstrip());end=start+len(body)
                return {'quote':body,'doc_id':r['doc_id'],'title':r['title'],'start':start,'end':end,'citation':f"{r['doc_id']}:{start}:{end}",'pages':r['pages']}
            _,m,body,_=max(candidates,key=lambda x:x[0]);evidence.append(citation(m,body));used.add(r['doc_id'])
            opposite=[c for c in candidates if c[3]]
            if opposite:
                _,mm,bb,_=max(opposite,key=lambda x:x[0]);limiting.append(citation(mm,bb))
            if len(evidence)==4:break
        if not evidence:return {'answer':'Insufficient matching source text. No conclusion; review search filters or rephrase.','citations':[],'limiting_evidence':[],'abstained':True}
        answer='\n'.join(f'• Source excerpt [{x["citation"]}]: {x["quote"]}' for x in evidence)
        if limiting:
            chosen=limiting[0];answer+=f'\n• Potential qualifying or limiting wording [{chosen["citation"]}]: {chosen["quote"]}'
            if chosen['citation'] not in {x['citation'] for x in evidence}:evidence.append(chosen)
        return {'answer':answer+'\nThese are historical source excerpts, not a current-law opinion. Limiting-word detection is heuristic; inspect context before relying on a source.','citations':evidence,'limiting_evidence':limiting[:1],'abstained':False}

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
        restored=None
        try:
            bundle=os.environ.get('VAIDH_RETRIEVAL_BUNDLE')
            if not bundle:
                from bundle_bootstrap import restore
                restored=restore()
                bundle=restored
            model=os.environ.get('VAIDH_DENSE_MODEL') or Path(__file__).parent/'assets'
            app.state.retrieval=Retrieval(bundle,model)
            yield
        finally:
            if hasattr(app.state,'retrieval'):app.state.retrieval.db.close()
            if restored:shutil.rmtree(restored,ignore_errors=True)
    app=FastAPI(lifespan=life,docs_url=None,redoc_url=None,openapi_url=None)
    def authenticate(auth):
        if not auth or not hmac.compare_digest(auth.encode(),('Bearer '+app.state.key).encode()):
            raise HTTPException(401,'Unauthorized')
    @app.get('/health')
    def health():
        return {'status':'ready'}
    def check_search(request,authorization):
        authenticate(authorization)
        if request.method not in ('sparse','dense','hybrid'):raise HTTPException(400,'Unknown search method')
        if set(request.filters)-{'court','document_type','decision_date_from','decision_date_to'}:
            raise HTTPException(400,'Unknown filter')
    @app.post('/v1/search')
    def search(request:SearchRequest,authorization:str|None=Header(default=None)):
        check_search(request,authorization)
        return {'results':app.state.retrieval.search(request.query,request.method,request.filters,request.k)}
    @app.post('/v1/rerank/{model}')
    def rerank(model:str,request:SearchRequest,authorization:str|None=Header(default=None)):
        check_search(request,authorization)
        e=app.state.retrieval
        if model not in e.rerankers:raise HTTPException(503,'Requested trained reranker unavailable')
        rows=e.search(request.query,'hybrid',request.filters,20)
        return {'results':e.rerankers[model].rank(request.query,rows)[:request.k],
                'configuration':model,'candidate_pool':len(rows),
                'annotation_status':'Proposed labels; independent student review pending'}
    @app.post('/v1/answer')
    def answer(request:SearchRequest,authorization:str|None=Header(default=None)):
        check_search(request,authorization)
        e=app.state.retrieval;rows=e.search(request.query,request.method,request.filters,request.k)
        return {'results':rows,**e.answer(request.query,rows)}
    @app.post('/v1/graph')
    def graph(request:SearchRequest,authorization:str|None=Header(default=None)):
        check_search(request,authorization)
        try:return app.state.retrieval.graph_search(request.query,request.method,request.filters,request.k)
        except ValueError:raise HTTPException(503,'Source-backed graph not installed')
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
