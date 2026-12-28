"""Local, public-corpus legal retrieval; deterministic CPU baseline and optional pretrained embeddings.
No private matter text is ever indexed by this module. All citations are corpus offsets.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import resource
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

TOKEN_RE = re.compile(r"(?u)\b\w+(?:['’]\w+)?\b")
STOP = set(ENGLISH_STOP_WORDS) - {'not','no','nor','never','without','against','before','after','must','may','cannot'}
def tokens(text):
    return [m.group().lower() for m in TOKEN_RE.finditer(text) if m.group().lower() not in STOP]

def jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def passage_chunks(text, size=230, stride=155):
    """Exact Unicode offsets, overlapping word windows; preserve original source bytes/spacing."""
    matches=list(re.finditer(r'\S+',text))
    for pos in range(0,len(matches),stride):
        endpos=min(pos+size,len(matches))
        start=matches[pos].start()
        end=matches[endpos-1].end()
        yield start,end,text[start:end]
        if endpos==len(matches): break


class SearchEngine:
    def __init__(self, root, dense_model=None):
        self.root=Path(root).resolve()
        self.docs={r['document_id']:r for r in jsonl(self.root/'data/clean_corpus/documents.jsonl')}
        self.queries=jsonl(self.root/'data/evaluation/retrieval_queries.jsonl')
        self.references={r['query_id']:r['relevant_passages'] for r in jsonl(self.root/'data/evaluation/retrieval_reference_passages.jsonl')}
        self.rows=[]
        for did,d in self.docs.items():
            for start,end,text in passage_chunks(d['text']):
                self.rows.append((did,start,end,text))
        self.texts=[r[3] for r in self.rows]
        self.by_doc=defaultdict(list)
        for i,r in enumerate(self.rows): self.by_doc[r[0]].append(i)
        self.coverage={'records':len(self.docs),'words':sum(len(d['text'].split()) for d in self.docs.values()),'passages':len(self.rows),'sparse_records':len(self.by_doc),'dense_records':len(self.by_doc),'chunk_words':230,'stride_words':155}
        with threadpool_limits(limits=2): self._build_sparse();self._build_dense(dense_model)
        self.coverage['dense_model']=self.dense_label
        if hasattr(self,'dense_error'):self.coverage['dense_fallback_reason']=self.dense_error
        self._graph=None

    def _build_sparse(self):
        self.cv=CountVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False, dtype=np.float32)
        C=self.cv.fit_transform(self.texts).tocsr()
        N=C.shape[0]
        df=np.asarray((C!=0).sum(axis=0)).ravel()
        idf=np.log1p((N-df+0.5)/(df+0.5)).astype(np.float32)
        lengths=np.asarray(C.sum(axis=1)).ravel()
        k1,b=1.4,0.75
        denom=k1*(1-b+b*lengths/max(float(lengths.mean()),1))
        rowids=np.repeat(np.arange(N),np.diff(C.indptr))
        C.data=C.data*(k1+1)/(C.data+denom[rowids])*idf[C.indices]
        self.bm=C

    def _build_dense(self, dense_model):
        self.encoder=None
        self.encoder_backend=None
        model=dense_model or os.environ.get('VAIDH_DENSE_MODEL')
        if model:
            try:
                model_path=Path(model)
                if (model_path/'model.onnx').is_file() and (model_path/'tokenizer.json').is_file():
                    from src.meetings import FrozenMiniLM
                    self.encoder=FrozenMiniLM(model_path)
                    self.encoder.tokenizer.enable_truncation(max_length=256)
                    self.encoder_backend='onnx'
                    # Index cache stores only PUBLIC corpus embeddings; keep optional cache external.
                    fingerprint=hashlib.sha256(('\n'.join(d['text_sha256'] for d in self.docs.values())+'\n230/155/256\n').encode())
                    for name in ('model.onnx','tokenizer.json'):
                        fingerprint.update((model_path/name).read_bytes())
                    key=fingerprint.hexdigest()
                    cache_dir=os.environ.get('VAIDH_DENSE_CACHE')
                    cache_path=Path(cache_dir)/f'minilm-{key}.npy' if cache_dir else None
                    if cache_path and cache_path.is_file():
                        loaded=np.load(cache_path,allow_pickle=False)
                        if loaded.shape!=(len(self.rows),384) or not np.isfinite(loaded).all(): raise ValueError('Invalid cached index')
                        self.emb=loaded.astype(np.float32)
                    else:
                        self.emb=self.encoder.encode(self.texts,batch_size=24)
                        if cache_path:
                            cache_path.parent.mkdir(parents=True,exist_ok=True)
                            tmp=cache_path.with_suffix(f'.{os.getpid()}.tmp.npy')
                            np.save(tmp,self.emb,allow_pickle=False);tmp.replace(cache_path)
                    self.dense_label='pretrained all-MiniLM-L6-v2 via quantized ONNX, 384D mean-pooled vectors; token limit 256 (long chunks truncated)'
                    return
                from sentence_transformers import SentenceTransformer
                # Explicit checkpoint only; do not unexpectedly pull unbounded network resources.
                self.encoder=SentenceTransformer(model,device='cpu',local_files_only=True)
                self.emb=np.asarray(self.encoder.encode(self.texts,batch_size=16,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
                self.encoder_backend='sentence-transformers'
                self.dense_label=f'pretrained sentence embeddings: {model}'
                return
            except Exception as exc:
                self.encoder=None
                self.dense_error=f'{type(exc).__name__}: {str(exc)[:200]}'
        self.tv=TfidfVectorizer(tokenizer=tokens,token_pattern=None,lowercase=False,ngram_range=(1,2),min_df=2,max_features=45000,dtype=np.float32,sublinear_tf=True)
        T=self.tv.fit_transform(self.texts)
        n=min(96,T.shape[0]-1,T.shape[1]-1)
        self.svd=TruncatedSVD(n_components=n,n_iter=4,random_state=42)
        self.emb=normalize(self.svd.fit_transform(T)).astype(np.float32)
        self.dense_label=f'LSA / TF-IDF TruncatedSVD ({n} dimensions, corpus-fitted; not a pretrained transformer)'

    def query_text(self,row):
        return self.petition_query() if row.get('input_type')=='petition' else row['question']

    def petition_query(self,path=None):
        import fitz
        pp=Path(path or self.root/'data/matters/matter-a/petition.pdf').resolve()
        if not pp.is_relative_to(self.root/'data/matters/matter-a'):
            raise PermissionError('Petition query may read Client A matter only')
        with fitz.open(pp) as pdf: content=' '.join(p.get_text() for p in pdf)
        content=content.replace('ﬁ','fi').lower()
        # Derived issue, no private amounts/party names or distinctive strings included.
        terms=[]
        if re.search(r'no[- ]dues\s+certificate',content): terms.append('disputed no-dues certificate and full and final settlement')
        if any(w in content for w in ('payment','unpaid','invoice')): terms.append('further payment claim')
        if 'arbitration' in content: terms.append('arbitration')
        return ('Does a '+terms[0]+' prevent '+ ' or '.join(terms[1:])+'? Supporting and limiting material.' if len(terms)>1 else 'Find relevant law about '+(' '.join(terms) or 'the disputed obligations')+'.')

    def permits(self,doc,filters=None):
        f=filters or {}; court=f.get('court'); typ=f.get('document_type'); lo=f.get('decision_date_from'); hi=f.get('decision_date_to')
        if court is not None and (doc.get('court') or '').casefold()!=str(court).casefold():return False
        if typ is not None and doc.get('document_type')!=typ:return False
        date=doc.get('decision_date')
        if (lo is not None and (not date or date<lo)) or (hi is not None and (not date or date>hi)):return False
        return True

    def _filter_indices(self,filters):
        allowed={did for did,d in self.docs.items() if self.permits(d,filters)}
        return np.fromiter((i for i,r in enumerate(self.rows) if r[0] in allowed),dtype=np.int64)

    def _scores(self,query):
        q=self.cv.transform([query]);s=np.asarray((self.bm@q.T).toarray()).ravel()
        if self.encoder and self.encoder_backend=='onnx':
            v=self.encoder.encode([query],batch_size=1)[0]
        elif self.encoder:
            v=np.asarray(self.encoder.encode([query],normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)[0]
        else: v=normalize(self.svd.transform(self.tv.transform([query])))[0].astype(np.float32)
        d=self.emb@v
        return s,d

    @staticmethod
    def _top(scores,eligible,k,optimized=True):
        if k<=0 or len(eligible)==0:return np.array([],dtype=np.int64)
        # deterministic tie-break using corpus passage order. Partial selection is exact.
        if optimized and len(eligible)>k:
            v=scores[eligible]; threshold=np.partition(v,-k)[-k]
            greater=eligible[v>threshold]
            equal=eligible[v==threshold][:max(0,k-len(greater))]
            candidates=np.concatenate([greater,equal])
        else: candidates=eligible
        order=np.lexsort((candidates,-scores[candidates]))
        return candidates[order[:k]]

    def _result(self,i,score):
        did,start,end,text=self.rows[int(i)];d=self.docs[did]
        pages=[p['page'] for p in d.get('page_map',[]) if min(end,p['offset_end'])>max(start,p['offset_start'])]
        metadata={key:d.get(key) for key in ('court','decision_date','document_type','language','original_pdf','original_page_map_available','case_family_id','text_sha256','page_map','provenance','metadata_status')}
        return {'doc_id':did,'document_id':did,'title':d['title'],'text':text,'start':start,'end':end,'offset_start':start,'offset_end':end,'score':float(score),'passage_id':f'{did}:{start}:{end}','case_family_id':d['case_family_id'],'text_sha256':d['text_sha256'],'document_type':d['document_type'],'pages':pages,'metadata':metadata,'scope':'public'}

    def get_source(self,doc_id):
        # No arbitrary filesystem read; document IDs must occur in public corpus.
        if doc_id not in self.docs: raise PermissionError('Source is not in public corpus')
        return self.docs[doc_id]

    def search(self,query,method='hybrid',filters=None,k=5,optimized=True):
        if method not in {'sparse','dense','hybrid'}:raise ValueError('Unknown search method')
        if not str(query).strip():return []
        eligible=self._filter_indices(filters)
        if not len(eligible):return []
        with threadpool_limits(limits=2):s,d=self._scores(query)
        if method=='sparse':
            idx=self._top(s,eligible,min(k,len(eligible)),optimized);return [self._result(i,s[i]) for i in idx]
        if method=='dense':
            idx=self._top(d,eligible,min(k,len(eligible)),optimized);return [self._result(i,d[i]) for i in idx]
        # Reciprocal rank fusion with identical depth and deterministic ordering in both configurations.
        depth=min(max(k,150),len(eligible)); a=self._top(s,eligible,depth,optimized); b=self._top(d,eligible,depth,optimized)
        fused=defaultdict(float)
        for rank,i in enumerate(a,1):fused[int(i)]+=1.0/(60+rank)
        for rank,i in enumerate(b,1):fused[int(i)]+=1.0/(60+rank)
        selected=sorted(fused,key=lambda i:(-fused[i],i))[:k]
        return [self._result(i,fused[i]) for i in selected]

    def metric(self,results,query_id):
        """Document-level matching (declared in assignment p10); unique document IDs before top5."""
        known={r['document_id'] for r in self.references[query_id]};top=[]
        for r in results:
            did=r.get('doc_id',r.get('document_id'))
            if did not in top: top.append(did)
            if len(top)==5:break
        found=set(top)&known
        first=next((i for i,did in enumerate(top,1) if did in known),None)
        return {'recall_at_5':len(found)/len(known) if known else 0.0,'mrr_at_5':1/first if first else 0.0,'first_relevant_rank':first,'top_document_ids':top,'known_document_ids':sorted(known)}

    def answer(self,query,results):
        q=set(tokens(query)); evidence=[]; used=set(); limiting=[]
        for r in results:
            if r['scope']!='public' or r['doc_id'] not in self.docs:continue
            if r['doc_id'] in used:continue
            candidates=[]
            # Sentence-level verbatim extracts; retain exact offsets and never generate legal facts.
            for m in re.finditer(r'[^.!?\n]+(?:[.!?]+|\n|$)',r['text']):
                body=m.group().strip(); t=set(tokens(body)); n=len(q&t)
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

    def _build_graph(self):
        # Graph experiment subset chosen once using allowed reference IDs and ranked retrieval for Q01/Q03/Q09.
        qids=('Q01','Q03','Q09'); chosen=['statute-contract-extract'];
        for qid in qids:
            for ref in self.references[qid]:
                if ref['document_id'] not in chosen:chosen.append(ref['document_id'])
            row=next(r for r in self.queries if r['query_id']==qid)
            for p in self.search(self.query_text(row),'hybrid',row,20):
                if p['doc_id'] not in chosen and len(chosen)<12:chosen.append(p['doc_id'])
        if len(chosen)<12:
            for did in self.docs:
                if did not in chosen and len(chosen)<12:chosen.append(did)
        graph={'record_ids':chosen,'query_ids':list(qids),'edges':[],'nodes':[]}
        section_edges={}
        # Only explicitly supported statutory section headings. Restrict statute identification to Contract Act.
        statute=self.docs['statute-contract-extract'];tx=statute['text']
        heading_re=re.compile(r'(?m)^\s*((?:70|71|72|73|74|75))\.\s*[A-Z][^\n]{10,130}')
        headings=list(heading_re.finditer(tx))
        for n,m in enumerate(headings):
            st=m.start();en=min(headings[n+1].start() if n+1<len(headings) else len(tx),st+1250);num=m.group(1)
            edge={'from':'statute-contract-extract','to':f'contract-act-section-{num}','relation':'contains section','evidence':{'doc_id':'statute-contract-extract','start':st,'end':en,'text':tx[st:en]}}
            graph['edges'].append(edge);section_edges[num]=edge
        # The textual context must identify the Indian Contract Act; otherwise skip ambiguous section numbers.
        for did in chosen:
            if did==statute['document_id']:continue
            tx=self.docs[did]['text'];seen=set()
            for m in re.finditer(r'(?i)\b(?:sections?|sec\.?|s\.)\s*(7[0-5])\b',tx):
                num=m.group(1)
                if num in seen or num not in section_edges:continue
                st=max(0,m.start()-160);en=min(len(tx),m.end()+160);snippet=tx[st:en]
                if not re.search(r'(?i)\bcontract\s+act\b',snippet):continue
                graph['edges'].append({'from':did,'to':f'contract-act-section-{num}','relation':'mentions section of Contract Act','evidence':{'doc_id':did,'start':st,'end':en,'text':snippet}});seen.add(num)
        graph['nodes']=sorted(set(chosen)|{e['from'] for e in graph['edges']}|{e['to'] for e in graph['edges']})
        self._graph=graph
        return graph

    def graph_search(self,query,filters=None,k=5,method='hybrid'):
        graph=self._graph if self._graph else self._build_graph();initial=self.search(query,method,filters,max(k,20));paths=[];extra=[]
        matches=set(re.findall(r'(?i)\b(?:sections?|sec\.?|s\.)\s*(7[0-5])\b',query))
        starting={r['doc_id'] for r in initial};seen=set()
        for edge in graph['edges']:
            if edge['from'] not in starting:continue
            if not matches or edge['to'].split('-')[-1] not in matches:continue
            st_edge=next((x for x in graph['edges'] if x['from']=='statute-contract-extract' and x['to']==edge['to']),None)
            if not st_edge:continue
            ev=st_edge['evidence']; allowed=self.permits(self.docs[ev['doc_id']],filters)
            path={'nodes':[edge['from'],edge['to'],'statute-contract-extract'],'evidence':[edge['evidence'],ev] if edge is not st_edge else [ev],'admitted':allowed,'reason':'Shared source meets active filters' if allowed else 'Linked statute has missing court/date or disallowed type; excluded'}
            paths.append(path)
            if not allowed:continue
            candidates=self.by_doc[ev['doc_id']]; start,end=ev['start'],ev['end']
            best=max(candidates,key=lambda i:max(0,min(end,self.rows[i][2])-max(start,self.rows[i][1])))
            if best not in seen:extra.append(self._result(best,0.04));seen.add(best)
        if extra:
            # graph score is a declared fixed promotion, not tuned on public labels
            ids={p['passage_id'] for p in extra};results=(extra+[r for r in initial if r['passage_id'] not in ids])[:k]
        else:results=initial[:k]
        return {'results':results,'examined_paths':paths,'record_ids':graph['record_ids'],'graph_added':len(extra),'matching_rule':'exact cited section plus explicit statute name near mention; apply active filters before retrieving'}

    def evaluate(self, benchmark=True):
        out={'coverage':self.coverage,'matching_rule':'Document-level IDs; deduplicate result order before top 5, retrieved top 20 passages; known-positive anchors not exhaustive.','methods':{},'queries':[],'graph':{}}
        for q in self.queries:
            row={'query_id':q['query_id'],'question':self.query_text(q),'methods':{}}
            for method in ('sparse','dense','hybrid'):
                results=self.search(row['question'],method,q,k=20)
                row['methods'][method]={**self.metric(results,q['query_id']),'ranked_passages':[{'doc_id':r['doc_id'],'passage_id':r['passage_id'],'start':r['start'],'end':r['end'],'score':r['score']} for r in results]}
            out['queries'].append(row)
        for method in ('sparse','dense','hybrid'):
            out['methods'][method]={k:float(np.mean([r['methods'][method][k] for r in out['queries']])) for k in ('recall_at_5','mrr_at_5')}
        g=self._graph if self._graph else self._build_graph();rows=[]
        for qid in g['query_ids']:
            q=next(r for r in self.queries if r['query_id']==qid);query=self.query_text(q)
            off=self.search(query,'hybrid',q,k=20);on=self.graph_search(query,q,k=20)
            rows.append({'query_id':qid,'off':self.metric(off,qid),'on':self.metric(on['results'],qid),'examined_paths':on['examined_paths'],'graph_added':on['graph_added']})
        out['graph']={'record_ids':g['record_ids'],'query_ids':g['query_ids'],'nodes':g['nodes'],'edges':g['edges'],'rows':rows,'averages':{variant:{k:float(np.mean([x[variant][k] for x in rows])) for k in ('recall_at_5','mrr_at_5')} for variant in ('off','on')},'limitation':'Small source-linked graph. It may add no new document or be blocked by query filters; both outcomes are valid.'}
        if benchmark:out['optimization']=self.benchmark()
        return out

    def benchmark(self,repeats=2):
        timings={'full_sort':[],'partial_selection':[]};quality=True;peak={}; fingerprints={}
        try:
            import psutil
            proc=psutil.Process()
            rss=lambda:round(proc.memory_info().rss/2**20,3)
        except ImportError:rss=lambda:round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,3)
        for variant,opt in [('full_sort',False),('partial_selection',True)]:
            results=[];mem=[rss()]
            for rep in range(repeats):
                for q in self.queries:
                    t=time.perf_counter();r=self.search(self.query_text(q),'hybrid',q,k=20,optimized=opt)
                    timings[variant].append((time.perf_counter()-t)*1000);mem.append(rss())
                    results.append([(x['passage_id'],x['score']) for x in r])
            peak[variant]=max(mem);fingerprints[variant]=results
        quality=fingerprints['full_sort']==fingerprints['partial_selection']
        return {'comparison':'Full ranking sort vs exact partial selection; same RRF depth and query encoder; CPU; warm already-built index, no query-result cache','queries':len(self.queries),'repeats_per_query':repeats,'mean_ms':{k:float(np.mean(v)) for k,v in timings.items()},'median_ms':{k:float(np.median(v)) for k,v in timings.items()},'sampled_peak_process_rss_mib':peak,'memory_method':'Sampled process RSS starting and after each search (not instantaneous allocation peak or isolated subprocess).','identical_rankings_and_scores':quality,'latencies_ms':timings}
