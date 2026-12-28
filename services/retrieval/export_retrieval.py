"""Offline-only exporter. Run from repo root with existing private DATA_ROOT and MiniLM cache.
Never publish this generated bundle without permission to redistribute the legal corpus.
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path
from src.search import SearchEngine, STOP, tokens
import numpy as np
from retrieval_service import METADATA_KEYS, MODEL_NAME, sha_file

def export(engine, model_dir, bundle):
    bundle=Path(bundle)
    if bundle.exists():raise FileExistsError("Choose a new, empty bundle path")
    if engine.encoder_backend!='onnx' or engine.emb.shape!=(len(engine.rows),384):
        raise ValueError("Exact pretrained ONNX embeddings required; no fallback allowed")
    if len(engine.docs)!=244:raise ValueError("Complete 244-record supplied public legal corpus required")
    bundle.mkdir(parents=True)
    try:
        db=sqlite3.connect(bundle/'index.sqlite')
        db.executescript("""
        CREATE TABLE documents(doc_id TEXT PRIMARY KEY,title TEXT,court TEXT COLLATE NOCASE,
                document_type TEXT,decision_date TEXT,metadata TEXT,source TEXT);
        CREATE TABLE passages(i INTEGER PRIMARY KEY,doc_id TEXT REFERENCES documents,start INTEGER,end INTEGER,text TEXT);
        CREATE TABLE postings(token TEXT PRIMARY KEY,indices BLOB,weights BLOB);
        """)
        db.executemany('INSERT INTO documents VALUES(?,?,?,?,?,?,?)',(
            (did,d['title'],d.get('court'),d.get('document_type'),d.get('decision_date'),
             json.dumps({key:d.get(key) for key in METADATA_KEYS},ensure_ascii=False),json.dumps(d,ensure_ascii=False))
            for did,d in engine.docs.items()))
        db.executemany('INSERT INTO passages VALUES(?,?,?,?,?)',((i,*r) for i,r in enumerate(engine.rows)))
        matrix=engine.bm.tocsc()
        db.executemany('INSERT INTO postings VALUES(?,?,?)',(
            (word,matrix.indices[matrix.indptr[j]:matrix.indptr[j+1]].astype('<i4').tobytes(),
             matrix.data[matrix.indptr[j]:matrix.indptr[j+1]].astype('<f4').tobytes())
            for word,j in engine.cv.vocabulary_.items()))
        db.commit();db.close()
        np.save(bundle/'embeddings.npy',engine.emb,allow_pickle=False)
        manifest={'format':1,'scope':'public_legal_only','coverage':engine.coverage,
                  'stop':sorted(STOP),'graph':engine._build_graph(),'model_hashes':{n:sha_file(Path(model_dir)/n) for n in ('model.onnx','tokenizer.json')},
                  'bundle_hashes':{n:sha_file(bundle/n) for n in ('index.sqlite','embeddings.npy')}}
        (bundle/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    except BaseException:
        shutil.rmtree(bundle)
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True);p.add_argument('--model',required=True)
    p.add_argument('--cache',required=True);p.add_argument('--out',required=True)
    args=p.parse_args()
    # Fail before index regeneration if no existing cache file. Exact cached index required.
    from src.search import jsonl
    docs=jsonl(Path(args.data)/'data/clean_corpus/documents.jsonl')
    fingerprint=hashlib.sha256(('\n'.join(d['text_sha256'] for d in docs)+'\n230/155/256\n').encode())
    for name in ('model.onnx','tokenizer.json'):
        fingerprint.update((Path(args.model)/name).read_bytes())
    expected=Path(args.cache)/f'minilm-{fingerprint.hexdigest()}.npy'
    if not expected.is_file():raise FileNotFoundError("Exact previously computed MiniLM cache missing")
    del docs
    os.environ['VAIDH_DENSE_CACHE']=args.cache
    export(SearchEngine(args.data,dense_model=args.model),args.model,args.out)
    print('Export complete; keep bundle private unless redistribution is authorized.')
