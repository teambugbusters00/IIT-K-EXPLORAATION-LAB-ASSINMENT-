"""Tests with a tiny artificial corpus only; do not interpret as actual legal benchmark."""
import json
import sqlite3
import tempfile
from pathlib import Path
import unittest
import numpy as np
from retrieval_service import Retrieval, sha_file, create_app, METADATA_KEYS
from fastapi.testclient import TestClient
from unittest.mock import patch
import os

class SyntheticEncoder:
    def __init__(self,model):pass
    def query(self,text):
        v=np.zeros(384,dtype=np.float32);v[0]=1;return v

class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.bundle=self.root/'bundle';self.bundle.mkdir()
        self.model=self.root/'model';self.model.mkdir()
        for name in ('model.onnx','tokenizer.json'):(self.model/name).write_bytes(b'unit fixture, not model')
        db=sqlite3.connect(self.bundle/'index.sqlite')
        db.executescript("""
        CREATE TABLE documents(doc_id TEXT PRIMARY KEY,title TEXT,court TEXT COLLATE NOCASE,
                document_type TEXT,decision_date TEXT,metadata TEXT,source TEXT);
        CREATE TABLE passages(i INTEGER PRIMARY KEY,doc_id TEXT REFERENCES documents,start INTEGER,end INTEGER,text TEXT);
        CREATE TABLE postings(token TEXT PRIMARY KEY,indices BLOB,weights BLOB);
        """)
        for i,(court,date,text) in enumerate([('Court A','2025-01-01','Contract words'),('Court B',None,'A second text')]):
            did=f'public-{i}'
            md={k:None for k in METADATA_KEYS};md.update(court=court,decision_date=date,document_type='case',text_sha256='fixture',case_family_id='family',page_map=[])
            document={'document_id':did,'text':text,'title':did,**md}
            db.execute('INSERT INTO documents VALUES(?,?,?,?,?,?,?)',(did,did,court,'case',date,json.dumps(md),json.dumps(document)))
            db.execute('INSERT INTO passages VALUES(?,?,?,?,?)',(i,did,0,len(text),text))
        db.execute('INSERT INTO postings VALUES(?,?,?)',('contract',np.array([0],dtype='<i4').tobytes(),np.array([2.],dtype='<f4').tobytes()))
        db.commit();db.close()
        vectors=np.zeros((2,384),dtype=np.float32);vectors[:,0]=[1,.1]
        np.save(self.bundle/'embeddings.npy',vectors,allow_pickle=False)
        self.manifest={'format':1,'scope':'public_legal_only','coverage':{'records':2,'passages':2},'stop':['the'],
                       'model_hashes':{n:sha_file(self.model/n) for n in ('model.onnx','tokenizer.json')},
                       'bundle_hashes':{n:sha_file(self.bundle/n) for n in ('index.sqlite','embeddings.npy')}}
        (self.bundle/'manifest.json').write_text(json.dumps(self.manifest))
    def tearDown(self):self.tmp.cleanup()
    def test_search_and_filters(self):
        e=Retrieval(self.bundle,self.model,SyntheticEncoder)
        try:
            for method in ('sparse','dense','hybrid'):
                results=e.search('contract',method,{},2)
                self.assertEqual(results[0]['doc_id'],'public-0')
                self.assertEqual(results[0]['text'],'Contract words')
                self.assertEqual(results[0]['scope'],'public')
            self.assertEqual(e.search('contract','hybrid',{'court':'COURT B'},2)[0]['doc_id'],'public-1')
            self.assertEqual(len(e.search('contract','hybrid',{'decision_date_from':'2024-01-01'},2)),1)
            self.assertEqual(len(e.search('contract','hybrid',{'decision_date_from':None},2)),2)
            self.assertEqual(e.source('public-0')['text'],'Contract words')
            with self.assertRaises(KeyError):e.source('private')
        finally:e.db.close()
    def test_bad_checksum(self):
        (self.model/'tokenizer.json').write_bytes(b'altered')
        with self.assertRaisesRegex(ValueError,'Encoder mismatch'):
            Retrieval(self.bundle,self.model,SyntheticEncoder)
    def test_auth(self):
        key='x'*32
        with patch.dict(os.environ,{'VAIDH_RETRIEVAL_KEY':key,'VAIDH_RETRIEVAL_BUNDLE':str(self.bundle),'VAIDH_DENSE_MODEL':str(self.model)}):
            with patch('retrieval_service.Retrieval',side_effect=lambda *args:Retrieval(*args,encoder_factory=SyntheticEncoder)):
                with TestClient(create_app()) as c:
                    self.assertEqual(c.get('/health').status_code,200)
                    self.assertEqual(c.get('/v1/coverage').status_code,401)
                    self.assertEqual(c.post('/v1/search',json={'query':'contract'},headers={'Authorization':'Bearer bad'}).status_code,401)
                    h={'Authorization':'Bearer '+key}
                    r=c.post('/v1/search',json={'query':'contract'},headers=h)
                    self.assertEqual(r.status_code,200)
                    self.assertEqual(r.json()['results'][0]['doc_id'],'public-0')
                    self.assertEqual(c.get('/v1/source/private',headers=h).status_code,404)
if __name__=='__main__':unittest.main()
