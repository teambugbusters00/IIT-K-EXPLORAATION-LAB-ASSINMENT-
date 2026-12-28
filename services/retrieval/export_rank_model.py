"""Offline conversion from trusted local original training artifacts to numeric JSON in SQLite."""
import argparse
import io
import json
import sqlite3
import zipfile
from pathlib import Path
import joblib
from bundle_bootstrap import digest_file

def convert(model):
    def weights(v):
        return {k:float(v.idf_[i]) for k,i in v.vocabulary_.items()}
    if list(model.classifier.classes_)!=[0,1]:raise ValueError('Unexpected binary classes')
    return {'word':weights(model.word_vectorizer),'char':weights(model.char_vectorizer) if model.char_vectorizer else None,
            'coef':model.classifier.coef_[0].tolist(),'intercept':float(model.classifier.intercept_[0])}

def write_models(bundle,archive):
    bundle=Path(bundle);db=sqlite3.connect(bundle/'index.sqlite')
    with zipfile.ZipFile(archive) as z,db:
        db.execute('CREATE TABLE IF NOT EXISTS rerank_models(name TEXT PRIMARY KEY, config TEXT NOT NULL)')
        for name in ('word_only','word_char'):
            # Only trusted original local submission checkpoints; no arbitrary remote pickle.
            data=z.read('artifacts/rank/'+name+'.joblib')
            model=joblib.load(io.BytesIO(data))
            db.execute('INSERT OR REPLACE INTO rerank_models VALUES (?,?)',(name,json.dumps(convert(model),separators=(',',':'))))
    db.close()
    p=bundle/'manifest.json';m=json.loads(p.read_text())
    m['rerank_models']=['word_only','word_char']
    m['bundle_hashes']['index.sqlite']=digest_file(bundle/'index.sqlite')
    p.write_text(json.dumps(m,ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--trusted-local-submission-zip',required=True);a=p.parse_args()
    write_models(a.bundle,a.trusted_local_submission_zip)
