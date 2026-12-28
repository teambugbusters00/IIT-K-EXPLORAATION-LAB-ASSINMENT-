"""Fetch only public MiniLM model/tokenizer and verify their pinned SHA-256 content."""
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path
from bundle_bootstrap import MODEL_HASHES, digest_file

BASE=Path(__file__).parent/'assets'
URL='https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/'
PATHS={'tokenizer.json':'tokenizer.json','model.onnx':'onnx/model_quint8_avx2.onnx'}
if __name__=='__main__':
    BASE.mkdir(exist_ok=True)
    for name,path in PATHS.items():
        dest=BASE/name
        if dest.is_file() and digest_file(dest)==MODEL_HASHES[name]:continue
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=BASE,delete=False) as f:
                tmp=Path(f.name)
                with urllib.request.urlopen(URL+path,timeout=90) as res:
                    size=0;h=hashlib.sha256()
                    while block:=res.read(1024*1024):
                        size+=len(block)
                        if size>32*1024*1024:raise ValueError('Oversized public model file')
                        h.update(block);f.write(block)
            if h.hexdigest()!=MODEL_HASHES[name]:raise ValueError('Public model checksum mismatch: '+name)
            os.replace(tmp,dest)
        finally:
            if tmp and tmp.exists():tmp.unlink()
    print('Public model assets verified')
