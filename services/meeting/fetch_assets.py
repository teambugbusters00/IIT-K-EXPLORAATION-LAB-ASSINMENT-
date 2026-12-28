"""Download immutable-content-verified public model assets at build time."""
import base64
import hashlib
import urllib.request
from pathlib import Path
BASE=Path(__file__).resolve().parent/"assets"
BASE.mkdir(exist_ok=True)
URL="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
ASSETS={
"tokenizer.json":("tokenizer.json","be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
"model.onnx":("onnx/model_quint8_avx2.onnx","b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
}
for name,(path,digest) in ASSETS.items():
    dest=BASE/name
    if not dest.exists():
        urllib.request.urlretrieve(URL+path,dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
        raise RuntimeError(f"Checksum mismatch for {name}")

# Transport the original safe numeric NPZ as text for GitHub connector compatibility.
head=BASE/"meeting_head.npz"
encoded=BASE/"meeting_head.npz.b64"
if not head.exists():
    head.write_bytes(base64.b64decode(encoded.read_bytes(),validate=True))
if hashlib.sha256(head.read_bytes()).hexdigest()!="6eebe331c1d0f8f1ff906610848a417c386341dee73ae0b7ac517f8630bc4451":
    raise RuntimeError("Meeting classifier checkpoint checksum mismatch")
