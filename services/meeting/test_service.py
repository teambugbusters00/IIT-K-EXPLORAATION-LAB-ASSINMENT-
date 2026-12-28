import os, resource, time, secrets
from fastapi.testclient import TestClient
from app import app
KEY=secrets.token_urlsafe(32)
os.environ["VAIDH_SERVICE_KEY"]=KEY
rows=[{"text":"I will send the signed report tomorrow.","context":"Counsel: [TARGET] I will send the signed report tomorrow. [/TARGET]"},
{"text":"The deadline is 10 April.","context":"Counsel: [TARGET] The deadline is 10 April. [/TARGET]"}]
auth={"Authorization":"Bearer "+KEY}
with TestClient(app) as client:
    assert client.get("/health").status_code==200
    assert client.post("/v1/roles",json={"rows":rows}).status_code==401
    assert client.post("/v1/roles",json={"rows":rows},headers=auth).status_code==200
    assert client.post("/v1/roles",json={"rows":[]},headers=auth).status_code==422
    assert client.post("/v1/roles",json={"rows":rows*33},headers=auth).status_code==422
    t=time.perf_counter()
    # Distinct long input forces 128 encodings near the maximum token length.
    stress=[{"text":f"Item {i} " + "Prepare documents for review and submit by deadline. "*35,"context": f"Discussion {i} " + "The parties referred to earlier documents and pending review. "*35} for i in range(64)]
    r=client.post("/v1/roles",json={"rows":stress},headers=auth)
    assert r.status_code==200,r.text
    assert len(r.json()["predictions"])==64
    assert all(0<=p["confidence"]<=1 for p in r.json()["predictions"])
    print("64 distinct long spans: %.3fs, peak RSS %.1f MiB"%(time.perf_counter()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    print("6 HTTP checks passed; actual predictions:",client.post("/v1/roles",json={"rows":rows},headers=auth).json())
