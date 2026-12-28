import unittest, os, hashlib, tempfile, json
from pathlib import Path
from fastapi.testclient import TestClient
from app import create_app
from src.store import LocalStore, StoreDocuments, NeonStore
from src.review import ReviewQueue
ROOT=os.environ["DATA_ROOT"]
A={"Authorization":"Bearer test-a-only"}
B={"Authorization":"Bearer test-b-only"}
PUBLIC={"Authorization":"Bearer test-public-only"}
TOKEN_SCOPES={hashlib.sha256(key.encode()).hexdigest():[val] for key,val in [("test-a-only","matter-a"),("test-b-only","matter-b"),("test-public-only","public")]}

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td=tempfile.TemporaryDirectory(); cls.store=LocalStore(ROOT)
        cls.client=TestClient(create_app(cls.store,TOKEN_SCOPES,ReviewQueue(Path(cls.td.name)/"review.sqlite")))
        cls.client.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None);cls.td.cleanup()
    def test_auth(self):
        self.assertEqual(self.client.get("/healthz").status_code,200)
        self.assertEqual(self.client.get("/v1/matter-a/documents").status_code,401)
        self.assertEqual(self.client.get("/v1/matter-a/documents",headers=B).status_code,404)
        self.assertEqual(self.client.get("/v1/matter-a/documents",headers=A).status_code,200)
        self.assertNotIn("matter-b",self.client.get("/v1/matter-a/documents",headers=A).text)
    def test_versions(self):
        a=self.client.post("/v1/matter-a/compare",headers=A,json={"version":"v1"}).json()
        b=self.client.post("/v1/matter-a/compare",headers=A,json={"version":"v2"}).json()
        self.assertNotEqual(a["response"]["payment_date"]["value"],b["response"]["payment_date"]["value"])
        self.assertEqual(a["response"]["source"],"matter-a-response@v1")
        original=self.client.get("/v1/matter-a/documents/matter-a-response@v1",headers=A)
        self.assertEqual(original.json()["version_id"],"v1")
        self.assertEqual(self.client.get("/v1/matter-a/documents/matter-a-response@v1/pdf",headers=A).content[:4],b"%PDF")
        self.assertEqual(self.client.get("/v1/matter-b/documents/matter-a-response@v1/pdf",headers=B).status_code,404)
        self.assertIn("no-store",original.headers["Cache-Control"])
    def test_file_scope(self):
        p="data/meetings/client_a_meeting.txt"
        self.assertEqual(self.client.get("/v1/matter-a/files",params={"path":p},headers=A).status_code,200)
        self.assertEqual(self.client.get("/v1/matter-b/files",params={"path":p},headers=B).status_code,404)
        self.assertEqual(self.client.get("/v1/public/files",params={"path":p},headers=PUBLIC).status_code,404)
        self.assertEqual(self.client.get("/v1/public/files",params={"path":"data/clean_corpus/documents.jsonl"},headers=PUBLIC).status_code,200)
        self.assertEqual(self.client.get("/v1/public/files",params={"path":"../file_manifest.json"},headers=PUBLIC).status_code,404)
        self.assertEqual(self.client.post("/v1/matter-a/files",params={"path":p},headers=A,content=b"bad").status_code,403)
    def test_claim_and_review(self):
        doc=StoreDocuments(self.store)
        case=next(r for r in map(json.loads,(Path(ROOT)/"data/references/claim_checks.jsonl").read_text().splitlines()) if r["matter_id"]=="matter-a")
        res=self.client.post("/v1/matter-a/claims/check",headers=A,json={"claim":case["claim"],"source":case["cited_evidence"]})
        self.assertEqual(res.status_code,200)
        self.assertIn(res.json()["status"],["supported","unsupported","needs review"])
        rid=res.json()["review_id"]
        self.assertEqual(self.client.get("/v1/matter-b/reviews",headers=B).json(),[])
        self.assertEqual(self.client.post(f"/v1/matter-b/reviews/{rid}/ack",headers=B).status_code,404)
        self.assertTrue(any(r["id"]==rid for r in self.client.get("/v1/matter-a/reviews",headers=A).json()))
    def test_all_nine_claims_real(self):
        d=StoreDocuments(self.store)
        cases=list(map(json.loads,(Path(ROOT)/"data/references/claim_checks.jsonl").read_text().splitlines()))
        self.assertEqual(len(cases),9)
        for case in cases:
            r=d.check_claim(case["claim"],case["matter_id"],case["cited_evidence"])
            self.assertEqual(r["status"],"supported" if case["reference_status"]=="supported_as_party_assertion" else "unsupported",case["claim_id"])
    def test_isolation_and_errors(self):
        r=self.client.post("/v1/matter-b/invoice",headers=B,json={"query":"","version":"v1"})
        self.assertEqual(r.status_code,200)
        self.assertNotIn("matter-a",r.text)
        self.assertFalse(self.client.get("/v1/matter-a/diagnostics",headers=A).json()["ok"])
        self.assertTrue(self.client.get("/v1/matter-a/duplicates",headers=A).json()["duplicate"])
        img=self.client.get("/v1/matter-a/reference-page",headers=A,params={"path":"data/raw_pdfs/statute-contract_source_en.pdf","page":31})
        self.assertEqual(img.status_code,200)
        self.assertTrue(img.content.startswith(b"\x89PNG"))
if __name__=="__main__": unittest.main()
