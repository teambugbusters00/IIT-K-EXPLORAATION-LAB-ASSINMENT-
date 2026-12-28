"""Actual original spans; mock classifier used separately from real model inference test."""
import unittest, os, hashlib, tempfile
from pathlib import Path
from fastapi.testclient import TestClient
from app import create_app
from src.store import LocalStore
from src.review import ReviewQueue
from src.meeting_runtime import get_spans, predict_minutes, export_spans, ROW_KEYS, BATCH
from src.documents import SourceError
DATA_ROOT=os.environ["DATA_ROOT"]
class MeetingRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store=LocalStore(DATA_ROOT)
        cls.dir=tempfile.TemporaryDirectory()
        cls.calls=[]
        def mock(rows):
            cls.calls.append(rows)
            return [{"role":"OTHER","confidence":0.5} for _ in rows]
        tokens={hashlib.sha256(key.encode()).hexdigest():[scope] for key,scope in [("test-a","matter-a"),("test-b","matter-b"),("test-public","public")]}
        cls.a={"Authorization":"Bearer test-a"}
        cls.b={"Authorization":"Bearer test-b"}
        cls.public={"Authorization":"Bearer test-public"}
        cls.client=TestClient(create_app(cls.store,tokens,ReviewQueue(Path(cls.dir.name)/"review.sqlite"),meeting_predict=mock))
        cls.client.__enter__()
    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None)
        cls.dir.cleanup()
    def test_spans_exact_unlabeled(self):
        rows=get_spans(self.store)["rows"]
        self.assertEqual(len(rows),45)
        for row in rows:
            self.assertEqual(set(row),ROW_KEYS)
        self.assertNotIn(b'"label":',export_spans(self.store))
        self.assertNotIn(b'"origin":',export_spans(self.store))
        self.assertNotIn(b'"split":',export_spans(self.store))
    def test_scoped_access(self):
        for path,method in [("meeting-spans",self.client.get),("meeting-minutes",self.client.post)]:
            self.assertEqual(method(f"/v1/matter-a/{path}").status_code,401)
            self.assertEqual(method(f"/v1/matter-a/{path}",headers=self.b).status_code,404)
            self.assertEqual(method(f"/v1/matter-b/{path}",headers=self.b).status_code,404)
            self.assertEqual(method(f"/v1/matter-a/{path}",headers=self.public).status_code,404)
        self.assertEqual(self.client.get("/v1/matter-a/meeting-spans",headers=self.a).status_code,200)
    def test_mock_transport_integration(self):
        self.calls.clear()
        r=self.client.post("/v1/matter-a/meeting-minutes",headers=self.a)
        self.assertEqual(r.status_code,200)
        self.assertEqual(len(r.json()["predictions"]),45)
        self.assertEqual([len(x) for x in self.calls],[16,16,13])
        self.assertTrue(all(set(row)=={"text","context"} for call in self.calls for row in call))
        self.assertTrue(all(set(r)==(ROW_KEYS-{"context"})|{"role","confidence"} for r in r.json()["predictions"]))
    def test_invalid_model_result_no_minutes(self):
        with self.assertRaises(SourceError):
            predict_minutes(get_spans(self.store),lambda rows:[])
if __name__=="__main__": unittest.main()
