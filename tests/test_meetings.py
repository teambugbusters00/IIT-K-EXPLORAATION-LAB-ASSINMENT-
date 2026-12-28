import os
import tempfile
import unittest
from pathlib import Path
from src.meetings import MeetingClassifier, build_minutes, LABELS

ROOT = os.environ.get("DATA_ROOT")
@unittest.skipUnless(ROOT, "Set DATA_ROOT to the unpacked private student pack")
class MeetingTests(unittest.TestCase):
    def setUp(self):
        self.model = MeetingClassifier(ROOT, os.environ.get("VAIDH_MEETING_ARTIFACTS"))
    def test_split_integrity(self):
        groups = {}
        for name, mc, sc in (("train",80,3893),("dev",10,316),("public_eval",10,337)):
            meetings, spans = self.model._load_split(name)
            self.assertEqual((len(meetings),len(spans)),(mc,sc))
            groups[name] = {m["meeting_id"] for m in meetings}
            self.assertEqual(set(x["label"] for x in spans),set(LABELS))
        self.assertFalse(groups["train"] & groups["dev"])
        self.assertFalse(groups["train"] & groups["public_eval"])
        self.assertFalse(groups["dev"] & groups["public_eval"])
        self.assertNotIn("matter-a-meeting",groups["train"])
    def test_scope(self):
        with self.assertRaises(PermissionError):
            self.model.predict_client("matter-b")
        with self.assertRaises(PermissionError):
            self.model.source("matter-b","matter-a-meeting",0,10)
    def test_exact_source(self):
        meeting = self.model._client_meeting("matter-a")
        span = meeting["spans"][2]
        self.assertEqual(self.model.source("matter-a",meeting["meeting_id"],span["offset_start"],span["offset_end"]),span["text"])
        with self.assertRaises(PermissionError):
            self.model.source("matter-a","meeting-other",0,10)
    def test_prediction_if_checkpoint_present(self):
        if not (self.model.artifacts/"meeting_model.joblib").exists():
            self.skipTest("Train checkpoint first")
        result = self.model.predict_client("matter-a")
        self.assertEqual(len(result["predictions"]),45)
        self.assertTrue(result["minutes"])
        for p in result["predictions"]:
            self.assertIn(p["role"],LABELS)
            self.assertEqual(self.model.source("matter-a",p["meeting_id"],p["start"],p["end"]),p["text"])
        self.assertTrue(0 <= self.model.evaluate()["trained"]["macro_f1"] <= 1)

class MinutesTests(unittest.TestCase):
    def test_deferred_suggestion_and_historical_dates(self):
        def row(n, role, text, speaker='Nisha', turn='M01'):
            return dict(meeting_id='m',source_file='local.txt',span_id=f'S{n}',turn_id=turn,
                        speaker=speaker,start=n*100,end=n*100+len(text),text=text,
                        confidence=.8,role=role)
        predictions = [row(1,'ACTION_ITEM','Could we send a demand letter tomorrow?'),
                       row(2,'DECISION','We have not agreed to send a demand letter.'),
                       row(3,'ACTION_ITEM','We need someone to collect the certificate.'),
                       row(4,'DEADLINE','The reply says it was paid on 30 March 2026.')]
        notes = build_minutes(predictions)
        self.assertIn('deferred',notes['actions'][0]['status'])
        self.assertEqual(notes['actions'][1]['owner'],'not stated')
        self.assertEqual(notes['actions'][1]['deadline'],'not stated')
        self.assertEqual(notes['deadlines'],[])
        self.assertEqual(notes['facts'][0]['span_id'],'S4')

if __name__ == "__main__":
    unittest.main()
