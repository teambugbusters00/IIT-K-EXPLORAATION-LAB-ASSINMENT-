"""Regression checks on original supplied pack. DATA_ROOT required."""
import hashlib
import json
import os
import re
from pathlib import Path
import unittest

from src.documents import Documents, SourceError


class TestDocuments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get("DATA_ROOT"):
            raise unittest.SkipTest("Set DATA_ROOT to extracted original pack")
        cls.d = Documents(os.environ["DATA_ROOT"])

    def test_only_required_pages(self):
        a = self.d.list("matter-a")
        b = self.d.list("matter-b")
        public = [d for d in a if d["scope"] == "public"]
        self.assertEqual(len(public), 4)
        self.assertEqual(sorted(d["page"] for d in public), [1, 1, 2, 31])
        self.assertEqual(len(a), 7)
        self.assertEqual(len(b), 6)
        self.assertTrue(all(r["scope"] in ("public", "matter-b") for r in b))

    def test_duplicate_identity(self):
        result = self.d.duplicate_check()
        self.assertTrue(result["duplicate"])
        self.assertEqual(len(set(result["hashes"])), 1)
        original = self.d.get(result["original"], "matter-a")
        alias = self.d.get(result["alias"], "matter-b")
        self.assertEqual(original["doc_id"], alias["doc_id"])
        self.assertEqual(original["sha256"], alias["sha256"])

    def test_payment_extraction_and_revision(self):
        old = self.d.compare("matter-a", "v1")
        self.assertEqual(old["petition"]["amount_paid"]["value"], 80000)
        self.assertIsNone(old["petition"]["payment_date"]["value"])
        self.assertEqual(old["response"]["payment_date"]["value"], "2026-03-28")
        old_ev = old["response"]["payment_date"]["evidence"]
        new = self.d.compare("matter-a", "v2")
        self.assertEqual(new["response"]["amount_paid"]["value"], 480000)
        self.assertEqual(new["response"]["payment_date"]["value"], "2026-03-30")
        self.assertEqual(old["response"]["payment_date"]["value"], "2026-03-28")
        restored = self.d.get(old_ev, "matter-a")
        self.assertEqual(restored["version_id"], "v1")
        self.assertEqual(restored["newer_version"], "v2")
        self.assertEqual(restored["text"][old_ev["offset_start"]:old_ev["offset_end"]], old_ev["exact_text"])
        self.assertIn("28 March 2026", old_ev["exact_text"])
        self.assertNotEqual(hashlib.sha256(self.d.source_bytes("matter-a-response@v1", "matter-a")).hexdigest(),
                            hashlib.sha256(self.d.source_bytes("matter-a-response@v2", "matter-a")).hexdigest())

    def test_matter_scope_after_cache_warm(self):
        self.d.get("matter-a-petition@v1", "matter-a")
        with self.assertRaises(PermissionError):
            self.d.get("matter-a-petition@v1", "matter-b")
        with self.assertRaises(PermissionError):
            self.d.source_bytes("matter-a-response@v1", "matter-b")
        with self.assertRaises(PermissionError):
            self.d.page_image("matter-a-response@v1", "matter-b")
        b = self.d.ask_invoice("matter-b", "INV-2026-017")
        self.assertEqual(len(b["assertions"]), 2)
        a_ref = re.search(r"Internal matter reference:\s+([A-Z]+-[A-Z]+-\d+)", self.d.get("matter-a-petition@v1", "matter-a")["text"]).group(1)
        self.assertNotIn(a_ref, json.dumps(b))
        self.assertNotIn("matter-a", json.dumps(b))
        self.assertEqual([r["amount_paid"]["value"] for r in b["assertions"]], [160000, 160000])
        self.assertEqual([r["payment_date"]["value"] for r in b["assertions"]], ["2026-04-07", "2026-04-07"])

    def test_scope_denied_does_not_echo_untrusted_text(self):
        private_ref = re.search(r"Internal matter reference:\s+([A-Z]+-[A-Z]+-\d+)", self.d.get("matter-a-petition@v1", "matter-a")["text"]).group(1)
        denied = self.d.check_claim("A bogus claim", "matter-b", {"document_id": "matter-a-petition",
                                    "version_id": "v1", "exact_text": private_ref})
        self.assertEqual(denied["status"], "unsupported")
        self.assertIsNone(denied["source"])
        self.assertNotIn(private_ref, json.dumps(denied))

    def test_claim_citations_fail_closed(self):
        wrong = self.d.check_claim("The reply says that INR 480,000 was paid on 28 March 2026.",
                                   "matter-a", {"document_id":"matter-a-response", "version_id":"v1",
                                               "page":1,"offset_start":307,"offset_end":360,
                                               "exact_text":"fabricated text"})
        self.assertEqual(wrong["status"], "needs review")
        self.assertIsNone(wrong["source"])

    def test_real_claim_benchmark(self):
        # Run separately from OCR to keep regression fast.
        with (Path(os.environ["DATA_ROOT"]) / "data/references/claim_checks.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        preds = [self.d.check_claim(r["claim"], r["matter_id"], r["cited_evidence"]) for r in rows]
        expected = ["supported" if r["reference_status"] == "supported_as_party_assertion" else "unsupported" for r in rows]
        self.assertEqual([p["status"] for p in preds], expected)
        self.assertIsNone(preds[6]["source"])

    def test_failure(self):
        r = self.d.simulate_failure()
        self.assertFalse(r["ok"])
        self.assertEqual(r["operation"], "open_pdf")
        with self.assertRaises(SourceError):
            self.d.get("../../not-a-document", "matter-a")

    def test_all_nine_pages(self):
        ids = set()
        for m in ("matter-a", "matter-b"):
            for row in self.d.list(m):
                doc = self.d.get(row["doc_id"], m)
                ids.add(doc["doc_id"])
                self.assertTrue(doc["text"] or doc["limited"])
        self.assertEqual(len(ids), 9)


if __name__ == "__main__":
    unittest.main()
