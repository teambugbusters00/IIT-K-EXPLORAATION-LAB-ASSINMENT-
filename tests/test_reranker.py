"""Unit tests require no external model download or private dataset."""
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.reranker import Reranker,excerpt,shingles,val_mrr
class Tests(unittest.TestCase):
    def test_exact_offsets(self):
        d={"document_id":"X","text":"Intro. Some context. The money was received. It was paid late. "+"More text. "*100}
        start,end,span=excerpt(d,"money was received")
        self.assertEqual(span,d["text"][start:end])
        self.assertIn("money was received",span)
    def test_shingle_normalization(self):
        a="One Two three four five six seven eight nine ten eleven twelve thirteen"
        b="one two three four FIVE six seven eight nine ten eleven twelve"
        self.assertTrue(shingles(a)&shingles(b))
    def test_reranker_preserves_candidates(self):
        rows=[{"question":"payment due","exact_passage":"payment due today","label":1},{"question":"payment due","exact_passage":"meeting lunch break","label":0},
              {"question":"meeting date","exact_passage":"meeting date today","label":1},{"question":"meeting date","exact_passage":"loan amount","label":0}]
        m=Reranker(True).fit(rows)
        candidate=[{"doc_id":"1","text":"meeting lunch break","score":2},{"doc_id":"2","text":"payment due today","score":1}]
        out=m.rank("payment due",candidate)
        self.assertEqual({x["doc_id"] for x in out},{"1","2"})
        self.assertTrue(all(0<=x["reranker_score"]<=1 for x in out))
        self.assertEqual(candidate[0]["score"],2)
if __name__=="__main__":unittest.main()
