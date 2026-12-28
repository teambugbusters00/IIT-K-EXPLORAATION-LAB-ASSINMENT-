import tempfile,unittest
from pathlib import Path
from src.review import ReviewQueue,review_route
class TestReview(unittest.TestCase):
    def test_route(self):
        self.assertEqual(review_route("supported",evidence_count=1)["route"],"SOURCE_SUPPORTED")
        for kw in ({"missing":True},{"conflict":True},{"outdated":True}):
            self.assertEqual(review_route("supported",evidence_count=1,**kw)["route"],"HUMAN_REVIEW")
        self.assertEqual(review_route("unsupported",evidence_count=1)["route"],"HUMAN_REVIEW")
    def test_scope(self):
        with tempfile.TemporaryDirectory() as t:
            q=ReviewQueue(Path(t)/"db.sqlite")
            rid=q.add("matter-a",review_route("needs review"),"a-secret")
            self.assertEqual(q.list("matter-b"),[])
            with self.assertRaises(PermissionError):q.acknowledge("matter-b",rid)
            q.acknowledge("matter-a",rid)
            self.assertEqual(q.list("matter-a")[0]["state"],"reviewed")
            self.assertNotIn("a-secret",str(q.list("matter-a")))
if __name__=="__main__":unittest.main()
