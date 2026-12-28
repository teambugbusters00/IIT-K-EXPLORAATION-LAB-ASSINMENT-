"""Local integration tests against the supplied pack. Never copy fixtures into the public repo."""
import os,pathlib,re,sys,unittest
import fitz
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from src.search import SearchEngine,passage_chunks
ROOT=os.environ.get('VAIDH_DATA_ROOT') or os.environ.get('DATA_ROOT')

class PassageUnitTest(unittest.TestCase):
    def test_offsets(self):
        text='A  short\npassage, preserved exactly.'
        for st,en,chunk in passage_chunks(text,3,2): self.assertEqual(text[st:en],chunk)

@unittest.skipUnless(ROOT,'Set DATA_ROOT for supplied-pack integration tests')
class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=SearchEngine(ROOT)
        with fitz.open(pathlib.Path(ROOT)/"data/matters/matter-a/petition.pdf") as pdf:
            text=" ".join(p.get_text() for p in pdf)
        cls.private_marker=re.search(r"Internal matter reference:\s*([A-Z0-9-]+)",text).group(1)
    def test_coverage(self):
        c=self.s.coverage;self.assertEqual((c['records'],c['words'],c['sparse_records'],c['dense_records']),(244,1000000,244,244))
    def test_source_offsets(self):
        for method in ('sparse','dense','hybrid'):
            for r in self.s.search('Section 74 contractual compensation',method,k=10):
                self.assertEqual(r['text'],self.s.docs[r['doc_id']]['text'][r['start']:r['end']]);self.assertEqual(r['scope'],'public')
    def test_null_filter_keeps_statutes(self):
        r=self.s.search('Section 74 penalty','hybrid',{'document_type':'statutory_extract','court':None,'decision_date_to':None},k=10)
        self.assertTrue(r); self.assertTrue(all(x['doc_id'].startswith('statute-') for x in r))
    def test_court_and_date_filters(self):
        f={'court':'Supreme Court of India','decision_date_to':'2005-12-31'}
        for r in self.s.search('Section 74 compensation','hybrid',f,k=20):
            d=self.s.docs[r['doc_id']];self.assertEqual(d['court'],f['court']);self.assertLessEqual(d['decision_date'],f['decision_date_to'])
    def test_client_private_never_indexed(self):
        self.assertFalse(any(x.startswith('matter-') for x in self.s.docs));self.assertNotIn(self.private_marker,str(self.s.search('invoice '+self.private_marker,k=10)))
        with self.assertRaises(PermissionError): self.s.get_source('matter-a-petition')
    def test_petition_derived_query(self):
        q=self.s.petition_query();self.assertIn('no-dues certificate',q);self.assertIn('arbitration',q);self.assertNotIn(self.private_marker,q)
    def test_graph_permissions(self):
        r=self.s.graph_search('Section 74 contractual compensation',{'court':'Supreme Court of India','decision_date_to':'2005-12-31'},20)
        self.assertTrue(all(not p['doc_id'].startswith('statute-') for p in r['results']))
        for path in r['examined_paths']:
            self.assertFalse(path['admitted'])
        r=self.s.graph_search('Section 74 compensation',{'document_type':'statutory_extract'},20)
        self.assertTrue(any(path['admitted'] for path in r['examined_paths']))
        self.assertTrue(10<=len(r['record_ids'])<=15)
        for path in r['examined_paths']:
            for e in path['evidence']:self.assertEqual(e['text'],self.s.docs[e['doc_id']]['text'][e['start']:e['end']])
    def test_optimization_identical(self):
        for q in self.s.queries:
            x=self.s.search(self.s.query_text(q),'hybrid',q,20,optimized=False);y=self.s.search(self.s.query_text(q),'hybrid',q,20,optimized=True)
            self.assertEqual([(r['passage_id'],r['score']) for r in x],[(r['passage_id'],r['score']) for r in y])
    def test_answer_citations_exact(self):
        q='What does Section 74 say about compensation for breach?';a=self.s.answer(q,self.s.search(q,k=20))
        self.assertTrue(a['citations']);
        for c in a['citations']: self.assertEqual(c['quote'],self.s.docs[c['doc_id']]['text'][c['start']:c['end']])
    def test_metric_matches_unique_documents(self):
        refs=self.s.references['Q10'];r=[{'doc_id':refs[0]['document_id']}] * 8 + [{'doc_id':refs[1]['document_id']}]
        self.assertEqual(self.s.metric(r,'Q10')['recall_at_5'],1.)

if __name__=='__main__':unittest.main()
