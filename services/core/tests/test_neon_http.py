import base64,json,os,unittest
from unittest.mock import patch
from src.neon_http import NeonHTTP
from src.store import NeonStore,digest
from src.documents import SourceError

# Deliberately dummy connection string for tests, never connected to network.
URL="postgresql://dummy_user:dummy_password@dummy.neon.tech/dummy?sslmode=verify-full"

class Response:
    def __init__(self,data):self.data=json.dumps(data).encode()
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def read(self,n):return self.data

class FakeOpener:
    def __init__(self,respond):self.respond=respond;self.requests=[]
    def open(self,req,timeout):
        self.requests.append(req)
        return Response(self.respond(json.loads(req.data)))

class HttpTransport(unittest.TestCase):
    def test_health(self):
        h=NeonHTTP(URL)
        h.opener=FakeOpener(lambda body:{"rows":[{"n":"1"}],"rowCount":1})
        self.assertEqual(h.execute("SELECT 1").fetchone(),(1,))
        self.assertEqual(h.opener.requests[0].full_url,"https://dummy.neon.tech/sql")
    def test_no_arbitrary_sql(self):
        h=NeonHTTP(URL);h.opener=FakeOpener(lambda body:{})
        with self.assertRaises(SourceError):h.execute("DROP TABLE private")
        self.assertEqual(h.opener.requests,[])
    def test_host_and_tls_reject(self):
        for url in (URL.replace("dummy.neon.tech","neon.tech.example.org"),URL.replace("verify-full","require"),URL.replace("dummy.neon.tech","dummy.neon.tech:1234")):
            with self.assertRaises(ValueError):NeonHTTP(url)
    def test_encrypted_blob_io_parameterized(self):
        with patch.dict(os.environ,{"VAIDH_NEON_TRANSPORT":"http"}):
            s=NeonStore(URL,"0"*64)
        payload=b"local synthetic test only"
        sha=digest(payload); stored={}
        def respond(body):
            q,params=body["query"],body["params"]
            if q.startswith("INSERT"):
                self.assertEqual(params[:3],["matter-a","test/source",sha]); self.assertIn("decode($4,'base64')",q)
                stored.update({"digest":params[2],"nonce":params[3],"payload":params[4]})
                return {"rows":[{"digest":sha}],"rowCount":1}
            self.assertEqual(params,["matter-a","test/source"]);self.assertNotIn("test/source",q)
            return {"rows":[stored],"rowCount":1}
        s.http.opener=FakeOpener(respond)
        self.assertEqual(s._put("matter-a","test/source",payload,sha)["status"],"created")
        self.assertNotEqual(base64.b64decode(stored["payload"]),payload)
        self.assertEqual(s._get("matter-a","test/source",sha),payload)
    def test_rowcount(self):
        h=NeonHTTP(URL)
        h.opener=FakeOpener(lambda body:{"rows":[{"id":"abc"}],"rowCount":None})
        sql="UPDATE vaidh_core.reviews SET state='reviewed' WHERE matter=%s AND id=%s AND state='pending'"
        self.assertEqual(h.execute(sql,("matter-a","abc")).rowcount,1)
    def test_error_redacts(self):
        h=NeonHTTP(URL)
        class Broken:
            def open(self,*a,**kw):raise ValueError("untrusted detail")
        h.opener=Broken()
        with self.assertRaisesRegex(SourceError,"^Neon database unavailable or invalid response$"):h.execute("SELECT 1")
if __name__=="__main__": unittest.main()
