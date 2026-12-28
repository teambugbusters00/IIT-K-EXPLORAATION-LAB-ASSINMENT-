"""Conservative review routing; decisions concern evidence, never legal merits."""
import hashlib, json, os, sqlite3, uuid
from pathlib import Path
from datetime import datetime, timezone

def review_route(decision, *, evidence_count=0, conflict=False, missing=False, outdated=False):
    reasons=[]
    if decision not in {"supported","supported_as_party_assertion"}: reasons.append("Statement not sufficiently supported by its cited source")
    if not evidence_count: reasons.append("No source evidence")
    if conflict: reasons.append("Conflicting party statements")
    if missing: reasons.append("A required value is missing")
    if outdated: reasons.append("Source version superseded")
    return {"route":"HUMAN_REVIEW" if reasons else "SOURCE_SUPPORTED", "reasons":reasons or ["Cited source supports the statement as a party assertion"], "disclaimer":"Not a finding of fact or legal advice"}

class ReviewQueue:
    """Local scoped decision log. Optional PostgreSQL stores only opaque safe metadata."""
    def __init__(self, path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(self.path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS review (id TEXT PRIMARY KEY, matter TEXT NOT NULL, route TEXT NOT NULL, reason TEXT NOT NULL, source_ref TEXT NOT NULL, state TEXT NOT NULL, created TEXT NOT NULL)")
    def add(self,matter,result,source_ref=""):
        if matter not in {"matter-a","matter-b"}: raise PermissionError("Invalid matter")
        rid=uuid.uuid4().hex
        stamp=datetime.now(timezone.utc).isoformat()
        # Only opaque source identifier; raw claim text never stored.
        ref=hashlib.sha256(str(source_ref).encode()).hexdigest()[:16]
        with sqlite3.connect(self.path) as c:
            c.execute("INSERT INTO review VALUES (?,?,?,?,?,?,?)",(rid,matter,result["route"],json.dumps(result["reasons"]),ref,"pending" if result["route"]=="HUMAN_REVIEW" else "source_supported",stamp))
        return rid
    def list(self,matter):
        if matter not in {"matter-a","matter-b"}: raise PermissionError("Invalid matter")
        with sqlite3.connect(self.path) as c:
            c.row_factory=sqlite3.Row
            return [dict(r) for r in c.execute("SELECT * FROM review WHERE matter=? ORDER BY created DESC",(matter,))]
    def acknowledge(self,matter,rid):
        if matter not in {"matter-a","matter-b"}: raise PermissionError("Invalid matter")
        with sqlite3.connect(self.path) as c:
            n=c.execute("UPDATE review SET state='reviewed' WHERE id=? AND matter=? AND state='pending'",(rid,matter)).rowcount
            if not n: raise PermissionError("Review not found for selected matter")
    def publish_aggregate(self, matter):
        """Explicit opt-in only, not auto-sync. No matter names, source refs or texts leave device."""
        url=os.environ.get("VAIDH_METRICS_POSTGRES_URL")
        if not url: return {"status":"not configured"}
        if os.environ.get("VAIDH_ENABLE_REMOTE_METRICS")!="1": return {"status":"disabled"}
        import psycopg
        counts={}
        for row in self.list(matter):
            key=(row["route"],row["state"]);counts[key]=counts.get(key,0)+1
        # The database receives only aggregate synthetic demo results, never private evidence.
        with psycopg.connect(url,connect_timeout=5) as c:
            c.execute("CREATE TABLE IF NOT EXISTS vaidh_demo_metrics (id bigserial PRIMARY KEY, recorded_at timestamptz DEFAULT now(), route text NOT NULL, state text NOT NULL, count integer NOT NULL)")
            for (route,state),count in counts.items(): c.execute("INSERT INTO vaidh_demo_metrics(route,state,count) VALUES (%s,%s,%s)",(route,state,count))
        return {"status":"aggregate written","rows":len(counts)}
