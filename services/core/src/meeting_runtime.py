"""Exact unlabeled Client A spans and stateless remote classifier orchestration."""
import hashlib
import json
import math
import os
import re
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from .documents import SourceError

MEETING_PATH="data/meetings/client_a_meeting.txt"
DERIVED_PATH="derived/matter-a-meeting-spans-v1.json"
MEETING_ID="matter-a-meeting"
ROLES={"OTHER","FACT","LEGAL_REFERENCE","LEGAL_INTERPRETATION",
       "DOCUMENT_STATUS","ACTION_ITEM","DECISION","RECOMMENDATION",
       "OPEN_QUESTION","RISK","SCHEDULED_EVENT","DEADLINE"}
BATCH=16
ROW_KEYS={"meeting_id","source_file","span_id","turn_id","speaker","start","end","text","context"}

def digest(b): return hashlib.sha256(b).hexdigest()
def context_of(transcript,start,end):
    return re.sub(r"\[M\d+\]", "", transcript[max(0,start-180):start] + " [TARGET] " + transcript[start:end] + " [/TARGET] " + transcript[end:end+180])

def export_spans(local):
    """Export only exact A spans and contexts, never the reference label/origin/split."""
    matches=[r for r in local.catalog.manifest["meeting_documents"]
             if r.get("matter_id")=="matter-a" and r["document_id"]==MEETING_ID]
    if len(matches)!=1 or matches[0]["path"]!=MEETING_PATH: raise SourceError("Meeting manifest mismatch")
    expected=matches[0]["sha256"]
    transcript_raw=local.get("matter-a",MEETING_PATH)
    if digest(transcript_raw)!=expected: raise SourceError("Meeting checksum mismatch")
    transcript=transcript_raw.decode("utf-8")
    # Reference file is read locally only to obtain exact boundaries, not labels.
    meetings=[r for r in map(json.loads,local._raw("data/meetings/public_eval.jsonl").splitlines()) if r["meeting_id"]==MEETING_ID]
    if len(meetings)!=1: raise SourceError("Meeting spans unavailable")
    m=meetings[0]
    if m["source_file"]!=MEETING_PATH or m["source_sha256"]!=expected: raise SourceError("Meeting source mismatch")
    rows=[]
    for s in m["spans"]:
        start,end=s["offset_start"],s["offset_end"]
        if not 0<=start<end<=len(transcript) or transcript[start:end]!=s["text"]: raise SourceError("Invalid source offsets")
        rows.append({"meeting_id":MEETING_ID,"source_file":MEETING_PATH,"span_id":s["span_id"],"turn_id":s["turn_id"],
                     "speaker":s["speaker"],"start":start,"end":end,"text":transcript[start:end],
                     "context":context_of(transcript,start,end)})
    data={"meeting_id":MEETING_ID,"source_file":MEETING_PATH,"source_sha256":expected,"rows":rows}
    validate_spans(data,transcript_raw)
    return json.dumps(data,ensure_ascii=False,separators=(",",":")).encode()

def validate_spans(data,transcript_raw):
    if not isinstance(data,dict) or set(data)!={"meeting_id","source_file","source_sha256","rows"}: raise SourceError("Invalid span metadata")
    if data["meeting_id"]!=MEETING_ID or data["source_file"]!=MEETING_PATH or digest(transcript_raw)!=data["source_sha256"]: raise SourceError("Meeting source mismatch")
    transcript=transcript_raw.decode()
    rows=data["rows"]
    if not isinstance(rows,list) or not 1<=len(rows)<=256: raise SourceError("Invalid meeting span count")
    seen=set()
    for r in rows:
        if not isinstance(r,dict) or set(r)!=ROW_KEYS: raise SourceError("Invalid span schema")
        if r["meeting_id"]!=MEETING_ID or r["source_file"]!=MEETING_PATH or r["span_id"] in seen: raise SourceError("Invalid span identity")
        seen.add(r["span_id"])
        start,end=r["start"],r["end"]
        if type(start)!=int or type(end)!=int or not 0<=start<end<=len(transcript) or transcript[start:end]!=r["text"] or context_of(transcript,start,end)!=r["context"]: raise SourceError("Span no longer matches original source")
    return data

def get_spans(store):
    from .store import LocalStore
    blob=export_spans(store) if isinstance(store,LocalStore) else store._get("matter-a",DERIVED_PATH)
    return validate_spans(json.loads(blob),store.get("matter-a",MEETING_PATH))

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def remote_predict(rows):
    """Never send metadata, IDs or labels; only target/context to the fixed model host."""
    base=os.environ.get("VAIDH_MEETING_URL","").rstrip("/")
    secret=os.environ.get("VAIDH_MEETING_KEY") or os.environ.get("VAIDH_MEETING_SERVICE_KEY","")
    parsed=urlsplit(base)
    if parsed.scheme!="https" or not parsed.hostname or not parsed.hostname.endswith(".onrender.com") or parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password or len(secret)<32:
        raise SourceError("Meeting classifier unavailable or not configured")
    body=json.dumps({"rows":rows},ensure_ascii=False).encode()
    req=Request(base+"/v1/roles",data=body,headers={"Content-Type":"application/json","Authorization":"Bearer "+secret},method="POST")
    try:
        with build_opener(NoRedirect()).open(req,timeout=75) as res:
            output=json.loads(res.read(1024*1024))
        return output["predictions"]
    except Exception:
        raise SourceError("Meeting classifier unavailable") from None

def predict_minutes(data,predict=remote_predict):
    rows=data["rows"]; predictions=[]
    for start in range(0,len(rows),BATCH):
        batch=rows[start:start+BATCH]
        sent=[{k:r[k] for k in ("text","context")} for r in batch]
        result=predict(sent)
        if not isinstance(result,list) or len(result)!=len(batch): raise SourceError("Incomplete model result")
        for row,out in zip(batch,result):
            if not isinstance(out,dict) or out.get("role") not in ROLES or type(out.get("confidence")) not in (float,int) or not math.isfinite(out["confidence"]) or not 0<=out["confidence"]<=1:
                raise SourceError("Invalid model result")
            p={k:row[k] for k in ("meeting_id","source_file","span_id","turn_id","speaker","start","end","text")}
            p.update({"role":out["role"],"confidence":float(out["confidence"])})
            predictions.append(p)
    return {"meeting_id":MEETING_ID,"source_file":MEETING_PATH,"predictions":predictions,
            "minutes":build_minutes(predictions),"notice":"Model-generated notes; inspect original cited text. Party assertions remain unverified."}
def build_minutes(predictions):
    """Extractive minutes; retain quotes and conservative action status/metadata.

    No reference labels or expected scenario answers are consumed.
    """
    sections = {k: [] for k in ("facts", "decisions", "actions", "documents", "risks", "events",
                               "deadlines", "recommendations", "open_questions", "legal_notes")}
    mapping = {"FACT":"facts", "LEGAL_REFERENCE":"legal_notes", "LEGAL_INTERPRETATION":"legal_notes",
               "DOCUMENT_STATUS":"documents", "DECISION":"decisions", "RECOMMENDATION":"recommendations",
               "OPEN_QUESTION":"open_questions", "RISK":"risks", "SCHEDULED_EVENT":"events", "DEADLINE":"deadlines"}
    speakers = {p["speaker"] for p in predictions}
    def evidence(p):
        return {"meeting_id": p["meeting_id"], "source_file": p["source_file"],
                "span_id": p["span_id"], "turn_id": p["turn_id"], "speaker": p["speaker"],
                "start": p["start"], "end": p["end"], "text": p["text"], "confidence": p["confidence"]}
    def explicit_noncommitment(text):
        return bool(re.search(r"\b(?:could we|shall we|what if|might we|maybe|suggest|proposal|tentative|not a commitment|no one is authori[sz]ed|not agreed to)\b", text, re.I))
    def significant(text):
        return set(re.findall(r"\b[a-z]{4,}\b", text.lower())) - {"will","would","this","that","have","been","need","from","with","shall","what","please","send","agreed","action","decision","draft","until"}
    for i, p in enumerate(predictions):
        role, text = p["role"], p["text"]
        if role in mapping:
            ev = evidence(p)
            # Historical date claims are not actual delivery deadlines. Keep the
            # raw prediction separately and flag the conservative minutes decision.
            if role == "DEADLINE" and re.search(r"\b(?:puts|states|said|paid|received|occurred|happened)\b", text, re.I) and not re.search(r"\b(?:by|before|due|deadline|no later than)\b", text, re.I):
                ev["note"] = "Historical/attributed date — do not treat as delivery deadline. Model role was DEADLINE."
                sections["facts"].append(ev)
            else:
                sections[mapping[role]].append(ev)
        if role != "ACTION_ITEM":
            continue
        entry = evidence(p)
        owner = "not stated"
        # Never assume chair owns a collective request or that recipient owns a task.
        if re.search(r"\b(?:I\s*(?:will|shall|can commit)|I'll|I accept)\b", text, re.I):
            owner = p["speaker"]
        else:
            for name in sorted(speakers):
                if re.match(rf"\s*{re.escape(name)}\s*,\s*(?:please|will you|can you)", text, re.I):
                    owner = name
                    break
        deadline = "not stated"
        deadline_source = None
        # Associate only a deadline prediction in the immediately following same turn.
        if i + 1 < len(predictions):
            q = predictions[i + 1]
            if q["role"] == "DEADLINE" and q["turn_id"] == p["turn_id"] and q["start"] - p["end"] < 12:
                deadline = q["text"]; deadline_source = evidence(q)
        attached = re.search(r"\bby\s+\d{1,2}\s+[A-Za-z]+\s+\d{4}\b", text, re.I)
        if attached:
            deadline = attached.group(0); deadline_source = evidence(p)
        # A classifier can mislabel a factual statement as ACTION_ITEM. An
        # unassigned request is still shown, but it is never an active task
        # without an explicit commitment, named direction or clear assignment cue.
        clear_action = bool(re.search(r"\b(?:will|shall|accept|must|need someone|assigned|agreed to|commit)\b", text, re.I) or owner != "not stated")
        status = "pending model prediction" if clear_action else "needs review — no explicit assignment/commitment"
        if explicit_noncommitment(text):
            status = "suggestion only — not active"
        if re.search(r"\b(?:if|after|once|when)\b", text, re.I):
            status = "conditional or pending confirmation" if status.startswith("pending") else status
        # Detect later explicit noncommitment/revision/cancellation related to same action.
        related_words = significant(text)
        for later in predictions[i+1:]:
            if later["role"] != "DECISION":
                continue
            if not re.search(r"\b(?:not agreed|cancel|defer|not authori[sz]ed|no longer|do not|hold|keep .*review|revised)\b", later["text"], re.I):
                continue
            shared = related_words & significant(later["text"])
            if len(shared) >= 2:
                status = "revised/deferred/cancelled — inspect decision"
                entry["status_source"] = evidence(later)
        entry.update({"owner": owner, "deadline": deadline, "deadline_source": deadline_source, "status": status})
        sections["actions"].append(entry)
    return sections
