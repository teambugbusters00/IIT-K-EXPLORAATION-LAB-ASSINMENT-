from __future__ import annotations
import os, json, hashlib
from pathlib import Path
import streamlit as st
import fitz
from src.documents import Documents, SourceError, entities
from src.search import SearchEngine
from src.meetings import MeetingClassifier
from src.reranker import Reranker
from src.review import ReviewQueue,review_route

st.set_page_config(page_title="VAIDH | Evidence workspace",page_icon="⚖️",layout="wide")
st.markdown("""<style>.block-container{padding-top:1.7rem;max-width:1280px}
div[data-testid=stMetric]{background:#eef4fa;border:1px solid #d8e1ea;border-radius:9px;padding:12px;color:#183149}
.stCaption{line-height:1.4}.stButton button{border-radius:7px}.stAlert{border-radius:8px}</style>""",unsafe_allow_html=True)
ROOT=Path(os.environ.get("VAIDH_DATA_ROOT","Applied_AI_Student_Pack")).expanduser()
ART=Path(os.environ.get("VAIDH_ARTIFACTS_ROOT",".vaidh-local"))
if not (ROOT/"data/required_inputs.json").is_file():
    st.title("VAIDH — local evidence workspace")
    st.error("Student pack not available. Set VAIDH_DATA_ROOT to the extracted assignment folder and restart. No data is transmitted.")
    st.stop()
ROOT=ROOT.resolve(); ART=ART.resolve()
@st.cache_resource(show_spinner="Indexing shared legal corpus…")
def public_search(path,model):
    return SearchEngine(path,dense_model=model or None)
def docs():
    # No cross-session private document cache. Scope checked before each access.
    key="documents_"+str(ROOT)
    if key not in st.session_state:st.session_state[key]=Documents(ROOT)
    return st.session_state[key]
def artifact(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return None
def artifact_first(*paths):
    for p in paths:
        data=artifact(p)
        if data is not None:return data
    return None
def readable_error(e):
    return str(e) if isinstance(e,(SourceError,PermissionError,ValueError)) else "Operation unavailable. Check local dependencies and preparation logs."
def show_doc(d,ident,matter):
    item=d.get(ident,matter)
    a,b=st.columns([1,1.3])
    with a:
        st.image(d.page_image(ident,matter),caption=f"Original physical page {item['page']}")
    with b:
        st.caption(f"{item['doc_id']} · {item.get('method',item.get('extraction_method',''))}")
        if item.get("newer_version"):st.warning("Newer version exists; this citation remains pinned to the original.")
        st.text_area("Extracted source text",item.get("text",""),height=250,key=f"extract_{matter}_{ident}",disabled=True)
        st.dataframe(item.get("entities",[]),hide_index=True,use_container_width=True)
    return item
def show_hit(r,d,matter,key):
    did=r.get("doc_id",r.get("document_id")); score=r.get("reranker_score",r.get("score",0))
    with st.expander(f"{r.get('title',did)}  |  score {score:.4f}"):
        st.caption(f"{did} · offsets {r.get('start')}–{r.get('end')} · shared public library")
        st.write(r.get("text",""))
        meta=r.get("metadata",{})
        if meta.get("original_pdf") and r.get("pages"):
            p=r["pages"][0]
            try:st.image(d.reference_page(meta["original_pdf"],p,matter),caption=f"Original PDF page {p}")
            except (PermissionError,SourceError,TypeError):st.info("Original PDF page not available here; exact supplied extract is above.")
        source=public_search(str(ROOT),os.environ.get("VAIDH_DENSE_MODEL","")).get_source(did)
        st.text_area("Complete supplied text (citation offsets refer to this source)",source["text"],height=230,disabled=True,key=key+"_source")
def queue():
    return ReviewQueue(ART/"review.sqlite")

st.sidebar.markdown("# ⚖️ VAIDH\nLocal legal evidence workspace")
matter=st.sidebar.radio("Active client matter",["matter-a","matter-b"],format_func=lambda x:"Client A" if x=="matter-a" else "Client B")
st.sidebar.caption("Only the selected client's evidence is accessible. Shared legal corpus is public.")
page=st.sidebar.radio("Workspace",["Overview","Document Desk","Legal Research","Graph Evidence","Evidence Review","Meeting Minutes","Human Review","Label Review","Evaluation","Diagnostics"])
st.title(page)
st.caption("Assessment prototype • supplied legal text and synthetic client records • not legal advice")
d=docs()

if page=="Overview":
    c=st.columns(4)
    for col,label,val in zip(c,["Shared records","Corpus words","Meeting transcripts","Claim checks"],[244,"1,000,000",100,9]):col.metric(label,val)
    st.markdown("### Evidence-first workflow")
    st.write("Ingest documents → source-grounded retrieval → ranked evidence → statement checks → human review → reproducible evaluation.")
    st.info("A source-supported party assertion is not proof that payment occurred. Unknown dates, conflicting evidence and stale versions route to human review.")
    st.markdown("**Review walkthrough:** Document Desk → Legal Research → Evidence Review → Meeting Minutes → switch to Client B → Diagnostics.")
    st.caption("The demo is local-only by default. Dataset, model checkpoints and private reports are not embedded in the public repository.")
elif page=="Document Desk":
    rows=d.list(matter); opts={x["doc_id"]:f"{x.get('title') or Path(x['path']).name} · {x['version_id']} · p{x['page']}" for x in rows}
    ident=st.selectbox("Select authorized source",list(opts),format_func=opts.get,key="doc_"+matter)
    try:show_doc(d,ident,matter)
    except (SourceError,PermissionError,ValueError) as e:st.error(readable_error(e))
    with st.expander("Duplicate upload demonstration"):
        st.json(d.duplicate_check())
        u=st.file_uploader("Check another PDF against permitted supplied sources (not uploaded to any server)",type=["pdf"],key="upload_"+matter)
        if u:
            data=u.getvalue();h=hashlib.sha256(data).hexdigest();matching=[x for x in rows if x.get("sha256")==h]
            st.write({"sha256":h,"status":"known identical permitted document" if matching else "new/unknown document; not indexed","matches":[x["doc_id"] for x in matching]})
            if not matching:
                st.info("Unknown PDFs can be inspected locally, but are not assigned to an existing matter or added to the verified corpus.")
                try:
                    with fitz.open(stream=data,filetype="pdf") as pdf:
                        p=pdf[0];txt=p.get_text();st.image(p.get_pixmap(dpi=90).tobytes("png"))
                        if txt.strip():st.text_area("Local first-page text",txt,disabled=True);st.dataframe(entities(txt),hide_index=True)
                        else:st.warning("No native text; OCR of unknown uploads is not enabled in this assessment path.")
                except Exception:st.error("Unreadable PDF. No information was recorded.")
elif page in {"Legal Research","Graph Evidence"}:
    graph=page=="Graph Evidence"
    engine=public_search(str(ROOT),os.environ.get("VAIDH_DENSE_MODEL",""))
    st.caption(str(engine.coverage))
    if graph:st.caption("Fixed small graph; exact passage-backed relationships. No graph traversal can change client or metadata scope.")
    mode=st.radio("Query mode",["Typed question","Client A petition-derived question"] if matter=="matter-a" else ["Typed question"],horizontal=True,key=page+"_mode_"+matter)
    if mode.startswith("Client A"):
        query=engine.petition_query();st.text_area("Derived from actual petition",query,disabled=True)
    else:query=st.text_input("Question",key=page+"_query_"+matter,placeholder="Does a no-dues certificate always bar a further claim?")
    fc,fd,ft=st.columns(3)
    court=fc.selectbox("Court filter",["Any","Supreme Court of India"])
    date=fd.text_input("Decision date through (YYYY-MM-DD)",placeholder="2005-12-31")
    dtype=ft.selectbox("Document type",["Any","judgment","statutory_extract"])
    filters={"court":None if court=="Any" else court,"decision_date_to":date.strip() or None,"document_type":None if dtype=="Any" else dtype}
    method=st.radio("Retrieval method",["sparse","dense","hybrid","hybrid + reranker"],horizontal=True)
    if st.button("Search now",type="primary"):
        if not query.strip():st.warning("Enter a research question.")
        else:
            try:
                model_method="hybrid" if method=="hybrid + reranker" else method
                if graph:
                    baseline=engine.search(query,method=model_method,filters=filters,k=20)
                    gres=engine.graph_search(query,method=model_method,filters=filters,k=20)
                    hits=gres["results"]
                    st.subheader("Graph off");st.write(engine.answer(query,baseline)["answer"])
                    st.subheader("Graph on");st.json(gres.get("examined_paths",[]),expanded=False)
                else:hits=engine.search(query,method=model_method,filters=filters,k=20)
                if method=="hybrid + reranker":
                    rankdir=ART/"rank";ev=artifact(rankdir/"evaluation.json")
                    if ev:
                        model=Reranker.load(rankdir/(ev["preferred"]+".joblib"));hits=model.rank(query,hits)
                        if ev.get("provisional"):st.warning("Provisional reranker: proposed annotations are not yet student-verified.")
                        if ev.get("retrieval_backend") and str(engine.coverage.get("dense_model")) not in str(ev["retrieval_backend"]):
                            st.caption("Reranking live candidates; benchmark backend is identified separately in Evaluation.")
                    else:st.warning("Saved reranker not found; limited result uses hybrid order.")
                answer=engine.answer(query,hits)
                st.subheader("Source-grounded answer");st.write(answer.get("answer"))
                st.caption("Extractive evidence; scores are ranking signals, not calibrated legal confidence.")
                for c in answer.get("citations",[]):st.json(c,expanded=False)
                if answer.get("abstained"):st.warning("Human review: insufficient evidence.")
                for i,r in enumerate(hits[:8]):show_hit(r,d,matter,f"{page}_{matter}_{i}_{r.get('passage_id')}")
            except Exception as e:st.error(readable_error(e))
elif page=="Evidence Review":
    version=st.radio("Select active reply version",["v1","v2"],horizontal=True,key="version_"+matter) if matter=="matter-a" else "v1"
    try:
        c=d.compare(matter,version); st.subheader("Payment assertions");st.caption("Statements attributed to parties; missing date is not inferred.")
        def field_val(x):return x.get("value") if isinstance(x,dict) else x
        fs=c.get("fields",[])
        st.dataframe([{"Field":x.get("field"),"Petition / account":str(field_val(x.get("petition"))),"Reply":str(field_val(x.get("response"))),"Comparison":str(x.get("comparison"))} for x in fs],hide_index=True,use_container_width=True)
        for x in fs:
            with st.expander(str(x.get("field"))+" — source evidence"):st.json(x,expanded=False)
        conflict=any("conflicting" in str(x.get("comparison","")).lower() for x in fs)
        missing=any(field_val(x.get("petition")) is None or field_val(x.get("response")) is None for x in fs)
        if matter=="matter-a":st.caption("Original and corrected replies remain individually openable in Document Desk.")
        st.subheader("Claim checker")
        opts={x["doc_id"]:f"{Path(x['path']).name} | {x['version_id']}" for x in d.list(matter) if x.get("scope")==matter}
        source=st.selectbox("Evidence document",list(opts),format_func=opts.get,key="claim_source_"+matter)
        claim=st.text_area("Claim to check",key="claim_"+matter,placeholder="Enter a claim about what the document states.")
        if st.button("Check cited claim"):
            result=d.check_claim(claim,matter,source);st.json(result,expanded=False)
            st.session_state["last_route_"+matter]=review_route(result.get("status",result.get("decision","needs review")),evidence_count=int(bool(result.get("evidence") or result.get("status") in {"supported","supported_as_party_assertion"})),conflict=conflict,missing=missing,outdated=(matter=="matter-a" and source.endswith("@v1") and version=="v2"))
            st.json(st.session_state["last_route_"+matter])
        if "last_route_"+matter in st.session_state and st.button("Record review routing"):
            rid=queue().add(matter,st.session_state["last_route_"+matter],source);st.success(f"Recorded review event {rid[:10]}")
        if st.button("Test same invoice in selected client"):
            st.json(d.ask_invoice(matter,"INV-2026-017",version),expanded=False)
    except (SourceError,PermissionError,ValueError) as e:st.error(readable_error(e))
elif page=="Meeting Minutes":
    if matter!="matter-a":
        st.warning("Client A's private transcript, predictions and minutes are inaccessible to Client B.")
    else:
        modelpath=ART/"meetings-pretrained" if (ART/"meetings-pretrained/meeting_model.joblib").exists() else ART/"meetings"
        if st.button("Load trained role model and classify Client A transcript",type="primary"):
            try:
                result=MeetingClassifier(ROOT,artifacts_dir=modelpath).predict_client(matter)
                st.subheader("Predicted semantic roles");st.dataframe(result["predictions"],hide_index=True)
                for section,items in result["minutes"].items():
                    with st.expander(section.replace("_"," ").title()):st.json(items,expanded=False)
                with st.expander("Original cited transcript"):st.text_area("Transcript",result["source_text"],height=420,disabled=True)
                st.caption(result.get("notice","Check source before relying on minutes."))
            except Exception as e:st.error(readable_error(e))
elif page=="Human Review":
    q=queue()
    st.caption("Review queue contains only this matter's opaque source references and reasons. Human review is a workflow decision, not a legal conclusion.")
    rows=q.list(matter);st.dataframe(rows,hide_index=True)
    pending=[r["id"] for r in rows if r["state"]=="pending"]
    if pending:
        rid=st.selectbox("Review event to acknowledge",pending,key="review_"+matter)
        if st.button("Mark reviewed"):q.acknowledge(matter,rid);st.rerun()
    st.subheader("Policy examples")
    st.json(review_route("supported",evidence_count=1))
    st.json(review_route("unsupported",evidence_count=1,conflict=True))
    st.json(review_route("needs review",evidence_count=0,missing=True))
    st.caption("Optional PostgreSQL aggregate metrics adapter is disabled; no private source content is synchronized.")
elif page=="Label Review":
    st.warning("Candidate relevance annotations are AI-proposed. The student must check question, source and label before marking each row reviewed.")
    proposal=ART/"rank/proposed_pairs.jsonl"
    reviewed=ART/"rank/reviewed_pairs.jsonl"
    if not proposal.exists():st.info("Run the candidate-pair generation script first.")
    else:
        rows=[json.loads(line) for line in (reviewed if reviewed.exists() else proposal).read_text().splitlines() if line.strip()]
        st.metric("Student-verified rows",f"{sum(bool(r.get('student_reviewed')) for r in rows)} / {len(rows)}")
        n=st.number_input("Candidate row (1-based)",1,len(rows),1,step=1)
        row=rows[n-1]; st.write(row["question"]);st.caption(f"{row['document_id']} · {row['offset_start']}:{row['offset_end']} · {row['partition']}")
        st.write(row["exact_passage"])
        try:
            src=public_search(str(ROOT),os.environ.get("VAIDH_DENSE_MODEL","")).get_source(row["document_id"])
            a=max(0,row["offset_start"]-500);b=min(len(src["text"]),row["offset_end"]+500)
            st.text_area("Surrounding source context",src["text"][a:b],height=200,disabled=True,key=f"ctx{n}")
        except Exception:st.warning("Source context unavailable; do not certify the row.")
        label=st.radio("Relevance decision",[0,1],index=int(row["label"]),format_func=lambda v:"Relevant" if v else "Not relevant",key=f"label{n}")
        reason=st.text_area("Your reviewed reason",row["reason"],key=f"reason{n}")
        confirm=st.checkbox("I read the exact passage and context and verify this label",key=f"check{n}",value=bool(row.get("student_reviewed")))
        if st.button("Save this row only"):
            if not confirm or not reason.strip():st.warning("Review the source and record a reason first.")
            else:
                row.update(label=label,reason=reason,student_reviewed=True,review_status="student_verified")
                reviewed.write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in rows)+"\n")
                st.success("One row saved.")
        st.caption("After all rows are verified, run the final reranker command using reviewed_pairs.jsonl. Provisional benchmark remains labeled.")
elif page=="Evaluation":
    st.caption("Read-only actual saved runs. No training on public evaluation questions; reranker labels require human review.")
    sr=artifact(ART/"search/evaluation.json");rr=artifact(ART/"rank/evaluation.json");pre=artifact_first(ART/"search-pretrained/evaluation.json",ART/"search/evaluation_minilm.json");prerank=artifact_first(ART/"rank-pretrained/evaluation.json",ART/"rank-minilm/evaluation.json");dm=artifact_first(ART/"document_metrics.json",ART.parent/"document_metrics.json")
    mm=artifact_first(ART/"meetings-pretrained/meeting_metrics.json",ART/"meetings/meeting_metrics.json")
    if sr:
        st.subheader("Full corpus retrieval");st.json(sr["coverage"]);st.table(sr["methods"])
        st.subheader("Graph experiment");g=sr.get("graph",{});st.json({k:v for k,v in g.items() if k not in ("queries","paths")},expanded=False)
        st.subheader("Optimization");st.json(sr.get("optimization",{}),expanded=False)
    else:st.info("Run scripts/eval_search.py to generate evaluation.")
    if pre:
        st.subheader("Pretrained MiniLM retrieval — separate run");st.json(pre["coverage"]);st.table(pre["methods"]);st.json({"graph":pre["graph"]["averages"],"optimization":{k:v for k,v in pre["optimization"].items() if k!="latencies_ms"}},expanded=False)
    if prerank:
        st.subheader("Frozen rerankers on MiniLM candidate pools");st.warning("Provisional labels; original validation-selected checkpoint unchanged.")
        st.table(prerank["public_metrics"])
    if rr:
        st.subheader("Reranker");st.warning("Provisional model: student review pending." if rr.get("provisional") else "Student-reviewed pairs used.")
        st.json({"audit":rr.get("audit"),"preferred":rr.get("preferred"),"public_metrics":rr.get("public_metrics"),"retrieval_backend":rr.get("retrieval_backend")})
    if dm:
        st.subheader("OCR and citation checks");st.json({k:v for k,v in dm.items() if k in ("claim_accuracy","claim_count","claim_correct","false_acceptance_rate","supported_accepted","supported_expected","needs_review_count")})
        st.json([{k:v for k,v in x.items() if k not in ("text","reference","prediction","ground_truth","predicted_text","reference_text")} for x in dm.get("ocr",[])],expanded=False)
    if mm:
        st.subheader("Semantic role evaluation");st.json({k:v for k,v in mm.items() if k not in ("predictions","train","logs","train_logs","training_history")},expanded=False)
    else:st.info("Meeting metrics appear when a local model run exists.")
elif page=="Diagnostics":
    st.subheader("Controlled failure")
    if st.button("Simulate unreadable source"):
        st.json(d.simulate_failure());st.warning("No answer or false evidence is generated.")
    st.subheader("Isolation test")
    if st.button("Check current client's source access"):
        other="matter-b" if matter=="matter-a" else "matter-a"
        foreign=next(x["doc_id"] for x in d.list(other) if x.get("scope")==other)
        try:d.get(foreign,matter);st.error("Scope test failed.")
        except PermissionError:st.success("Foreign matter file rejected before content access.")
        if matter=="matter-b":
            try:MeetingClassifier(ROOT,artifacts_dir=ART/"meetings").predict_client(matter);st.error("Scope failed")
            except PermissionError:st.success("Client A meeting prediction blocked before model load.")
    st.caption("No cloud account, database, or paid API needed for local review.")
