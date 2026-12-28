"""Task 3: provisional source-linked annotation, held-out model fitting, frozen ranking.

No student pack text is shipped by this module; exact passages are recovered from
supplied records at runtime. Review is deliberately a human gate. Public reference
passages are used only for duplicate exclusion, never features or positive labels.
"""
from pathlib import Path
from collections import defaultdict
import csv, hashlib, json, math, re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Questions sourced from individual TRAIN cases, not public-evaluation prompts.
# Tuple: doc id suffix, question, short locator, why relevant, issue of excerpt.
SPEC = [
("012e230ed552c956","In Gamdoor Singh, what prompted the employee to seek voluntary retirement?","Disciplinary action for unauthorised absence","Describes the disciplinary action and the employee's retirement request.","employee's voluntary retirement and disciplinary action"),
("02cb57b113ddae02","What statutory function did the High Court's interim order prevent the Deputy Commissioner at Agra from discharging?","restrained from discharging his function","Quotes the interim restraint on the sales tax appellate officer.","injunction against a sales tax appellate officer"),
("03d72be4fab2889e","Why did the earlier Velliappa majority see a problem in prosecuting a company under a provision requiring imprisonment?","Each of the punishing sections","Describes the mandatory imprisonment and fine and artificial-person difficulty.","corporate criminal punishment"),
("04aa1bcb8d622040","What relief did the former insurance-company employee seek from the Calcutta High Court in Amar Krishna Ghose?","filed a suit against the L.I.C.","Describes the employee's challenge to purported termination and status.","employment termination in a life insurance corporation"),
("053834f2b5372087","When did the majority say the house sale was completed for the purpose of preemption in Ram Saran Lall?","the sale was completed only on February","States both the completion date and effect of registration for preemption.","registration and preemption of a house sale"),
("0ec834ea4103d039","What were the widow landlord's living circumstances and reasons for wanting possession of her house?","old widow who is residing","Sets out her living arrangements and reason for seeking eviction.","landlord's accommodation and eviction"),
("1092492e858b2ace","Who appointed the chairman of the Mines Board of Health, and from which group was the chair chosen?","The Chairman of the Board is appointed","Identifies appointing authority and membership condition.","chairmanship of a statutory mining board"),
("121050e87c0964eb","Why was the provisionally promoted clerk in Shamsher Jang Bahadur reverted to clerk?","was provisionally promoted as an Assistant","States the temporary promotion and failure of the prescribed test.","promotion and reversion of a civil servant"),
("122e8bffe47141a6","On what membership threshold and duration was registration of the representative Bombay textile union based?","It is registered as a representative union","States the membership threshold and required calendar-month period.","representative union membership threshold"),
("12cb93e0f0bcbd28","What loan amount, loan documentation and guarantors did United Bank of India allege in the money-recovery action?","sum of Rs. 50,000/- was advanced","Describes the alleged loan, executed documents and guarantors.","bank loan recovery and guarantees"),
("12cdd066553770a3","Under Northern India Caterers as clarified in the Railway Catering decision, what distinguishes a taxable food sale from a service?","where food is supplied in an eating house","Explains the dominant object test for a taxable food sale.","sales tax on catering"),
("136cc12d6adecfe4","What claim regarding worker bonus was referred to the Industrial Tribunal for adjudication?","claim of the workmen for the grant of bonus","Specifies the relevant year and bonus dispute scope.","industrial bonus reference"),
("14016f7bd976de2b","What did the Supreme Court say about an appeal to CEGAT against a Central Excise order made under Section 35E?","Section 35B of the Act provides","States its distinction between appealable Section 35B orders and Section 35E.","appeal route under Central Excise"),
("1834b6bd92570f3f","What sequence of corporate transactions raised the question of an illegal mining lease transfer in Gotan Lime Stone?","Whether transformation of partnership into company","Describes conversion to a company followed by a transfer of shareholding.","mining lease transfer through a change in corporate control"),
("1960f26d3bf0e07d","What time period does Section 116-A provide for an appeal from the High Court in the election matter of A. Raja?","Every appeal under this Chapter shall be preferred","Quotes the appeal time limit and proviso.","appeal timing in an election petition"),
("1de9278f634d1c5c","What did the excise commissioner order after the distillery allegedly violated condition 5 of its licence?","In view of the failure of the appellant company","Describes the alleged breach and penalty instead of cancellation.","distillery licence cancellation and excise penalty"),
("1efc9b85b708eafe","What did the respondents seek by asking that their counterclaim be treated as a plaint in a cross-suit?","made a counter-claim in the written statement","Describes rendition of partnership accounts and the prayer to treat the claim as a plaint.","partnership accounting counterclaim"),
("297ba067389dcb58","Who is expressly liable for the laden-vehicle toll, and are passengers liable under the Nainital toll provision?","The toll imposed on the laden vehicles","States liability of the person in charge rather than passengers.","municipal toll liability"),
]
# Human-readable case-specific contrast plan. All options within same partition.
NEG = [
[7,3,5],[10,12,6],[9,12,13],[0,7,11],[5,13,9],[0,4,3],
[13,1,7],[0,3,6],[11,7,6],[2,13,4],[1,12,9],[8,3,7],[1,10,2],[6,4,2],
[15,16,17],[16,17,14],[15,14,17],[15,16,14],
]

def jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def write_jsonl(path,rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+"\n")

def read_pairs(path):
    path=Path(path)
    if path.suffix.lower()!=".csv":return jsonl(path)
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for k in ("label","offset_start","offset_end"):row[k]=int(row[k])
        # Explicit affirmative only: the student should write TRUE after reading source.
        row["student_reviewed"]=row.get("student_reviewed","").strip().lower()=="true"
    return rows

def export_review_csv(path,rows):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def tokens(text):
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)

def shingles(text,n=12):
    ts=tokens(text)
    return {tuple(ts[i:i+n]) for i in range(max(0,len(ts)-n+1))}

def corpus(root):
    root=Path(root)
    ds={d["document_id"]:d for d in jsonl(root/"data/clean_corpus/documents.jsonl")}
    splits={d["document_id"]:d for d in jsonl(root/"data/clean_corpus/splits.jsonl")}
    refs=jsonl(root/"data/evaluation/retrieval_reference_passages.jsonl")
    blocked_families={d["case_family_id"] for d in splits.values() if d["split"]!="train"}
    public_phrases=set()
    for q in refs:
        for p in q["relevant_passages"]:
            if p["document_id"] in splits: blocked_families.add(splits[p["document_id"]]["case_family_id"])
            public_phrases.update(shingles(p["exact_text"]))
    return ds,splits,blocked_families,public_phrases

def excerpt(d,anchor):
    text=d["text"]; pos=text.lower().find(anchor.lower())
    if pos<0:
        # tolerate wrapped whitespace only. No fuzzy source matching.
        expr=r"\s+".join(re.escape(w) for w in anchor.split())
        m=re.search(expr,text,re.I)
        if m: pos=m.start()
    if pos<0: raise ValueError(f"missing anchor in {d['document_id']}: {anchor}")
    # Keep a complete context slice, beginning at last sentence or paragraph
    # boundary close to the anchor, ending at next boundary after 550 chars.
    boundaries=[m.end() for m in re.finditer(r"(?:[.!?]\s+|\n\n)",text[max(0,pos-220):pos])]
    start=max(0,pos-220)+(boundaries[-1] if boundaries else 0)
    if not boundaries:
        start=text.rfind("\n\n",0,pos)
        start=(start+2) if start>=0 and pos-start<=500 else max(0,pos-100)
    goal=min(len(text),pos+610)
    ends=list(re.finditer(r"(?:[.!?](?=\s|$)|\n\n)",text[goal:min(len(text),goal+210)]))
    end=goal+(ends[0].end() if ends else 0)
    if end<=start: raise ValueError("invalid excerpt")
    return start,end,text[start:end]

def generate_pairs(root,out):
    """Generate proposed labels with provenance. Explicitly unreviewed by applicant."""
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ds,splits,blocked,public_shingles=corpus(root)
    snippets=[]
    for i,(sid,question,anchor,why,issue) in enumerate(SPEC):
        did="sc-"+sid
        d=ds[did]
        if splits[did]["split"]!="train" or d["case_family_id"] in blocked:
            raise ValueError(f"disallowed source family: {did}")
        start,end,text=excerpt(d,anchor)
        if shingles(text)&public_shingles:
            raise ValueError(f"reference-text duplicate detected: {did}")
        snippets.append((d,start,end,text))
    rows=[]
    for i,(_,q,_,why,issue) in enumerate(SPEC):
        qid=f"T{i+1:02d}"; split="validation" if i>=14 else "train"
        family=snippets[i][0]["case_family_id"]
        for j in [i]+NEG[i]:
            d,start,end,p=snippets[j]
            label=int(i==j)
            reason=why if label else f"Contrasting excerpt addresses {SPEC[j][4]}, not {issue}; possible hard negative sharing legal terminology. Check relevance against the question before approving."
            rows.append(dict(question_id=qid,question=q,question_family_id=family,
                document_id=d["document_id"],case_family_id=d["case_family_id"],title=d["title"],
                text_sha256=d["text_sha256"],offset_start=start,offset_end=end,
                exact_passage=p,label=label,reason=reason,
                partition=split,student_reviewed=False,
                review_status="AI_proposed_requires_student_check"))
    validate_pairs(rows,root,require_review=False)
    write_jsonl(out/"proposed_pairs.jsonl",rows)
    export_review_csv(out/"proposed_pairs_for_student_review.csv",rows)
    return rows

def validate_pairs(rows,root,require_review=True):
    ds,splits,blocked,public_shingles=corpus(root)
    partition_families=defaultdict(set); qs=defaultdict(list); keys=set()
    qpart={}; qtext={}; qfamilies={}
    train_families={x["case_family_id"] for x in splits.values() if x["split"]=="train"}
    public_queries=jsonl(Path(root)/"data/evaluation/retrieval_queries.jsonl")
    public_ids={x["query_id"] for x in public_queries}
    public_questions={tuple(tokens(x["question"])) for x in public_queries if isinstance(x.get("question"),str)}
    for r in rows:
        q=r["question_id"];did=r["document_id"];d=ds[did];part=r["partition"]
        if part not in {"train","validation"}: raise ValueError("invalid partition")
        if q in public_ids or tuple(tokens(r["question"])) in public_questions: raise ValueError("public query duplicated in training candidates")
        if r["case_family_id"]!=d["case_family_id"] or splits[did]["split"]!="train" or d["case_family_id"] in blocked: raise ValueError("source family leakage")
        if r["question_family_id"] in blocked or r["question_family_id"] not in train_families: raise ValueError("question family leakage")
        start,end=r["offset_start"],r["offset_end"]
        if not (0<=start<end<=len(d["text"])) or d["text"][start:end]!=r["exact_passage"] or r["text_sha256"]!=d["text_sha256"]: raise ValueError("invalid passage source/offset")
        if shingles(r["exact_passage"]) & public_shingles: raise ValueError("reference quotation duplication")
        key=(q,did,start,end)
        if key in keys: raise ValueError("duplicate pair")
        keys.add(key)
        if require_review and r.get("student_reviewed") is not True: raise ValueError("student must review every row first")
        if r["label"] not in (0,1): raise ValueError("binary labels required")
        if not str(r.get("reason","")).strip(): raise ValueError("label rationale missing")
        qs[q].append(r)
        if qpart.setdefault(q,part)!=part or qtext.setdefault(q,r["question"])!=r["question"] or qfamilies.setdefault(q,r["question_family_id"])!=r["question_family_id"]: raise ValueError("question identity inconsistent")
        partition_families[part].update([r["case_family_id"],r["question_family_id"]])
    if partition_families["train"]&partition_families["validation"]: raise ValueError("train-validation case overlap")
    if len(rows)<60 or len(qs)<10 or len(set(qfamilies.values()))<5: raise ValueError("not enough proposed samples")
    if len({tuple(tokens(t)) for t in qtext.values()})!=len(qs): raise ValueError("question IDs do not represent distinct question texts")
    valqs=[q for q in qs if qpart[q]=="validation"]
    if len(valqs)<3 or len({qfamilies[q] for q in valqs})<2: raise ValueError("not enough held-out validation questions/families")
    for q,items in qs.items():
        if {r["label"] for r in items}!={0,1}: raise ValueError(f"question {q} lacks both classes")
        if not any(r["label"]==1 and r["case_family_id"]==qfamilies[q] for r in items): raise ValueError(f"question {q} missing relevant originating-case evidence")
    return {"pairs":len(rows),"questions":len(qs),"train_questions":sum(p=="train" for p in qpart.values()),"val_questions":len(valqs),
        "train_families":sorted(partition_families["train"]),"validation_families":sorted(partition_families["validation"]),
        "student_reviewed_rows":sum(r.get("student_reviewed") is True for r in rows),"reference_duplicate_filter":"Reject any shared normalized 12-token contiguous shingle; exclude all supplied non-train and public-reference source case families."}

class Reranker:
    """Logistic passage scoring trained on pair features, not document identities."""
    def __init__(self,character_feature=False,C=1.0):
        self.character_feature=character_feature;self.C=C
        self.word_vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=30000,sublinear_tf=True,dtype=np.float64)
        self.char_vectorizer=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),max_features=30000,sublinear_tf=True,dtype=np.float64) if character_feature else None
        self.classifier=LogisticRegression(C=C,class_weight="balanced",max_iter=500,random_state=13)
    def fit(self,rows):
        q=[r["question"] for r in rows]; p=[r["exact_passage"] for r in rows]
        self.word_vectorizer.fit(q+p)
        if self.char_vectorizer:self.char_vectorizer.fit(q+p)
        self.classifier.fit(self.features(q,p),[r["label"] for r in rows])
        return self
    def features(self,q,p):
        # vectorizers fitted on training pair text only. No title, case ID, or labels.
        wa=self.word_vectorizer.transform(q);wb=self.word_vectorizer.transform(p)
        wc=np.asarray(wa.multiply(wb).sum(axis=1)).reshape(-1)
        arr=[]
        for question,passage,word_cos in zip(q,p,wc):
            qt=tokens(question);pt=tokens(passage);qs=set(qt);ps=set(pt)
            ov=len(qs&ps); bigq=set(zip(qt,qt[1:]));bigp=set(zip(pt,pt[1:]))
            arr.append([word_cos,ov/max(1,len(qs)),ov/max(1,len(qs|ps)),len(bigq&bigp)/max(1,len(bigq)),
                        math.log1p(len(pt))/10,ov/max(1,math.sqrt(len(qs)*len(ps)))])
        if self.char_vectorizer:
            a=self.char_vectorizer.transform(q);b=self.char_vectorizer.transform(p)
            cc=np.asarray(a.multiply(b).sum(axis=1)).reshape(-1)
            return np.column_stack([np.asarray(arr),cc])
        return np.asarray(arr)
    def score(self,question,passages):
        if not passages:return np.empty(0)
        return self.classifier.predict_proba(self.features([question]*len(passages),passages))[:,1]
    def rank(self,question,candidates):
        scored=[]
        for x,s in zip(candidates,self.score(question,[r.get("text",r.get("exact_passage","")) for r in candidates])):
            scored.append({**x,"hybrid_score":x.get("score"),"reranker_score":float(s),"score":float(s)})
        return sorted(scored,key=lambda row:-row["reranker_score"])
    def save(self,path):joblib.dump(self,path)
    @staticmethod
    def load(path):
        # Trusted local artifact generated by this script only; not downloaded files.
        return joblib.load(path)

def val_mrr(model,rows):
    groups=defaultdict(list)
    for r in rows:groups[r["question_id"]].append(r)
    result={}
    for q,group in groups.items():
        # Tie-breaking is independent of relevance label. Proposed pairs put the positive first.
        shuffled=sorted(group,key=lambda r:hashlib.sha256(f"{q}|{r['document_id']}|{r['offset_start']}".encode()).hexdigest())
        candidate=[{**r,"text":r["exact_passage"]} for r in shuffled]
        ordered=model.rank(group[0]["question"],candidate)
        hit=next((i for i,r in enumerate(ordered[:5],start=1) if r["label"]==1),None)
        result[q]=0 if hit is None else 1/hit
    return float(np.mean(list(result.values()))),result

def train_and_evaluate(root,out,allow_proposed=False,pairs_path=None,engine=None,dense_model=None):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=read_pairs(pairs_path) if pairs_path else generate_pairs(root,out)
    audit=validate_pairs(rows,root,require_review=not allow_proposed)
    train=[r for r in rows if r["partition"]=="train"]
    val=[r for r in rows if r["partition"]=="validation"]
    log=[]
    for cf in (False,True):
        for C in (.1,1,10):
            model=Reranker(cf,C).fit(train)
            mrr,details=val_mrr(model,val)
            log.append({"configuration":"word_char" if cf else "word_only","C":C,"validation_mrr_at_5":mrr,"per_question":details})
    names=("word_only","word_char")
    choices={name:max((r for r in log if r["configuration"]==name),key=lambda r:(r["validation_mrr_at_5"],-r["C"])) for name in names}
    preferred=max(names,key=lambda n:(choices[n]["validation_mrr_at_5"],n=="word_only"))
    models={}; model_hashes={}
    for name in names:
        model=Reranker(name=="word_char",choices[name]["C"]).fit(train)
        path=out/f"{name}.joblib"
        model.save(path)
        model_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        models[name]=model
    picked={"audit":audit,"validation_trials":log,"selected_hyperparameters":choices,"preferred":preferred,
            "provisional":any(r.get("student_reviewed") is not True for r in rows),
            "objective":"class-balanced logistic cross-entropy; score is positive probability",
            "ablation":"add one character ngram TF-IDF cosine feature; all other features/data/objective fixed",
            "method_reference":"https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression",
            "candidate_pool":"Hybrid top 20, fixed graph-off and identical filters per query",
            "pairs_used_sha256":hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
            "frozen_checkpoint_sha256":model_hashes,
            "metric_matching":"Document ID, deduplicate before top five; known-positive anchors not exhaustive."}
    (out/"training_log.json").write_text(json.dumps(picked,indent=2))
    return evaluate_frozen(root,out,out,engine=engine,dense_model=dense_model)

def evaluate_frozen(root,model_dir,out,engine=None,dense_model=None):
    """Evaluate previously frozen checkpoints against an alternate fixed Hybrid pool.
    Validation selection is read, never changed from public scores.
    Model files must be trustworthy local training outputs.
    """
    root=Path(root); model_dir=Path(model_dir);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    picked=json.loads((model_dir/"training_log.json").read_text())
    model_hashes=picked["frozen_checkpoint_sha256"]
    names=("word_only","word_char")
    models={}
    for name in names:
        path=model_dir/f"{name}.joblib"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=model_hashes[name]:raise ValueError("Checkpoint hash differs from frozen training log")
        models[name]=Reranker.load(path)
    # Import only after freezing both model configurations.
    if engine is None:
        from src.search import SearchEngine
        engine=SearchEngine(root,dense_model=dense_model)
    results=[]
    for qr in engine.queries:
        q=engine.query_text(qr)
        candidates=engine.search(q,method="hybrid",filters=qr,k=20)
        if len(candidates)>20:raise ValueError("search returned too many candidates")
        query_result={"query_id":qr["query_id"],"question":q,"candidate_count":len(candidates),
                      "candidate_ids":[[r.get("doc_id",r.get("document_id")),r.get("start"),r.get("end")] for r in candidates],
                      "methods":{}}
        for name,items in [("hybrid",candidates)]+[(n,models[n].rank(q,candidates)) for n in names]:
            order=[{"document_id":r.get("doc_id",r.get("document_id")),"score":r.get("score"),"start":r.get("start"),"end":r.get("end")} for r in items]
            if sorted((x["document_id"],x["start"],x["end"]) for x in order)!=sorted(tuple(x) for x in query_result["candidate_ids"]): raise ValueError("candidate pool changed")
            query_result["methods"][name]={**engine.metric(items,qr["query_id"]),"order":order}
        results.append(query_result)
    metrics={}
    for name in ("hybrid",)+names:
        metrics[name]={k:float(np.mean([r["methods"][name][k] for r in results])) for k in ("recall_at_5","mrr_at_5")}
    if any(hashlib.sha256((model_dir/f"{name}.joblib").read_bytes()).hexdigest()!=model_hashes[name] for name in names): raise ValueError("checkpoint changed during public evaluation")
    report={**picked,"retrieval_backend":getattr(engine,"dense_label","unknown"),"public_queries":len(results),"public_metrics":metrics,"queries":results}
    (out/"evaluation.json").write_text(json.dumps(report,indent=2))
    return report
