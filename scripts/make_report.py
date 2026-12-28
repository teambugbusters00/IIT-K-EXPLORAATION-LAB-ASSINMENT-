"""Create safe, aggregate-only 2-page report. No source text or private identifiers are exported."""
from pathlib import Path
import argparse,json
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor,white
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit

p=argparse.ArgumentParser()
p.add_argument("--artifacts-root",required=True)
p.add_argument("--output",default="report.pdf")
p.add_argument("--doc-metrics")
a=p.parse_args();root=Path(a.artifacts_root)
def read(path):return json.loads(Path(path).read_text())
docs=read(a.doc_metrics or root/"document_metrics.json")
search=read(root/"search/evaluation.json")
rr=read(root/"rank/evaluation.json")
mm=read(root/"meetings-pretrained/meeting_metrics.json")
pre=read(root/"search/evaluation_minilm.json") if (root/"search/evaluation_minilm.json").exists() else None
pre_rr=read(root/"rank-minilm/evaluation.json") if (root/"rank-minilm/evaluation.json").exists() else None
opt=search["optimization"];graph=search["graph"]["averages"]
safe={"coverage":search["coverage"],"retrieval":search["methods"],"graph_aggregate":graph,
      "reranker":{"provisional":rr["provisional"],"preferred":rr["preferred"],"audit":rr["audit"],"metrics":rr["public_metrics"]},
      "ocr":[{k:v for k,v in r.items() if k in {"language","method","cer","errors","reference_characters","limited"}} for r in docs["ocr"]],
      "claims":{k:docs[k] for k in ("claim_accuracy","claim_count","claim_correct","false_acceptance_rate","false_acceptance_count","unsupported_count","supported_expected","supported_accepted","needs_review_count")},
      "scenarios":docs.get("scenario_checks"),"meeting":{"encoder":mm["encoder"],"initial_macro_f1":mm["initial"]["macro_f1"],"trained_macro_f1":mm["trained"]["macro_f1"],"per_class":mm["trained"]["per_class"],"splits":mm["splits"],"seconds":mm["seconds"],"selected_epoch":mm["selected_epoch"],"selected_dev_macro_f1":mm["selected_dev_macro_f1"]},
      "optimization":{k:v for k,v in opt.items() if k!="latencies_ms"}}
if pre: safe["pretrained_retrieval"]={"coverage":pre["coverage"],"methods":pre["methods"],"graph_aggregate":pre["graph"]["averages"],"optimization":{k:v for k,v in pre["optimization"].items() if k!="latencies_ms"},"elapsed_s":pre["elapsed_s"]}
if pre_rr: safe["frozen_reranker_minilm"]={"metrics":pre_rr["public_metrics"],"preferred":pre_rr["preferred"],"provisional":pre_rr["provisional"],"frozen_checkpoint_sha256":pre_rr["frozen_checkpoint_sha256"]}
dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
dest.with_name("results.json").write_text(json.dumps(safe,indent=2,ensure_ascii=False))
c=canvas.Canvas(str(dest),pagesize=A4);W,H=A4
def header(n):
    c.setFillColor(HexColor("#18354a"));c.rect(0,H-83,W,83,fill=1,stroke=0)
    c.setFillColor(white);c.setFont("Helvetica-Bold",23);c.drawString(40,H-37,"VAIDH")
    c.setFont("Helvetica",10);c.drawString(40,H-57,"Source-grounded legal research | Applied AI Developer assessment")
    c.setFillColor(HexColor("#4e6271"));c.setFont("Helvetica",9);c.drawString(40,24,"Independent prototype • aggregate evaluation only • no legal advice");c.drawRightString(W-40,24,f"{n}/2")
    return H-108
def title(y,t):
    c.setFillColor(HexColor("#18354a"));c.setFont("Helvetica-Bold",13);c.drawString(40,y,t);return y-20
def para(y,t):
    c.setFont("Helvetica",10);c.setFillColor(HexColor("#303e46"))
    for line in simpleSplit(t,"Helvetica",10,W-80):
        c.drawString(40,y,line);y-=13
    return y-10
def table(y,rows, widths):
    x0=40;h=19
    for i,row in enumerate(rows):
        c.setFillColor(HexColor("#18354a") if i==0 else HexColor("#eef3f6" if i%2 else "#f9fbfc"));c.rect(x0,y-h,sum(widths),h,fill=1,stroke=0)
        c.setFillColor(white if i==0 else HexColor("#233b4b"));c.setFont("Helvetica-Bold" if i==0 else "Helvetica",9)
        x=x0
        for w,v in zip(widths,row):c.drawString(x+6,y-h+5,str(v));x+=w
        y-=h
    return y-13
y=header(1);y=title(y,"1. System and data")
y=para(y,"Local Streamlit workspace; native/OCR PDF ingestion, versioned citations, scoped client evidence, BM25/LSA/Hybrid retrieval, small supported graph, reranker, meeting adapter and human-review routing. Verified every supplied manifest file locally. No paid APIs or cloud storage; the repo contains no raw corpus or client files.")
y=title(y,"2. Evidence checks")
y=table(y,[["Check","Result"],["OCR English","0 / 318 errors (CER 0.00%)"],["OCR Hindi","4 / 307 errors (CER 1.30%)"],["Claim checks","9 / 9 correct; 0 / 6 false acceptances"],["Supported assertions","3 / 3 accepted as assertions, not facts"],["Version and scope","Old citation retained; revision and B isolation verified"]],[210,305])
y=para(y,"Hindi OCR misread the invoice identifier; numeric values and negation were preserved in the controlled exercise. Rule-based claim checks are dataset-specific, not comprehensive natural-language entailment or actual payment verification.")
y=title(y,"3. Full-corpus retrieval and graph")
y=para(y,f"244 records, 1,000,000 words, {search['coverage']['passages']:,} passages. Sparse BM25; dense TF-IDF/SVD 96D (LSA), not a pretrained transformer. Reciprocal-rank fusion. Document-ID matching deduplicated before top 5; filters remain fixed.")
rows=[["Method","Recall@5","MRR@5"]]+[[k,f"{v['recall_at_5']:.3f}",f"{v['mrr_at_5']:.3f}"] for k,v in search["methods"].items()]
y=table(y,rows,[230,140,145]);y=para(y,"Graph Q01/Q03/Q09: fixed 12 records; LSA graph off/on both recall 1.000/MRR .833. MiniLM graph off/on both 1.000/.583. No metric uplift, exact evidence links and filters retained.")
if pre:y=para(y,"Independent pretrained MiniLM run: dense Recall@5/MRR@5 1.000/.867, Hybrid 1.000/.808; 384D quantized ONNX, 256-token cap. Full index took ~624s CPU; cached reuse is faster.")
y=title(y,"4. Provisional trained reranker")
y=para(y,"72 AI-proposed source-linked pairs, 18 questions and 18 train case families. 56 fit / 16 held-out pairs; zero student-reviewed. Both configurations tuned by held-out MRR; validation tie chose word_only before public scoring. Final checked-label training is outstanding.")
rows=[["Fixed Hybrid candidate pool","Recall@5","MRR@5"]]+[[k,f"{v['recall_at_5']:.3f}",f"{v['mrr_at_5']:.3f}"] for k,v in rr["public_metrics"].items()]
y=table(y,rows,[230,140,145]);y=para(y,"Frozen identical models on MiniLM Hybrid: both rerankers 1.000 Recall/.933 MRR (Hybrid 1.000/.808). No reselection using public scores. LSA Q01 regressed and Q10 missed a source; results remain provisional.")
assert y>38,y
c.showPage()
y=header(2);y=title(y,"5. Contextual semantic role classifier")
y=para(y,f"Frozen pretrained MiniLM ONNX encoder + trained 48-unit nonlinear residual adapter and 12-role head. Context includes preceding/following transcript spans without gold labels. Train/dev/evaluation 80/10/10 meetings; 3893/316/337 spans. Dev selected epoch {mm['selected_epoch']}, training {mm['seconds']:.1f}s CPU. Public evaluation uses only held-out meetings.")
y=table(y,[["Initial macro-F1","Trained macro-F1","Evaluation spans"],[f"{mm['initial']['macro_f1']:.4f}",f"{mm['trained']['macro_f1']:.4f}","337"]],[165,180,170])
rows=[["Role","Precision","Recall","F1","n"]]
for role,x in mm["trained"]["per_class"].items():rows.append([role,f"{x['precision']:.3f}",f"{x['recall']:.3f}",f"{x['f1']:.3f}",x["reference_count"]])
y=table(y,rows,[210,78,78,78,71]);y=para(y,"Decision, document status and fact roles remain weaker. Minutes preserve missing owners/deadlines, source offsets and uncertain action review; predictions are not calibrated confidence. No private A minutes are accessible to B.")
y=title(y,"6. Optimization and safety")
y=para(y,f"Same 10 public queries, 2 repeats per configuration; warm index, no result cache. Full sort mean {opt['mean_ms']['full_sort']:.2f} ms vs exact partial selection {opt['mean_ms']['partial_selection']:.2f} ms; rankings identical; sampled RSS {opt['sampled_peak_process_rss_mib']['full_sort']:.1f} MiB both. Small difference only; sampled RSS is not peak allocation. On MiniLM, full-sort mean 15.62 ms vs partial 30.30 ms; same rankings, no speedup. CPU: Intel Xeon Platinum 8573C, 9 logical CPUs, 9.7 GiB RAM.")
y=para(y,"Review routing is deterministic: unsupported, missing, conflicting or superseded evidence enters scoped human-review queue. Controlled failure and client switch were tested. Optional Capacitor client is a launcher for local Python app; optional Postgres adapter disabled, no private records sent.")
y=title(y,"7. Reproducibility and outstanding items")
y=para(y,"Run README commands against the original local pack. Test and UI smoke scripts exercise real components. AI-assisted implementation and proposed labels require applicant review; student must personally verify pairs and write handwritten responses. Reranker final reviewed training, unseen evaluation and native Android build are not claimed complete. Model/prediction artifacts stay local.")
assert y>38,y
c.save()
print("Wrote",dest,"and",dest.with_name("results.json"))
