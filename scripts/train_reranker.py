"""Generate/review candidates and fit Task 3. Run from repository root."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.reranker import generate_pairs,train_and_evaluate,evaluate_frozen
p=argparse.ArgumentParser()
p.add_argument("--data-root",required=True)
p.add_argument("--out",required=True,help="Private output directory outside public repo")
p.add_argument("--generate-only",action="store_true")
p.add_argument("--pairs",help="Student-reviewed JSONL or CSV (required for final training)")
p.add_argument("--evaluate-frozen",help="Directory containing training log and unchanged two checkpoints; no retraining")
p.add_argument("--dense-model",help="Optional same dense backend/checkpoint used in retrieval evaluation")
p.add_argument("--allow-proposed",action="store_true",help="Train explicit provisional model on unreviewed candidates")
a=p.parse_args()
if a.generate_only:
    rows=generate_pairs(a.data_root,a.out);print(f"Generated {len(rows)} proposed pairs, none student-reviewed. Review actual source and amend labels/reason before setting student_reviewed TRUE in the generated JSONL/CSV.")
else:
    report=evaluate_frozen(a.data_root,a.evaluate_frozen,a.out,dense_model=a.dense_model) if a.evaluate_frozen else train_and_evaluate(a.data_root,a.out,a.allow_proposed,a.pairs,dense_model=a.dense_model)
    print(json.dumps({k:report[k] for k in ("provisional","preferred","audit","selected_hyperparameters","public_metrics")},indent=2))
