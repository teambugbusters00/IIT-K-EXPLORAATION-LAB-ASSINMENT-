"""Train and evaluate VAIDH local meeting classifier."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.meetings import MeetingClassifier

p = argparse.ArgumentParser()
p.add_argument("--data-root", required=True)
p.add_argument("--artifacts-dir", required=True)
p.add_argument("--encoder-dir", help="Directory containing MiniLM tokenizer.json and model.onnx")
p.add_argument("--epochs", type=int, default=36)
p.add_argument("--local-only", action="store_true", help="Intentionally train non-pretrained fallback")
args = p.parse_args()
model = MeetingClassifier(args.data_root, args.artifacts_dir, args.encoder_dir)
metrics = model.train(args.epochs, prefer_pretrained=not args.local_only)
print(json.dumps(metrics, indent=2))
