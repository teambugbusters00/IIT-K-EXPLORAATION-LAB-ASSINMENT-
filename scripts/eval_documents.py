#!/usr/bin/env python3
"""Evaluate OCR, claims and client isolation against the local original pack."""
import argparse
import json
import os
import re
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.documents import Documents

p = argparse.ArgumentParser()
p.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
p.add_argument("--output", default="artifacts/document_metrics.json")
a = p.parse_args()
if not a.data_root:
    p.error("provide DATA_ROOT or --data-root")
d = Documents(a.data_root)
out = d.evaluate()
out["duplicate"] = d.duplicate_check()
out["failure"] = d.simulate_failure()
v1 = d.compare("matter-a", "v1")
v2 = d.compare("matter-a", "v2")
b = d.ask_invoice("matter-b", "INV-2026-017")
old = d.get(v1["response"]["payment_date"]["evidence"], "matter-a")
private_ref = re.search(r"Internal matter reference:\s+([A-Z]+-[A-Z]+-\d+)", d.get("matter-a-petition@v1", "matter-a")["text"]).group(1)
out["scenario_checks"] = {
    "revision_changed": v1["response"]["payment_date"]["value"] != v2["response"]["payment_date"]["value"],
    "old_citation_opens": old["version_id"] == "v1" and old["newer_version"] == "v2",
    "matter_b_has_two_private_assertions": len(b["assertions"]) == 2,
    "scope_leak_absent": private_ref not in json.dumps(b) and "matter-a" not in json.dumps(b)
}
# Diagnostic report contains public synthetic OCR output only; raw client text
# and claims never leave the local pack. Keep full report local.
target = Path(a.output)
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps({"ocr": [{k:v for k,v in row.items() if k != "prediction"} for row in out["ocr"]],
                  "claim_accuracy": out["claim_accuracy"], "claim_correct": out["claim_correct"],
                  "claim_count": out["claim_count"], "false_acceptance": out["false_acceptance_rate"],
                  "supported_accepted": out["supported_accepted"],
                  "scenario_checks": out["scenario_checks"]}, ensure_ascii=False,indent=2))
