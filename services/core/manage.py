"""Explicit operator-only migration and verified source seed."""
import argparse, os
from src.store import NeonStore
p=argparse.ArgumentParser()
p.add_argument("command",choices=["migrate","seed","seed-meeting-spans"])
p.add_argument("--data-root")
a=p.parse_args()
store=NeonStore(os.environ["DATABASE_URL"],os.environ["VAIDH_BLOB_KEY"])
if a.command=="migrate":
    store.migrate(); print("Schema migration completed")
else:
    if not a.data_root: p.error("--data-root required")
    if a.command=="seed":
        print("Verified runtime source count:",len(store.seed(a.data_root)))
    else:
        from src.store import LocalStore, digest
        from src.meeting_runtime import export_spans, DERIVED_PATH
        data=export_spans(LocalStore(a.data_root))
        print("Verified meeting span import:",store._put("matter-a",DERIVED_PATH,data,digest(data))["status"])
