"""Explicit operator-only migration and verified source seed."""
import argparse, os
from src.store import NeonStore
p=argparse.ArgumentParser()
p.add_argument("command",choices=["migrate","seed"])
p.add_argument("--data-root")
a=p.parse_args()
store=NeonStore(os.environ["DATABASE_URL"],os.environ["VAIDH_BLOB_KEY"])
if a.command=="migrate":
    store.migrate(); print("Schema migration completed")
else:
    if not a.data_root: p.error("--data-root required")
    print("Verified runtime source count:",len(store.seed(a.data_root)))
