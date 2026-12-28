"""Run Streamlit's real script entry point with UI interactions against the local pack."""
from streamlit.testing.v1 import AppTest
from pathlib import Path
import os
root=Path(__file__).resolve().parents[1]
at=AppTest.from_file(str(root/"app.py"),default_timeout=120).run()
def check(label):
    errors=[x.message for x in at.exception]
    assert not errors,(label,errors)
    print("PASS",label,flush=True)
def page(name):
    at.sidebar.radio[1].set_value(name).run()
    check(name)
check("Overview")
page("Document Desk")
page("Evidence Review")
at.radio(key="version_matter-a").set_value("v2").run()
check("Evidence Review active v2")
page("Legal Research")
at.text_input(key="Legal Research_query_matter-a").set_value("What limit does Section 74 place on contractual penalties?")
next(b for b in at.button if b.label=="Search now").click().run(timeout=120)
check("Legal Research typed query")
assert any("Source-grounded answer" in s.value for s in at.subheader),"No result displayed"
page("Label Review")
page("Human Review")
page("Evaluation")
page("Meeting Minutes")
at.sidebar.radio[0].set_value("matter-b").run()
check("Client B meeting block")
assert any("inaccessible" in x.value for x in at.warning)
page("Diagnostics")
next(b for b in at.button if b.label=="Check current client's source access").click().run()
check("Foreign source blocked")
assert any("rejected" in x.value for x in at.success)
print("UI smoke complete",flush=True)
