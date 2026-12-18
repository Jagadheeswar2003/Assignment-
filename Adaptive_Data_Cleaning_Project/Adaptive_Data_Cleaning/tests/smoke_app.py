"""Optional programmatic UI test: python tests/smoke_app.py from project root."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
root=Path(__file__).resolve().parent.parent
app=AppTest.from_file(str(root/"app.py"),default_timeout=120).run()
assert not app.exception, "Initial UI failed"
print("Initial metrics:",[(m.label,m.value) for m in app.metric])
app.button[0].click().run()
assert not app.exception, "Experiment failed"
assert app.success, "No successful result"
print("Success:",[s.value for s in app.success])
print("Result metrics:",[(m.label,m.value) for m in app.metric])
print("Rendered dataframes:",len(app.dataframe))
