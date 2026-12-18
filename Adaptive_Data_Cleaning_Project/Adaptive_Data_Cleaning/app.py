"""Streamlit interface for the adaptive cleaning experiment."""
import hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
from src.engine import (normalize, profile, prepare, corrupt, optimize,
                        STRATEGIES, METRICS)

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Adaptive Data Cleaner", layout="wide", page_icon="🧪")
st.title("Adaptive Data Cleaner")
st.caption("Compare data-cleaning pipelines using cross-validation, then evaluate the selected pipeline on untouched holdout rows.")
with st.sidebar:
    st.header("Experiment settings")
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    source = uploaded.getvalue() if uploaded else (ROOT/"data/customer_churn.csv").read_bytes()
    try:
        import io
        raw = pd.read_csv(io.BytesIO(source))
        df = normalize(raw)
    except Exception as exc:
        st.error(f"Unable to read CSV: {exc}")
        st.stop()
    if len(df) > 50000:
        st.error("This prototype supports up to 50,000 rows; sample your data first.")
        st.stop()
    targets = [c for c in df if df[c].nunique() == 2]
    if not targets:
        st.error("CSV must contain a binary target.")
        st.stop()
    target = st.selectbox("Target column", targets, index=targets.index("Churn") if "Churn" in targets else 0)
    labels = sorted(df[target].dropna().astype(str).unique())
    positive = st.selectbox("Positive class", labels, index=labels.index("Yes") if "Yes" in labels else 1)
    exclude = st.multiselect("Exclude identifiers / leakage columns", [c for c in df if c != target],
                            default=["customerID"] if "customerID" in df and target!="customerID" else [])
    metric = st.selectbox("Selection metric", list(METRICS))
    folds = st.selectbox("CV folds", [3,5], index=0)
    holdout_size = st.slider("Holdout fraction", .15,.35,.20,.05)
    alternatives = st.multiselect("Candidate strategies (baseline always included)",
                                  [s.name for s in STRATEGIES[1:]],
                                  default=[s.name for s in STRATEGIES[1:]])
    if len(df) > 12000 and any("KNN" in s for s in alternatives):
        st.warning("KNN is expensive; remove both KNN candidates for large tables.")
        st.stop()
    stress = st.checkbox("Simulate dirty data")
    missing = st.slider("Missing probability", 0.0,.30,.10,.01,disabled=not stress)
    outliers = st.slider("Extreme-value probability", 0.0,.10,.02,.01,disabled=not stress)
    run = st.button("Run adaptive cleaning", type="primary", use_container_width=True)

try:
    X,y,meta=prepare(raw,target,exclude,positive)
    if stress: X=corrupt(X,missing,outliers)
except ValueError as exc:
    st.error(str(exc));st.stop()

info = st.columns(4)
info[0].metric("Usable rows",f"{len(X):,}")
info[1].metric("Predictors",X.shape[1])
info[2].metric("Missing feature cells",f"{int(X.isna().sum().sum()):,}")
info[3].metric("Positive class",f"{y.mean():.1%}")
st.caption(f"Exact duplicate records removed: {meta['duplicates']} | Missing-label rows in source: {meta['missing_targets']} | Mode: {'Simulated corruption' if stress else 'Original data'}")

data_tab, results_tab = st.tabs(["Data quality", "Experiment results"])
with data_tab:
    st.subheader("Feature quality")
    st.dataframe(profile(X), hide_index=True, use_container_width=True)
    st.subheader("Input preview")
    st.dataframe(X.head(12), hide_index=True, use_container_width=True)

key = (hashlib.sha256(source).hexdigest(), target, positive, tuple(exclude), metric,
       folds, holdout_size, tuple(alternatives), stress, missing, outliers)
if run:
    try:
        choices=[STRATEGIES[0], *[s for s in STRATEGIES[1:] if s.name in alternatives]]
        with st.spinner("Evaluating candidates and fitting selected pipeline…"):
            result=optimize(X,y,metric,folds,holdout_size,choices)
        st.session_state["result"]=(key,result)
    except Exception as exc:
        st.session_state.pop("result",None)
        st.error(f"Experiment failed: {exc}")

with results_tab:
    if "result" not in st.session_state or st.session_state["result"][0]!=key:
        st.info("Run the experiment using the sidebar settings to see validation and holdout results.")
    else:
        r=st.session_state["result"][1]
        st.success(f"Selected by validation {metric}: {r['selected']}")
        st.caption(f"Training: {r['train_n']:,} rows | Holdout: {r['test_n']:,} rows")
        h=r["holdout"]
        cols=st.columns(3)
        cols[0].metric("Selected holdout ROC-AUC",f"{h.iloc[1]['ROC-AUC']:.4f}",f"{h.iloc[1]['ROC-AUC']-h.iloc[0]['ROC-AUC']:+.4f} vs baseline")
        cols[1].metric("Selected holdout F1",f"{h.iloc[1]['F1']:.4f}")
        cols[2].metric("Remaining missing cells",int(r["cleaned"].isna().sum().sum()))
        st.subheader("Candidate validation ranking")
        st.bar_chart(r["ranking"].set_index("pipeline")[[metric]],horizontal=True)
        st.dataframe(r["ranking"].round(4),hide_index=True,use_container_width=True)
        st.subheader("Holdout comparison")
        st.dataframe(h.round(4),hide_index=True,use_container_width=True)
        st.write("Selected confusion matrix (actual rows, predicted columns)")
        st.dataframe(pd.DataFrame(r["matrix"],index=["Actual negative","Actual positive"],columns=["Predicted negative","Predicted positive"]))
        clean=r["cleaned"].copy();clean[target]=y.map({0:meta["negative"],1:meta["positive"]})
        st.subheader("Cleaned feature preview")
        st.dataframe(clean.head(10),hide_index=True,use_container_width=True)
        st.caption("Export includes imputed, optionally clipped features in original units, plus label; the separate model adds scaling and one-hot encoding. Do not use the holdout to tune choices.")
        a,b=st.columns(2)
        a.download_button("Download cleaned CSV",clean.to_csv(index=False),"cleaned_data.csv","text/csv")
        b.download_button("Download validation scores",r["ranking"].to_csv(index=False),"validation_scores.csv","text/csv")
