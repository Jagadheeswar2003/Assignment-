"""Reproduce the report's two scenarios and write CSV/JSON/PNG outputs."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.engine import profile, prepare, corrupt, optimize

ROOT = Path(__file__).resolve().parent

def main():
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT/"data/customer_churn.csv")
    profile(df).to_csv(out/"data_quality.csv", index=False)
    X,y,meta = prepare(df, "Churn", ["customerID"], "Yes")
    info = {"source_rows":len(df), "source_columns":len(df.columns), "churn_count":int(y.sum()), **meta}
    for name, x in [("natural",X), ("stress",corrupt(X))]:
        r = optimize(x,y)
        ranking,holdout=r["ranking"],r["holdout"]
        ranking.to_csv(out/f"{name}_cv.csv", index=False)
        holdout.to_csv(out/f"{name}_holdout.csv", index=False)
        clean = r["cleaned"].copy(); clean["Churn"]=y.map({0:"No",1:"Yes"})
        clean.to_csv(out/f"{name}_cleaned.csv", index=False)
        info[name]={"selected":r["selected"],"train_n":r["train_n"],"test_n":r["test_n"],
                    "missing_before":int(x.isna().sum().sum()),"missing_after":int(clean.isna().sum().sum()),
                    "confusion_matrix":r["matrix"].tolist()}
        fig,ax=plt.subplots(figsize=(8,3.6))
        plot=ranking.iloc[::-1]
        ax.barh(plot.pipeline,plot["ROC-AUC"],xerr=plot["ROC-AUC SD"],color=["#087f8c" if v==r["selected"] else "#b5c5d6" for v in plot.pipeline], capsize=3)
        ax.set_xlim(0,1); ax.set_xlabel("Mean validation ROC-AUC (± fold SD)")
        ax.set_title(f"{name.title()} data: candidate performance",loc="left",fontweight="bold")
        for i,v in enumerate(plot["ROC-AUC"]): ax.text(v+.025,i,f"{v:.4f}",va="center",fontsize=9)
        fig.tight_layout();fig.savefig(out/f"{name}_comparison.png",dpi=180);plt.close(fig)
        print(name, r["selected"], flush=True); print(holdout.to_string(index=False), flush=True)
    (out/"summary.json").write_text(json.dumps(info,indent=2))
if __name__ == "__main__":
    main()
