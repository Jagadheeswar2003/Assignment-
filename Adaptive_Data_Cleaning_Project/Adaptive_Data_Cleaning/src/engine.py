"""Leakage-aware adaptive cleaning for binary tabular classification."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.utils.validation import check_is_fitted

@dataclass(frozen=True)
class Strategy:
    name: str
    numeric: str
    categorical: str = "most_frequent"
    clip: bool = False

STRATEGIES = [
    Strategy("Baseline: median/mode", "median"),
    Strategy("Mean/mode", "mean"),
    Strategy("Median/unknown", "median", "constant"),
    Strategy("Median + clipping", "median", clip=True),
    Strategy("KNN + robust distance", "knn"),
    Strategy("KNN + clipping", "knn", clip=True),
]
METRICS = {"ROC-AUC": "roc_auc", "F1": "f1", "Accuracy": "accuracy",
           "Precision": "precision", "Recall": "recall"}

def normalize(df):
    """Stateless formatting: blank strings to NA; known Telco charge field to numeric."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique after trimming.")
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        df[col] = df[col].replace("", np.nan)
    if "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    return df

def profile(df):
    norm = normalize(df)
    return pd.DataFrame({"dtype": norm.dtypes.astype(str), "missing": norm.isna().sum(),
                         "missing_pct": (norm.isna().mean()*100).round(2),
                         "distinct": norm.nunique()}).rename_axis("column").reset_index()

def prepare(df, target, exclude=(), positive=None):
    """Remove exact duplicates and unlabelled rows; never impute labels."""
    d = normalize(df)
    if target not in d:
        raise ValueError("Unknown target column.")
    duplicate_rows = int(d.duplicated().sum())
    missing_targets = int(d[target].isna().sum())
    d = d.drop_duplicates().dropna(subset=[target]).reset_index(drop=True)
    labels = sorted(d[target].astype(str).unique())
    if len(labels) != 2:
        raise ValueError("Choose a target with exactly two nonmissing classes.")
    positive = str(positive) if positive is not None else ("Yes" if "Yes" in labels else labels[-1])
    if positive not in labels:
        raise ValueError("Positive label is not present in the data.")
    X = d.drop(columns=[target, *[c for c in exclude if c in d and c != target]])
    if X.shape[1] == 0:
        raise ValueError("At least one predictor is required.")
    y = (d[target].astype(str) == positive).astype(int)
    if y.value_counts().min() < 10:
        raise ValueError("At least 10 examples of each class are required.")
    return X, y, {"rows": len(d), "duplicates": duplicate_rows,
                  "missing_targets": missing_targets, "positive": positive,
                  "negative": next(x for x in labels if x != positive)}

class Cleaner(BaseEstimator, TransformerMixin):
    """Fits imputation/clipping on a training fold; returns an interpretable table."""
    def __init__(self, numeric="median", categorical="most_frequent", clip=False):
        self.numeric = numeric
        self.categorical = categorical
        self.clip = clip

    def fit(self, X, y=None):
        self.columns_ = list(X.columns)
        self.num_ = list(X.select_dtypes(include=np.number).columns)
        self.cat_ = [c for c in X if c not in self.num_]
        if self.num_:
            n = X[self.num_].astype(float)
            # Quantiles are estimated solely from fit rows; never clip binary/low-cardinality features.
            continuous = [c for c in self.num_ if n[c].nunique() > 10]
            self.lower_ = n[continuous].quantile(.01) if self.clip else pd.Series(dtype=float)
            self.upper_ = n[continuous].quantile(.99) if self.clip else pd.Series(dtype=float)
            n = self._clip(n)
            if self.numeric == "knn":
                self.distance_scaler_ = RobustScaler().fit(n)
                # All-missing columns cannot have a finite scale; fill those with zero
                # consistently before computing distances.
                self.empty_ = n.columns[n.isna().all()].tolist()
                n = n.copy()
                if self.empty_:
                    n[self.empty_] = 0.0
                    self.distance_scaler_ = RobustScaler().fit(n)
                self.num_imputer_ = KNNImputer(n_neighbors=5, keep_empty_features=True)
                self.num_imputer_.fit(self.distance_scaler_.transform(n))
            else:
                self.num_imputer_ = SimpleImputer(strategy=self.numeric, keep_empty_features=True).fit(n)
        if self.cat_:
            c = self._categories(X)
            self.cat_imputer_ = SimpleImputer(strategy=self.categorical,
                fill_value="__MISSING__", keep_empty_features=True).fit(c)
        return self

    def _categories(self, X):
        return X[self.cat_].apply(lambda s: s.map(lambda v: str(v) if pd.notna(v) else np.nan))

    def _clip(self, n):
        n = n.copy()
        if self.clip and len(self.lower_):
            cols = list(self.lower_.index)
            n[cols] = n[cols].clip(self.lower_, self.upper_, axis=1)
        return n

    def transform(self, X):
        check_is_fitted(self, "columns_")
        out = X[self.columns_].copy()
        if self.num_:
            n = self._clip(out[self.num_].astype(float))
            if self.numeric == "knn":
                if self.empty_:
                    n[self.empty_] = 0.0
                vals = self.distance_scaler_.inverse_transform(
                    self.num_imputer_.transform(self.distance_scaler_.transform(n)))
            else:
                vals = self.num_imputer_.transform(n)
            for i, col in enumerate(self.num_):
                out[col] = vals[:, i]
        if self.cat_:
            vals = self.cat_imputer_.transform(self._categories(out))
            for i, col in enumerate(self.cat_):
                out[col] = pd.Series(vals[:, i], index=out.index).astype(str)
        return out

def build_pipeline(strategy):
    cleaner = Cleaner(strategy.numeric, strategy.categorical, strategy.clip)
    encode = ColumnTransformer([
        ("numeric", StandardScaler(), make_column_selector(dtype_include=np.number)),
        ("category", OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude=np.number)),
    ])
    return Pipeline([("clean", cleaner), ("encode", encode),
                     ("model", LogisticRegression(max_iter=1000, random_state=42))])

def corrupt(X, missing=.10, outliers=.02, seed=42):
    """Controlled MCAR masking plus positive extreme values, with unchanged labels."""
    rng = np.random.default_rng(seed)
    dirty = X.copy()
    for col in dirty:
        mask = rng.random(len(dirty)) < missing
        dirty.loc[mask, col] = np.nan
    for col in X.select_dtypes(include=np.number):
        if X[col].nunique() <= 10:
            continue
        mask = (rng.random(len(dirty)) < outliers) & dirty[col].notna()
        dirty.loc[mask, col] = dirty.loc[mask, col].astype(float) * 10 + 1000
    return dirty

def measure(model, X, y, label):
    p = model.predict_proba(X)[:, 1]
    pred = (p >= .5).astype(int)
    return {"pipeline": label, "ROC-AUC": roc_auc_score(y, p),
            "F1": f1_score(y, pred, zero_division=0), "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0)}, confusion_matrix(y, pred, labels=[0,1])

def optimize(X, y, metric="ROC-AUC", folds=3, test_size=.2, strategies=None, seed=42):
    if metric not in METRICS:
        raise ValueError("Unsupported metric.")
    choices = list(STRATEGIES if strategies is None else strategies)
    if not choices or choices[0] != STRATEGIES[0]:
        raise ValueError("Keep the baseline as the first candidate.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    if y_train.value_counts().min() < folds or y_test.nunique() != 2:
        raise ValueError("Insufficient class samples for these split settings.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for s in choices:
        start = perf_counter()
        scores = cross_validate(build_pipeline(s), X_train, y_train, cv=cv,
                                scoring=METRICS, error_score="raise", n_jobs=1)
        row = {"pipeline": s.name, "seconds": perf_counter()-start}
        for m in METRICS:
            row[m] = float(np.mean(scores["test_"+m]))
            row[m+" SD"] = float(np.std(scores["test_"+m]))
        rows.append(row)
    ranking = pd.DataFrame(rows).sort_values(metric, ascending=False, kind="stable").reset_index(drop=True)
    best = next(s for s in choices if s.name == ranking.iloc[0]["pipeline"])
    baseline = build_pipeline(choices[0]).fit(X_train, y_train)
    winner = baseline if best == choices[0] else build_pipeline(best).fit(X_train, y_train)
    baseline_result, baseline_cm = measure(baseline, X_test, y_test, choices[0].name)
    winner_result, winner_cm = measure(winner, X_test, y_test, best.name)
    clean = winner.named_steps["clean"].transform(X)
    return {"ranking": ranking, "holdout": pd.DataFrame([baseline_result, winner_result],
                 index=["Baseline", "Selected"]).rename_axis("role").reset_index(),
            "selected": best.name, "matrix": winner_cm, "baseline_matrix": baseline_cm,
            "cleaned": clean, "model": winner,
            "train_n":len(X_train), "test_n":len(X_test), "metric":metric}
