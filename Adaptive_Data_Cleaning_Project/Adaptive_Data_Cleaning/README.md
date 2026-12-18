# Adaptive Data Cleaning for Machine Learning

A reproducible Python/Streamlit research prototype for performance-driven cleaning of tabular binary classification data. The bundled case study predicts telecommunications customer churn.

## Research question

Does selecting a cleaning strategy by stratified cross-validation improve held-out churn prediction, especially under controlled missing values and extreme numeric values, compared with a fixed median/mode baseline?

## Quick start (Windows PowerShell)

Install Python 3.11 or 3.12. Open this folder in VS Code and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --browser.gatherUsageStats false
```

On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python` instead. If the browser is not opened automatically, visit http://localhost:8501.

1. Use the bundled dataset or upload your own binary-classification CSV.
2. Choose the target, the positive class and ID/leakage columns to exclude.
3. Select validation metric, folds, holdout fraction and candidate methods.
4. Optionally simulate missingness and extreme values.
5. Click **Run adaptive cleaning**, then open **Experiment results**. Review the CV scores, holdout comparison, confusion matrix and cleaned preview.
6. Download the cleaned CSV and validation results.

## Reproduce the measured research

```bash
python run_experiment.py
python -m unittest discover -s tests -v
```

The CLI writes original-data and stress-test outputs into `results/`. The stress test uses seed 42, masks feature cells independently with probability 0.10 and corrupts observed continuous numeric cells with probability 0.02; labels are unchanged. Both runs use the same stratified 80/20 split, three-fold stratified CV, ROC-AUC selection, and fixed logistic regression. The selected and baseline pipelines are evaluated on the held-out 20% once. The CSV exports preserve interpretable units and class labels; one-hot encoding and scaling are applied separately inside the classifier. Never optimize based on holdout scores.

## Dataset and provenance

IBM, *Telco Customer Churn*, archived code-pattern repository:
https://github.com/IBM/telco-customer-churn-on-icp4d

Direct CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`.
Downloaded 18 December 2026; original data unchanged. IBM's code-pattern repository is Apache-2.0 licensed; retain its provenance and review applicable dataset terms before public redistribution. Confirm the dataset was not used in earlier module exercises.

## Measured results

| Scenario | Selected pipeline | Baseline holdout AUC | Selected holdout AUC |
|---|---|---:|---:|
| Original | KNN + clipping | 0.8419 | 0.8419 |
| Controlled stress | KNN + clipping | 0.8105 | 0.8174 |

The gain on the original dataset is essentially zero; the stress scenario shows a modest gain, not proof of general superiority. See CSV results for every candidate and the report for limitations.

## Structure

```text
app.py                 Streamlit interface
run_experiment.py      deterministic CLI experiment
src/engine.py          data validation, profiling, cleaning, CV selection
data/customer_churn.csv  original dataset
results/               measured results, cleaned exports and figures
tests/test_engine.py   unit tests
docs/                  report, architecture, flow and demonstration guide
requirements.txt       dependencies
```

## Scope and limitations

- Binary classification with one fixed logistic regression model; not general regression, multiclass or production ETL.
- Known TotalCharges parsing; for custom CSVs, verify numeric dtypes before upload.
- Exact duplicate rows are removed; entity-level duplicate resolution is not automatic. Exclude IDs and leakage variables.
- Quantile clipping is not a claim that extreme values are erroneous.
- KNN is expensive and is disabled for >12,000 rows in the UI unless deselected; high-cardinality categories also increase cost.
- Threshold 0.5 is illustrative; evaluate threshold/calibration and retention economics separately on fresh data.
- Use only data you are permitted to process; no external prediction service or persistence is built into the app.

## Repository and video

Repository URL: **[REPLACE WITH YOUR GITHUB REPOSITORY URL]**

Video demo URL: **[REPLACE WITH YOUR RECORDED VIDEO URL]**

Create a new repository on your GitHub account, then from this folder run:

```bash
git init
git add .
git commit -m "Add adaptive data cleaning research prototype"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

Replace both placeholders in this README and the report, validate links and complete all commits before the deadline. If applicable, document each contributor's work and preserve individual commit histories; do not rewrite dates.

For the optional programmatic UI smoke test run `python tests/smoke_app.py` from the project root. For application screenshots open the local Streamlit dashboard and capture the Data quality and Experiment results tabs, especially the holdout comparison.
