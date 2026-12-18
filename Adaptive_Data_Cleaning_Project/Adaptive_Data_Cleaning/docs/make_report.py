"""Build the editable research report from executed experiment outputs."""
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import pandas as pd
import json

ROOT=Path(__file__).resolve().parent.parent
D=ROOT/"docs"; R=ROOT/"results"
summary=json.loads((R/"summary.json").read_text())
natural=pd.read_csv(R/"natural_cv.csv"); stress=pd.read_csv(R/"stress_cv.csv")
nh=pd.read_csv(R/"natural_holdout.csv"); sh=pd.read_csv(R/"stress_holdout.csv")
d=Document(); sec=d.sections[0]; sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1)
for name in ["Normal","Title","Subtitle","Heading 1","Heading 2","Caption","List Bullet","List Number","Footer","Header"]:
    s=d.styles[name];s.font.name="Times New Roman";s.font.color.rgb=RGBColor(0,0,0)
    for a in ["asciiTheme","hAnsiTheme","eastAsiaTheme","cstheme"]:
        s.element.get_or_add_rPr().rFonts.attrib.pop(qn("w:"+a),None)
normal=d.styles["Normal"];normal.font.size=Pt(12);normal.paragraph_format.line_spacing=1.1;normal.paragraph_format.space_after=Pt(6)
for name,size in [("Title",19),("Heading 1",15),("Heading 2",13)]:
    s=d.styles[name];s.font.size=Pt(size);s.font.bold=True;s.paragraph_format.space_before=Pt(10);s.paragraph_format.space_after=Pt(6);s.paragraph_format.keep_with_next=True
for b in d.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):b.set(qn("w:val"),"nil")
d.styles["Caption"].font.size=Pt(10);d.styles["Caption"].font.italic=True
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),"PAGE");footer._p.append(field)
def p(t="",style=None):return d.add_paragraph(t,style)
def h(t):d.add_heading(t,1)
def sub(t):d.add_heading(t,2)
def bullet(t):p(t,"List Bullet")
def page():d.add_page_break()
def fig(path,caption,w=6.1):
    a=d.add_paragraph();a.alignment=WD_ALIGN_PARAGRAPH.CENTER;a.paragraph_format.keep_with_next=True
    a.add_run().add_picture(str(path),width=Inches(w))
    c=p(caption,"Caption");c.alignment=WD_ALIGN_PARAGRAPH.CENTER
def table(headers,rows,widths=None):
    t=d.add_table(rows=1,cols=len(headers));t.style="Table Grid";t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    if widths:
        for col,w in zip(t.columns,widths):col.width=Inches(w)
    for cell,txt in zip(t.rows[0].cells,headers):
        cell.text=str(txt);shd=OxmlElement("w:shd");shd.set(qn("w:fill"),"DCE9F3");cell._tc.get_or_add_tcPr().append(shd)
        for r in cell.paragraphs[0].runs:r.bold=True
    repeat=OxmlElement("w:tblHeader");t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i,row in enumerate(rows):
        cells=t.add_row().cells
        for j,(cell,txt) in enumerate(zip(cells,row)):
            cell.text=str(txt)
            if i%2:
                shd=OxmlElement("w:shd");shd.set(qn("w:fill"),"F3F6F8");cell._tc.get_or_add_tcPr().append(shd)
        trpr=t.rows[-1]._tr.get_or_add_trPr();trpr.append(OxmlElement("w:cantSplit"))
    for row in t.rows:
        for j,cell in enumerate(row.cells):
            if widths:cell.width=Inches(widths[j])
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for para in cell.paragraphs:
                para.paragraph_format.space_after=Pt(3);para.paragraph_format.space_before=Pt(3)
                para.paragraph_format.line_spacing=1.0
                for run in para.runs:run.font.size=Pt(10.5)
    return t
# 1 cover
p("MASTER OF TECHNOLOGY · DATA SCIENCE PROJECT").alignment=WD_ALIGN_PARAGRAPH.CENTER
p().paragraph_format.space_after=Pt(20)
title=d.add_paragraph("Adaptive Data Cleaning and Performance-Driven Pipeline Optimization for Machine Learning","Title");title.alignment=WD_ALIGN_PARAGRAPH.CENTER
p("A telecommunications customer churn classification case study").alignment=WD_ALIGN_PARAGRAPH.CENTER
p().paragraph_format.space_after=Pt(16)
table(["Student and project information","Details"],[
    ["Full name","Seshu Vardhan Reddy Ravala (verify spelling)"],
    ["Student ID","[Enter student ID]"],
    ["Programme / module","M.Tech / [Enter module name]"],
    ["Institution / tutor","[Enter institution and tutor]"],
    ["GitHub repository URL","[Insert live repository URL]"],
    ["Recorded demo URL","[Insert recorded video URL]"],
    ["Report date","18 December 2026"]],[2.25,4.25])
p()
p("Dataset direct URL:")
p("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
p("Research prototype and measured experimental report. Replace the bracketed entries, verify the personal details and confirm that the dataset is eligible before publishing or submitting.")
page()
# 2 abstracts introduction
h("Abstract")
p("Data cleaning is often designed as a separate stage from model learning, even though a cleaning method that removes apparent errors may not improve downstream prediction. This work implements an adaptive, validation-driven cleaning system for binary classification using IBM's telecommunications churn sample (7,043 customers and 21 raw variables). Six candidate pipelines combine numerical imputation, categorical handling and optional quantile clipping, followed by fixed feature encoding and logistic regression. Selection uses stratified three-fold cross-validation on the 80% training partition; the remaining 20% is reserved for final evaluation. On the original data, the selected KNN-plus-clipping pipeline achieved holdout ROC-AUC 0.84195 versus 0.84186 for median/mode cleaning. Under controlled feature corruption, the corresponding scores were 0.81736 and 0.81052. Both exports have zero missing cells. The original-data improvement is negligible, while the stress-test improvement is modest and does not establish general superiority. The prototype demonstrates reproducible, configurable cleaning that is coupled to predictive utility.")
p("Keywords: data cleaning; customer churn; missing values; KNN imputation; data leakage; model selection; cross-validation.")
h("1. Introduction")
p("A telecommunications provider seeks to identify subscribers who may leave, enabling the retention team to prioritise review or customer outreach. Billing and service records can contain missing values and extreme measurements. A fixed cleaning rule may work well for some variables but distort valid rare observations or reduce useful predictive information. The business objective is to support reliable churn-risk ranking, not to maximise the number of altered cells.")
sub("1.1 Research question and objectives")
p("Can validation-driven selection of cleaning strategies improve held-out churn ranking relative to a fixed median/mode baseline, especially when the input is affected by missingness and extreme numeric values?")
for x in ["Profile the dataset and identify data-quality issues before training.",
          "Implement modular, configurable cleaning strategies and compare them with identical splits and a fixed classifier.",
          "Select the best pipeline using validation performance, quantify holdout performance and compare computational cost.",
          "Provide an interactive application and reproducible outputs suitable for review and demonstration."]:bullet(x)
page()
# 3 related work / data
h("2. Research background and dataset")
p("Li et al. (2019) investigated the interaction between cleaning approaches, data errors and classification performance across multiple datasets and models. Their work motivates evaluating cleaning against predictive metrics rather than assuming that repaired inputs necessarily produce superior models. This project narrows that question to a single binary classification dataset, six repair configurations, and a consistent logistic-regression learner.")
p("Simple imputation replaces a missing entry using a feature statistic. Mean imputation is sensitive to extremes; median imputation is less affected by extreme values. K-nearest-neighbour (KNN) imputation estimates a missing value from similar training observations, but incurs distance-computation cost and depends on feature scales (scikit-learn developers, n.d.-b; n.d.-c). Quantile clipping can limit the influence of extremes, but genuine large values may be informative. Therefore the prototype evaluates clipped and unclipped approaches.")
sub("2.1 Dataset and data profile")
p("The dataset originates from IBM's archived Telco Customer Churn code-pattern repository (IBM, n.d.). Each observation represents one sample customer. The churn field is a binary label, where Yes is the positive class. The original file is retained without changes in data/customer_churn.csv. Its SHA-256 hash is listed in the repository README.")
table(["Characteristic","Observed value"],[
    ["Rows / raw columns","7,043 / 21"],["Predictors after ID and target exclusion","19"],
    ["Target distribution","1,869 Yes (26.5%); 5,174 No (73.5%)"],
    ["Exact duplicate records","0"],["Missing labels","0"],
    ["Missing predictor cells after normalisation","11 (all in TotalCharges)"],
    ["Continuous numeric variables","tenure, MonthlyCharges, TotalCharges"],
    ["Other feature groups","SeniorCitizen (binary numeric); service, contract, billing and demographic categories"]
],[3.05,3.45])
p("The TotalCharges field contains whitespace entries; deterministic conversion to numeric values exposes 11 missing entries (0.16% of that column). customerID is excluded because an identifier is not a meaningful explanatory variable and may encourage memorisation. Exact duplicate detection is performed before splitting; the data contain no duplicate full records. The source is a sample, not a current operational customer population.")
page()
# 4 architecture
h("3. System architecture")
p("The application is intentionally local and modular: Streamlit handles interaction, while the Python engine owns all transformation and model-selection logic. This separation permits unit testing without a web service and allows the command-line experiment to reuse the same engine.")
fig(D/"SYSTEM_ARCHITECTURE.png","Figure 1. Local application architecture and the fitted machine learning pipeline.",6.5)
table(["Component","Responsibility"],[
    ["app.py","CSV input, settings, quality dashboard, results and CSV downloads"],
    ["src/engine.py","Normalisation, data profiling, schema checks, duplicate removal, corruption, cleaning, CV and evaluation"],
    ["run_experiment.py","Run natural and stress scenarios; save CSVs, summary JSON and charts"],
    ["tests/test_engine.py","Unit tests of fit/transform behaviour, duplicate handling and optimisation"],
    ["data/ and results/","Unchanged input, experiment evidence and interpretable cleaned exports"]
],[1.8,4.7])
p("No external API or database is required at runtime. The design minimises unnecessary infrastructure for the prototype. The UI accepts user-provided binary classification data; its computational limits are explicitly enforced for large row counts and KNN candidates.")
page()
# 5 methods
h("4. Methodology")
sub("4.1 Candidate cleaning configurations")
p("A fixed baseline is necessary for a fair comparison. The baseline uses median numerical imputation and most-frequent categorical imputation, which is a practical minimum rather than a literally unprocessed dataset. All six strategies share the same classifier and feature encoding.")
table(["Pipeline","Numeric strategy","Categorical / clipping"],[
    ["Baseline","Median","Most frequent; no clipping"],["Mean/mode","Mean","Most frequent; no clipping"],
    ["Median/unknown","Median","Missing token; no clipping"],["Median + clipping","Median","Most frequent; 1st–99th percentile"],
    ["KNN + robust distance","5 neighbours, robust-scale distance","Most frequent; no clipping"],
    ["KNN + clipping","5 neighbours, robust-scale distance","Most frequent; 1st–99th percentile"]
],[2.1,2.0,2.4])
p("For clipped candidates, training-fold 1st and 99th percentile limits are learned only for numerical variables with more than ten distinct values; low-cardinality values are not clipped. Clipping precedes imputation. KNN distance is calculated after robust scaling of numeric inputs; imputed values are returned to original units. Categories are converted to strings, and an unseen category maps to an all-zero one-hot vector rather than throwing an error (scikit-learn developers, n.d.-d). Numerical features are standardised for classification.")
sub("4.2 Controlled stress test")
p("The original dataset has only 11 missing cells, making it a weak stress test of imputation. In a separate experiment, a seed-42 random generator masks every predictor cell independently with probability 0.10. It also transforms observed continuous numeric cells with independent probability 0.02 using x′ = 10x + 1000, leaving the labels unchanged. The stress condition has 13,262 missing cells (9.91% of feature cells). This is a deliberately artificial perturbation, not evidence of actual billing-system corruption.")
page()
# 6 protocol
h("5. Experimental design and implementation")
fig(D/"EXPERIMENT_FLOW.png","Figure 2. Selection is based on validation folds; the holdout is not used to rank candidates.",6.1)
p("The cleaned feature table and labels are stratified into training (5,634) and holdout (1,409) rows using seed 42 and an 80/20 split. Three-fold stratified cross-validation on training rows compares all candidates with identical fold definitions. The selected pipeline maximises mean ROC-AUC, with stable candidate-order tie resolution. Each candidate trains its own imputer, clipping thresholds, encoder, scaler and classifier on the current fold's training rows only. This avoids training-validation leakage (scikit-learn developers, n.d.-a).")
p("The chosen candidate and the baseline are separately refitted on all training rows and evaluated on the reserved holdout. The two scenarios use the same row ordering and split seed. No test scores influence selection. The cleaned export applies the selected training-fitted cleaner to all usable records in interpretable units; it is not an independent new training set.")
page()
# 7 implementation detail
h("5.1 Implementation and evaluation metrics")
fig(D/"screenshots/code_pipeline.png","Figure 3. Actual source excerpt: scikit-learn pipeline construction.",6.3)
p("The Cleaner is a scikit-learn-compatible estimator whose fit method calculates fold-specific numerical and categorical transformations. ColumnTransformer routes numeric columns to StandardScaler and categorical columns to OneHotEncoder; logistic regression uses fixed hyperparameters and a 0.5 decision threshold for label metrics. Keeping the learner constant isolates changes associated with the cleaning configurations.")
fig(D/"screenshots/code_selection.png","Figure 4. Actual source excerpt: candidate scoring and selection.",6.3)
p("ROC-AUC measures ranking across thresholds and is the default selection score. F1 is the harmonic mean of precision and recall; precision measures the proportion of predicted churners who actually churn, recall the fraction of churners detected, and accuracy the proportion of correct classifications. All label-based metrics use the 0.5 threshold. CV fold standard deviations describe variability, not confidence intervals (scikit-learn developers, n.d.-e).")
page()
# 8 cv results
h("6. Results: validation performance")
p("All candidates completed both three-fold experiments. The table reports mean ROC-AUC and observed total candidate CV runtime in this execution environment. Scores and timings are preserved in the results CSVs; timing varies by machine.")
rows=[]
for name in natural.pipeline:
    a=natural[natural.pipeline==name].iloc[0];b=stress[stress.pipeline==name].iloc[0]
    rows.append([name,f"{a['ROC-AUC']:.5f}",f"{b['ROC-AUC']:.5f}",f"{a.seconds:.2f}",f"{b.seconds:.2f}"])
table(["Candidate","Original AUC","Stress AUC","Original s","Stress s"],rows,[2.1,1.1,1.1,1.1,1.1])
fig(R/"stress_comparison.png","Figure 5. Stress-test validation ROC-AUC (error bars: one standard deviation across three folds).",6.2)
p("KNN + clipping ranked first in both scenarios. On original data, its mean validation AUC was 0.84586 versus 0.84579 for baseline (difference 0.00007), far smaller than the fold standard deviations near 0.0076. Under stress, the winner achieved 0.82744 compared with baseline 0.82256 (difference 0.00488). Median + clipping was close at 0.82511 and required considerably less computation (0.81 s versus 3.49 s in this run).")
p("The result suggests that clipping can be useful when applied to deliberately extreme numeric values, and KNN may add modest predictive benefit. It does not establish that the winning pipeline is statistically superior across datasets or corruption seeds.")
page()
# 9 holdout
h("6.1 Holdout evaluation")
rows=[]
for label,hdata in [("Original",nh),("Stress",sh)]:
    for _,r in hdata.iterrows():
        rows.append([f"{label} / {r['role']}",*(f"{r[m]:.4f}" for m in ["ROC-AUC","F1","Accuracy","Precision","Recall"])])
table(["Scenario / role","ROC-AUC","F1","Accuracy","Precision","Recall"],rows,[1.8,.94,.94,.94,.94,.94])
p("The selected model's held-out ROC-AUC increased by 0.00009 on original data and 0.00684 on stressed data. Its original-data F1 decreased slightly (0.6040 to 0.6032), and accuracy declined marginally. Under stress, F1 increased from 0.5391 to 0.5431; recall did not improve at the fixed threshold. The stress data still performs worse than the original data, so cleaning mitigates but does not eliminate the damage.")
table(["Scenario","True neg.","False pos.","False neg.","True pos."],[
    ["Original",925,110,165,209],["Stress",910,125,188,186]
],[2.1,1.1,1.1,1.1,1.1])
p("At the 0.5 threshold the selected stress pipeline detects 186 of 374 churners, missing 188; this demonstrates why retention decisions should examine costs and alternatives to the default threshold. A simple always-No classifier would be approximately 73.5% accurate, so accuracy alone is not sufficient for the imbalanced target.")
fig(D/"screenshots/experiment_output.png","Figure 6. Rendered output from the recorded stress-test result CSV.",6.3)
p("Both selected cleaners produce zero missing cells, from 11 on natural data and 13,262 under stress. The result establishes computational completeness, not ground-truth recovery of missing values. The dashboard allows inspection and export of the repaired table.")
page()
# 10 app verification
h("7. Application operation, testing and challenges")
sub("7.1 Application workflow")
for t in ["Start the Streamlit app in the project folder using the documented setup commands.",
          "Load the included Telco data, choose Churn as target, choose Yes as positive and exclude customerID.",
          "View data quality metrics and the feature preview. Select candidates and a validation metric.",
          "Run adaptive cleaning, inspect the Experiment results tab, compare validation and holdout metrics, then download the cleaned dataset and scores."]:
    p(t,"List Number")
p("A programmatic Streamlit AppTest exercised initial loading and the Run button without UI exceptions. The output reported 7,043 rows, 19 predictors, 11 missing feature cells, 26.5% positives, selection of KNN + clipping, holdout ROC-AUC 0.8419, F1 0.6032 and zero remaining missing cells. A live browser screenshot was not captured in this environment; figures 3–4 and 6 are direct code/output renders, and the user can capture the real browser after running the app locally.")
sub("7.2 Verification and challenges")
table(["Challenge","Implemented solution and evidence"],[
    ["Label leakage","Fit cleaner and encoder inside every fold; test fit-only statistics."],
    ["Whitespace numeric values","Explicit TotalCharges conversion; unit-tested blank handling."],
    ["Unseen categories","OneHotEncoder ignores unknown levels; covered by unit test."],
    ["KNN cost","Robust scale before distance computation; bounded UI rows; alternatives can be deselected."],
    ["False claims of improvement","Separate natural and simulated experiments and retain holdout comparison."],
    ["Reproducibility","Fixed random seed, input SHA-256, results CSVs, unit tests and scripted experiment."]
],[1.8,4.7])
p("All six unit tests passed in this environment, covering normalisation, fit-only statistics, clipping, preparation, unseen categories and end-to-end optimisation. Dependency versions tested: Python 3.12, pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0 and Streamlit 1.68.0.")
page()
# 11 conclusion / research limitations
h("8. Discussion, conclusion and future work")
p("The system achieves its engineering objective: an interactive workflow profiles data, fits multiple candidate repair configurations, ranks them using a user-selected predictive metric and exports an interpretable cleaned dataset. The controlled experiments show that cleaning choices can affect model quality, but the magnitude depends on the input condition. On the original Telco dataset, the fixed median/mode baseline is essentially as effective as the more expensive selected pipeline; under stress, the adaptive selection provides a modest ranking improvement. A pragmatic team would retain the simple baseline as a default for near-complete data and evaluate the extra cost of more complex cleaning when data quality deteriorates.")
sub("8.1 Limitations")
for t in ["The experiment uses one public sample dataset and one model family, so results cannot be generalised to other companies or tasks.",
          "Controlled random masking is missing completely at random (MCAR); real missingness may depend on observed or unobserved customer characteristics.",
          "A single holdout and three validation folds do not establish statistical significance. Selection creates an optimistic validation estimate; an independent future sample is needed.",
          "Clipping may suppress valid extreme customer values. Imputation and cleaning can change relationships between features; the study does not measure imputation accuracy against known true values.",
          "The application supports binary classification and operates in memory; KNN and high-cardinality encoding may be slow for larger datasets. No production deployment, privacy audit or business ROI assessment was performed."]:
    bullet(t)
sub("8.2 Future work")
p("Use repeated nested validation on additional datasets and independently seeded error mechanisms. Add domain-based validation rules, missingness indicators, robust models and regression/multiclass support. Quantify uncertainty in the baseline-to-selected difference, and compare runtime and memory with incremental or approximate imputation. Evaluate calibration, subgroup performance and cost-sensitive thresholds on fresh data before deployment.")
p("For a real retention team, the recommendation is a limited pilot with operational data and a pre-specified evaluation plan. A higher ROC-AUC alone is insufficient to justify intervention without assessing customer contact costs, fairness and outcomes.")
page()
# 12 references and submission
h("References")
for t in [
"IBM (n.d.) Telco customer churn on ICP4D: Telco-Customer-Churn.csv. Available at: https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv (Accessed: 18 December 2026).",
"Li, P., Rao, X., Blase, J., Zhang, Y., Chu, X. and Zhang, C. (2019) ‘CleanML: A Study for Evaluating the Impact of Data Cleaning on ML Classification Tasks’. arXiv:1904.09483. Available at: https://arxiv.org/abs/1904.09483 (Accessed: 18 December 2026).",
"scikit-learn developers (n.d.-a) Common pitfalls and recommended practices. Available at: https://scikit-learn.org/stable/common_pitfalls.html (Accessed: 18 December 2026).",
"scikit-learn developers (n.d.-b) SimpleImputer. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html (Accessed: 18 December 2026).",
"scikit-learn developers (n.d.-c) KNNImputer. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.impute.KNNImputer.html (Accessed: 18 December 2026).",
"scikit-learn developers (n.d.-d) OneHotEncoder. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html (Accessed: 18 December 2026).",
"scikit-learn developers (n.d.-e) roc_auc_score. Available at: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html (Accessed: 18 December 2026)."
]:p(t)
sub("Reproducibility and submission checklist")
p("Run python run_experiment.py to regenerate results, python -m unittest discover -s tests -v to verify the engine, and python -m streamlit run app.py to demonstrate the application. Complete the student details and genuine GitHub/video links on the first page and README; confirm dataset eligibility; record the 3–5 minute demonstration and commit all required files before the deadline. If this is a group project, document each student's contribution and use individual Git accounts.")
d.save(D/"Adaptive_Data_Cleaning_Report.docx")
