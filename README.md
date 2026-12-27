# Titanic Survival Prediction Using Decision Tree Classification

**InternCircle Project 04** · Supervised Machine Learning · Binary Classification

A complete, beginner-friendly, reproducible Python project that predicts whether a Titanic passenger survived using **passenger class, gender, age, and ticket fare**. Built with Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, and Jupyter Notebook.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Technologies Used](#4-technologies-used)
5. [Dataset Description](#5-dataset-description)
6. [Project Architecture](#6-project-architecture)
7. [Installation Instructions](#7-installation-instructions)
8. [Execution Instructions](#8-execution-instructions)
9. [Model Evaluation Results](#9-model-evaluation-results)
10. [Visualizations](#10-visualizations)
11. [Deployment](#11-deployment)
12. [Conclusion and Limitations](#12-conclusion-and-limitations)

---

## 1. Project Overview

This project implements the full supervised ML workflow end to end: data collection via Seaborn, inspection, preprocessing, exploratory data analysis, a stratified 80/20 train–test split, a majority-class baseline, a `DecisionTreeClassifier(max_depth=4, random_state=42)`, complete classification metrics, confusion-matrix interpretation, an overfitting study over depths 1–12, and feature importance analysis.

Every number in this README comes from **actually executing** `src/run_pipeline.py` and the Jupyter Notebook on this machine — nothing is fabricated. All charts and reports are saved in `outputs/`.

---

## 2. Problem Statement

Given a Titanic passenger's attributes (`pclass`, `sex`, `age`, `fare`), predict the binary target `survived`:

- `1` — the passenger survived
- `0` — the passenger did not survive

The model must learn decision rules from the training split only and be evaluated on a completely separate, stratified test split. Performance is judged against a majority-class baseline as well as by precision, recall, and F1-score for the minority (survived) class.

---

## 3. Objectives

- Load `sns.load_dataset("titanic")` and retain only `survived, pclass, sex, age, fare`.
- Inspect dataset info, first 5 records, missing values, shape, and statistical summary.
- Handle missing ages and encode gender as `Female = 1`, `Male = 0`.
- Produce six meaningful EDA visualizations with clear titles and labels.
- Split data (`test_size=0.2`, `random_state=42`, `stratify=y`) with no train/test contamination.
- Compute majority-class baseline accuracy and compare it with the Decision Tree.
- Train `DecisionTreeClassifier(max_depth=4, random_state=42)` on training data only.
- Report accuracy, confusion matrix (TP/TN/FP/FN), classification report, precision, recall, F1.
- Analyze overfitting for `max_depth` 1–12 with a training vs. testing accuracy graph.
- Rank features with `model.feature_importances_` and visualize them.
- Deliver a runnable notebook, modular source code, saved outputs, and professional documentation.

---

## 4. Technologies Used

| Tool | Purpose | Version used |
|---|---|---|
| Python | Programming language | 3.13.7 (3.10+ supported) |
| Pandas | Data loading, inspection, manipulation | 2.2.3 |
| NumPy | Numerical operations | 2.2.2 |
| Matplotlib | Plotting | 3.11.2 |
| Seaborn | Dataset loading and statistical plots | 0.13.2 |
| Scikit-learn | Splitting, Decision Tree, metrics | 1.6.1 |
| Jupyter Notebook / nbconvert | Interactive analysis and execution | notebook 7.7.0, nbconvert 7.18.0 |

---

## 5. Dataset Description

- **Source:** `sns.load_dataset("titanic")` (Seaborn's built-in Titanic passenger manifest).
- **Selected columns:** `survived`, `pclass`, `sex`, `age`, `fare`.
- **Shape:** **891 rows × 5 columns**.
- **Class balance:** 342 survived (38.38%), 549 did not survive (61.62%).

| Column | Meaning | Dtype | Missing |
|---|---|---|---|
| `survived` | Target: 1 = survived, 0 = did not survive | int64 | 0 |
| `pclass` | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) | int64 | 0 |
| `sex` | Gender (`female` / `male`) | object | 0 |
| `age` | Age in years | float64 | **177** (19.9%) |
| `fare` | Ticket fare paid | float64 | 0 |

**Statistical summary (raw numeric columns):**

| Statistic | survived | pclass | age | fare |
|---|---|---|---|---|
| count | 891 | 891 | 714 | 891 |
| mean | 0.3838 | 2.3086 | 29.6991 | 32.2042 |
| std | 0.4866 | 0.8361 | 14.5265 | 49.6934 |
| min | 0 | 1 | 0.42 | 0.00 |
| 25% | 0 | 2 | 20.125 | 7.9104 |
| 50% | 0 | 3 | 28.00 | 14.4542 |
| 75% | 1 | 3 | 38.00 | 31.00 |
| max | 1 | 3 | 80.00 | 512.3292 |

**Preprocessing:**
1. Missing `age` is imputed with the **median of the training split only (28.50 years)** — 137 training rows and 40 test rows. This avoids data leakage from the test set.
2. `sex` is encoded numerically: `Female = 1`, `Male = 0`.
3. Features `X = [pclass, sex, age, fare]` and target `y = survived` are separated; all features are numeric with zero remaining nulls.
4. Stratified split: **712 training rows / 179 testing rows** (`test_size=0.2`, `random_state=42`), survival rate 38.34% (train) vs. 38.55% (test).

---

## 6. Project Architecture

```
titanic-survival-prediction/
│
├── data/                              # Reserved for optional local CSV datasets
│
├── notebooks/
│   └── titanic_survival_prediction.ipynb   # Complete 14-section executed notebook
│
├── src/
│   ├── data_preprocessing.py          # Load, inspect, encode, impute, split
│   ├── eda_visualizations.py          # Six EDA chart generators
│   ├── model_training.py              # Baseline, Decision Tree, depth sweep, importance
│   ├── model_evaluation.py            # Metrics, confusion matrix, evaluation plots
│   ├── run_pipeline.py                # CLI entry point reproducing every artifact
│   └── export_web_app.py              # Exports exact trained tree to docs/data.js
│
├── docs/
│   ├── index.html                     # Public GitHub Pages interactive deployment
│   └── data.js                        # Auto-generated tree + verified metrics
│
├── outputs/
│   ├── visualizations/                # 10 PNG charts (EDA + evaluation + tree)
│   └── results/                       # JSON, CSV and text reports with actual metrics
│
├── requirements.txt
├── README.md
└── .gitignore
```

**Data-flow:** `load_titanic_data()` → `inspect_dataset()` → `prepare_train_test()` (stratified split, then training-only median imputation + gender encoding) → `calculate_baseline_accuracy()` / `train_decision_tree()` → `evaluate_model()`, `analyze_overfitting()`, `get_feature_importance()` → saved charts and reports.

---

## 7. Installation Instructions

### Windows (PowerShell or Command Prompt)

```powershell
# 1. Navigate to the project folder
cd C:\AI-Workspace\Titanic-Survival-Prediction

# 2. (Recommended) Create and activate a virtual environment
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, or use `.\.venv\Scripts\activate.bat` in Command Prompt.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is fetched automatically by `sns.load_dataset("titanic")` on first use (Seaborn caches it locally afterward), so no manual download into `data/` is required.

---

## 8. Execution Instructions

### Option A — Run the complete pipeline (CLI)

From the project root:

```powershell
python src/run_pipeline.py
```

This prints the full inspection and evaluation output and regenerates every file in `outputs/visualizations/` and `outputs/results/`.

### Option B — Run the Jupyter Notebook

```powershell
jupyter notebook
```

Open `notebooks/titanic_survival_prediction.ipynb` and choose **Kernel → Restart & Run All**. To execute non-interactively (and save outputs inside the notebook):

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks\titanic_survival_prediction.ipynb
```

Both options are deterministic (`random_state=42`) and produce identical metrics.

---

## 9. Model Evaluation Results

### Baseline vs. Decision Tree (held-out 179-row test set)

| Metric | Majority-Class Baseline | Decision Tree (`max_depth=4`) |
|---|---|---|
| **Accuracy** | **61.45%** (0.6145) | **77.65%** (0.7765) |
| Precision (survived) | 0.0000 | **0.8718** |
| Recall (survived) | 0.0000 | **0.4928** |
| F1-score (survived) | 0.0000 | **0.6296** |

The baseline always predicts the majority training class (`0`, did not survive) and gets 110 of 179 test rows right. The Decision Tree improves accuracy by **+16.20 percentage points**.

### Classification Report (Decision Tree, `max_depth=4`)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 — Did not survive | 0.75 | 0.95 | 0.84 | 110 |
| 1 — Survived | 0.87 | 0.49 | 0.63 | 69 |
| Accuracy | | | 0.78 | 179 |
| Macro avg | 0.81 | 0.72 | 0.73 | 179 |
| Weighted avg | 0.80 | 0.78 | 0.76 | 179 |

### Confusion Matrix

```
                 Predicted 0     Predicted 1
Actual 0            105 (TN)          5 (FP)
Actual 1             35 (FN)         34 (TP)
```

| Term | Value | Interpretation |
|---|---|---|
| **True Negative (TN)** | 105 | Non-survivors correctly predicted as not surviving |
| **True Positive (TP)** | 34 | Survivors correctly predicted as surviving |
| **False Positive (FP)** | 5 | Non-survivors wrongly predicted as surviving (Type I error) |
| **False Negative (FN)** | 35 | Survivors wrongly predicted as not surviving (Type II error) |

**Performance explanation:** the model rarely cries wolf (only 5 false positives → high precision 0.8718 on class 1), but it misses 35 of the 69 real survivors (recall 0.4928). Overall accuracy is strong (77.65%) largely because the majority class is predicted very reliably (recall 0.95 for class 0). If maximizing lives identified mattered more than false alarms, class weighting or probability-threshold tuning would be a sensible next step.

### Overfitting Analysis (`max_depth` 1–12)

| max_depth | Train accuracy | Test accuracy | Gap (train − test) |
|---:|---:|---:|---:|
| 1 | 0.7893 | 0.7765 | 0.0128 |
| 2 | 0.8048 | 0.7598 | 0.0450 |
| 3 | 0.8258 | **0.7933** | 0.0325 |
| 4 *(submission model)* | 0.8315 | 0.7765 | 0.0549 |
| 5 | 0.8652 | 0.7654 | 0.0998 |
| 6 | 0.8792 | 0.7765 | 0.1027 |
| 7 | 0.8834 | 0.7709 | 0.1125 |
| 8 | 0.9059 | 0.7765 | 0.1294 |
| 9 | 0.9185 | 0.7821 | 0.1364 |
| 10 | 0.9256 | 0.7654 | 0.1602 |
| 11 | 0.9340 | 0.7821 | 0.1519 |
| 12 | 0.9382 | **0.7989** | 0.1393 |

- Training accuracy increases monotonically from **78.93% → 93.82%** as the tree grows deeper — deeper trees memorize training records (including their noise).
- Testing accuracy stays in a narrow **76.54%–79.89%** band and does not follow the training curve; the train–test gap grows from **0.013 to ~0.14–0.16**. This is the classic signature of overfitting.
- **Best raw test accuracy:** `max_depth=12` (79.89%). **Best simplicity/generalization trade-off:** `max_depth=3` (79.33% with a gap of only 0.0325). The required `max_depth=4` model achieves 77.65% with a gap of 0.0549 — a reasonable, interpretable compromise.

### Feature Importance (`model.feature_importances_`)

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `sex` | **59.86%** |
| 2 | `pclass` | **20.82%** |
| 3 | `fare` | 9.88% |
| 4 | `age` | 9.44% |

`sex` dominates the tree's splits (female survival 74.2% vs. male 18.9%), followed by `pclass` (1st-class passengers had the best survival odds). `fare` acts partly as a proxy for class, while `age` contributes least — children's advantage is real but diluted by median imputation for 177 missing values.

Saved machine-readable results: `outputs/results/evaluation_results.json`, `evaluation_summary.txt`, `classification_report.txt`, `classification_report.csv`, `confusion_matrix.csv`, `overfitting_analysis.csv`, `feature_importance.csv`.

---

## 10. Visualizations

All charts are saved in `outputs/visualizations/` and displayed inline in the notebook.

| Visualization | File |
|---|---|
| Survival distribution | [survival_distribution.png](outputs/visualizations/survival_distribution.png) |
| Survival by gender | [survival_by_gender.png](outputs/visualizations/survival_by_gender.png) |
| Survival by passenger class | [survival_by_class.png](outputs/visualizations/survival_by_class.png) |
| Age distribution by survival | [age_distribution.png](outputs/visualizations/age_distribution.png) |
| Fare distribution by survival | [fare_distribution.png](outputs/visualizations/fare_distribution.png) |
| Correlation heatmap | [correlation_heatmap.png](outputs/visualizations/correlation_heatmap.png) |
| Confusion matrix | [confusion_matrix.png](outputs/visualizations/confusion_matrix.png) |
| Overfitting: train vs. test accuracy | [overfitting_analysis.png](outputs/visualizations/overfitting_analysis.png) |
| Feature importance | [feature_importance.png](outputs/visualizations/feature_importance.png) |
| Trained decision tree structure | [decision_tree.png](outputs/visualizations/decision_tree.png) |

---

## 11. Deployment

### 🌐 Public Deployment Link (GitHub Pages)

**https://vishakan07.github.io/titanic-survival-prediction/**

A public, browser-only interactive site generated from `docs/index.html` and `docs/data.js`.
`python src/export_web_app.py` serializes the **exact trained sklearn Decision Tree** (thresholds, branches, and leaf class distributions) plus all evaluation metrics into `docs/data.js`, so the live predictor reproduces Python's predictions and probabilities identically while hosting statically on GitHub Pages.

### Interactive Web App (Streamlit)

`app.py` deploys the trained Decision Tree as an interactive dashboard: enter passenger class, gender, age, and fare in the sidebar for a live survival prediction and probability, and explore model performance, confusion matrix, overfitting analysis, feature importance, and EDA in five tabs.

**Run locally (Windows):**

```powershell
# Use the project virtual environment (.venv) or install requirements.txt globally
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open **http://localhost:8501** in your browser. Alternatively, run the app from a fresh environment with `python -m streamlit run app.py` after `pip install -r requirements.txt`.

**Deploy to Streamlit Community Cloud:**
1. Push this repository to GitHub (see below).
2. Visit [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Choose this repository, set **Main file path** to `app.py`, and click **Deploy**.
4. Dependencies are installed automatically from `requirements.txt`; `.streamlit/config.toml` supplies the theme.

### GitHub Repository

The project is published at **https://github.com/vishakan07/titanic-survival-prediction** with all source modules, the executed notebook, saved visualizations, evaluation results, and the deployment app.

```powershell
git clone https://github.com/vishakan07/titanic-survival-prediction.git
cd titanic-survival-prediction
python src/run_pipeline.py
```

---

## 12. Conclusion and Limitations

### Conclusion

Using only four features and a shallow, interpretable Decision Tree (`max_depth=4`, `random_state=42`), the model reaches **77.65% test accuracy**, beating the **61.45%** majority-class baseline by **+16.20 percentage points**. Gender (59.86%) and passenger class (20.82%) are the primary drivers, matching the historical "women and children first" and class-based evacuation patterns. The depth sweep confirms that extra tree depth mostly increases training fit rather than test generalization, and the confusion matrix shows a conservative predictor: precise when it predicts survival (0.8718), but recovering only about half of actual survivors (recall 0.4928). All InternCircle Project 04 requirements are implemented, executed, and verified.

### Limitations

- **Restricted feature set:** the guide limits input to four columns; family size, title, cabin, embarked port, and group-ticket information are excluded.
- **Imputation approximation:** 177 missing ages (137 in training) are replaced by the training median, weakening the `age` signal and adding bias.
- **Single-split variance:** 179 test rows is small, so test accuracy can swing by a few points across depths; k-fold cross-validation would yield more reliable model selection.
- **Decision Tree instability:** small changes in training data can produce different split thresholds; ensembling (Random Forest / Gradient Boosting) typically generalizes better.
- **Precision–recall imbalance:** with class weighting or threshold tuning, recall for survivors could be raised at the cost of precision.
- **Historical bias:** survival disparities by gender and class are descriptive of 1912 evacuation practices and must not be treated as causal or used for modern decision-making.

---

*Reproduce everything with `python src/run_pipeline.py` or by restarting and running all cells in `notebooks/titanic_survival_prediction.ipynb`.*
