### Credit Risk Scoring & Portfolio Monitoring — Full Walkthrough

This document explains the project from the basics: what the app does, core financial concepts, how data flows through the pipeline, how models are built/evaluated, how risk is computed, how stress testing works, and how to present it in interviews.

### What This App Does
- Loads LendingClub-style loan data (or generates a demo dataset)
- Cleans and preprocesses features (missing values, encoding, scaling)
- Trains Probability of Default (PD) models: Logistic Regression, Random Forest, XGBoost
- Evaluates with ROC-AUC, PR AUC, confusion matrix, classification report
- Computes Expected Loss (EL = PD × LGD × EAD) and risk buckets
- Runs stress tests with macro shocks (interest rate, GDP)
- Displays everything in a Streamlit dashboard and exports Excel/PDF reports

### Financial Concepts (Quick Primer)
- PD: Probability a borrower defaults in a time horizon.
- LGD: Loss portion if default happens (1 - recovery). Defaults to a constant (e.g., 45%) in the app, but can be a column too.
- EAD: Exposure at default; for installment loans, use outstanding balance. If not available, `loan_amnt` or a constant is used.
- EL: Expected average loss = PD × LGD × EAD.
- Risk Buckets: Grouping by PD thresholds (Low/Medium/High) to summarize portfolio risk.

See also: `docs/Financial_Concepts.md` for more detail.

### Architecture
- Streamlit UI: `app.py`
- Core modules in `risk/`
  - `data_loader.py`: demo data, CSV load, basic cleaning, target inference, preprocessing, train/test split
  - `modeling.py`: model pipelines and evaluation helpers
  - `metrics.py`: EL, risk buckets, portfolio summary
  - `stress.py`: simple macro stress via log-odds shift on PD
  - `reporting.py`: Excel and PDF exports
- Interview notes: `docs/Interview_Guide.md`

### Setup and Run
1) Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```
2) Install dependencies
```bash
pip install -r requirements.txt
```
3) Run the app
```bash
streamlit run app.py
```
Then open the local URL shown in the terminal.

### Data Ingestion and Preprocessing
- Upload a CSV or use the demo dataset (sidebar)
- Basic clean:
  - Parse percentages like `int_rate` and cap extreme values (e.g., `dti`)
- Target selection in sidebar:
  - Prefer “infer from loan_status” (maps statuses like "Charged Off" to default=1)
  - Or pick a true numeric 0/1 column
- EAD selection in sidebar:
  - Choose a column (e.g., `loan_amnt`) or a constant value
- Preprocessing for modeling:
  - Numeric: median imputation + standard scaling
  - Categorical: most-frequent imputation + one-hot encoding

### EDA (Exploratory Data Analysis)
- Default rates by Grade and Purpose (bar charts)
- Distributions for key numeric fields
- Use this to spot drivers and data quality issues

### Modeling (PD)
- Models: Logistic Regression (with class_weight balanced), Random Forest, XGBoost
- Train/test split is stratified to preserve class balance
- Each model is built as a pipeline: preprocess → model
- Evaluation metrics:
  - ROC-AUC: overall discrimination
  - PR AUC: more sensitive to class imbalance
  - Confusion matrix + classification report: threshold-dependent view
- Best model selected by ROC-AUC; used to score all rows and create PDs

### Risk Metrics
- Compute PD for each borrower
- LGD: select a constant in the sidebar (or extend with a column)
- EAD: from selected column or constant
- EL = PD × LGD × EAD per borrower
- Risk buckets based on PD thresholds (configurable in code)

### Stress Testing
- Apply shocks like +3% interest rate, -2% GDP growth
- PD is transformed via a log-odds shift:
  - logit(PD_stressed) = logit(PD) + a × d(interest) + b × d(GDP)
  - Defaults: a=3.0, b=-5.0 (worse if rates increase or GDP falls)
- Compare base vs stressed averages and portfolio EL

### Portfolio View and Reporting
- Filters by `grade` and `purpose`
- Risk distribution (pie chart) and Top 10 riskiest loans
- Export:
  - Excel: portfolio and top-10 tables
  - PDF: compact summary of PD and EL (base and stressed)

### Common Pitfalls and How the App Handles Them
- Single-class target: the app prevents training and asks you to infer from `loan_status` or choose a valid 0/1 column
- Accidental selection of `loan_status` as numeric target: app excludes it from manual target list
- LGD type errors: `expected_loss` now accepts scalar or series LGD
- Missing EAD: choose a constant or `loan_amnt`

### How to Explain in an Interview (Short Narrative)
- Problem: Predict default risk to manage portfolio losses and capital
- Data: LendingClub-like loans; features include `grade`, `int_rate`, `dti`, income, and loan purpose
- Method: Clean and encode features, train baseline (Logistic), nonlinear (RF), and boosted trees (XGB)
- Evaluation: ROC-AUC, PR AUC; select best model; show confusion matrix for interpretability
- Business Output: PD per borrower → EL using LGD and EAD; risk buckets for actionability
- Stress Testing: Simple macro shocks to illustrate sensitivity of PD/EL
- Dashboard & Reporting: Exec-friendly visuals and one-click exports
- Simplicity: Readable, modular code; sensible defaults; easy to extend (LGD/EAD modeling, calibration, time-based validation)

### How to Extend (Ideas)
- Time-based train/test splits by vintage
- Calibrated PDs and macro coefficients using historical data
- Separate LGD and EAD models
- Model persistence and versioned reporting
- Role-based access and audit logs

If you only have 60–90 seconds in the interview, use the narrative above, then dive into `app.py` and a single core module (e.g., `modeling.py`) for specifics when asked. 