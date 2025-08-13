# Credit Risk Scoring & Portfolio Monitoring

An end-to-end, interview-friendly Streamlit application that loads LendingClub-style data, performs EDA, builds PD models (Logistic Regression, Random Forest, XGBoost), calculates Expected Loss, runs simple macro stress tests, and generates Excel/PDF reports.

## Quickstart

1) Create a virtual environment

```bash
python -m venv .venv
.venv\\Scripts\\activate  # Windows
# source .venv/bin/activate  # macOS/Linux
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Run the app

```bash
streamlit run app.py
```

4) Load data
- Use the sidebar to upload a LendingClub-style CSV (Kaggle dataset works). If you don’t have it handy, the app can generate a small synthetic demo dataset.

## Features
- Data ingestion and preprocessing (missing values, encoding, scaling)
- EDA with interactive visuals
- PD modeling: Logistic Regression, Random Forest, and XGBoost
- Model evaluation: ROC-AUC, PR AUC, confusion matrix, classification report
- Risk metrics: Expected Loss = PD × LGD × EAD and risk bucketing
- Stress testing with simple macro shocks (interest rate, GDP)
- Portfolio monitoring dashboard with filters and “Top 10 Riskiest Loans”
- Automated Excel/PDF reporting

## Notes
- The app is intentionally not overly complex, suitable for demonstrating concepts clearly in interviews.
- If some LendingClub columns are missing, the app adapts and uses available ones.

## License
MIT 