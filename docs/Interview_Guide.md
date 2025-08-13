### How to Explain This Project in an Interview

- **Goal**: A clear, end-to-end credit risk analytics app: data ingestion → EDA → PD modeling → Expected Loss → stress testing → portfolio view → reporting.

### Architecture Overview
- **Streamlit UI (`app.py`)**: Four tabs (EDA, Risk Modeling, Stress Testing, Portfolio View) + reporting buttons.
- **Modular Core (`risk/` package)**:
  - `data_loader.py`: Load, clean, encode, scale. Returns feature matrix and target.
  - `modeling.py`: Train Logistic Regression, Random Forest, XGBoost; evaluate with ROC/PR/CM.
  - `metrics.py`: Expected Loss and risk bucketing utilities.
  - `stress.py`: Simple macro stress function adjusting PD via log-odds shift.
  - `reporting.py`: Generate Excel and PDF summaries for sharing.

### Key Talking Points
- **Data Quality**: Missing values handled via `SimpleImputer`; categorical via `OneHotEncoder`; scaling numeric features with `StandardScaler` for linear models.
- **Model Choice**: Start simple (Logistic Regression) + non-linear (Random Forest) + gradient boosting (XGBoost). Pick best by ROC-AUC; still show all comparisons.
- **Imbalanced Data**: Use `class_weight='balanced'` for Logistic Regression; evaluate with PR AUC and confusion matrix.
- **Business Metrics**: Compute EL = PD × LGD × EAD; show portfolio distribution and “Top 10 Riskiest Loans”.
- **Stress Testing**: Illustrate sensitivity to macro shocks with interpretable parameters. Emphasize it’s a framework; coefficients can be calibrated.
- **Simplicity**: Code is intentionally readable and not over-engineered. Trade-offs: single-pass preprocessing, modest hyperparameters, clear defaults.

### What I'd Improve with More Time
- Add robust feature definitions per LendingClub schema; add time-based validation (e.g., train on older vintages, test on newer).
- Calibrate stress coefficients using macro + historical performance.
- Persist trained models and version reports to object storage; add user auth.
- Add LGD/EAD modeling and lifetime expected credit loss. 