### Key Financial Concepts

- **Probability of Default (PD)**: The likelihood that a borrower will miss required payments and default within a time horizon.
- **Loss Given Default (LGD)**: The percentage of exposure lost if a borrower defaults (1 - recovery rate). We use a simple constant assumption by default (e.g., 45%).
- **Exposure at Default (EAD)**: The amount at risk at the time of default. For installment loans, an approximation is the outstanding balance. We default to `loan_amnt` if more precise balances are not available.
- **Expected Loss (EL)**: The average loss expected from credit exposures.

[ EL ] = [ PD ] × [ LGD ] × [ EAD ]

- **Risk Buckets**: Categorizing borrowers by risk level using PD thresholds (e.g., Low < 10%, Medium 10–30%, High > 30%). Thresholds are configurable in the UI.
- **Stress Testing**: Assessing how PD and portfolio EL change under macroeconomic shocks (e.g., interest rate increase, GDP decline). We apply a simple log-odds shift to PD to reflect worse conditions.
- **ROC-AUC & PR AUC**: Model discrimination metrics. ROC-AUC measures true positive vs false positive trade-off; PR AUC focuses on precision/recall, helpful when defaults are rare.
- **Confusion Matrix & Classification Report**: Summaries of classification outcomes at a chosen threshold.

### LendingClub Columns (Common Examples)
- Identification: `id`, `member_id`
- Target (loan status): `loan_status` (e.g., "Fully Paid", "Charged Off", "Default", "Current", "Late (31-120 days)")
- Loan terms: `term`, `grade`, `sub_grade`, `int_rate`, `installment`, `loan_amnt`
- Borrower info: `emp_length`, `home_ownership`, `annual_inc`, `dti`
- Bureau behavior: `delinq_2yrs`, `open_acc`, `pub_rec`, `revol_util`
- Purpose: `purpose`

The app is resilient to missing columns and uses what it finds. 