import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from risk.data_loader import (
    generate_demo_data,
    load_csv,
    basic_clean,
    split_features,
    build_preprocessor,
    train_test_split_simple,
    infer_default_from_status,
    DEFAULT_TARGET_COL,
)
from risk.modeling import build_pipelines, evaluate_models, select_best_model_by_auc
from risk.metrics import expected_loss, risk_bucket, portfolio_summary
from risk.stress import apply_macroeconomic_stress
from risk.reporting import export_excel, export_pdf

st.set_page_config(page_title="Credit Risk Scoring & Portfolio Monitoring", layout="wide")

st.sidebar.title("Data Ingestion")
uploaded = st.sidebar.file_uploader("Upload LendingClub-style CSV", type=["csv"])
use_demo = st.sidebar.checkbox("Use demo synthetic dataset", value=True)

if uploaded is not None:
    df_raw = load_csv(uploaded)
else:
    if use_demo:
        df_raw = generate_demo_data(2000)
    else:
        st.warning("Upload a CSV or select the demo dataset in the sidebar.")
        st.stop()

# Cleaning
st.sidebar.subheader("Preprocessing Options")
lgd_default = st.sidebar.slider("LGD (Loss Given Default)", 0.0, 1.0, 0.45, 0.05)

st.write("## Dataset Snapshot")
with st.expander("Show raw head"):
    st.dataframe(df_raw.head())

# Basic clean
df = basic_clean(df_raw)

# Target/EAD selection to prevent missing-column errors
# Exclude 'loan_status' from manual numeric target selection to avoid all-zeros casting
manual_target_candidates = [c for c in df.columns if c != "loan_status"]
target_choice_options = ["<infer from loan_status>"] + manual_target_candidates
target_choice = st.sidebar.selectbox("Target column (0/1) or infer", target_choice_options, index=0)
status_choice = None
if target_choice == "<infer from loan_status>":
    if "loan_status" in df.columns:
        status_choice = st.sidebar.selectbox("Status column to infer default", ["loan_status"] + [c for c in df.columns if c != "loan_status"], index=0)
        try:
            df[DEFAULT_TARGET_COL] = infer_default_from_status(df, status_choice)
        except Exception as e:
            st.error(f"Could not infer target from '{status_choice}': {e}")
            st.stop()
    else:
        st.error("No binary target selected and 'loan_status' not found to infer. Please pick a target column in the sidebar.")
        st.stop()
else:
    if target_choice not in df.columns:
        st.error(f"Selected target column '{target_choice}' not found.")
        st.stop()
    # Ensure binary 0/1 ints
    df[DEFAULT_TARGET_COL] = pd.to_numeric(df[target_choice], errors="coerce").fillna(0).astype(int).clip(0, 1)

# EAD selection
ead_options = []
if "loan_amnt" in df.columns:
    ead_options.append("loan_amnt")
ead_options += [c for c in df.columns if c not in ead_options]
ead_options = ["<constant value>"] + ead_options
selected_ead = st.sidebar.selectbox("EAD column", ead_options, index=0)
constant_ead = st.sidebar.number_input("Constant EAD (if selected)", min_value=0, value=10000, step=1000)

# Target derivation if needed handled in split_features
X, y, num_cols, cat_cols = split_features(df, target_col=DEFAULT_TARGET_COL)

# Guard against single-class targets
unique_classes = y.dropna().unique()
if len(unique_classes) < 2:
    st.error("Target contains only one class. Please choose 'infer from loan_status' or a valid 0/1 target column. You can also try the demo dataset from the sidebar.")
    st.stop()

preprocessor = build_preprocessor(num_cols, cat_cols)

# Tabs
eda_tab, model_tab, stress_tab, portfolio_tab = st.tabs([
    "EDA",
    "Risk Modeling",
    "Stress Testing",
    "Portfolio View",
])

with eda_tab:
    st.subheader("Exploratory Data Analysis")
    col1, col2 = st.columns(2)
    if "grade" in df.columns and "loan_status" in df.columns:
        grade_default = df.groupby("grade")["loan_status"].apply(lambda s: (s == "Charged Off").mean()).reset_index(name="default_rate")
        fig = px.bar(grade_default, x="grade", y="default_rate", title="Default Rate by Grade")
        col1.plotly_chart(fig, use_container_width=True)

    if "purpose" in df.columns and "loan_status" in df.columns:
        purpose_default = df.groupby("purpose")["loan_status"].apply(lambda s: (s == "Charged Off").mean()).reset_index(name="default_rate")
        fig2 = px.bar(purpose_default.sort_values("default_rate", ascending=False), x="purpose", y="default_rate", title="Default Rate by Purpose")
        col2.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Distributions")
    cols_show = [c for c in ["loan_amnt", "int_rate", "annual_inc", "dti"] if c in df.columns]
    if cols_show:
        fig3 = px.histogram(df, x=cols_show[0], nbins=40, title=f"Distribution of {cols_show[0]}")
        st.plotly_chart(fig3, use_container_width=True)

with model_tab:
    st.subheader("Credit Risk Modeling (PD Prediction)")
    test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
    threshold = st.slider("Classification Threshold", 0.2, 0.8, 0.5, 0.05)

    X_train, X_test, y_train, y_test = train_test_split_simple(X, y, test_size=test_size)

    # Guard: ensure train and test each have at least 2 classes
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        st.error("Train/Test split resulted in a single class. Reduce the test size or adjust target selection.")
        st.stop()

    pipelines = build_pipelines(preprocessor)
    with st.spinner("Training models..."):
        results = evaluate_models(pipelines, X_train, X_test, y_train, y_test, threshold=threshold)

    # Metrics table
    metric_rows = []
    for name, res in results.items():
        metric_rows.append({"Model": name, "ROC-AUC": res["roc_auc"], "PR AUC": res["pr_auc"]})
    st.dataframe(pd.DataFrame(metric_rows).sort_values("ROC-AUC", ascending=False), use_container_width=True)

    # Select best
    best_name, best_pipe = select_best_model_by_auc(results)
    st.success(f"Best model: {best_name}")

    # Predictions on full data
    best_pd = best_pipe.predict_proba(X)[:, 1]
    df_model = df.copy()
    df_model["PD"] = best_pd
    df_model["LGD"] = lgd_default
    if selected_ead == "<constant value>":
        df_model["EAD"] = constant_ead
    else:
        df_model["EAD"] = pd.to_numeric(df_model.get(selected_ead, pd.Series(np.full(len(df_model), constant_ead))), errors="coerce").fillna(constant_ead)
    df_model["EL"] = expected_loss(df_model["PD"], df_model["LGD"], df_model["EAD"])
    df_model["RiskBucket"] = risk_bucket(df_model["PD"]).astype(str)

    with st.expander("Show confusion matrix and report for best model"):
        res = results[best_name]
        st.text("Confusion Matrix (test set)")
        st.write(res["confusion_matrix"])
        st.text("Classification Report (test set)")
        st.text(res["classification_report"])

    st.markdown("---")
    st.subheader("Risk Distribution")
    fig_rb = px.histogram(df_model, x="PD", color="RiskBucket", nbins=30, title="PD Distribution with Risk Buckets")
    st.plotly_chart(fig_rb, use_container_width=True)

    st.session_state["df_model"] = df_model

with stress_tab:
    st.subheader("Stress Testing")
    df_model = st.session_state.get("df_model")
    if df_model is None:
        st.info("Go to 'Risk Modeling' first to generate PDs.")
    else:
        col1, col2 = st.columns(2)
        di = col1.slider("Interest Rate Shock (absolute)", -0.05, 0.10, 0.03, 0.01)
        dg = col2.slider("GDP Growth Shock (absolute)", -0.05, 0.05, -0.02, 0.01)

        stressed_pd = apply_macroeconomic_stress(df_model["PD"], {"interest_rate_shift": di, "gdp_growth_shift": dg})
        df_stress = df_model.copy()
        df_stress["PD_Stressed"] = stressed_pd
        df_stress["EL_Stressed"] = expected_loss(df_stress["PD_Stressed"], df_stress["LGD"], df_stress["EAD"])

        avg_pd, total_el = portfolio_summary(df_model["PD"], df_model["EL"])
        avg_pd_s, total_el_s = portfolio_summary(df_stress["PD_Stressed"], df_stress["EL_Stressed"])

        st.metric("Avg PD (Base)", f"{avg_pd:.2%}")
        st.metric("Portfolio EL (Base)", f"${total_el:,.0f}")
        st.metric("Avg PD (Stressed)", f"{avg_pd_s:.2%}")
        st.metric("Portfolio EL (Stressed)", f"${total_el_s:,.0f}")

        fig_s = px.histogram(df_stress, x="PD_Stressed", nbins=30, title="Stressed PD Distribution")
        st.plotly_chart(fig_s, use_container_width=True)

        st.session_state["df_stress"] = df_stress

with portfolio_tab:
    st.subheader("Portfolio View")
    df_model = st.session_state.get("df_model")
    df_stress = st.session_state.get("df_stress")
    if df_model is None:
        st.info("Go to 'Risk Modeling' first to generate PDs.")
    else:
        # Filters
        selected_grade = st.multiselect("Filter Grade", sorted(df_model["grade"].dropna().unique().tolist()) if "grade" in df_model.columns else [])
        selected_purpose = st.multiselect("Filter Purpose", sorted(df_model["purpose"].dropna().unique().tolist()) if "purpose" in df_model.columns else [])

        df_view = df_model.copy()
        if selected_grade:
            df_view = df_view[df_view["grade"].isin(selected_grade)]
        if selected_purpose:
            df_view = df_view[df_view["purpose"].isin(selected_purpose)]

        # Risk distribution
        fig_risk = px.pie(df_view, names="RiskBucket", title="Risk Bucket Distribution")
        st.plotly_chart(fig_risk, use_container_width=True)

        # Top 10 riskiest loans
        st.subheader("Top 10 Riskiest Loans")
        cols_show = [c for c in ["PD", "EL", "loan_amnt", "int_rate", "grade", "purpose"] if c in df_view.columns]
        top10 = df_view.sort_values("PD", ascending=False).head(10)
        st.dataframe(top10[cols_show] if cols_show else top10.head(10), use_container_width=True)

        # Reporting
        st.markdown("---")
        st.subheader("Automated Reporting")
        if st.button("Download Excel Summary"):
            tables = {
                "Portfolio": df_view[[c for c in df_view.columns if c in ["PD", "EL", "loan_amnt", "grade", "purpose", "RiskBucket"]]].copy(),
                "Top10": top10[[c for c in top10.columns if c in ["PD", "EL", "loan_amnt", "grade", "purpose", "RiskBucket"]]].copy(),
            }
            excel_bytes = export_excel(tables)
            st.download_button("Save Excel", data=excel_bytes, file_name="portfolio_summary.xlsx")

        if st.button("Download PDF Summary"):
            if df_stress is None:
                avg_pd, total_el = portfolio_summary(df_view["PD"], df_view["EL"])
                text = f"Base Avg PD: {avg_pd:.2%}\nPortfolio EL: ${total_el:,.0f}"
            else:
                avg_pd, total_el = portfolio_summary(df_view["PD"], df_view["EL"])
                avg_pd_s, total_el_s = portfolio_summary(df_stress["PD_Stressed"], df_stress["EL_Stressed"])
                text = (
                    f"Base Avg PD: {avg_pd:.2%}\nPortfolio EL: ${total_el:,.0f}\n"
                    f"Stressed Avg PD: {avg_pd_s:.2%}\nStressed EL: ${total_el_s:,.0f}"
                )
            pdf_bytes = export_pdf({"Portfolio Summary": text})
            st.download_button("Save PDF", data=pdf_bytes, file_name="portfolio_summary.pdf")

st.sidebar.markdown("---")
st.sidebar.markdown("Helpful Docs")
st.sidebar.markdown("- Financial terms: see docs/Financial_Concepts.md")
st.sidebar.markdown("- Interview guide: see docs/Interview_Guide.md") 