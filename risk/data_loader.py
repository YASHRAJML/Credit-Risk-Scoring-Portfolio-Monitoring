import pandas as pd
import numpy as np
from typing import List, Tuple, Optional, Dict
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


DEFAULT_TARGET_COL = "default"


def generate_demo_data(num_rows: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """Generate a small synthetic LendingClub-like dataset for demo purposes.

    The synthetic target `default` has a logistic relationship with a few features
    and some noise, to resemble imbalanced default events.
    """
    rng = np.random.default_rng(random_state)
    grades = list("ABCDEFG")
    purposes = [
        "debt_consolidation",
        "credit_card",
        "home_improvement",
        "small_business",
        "major_purchase",
        "car",
    ]

    df = pd.DataFrame(
        {
            "loan_amnt": rng.integers(1000, 35000, size=num_rows),
            "int_rate": rng.normal(12.0, 4.0, size=num_rows).clip(5.0, 30.0),
            "annual_inc": rng.lognormal(mean=10.5, sigma=0.5, size=num_rows),
            "dti": rng.normal(16.0, 7.0, size=num_rows).clip(0, 45),
            "term": rng.choice(["36 months", "60 months"], size=num_rows, p=[0.7, 0.3]),
            "grade": rng.choice(grades, size=num_rows, p=[0.2, 0.2, 0.2, 0.15, 0.1, 0.08, 0.07]),
            "emp_length": rng.choice([
                "< 1 year",
                "1 year",
                "2 years",
                "3 years",
                "4 years",
                "5 years",
                "6 years",
                "7 years",
                "8 years",
                "9 years",
                "10+ years",
            ], size=num_rows),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], size=num_rows, p=[0.5, 0.4, 0.1]),
            "purpose": rng.choice(purposes, size=num_rows),
            "issue_d": pd.to_datetime("2016-01-01")
            + pd.to_timedelta(rng.integers(0, 365 * 3, size=num_rows), unit="D"),
        }
    )

    # Create a latent risk score using a few drivers
    grade_risk = df["grade"].map({
        "A": -2.0,
        "B": -1.3,
        "C": -0.7,
        "D": 0.0,
        "E": 0.6,
        "F": 1.2,
        "G": 1.8,
    }).astype(float)
    term_risk = (df["term"] == "60 months").astype(float) * 0.5
    dti_risk = (df["dti"] - 12.0) / 10.0
    rate_risk = (df["int_rate"] - 12.0) / 6.0
    inc_risk = -np.log(df["annual_inc"]) / 10.0

    logit = -2.0 + grade_risk + term_risk + dti_risk + rate_risk + inc_risk + rng.normal(0, 0.5, size=num_rows)
    pd_true = 1 / (1 + np.exp(-logit))
    df[DEFAULT_TARGET_COL] = rng.binomial(1, pd_true)

    # Emulate LendingClub-like loan_status for EDA mapping convenience
    df["loan_status"] = np.where(df[DEFAULT_TARGET_COL] == 1, "Charged Off", "Fully Paid")

    return df


def load_csv(path_or_buffer) -> pd.DataFrame:
    """Load CSV into DataFrame with basic parsing and dtype inference."""
    df = pd.read_csv(path_or_buffer, low_memory=False)
    return df


def infer_default_from_status(df: pd.DataFrame, status_col: str = "loan_status") -> pd.Series:
    """Map LendingClub-like loan statuses to a binary default indicator.

    Defaults if status is one of typical bad states. Current/fully paid treated as non-default.
    """
    if status_col not in df.columns:
        raise ValueError(f"Column '{status_col}' not found to infer default.")

    bad_statuses = {
        "Charged Off",
        "Default",
        "Late (31-120 days)",
        "Late (16-30 days)",
        "In Grace Period",
    }
    status = df[status_col].astype(str)
    default = status.isin(bad_statuses).astype(int)
    return default


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: trim column names, coerce numeric-like strings, and handle obvious outliers by capping."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # Common percentage fields
    for col in ["int_rate", "revol_util"]:
        if col in df.columns and df[col].dtype == object:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace("%", "", regex=False)
                .replace("nan", np.nan)
                .astype(float)
            )

    # Cap some skewed fields conservatively
    caps: Dict[str, float] = {"dti": 60.0, "int_rate": 36.0}
    for col, cap in caps.items():
        if col in df.columns:
            df[col] = df[col].astype(float).clip(lower=None, upper=cap)

    return df


def split_features(df: pd.DataFrame, target_col: str = DEFAULT_TARGET_COL) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Split dataframe into X, y and return lists of numeric and categorical columns.

    If target_col is missing, will attempt to infer from `loan_status`.
    """
    df = df.copy()
    if target_col not in df.columns:
        if "loan_status" in df.columns:
            df[target_col] = infer_default_from_status(df, "loan_status")
        else:
            raise ValueError(f"Target column '{target_col}' not found and 'loan_status' not available to infer.")

    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    # Drop obvious ID-like columns if present
    for col in ["id", "member_id"]:
        if col in X.columns:
            X = X.drop(columns=[col])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    return X, y, numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Create a ColumnTransformer with imputers, scaling, and one-hot encoding."""
    numeric_pipeline = (
        SimpleImputer(strategy="median"),
        StandardScaler(with_mean=True, with_std=True),
    )
    categorical_pipeline = (
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=True, with_std=True), numeric_cols),
            ("num_impute", SimpleImputer(strategy="median"), numeric_cols),
        ],
        remainder="passthrough",
        sparse_threshold=0.0,
    )

    # We want impute+scale for numeric and impute+one-hot for categoricals in correct order
    # To keep it simple and explicit, build a two-stage ColumnTransformer via pipelines is verbose.
    # Instead, compose using separate ColumnTransformer for each type via nested transformers.
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return preprocessor


# Local import to avoid polluting global namespace of module
from sklearn.pipeline import Pipeline  # noqa: E402  # isort: skip


def train_test_split_simple(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Simple stratified train/test split for classification."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y) 