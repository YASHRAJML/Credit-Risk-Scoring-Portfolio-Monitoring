from typing import Tuple
import numpy as np
import pandas as pd


def expected_loss(pd_series: pd.Series, lgd, ead_series: pd.Series) -> pd.Series:
    """Compute Expected Loss = PD × LGD × EAD per observation.

    - pd_series: PD values (0..1)
    - lgd: either a scalar float (0..1) or a Series aligned to pd_series
    - ead_series: exposure values (>= 0)
    """
    pd_clipped = pd.to_numeric(pd_series, errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0).astype(float)
    ead_nonneg = pd.to_numeric(ead_series, errors="coerce").fillna(0.0).clip(lower=0.0).astype(float)

    if np.isscalar(lgd):
        lgd_value = float(np.clip(lgd, 0.0, 1.0))
        lgd_aligned = pd.Series(lgd_value, index=pd_clipped.index, dtype=float)
    else:
        lgd_series = pd.to_numeric(pd.Series(lgd), errors="coerce").fillna(0.0)
        lgd_aligned = lgd_series.reindex(pd_clipped.index).fillna(0.0).clip(lower=0.0, upper=1.0).astype(float)

    return pd_clipped * lgd_aligned * ead_nonneg


def risk_bucket(pd_series: pd.Series, low_thr: float = 0.10, high_thr: float = 0.30) -> pd.Series:
    """Assign risk buckets based on PD thresholds.

    - Low: PD < low_thr
    - Medium: low_thr ≤ PD < high_thr
    - High: PD ≥ high_thr
    """
    bins = [-1.0, low_thr, high_thr, 1.01]
    labels = ["Low", "Medium", "High"]
    return pd.cut(pd_series.clip(0, 1), bins=bins, labels=labels, right=False)


def portfolio_summary(pd_series: pd.Series, el_series: pd.Series) -> Tuple[float, float]:
    """Return portfolio-level PD average and total EL."""
    avg_pd = float(pd_series.mean()) if len(pd_series) else 0.0
    total_el = float(el_series.sum()) if len(el_series) else 0.0
    return avg_pd, total_el 