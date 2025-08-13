import numpy as np
import pandas as pd
from typing import Dict


def apply_macroeconomic_stress(pd_series: pd.Series, shocks: Dict[str, float]) -> pd.Series:
    """Apply simple macro shocks to PD via log-odds shift.

    shocks: dict like {"interest_rate_shift": +0.03, "gdp_growth_shift": -0.02}

    The transformation is:
      logit(PD_stress) = logit(PD) + a * d(interest) + b * d(gdp)
    with simple defaults a=3.0, b=-5.0 (worsening if rates up or GDP down).
    """
    pd_clipped = pd_series.clip(0.001, 0.999).astype(float)
    logit = np.log(pd_clipped / (1.0 - pd_clipped))

    a = 3.0
    b = -5.0
    di = float(shocks.get("interest_rate_shift", 0.0))
    dg = float(shocks.get("gdp_growth_shift", 0.0))

    stressed_logit = logit + a * di + b * dg
    stressed_pd = 1.0 / (1.0 + np.exp(-stressed_logit))
    return pd.Series(stressed_pd, index=pd_series.index) 