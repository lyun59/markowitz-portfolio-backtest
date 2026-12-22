import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def prices() -> pd.DataFrame:
    """Four synthetic stocks on business days, 2019-2021; "D" starts trading in July 2019."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2019-01-01", "2021-06-30")
    vol = np.array([0.010, 0.015, 0.020, 0.025])
    mu = np.array([0.0002, 0.0004, 0.0006, 0.0008])
    r = mu + vol * rng.standard_normal((len(idx), 4))
    p = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=list("ABCD"))
    p.loc[:"2019-06-30", "D"] = np.nan
    return p
