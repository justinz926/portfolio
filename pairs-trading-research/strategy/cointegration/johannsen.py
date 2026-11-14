import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen, select_order

import config


def johansen_test(data, det_order=config.JOHANSEN_DET_ORDER, max_lags=config.JOHANSEN_MAX_LAGS):
    """Johansen cointegration test on a 2-column price array/DataFrame.

    Returns (johansen_result, cointegrated, hedge_ratio, speed) where
    cointegrated compares the trace statistic to the 95% critical value.
    """
    lag_result = select_order(data, maxlags=max_lags, deterministic="ci")  # maxlags <= n/10
    optimal_k = max(int(lag_result.bic), 1)  # bic is recommended for johansen

    johansen_result = coint_johansen(pd.DataFrame(data), det_order, optimal_k)

    # Hypothesis testing: r = 0
    trace_stat = johansen_result.trace_stat[0]
    critical_value_95 = johansen_result.trace_stat_crit_vals[0, 1]
    cointegrated = bool(trace_stat > critical_value_95)

    # Hedge ratio from the first cointegrating vector (eigvecs can be complex)
    vector = np.real_if_close(johansen_result.evec[:, 0]).real
    if vector[0] < 0:
        vector = -vector
    hedge_ratio = float(-vector[1] / vector[0])

    # Speed of mean reversion
    speed = float(np.real(johansen_result.eig[0]))

    return johansen_result, cointegrated, hedge_ratio, speed


def add_johansen(pairs_df, price_df):
    """Append Johansen cointegration results for every candidate pair.

    Parameters
    ----------
    pairs_df : candidate pairs with columns stock_1, stock_2.
    price_df : wide price panel from massive.py (index=date, columns=ticker).

    Returns
    -------
    A copy of pairs_df with columns johansen_cointegrated (True/False),
    johansen_hedge_ratio, johansen_speed.
    """
    cointegrated, hedges, speeds = [], [], []
    for a, b in pairs_df[["stock_1", "stock_2"]].itertuples(index=False):
        s = pd.concat([price_df[a], price_df[b]], axis=1).dropna()
        if len(s) < 500:
            cointegrated.append(False)
            hedges.append(np.nan)
            speeds.append(np.nan)
            continue
        try:
            _, c, hr, sp = johansen_test(s.values)
        except Exception:
            c, hr, sp = False, np.nan, np.nan
        cointegrated.append(c)
        hedges.append(hr)
        speeds.append(sp)

    out = pairs_df.copy()
    out["johansen_cointegrated"] = cointegrated
    out["johansen_hedge_ratio"] = hedges
    out["johansen_speed"] = speeds
    return out
