import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.adfvalues import mackinnonp

import config

SIGNIFICANCE = config.EG_SIGNIFICANCE


def engle_granger_test(x, y, significance=SIGNIFICANCE):
    """Engle-Granger cointegration test for two price series.

    Regresses y on x, runs ADF on the residual spread, and converts the ADF
    statistic to a cointegration p-value via MacKinnon (N=2).

    Returns (cointegrated, pvalue, alpha, beta).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    alpha, beta = np.linalg.lstsq(
        np.column_stack([np.ones(len(x)), x]), y, rcond=None
    )[0]
    spread = y - (alpha + beta * x)
    stat = adfuller(spread, regression="n", autolag="aic")[0]
    pvalue = mackinnonp(stat, regression="c", N=2)
    return bool(pvalue < significance), float(pvalue), float(alpha), float(beta)


def add_engle_granger(pairs_df, price_df, significance=SIGNIFICANCE):
    """Append Engle-Granger cointegration results for every candidate pair.

    Parameters
    ----------
    pairs_df : candidate pairs with columns stock_1, stock_2.
    price_df : wide price panel from massive.py (index=date, columns=ticker).

    Returns
    -------
    A copy of pairs_df with columns eg_cointegrated (True/False), eg_pvalue,
    eg_alpha, eg_beta.
    """
    cointegrated, pvals, alphas, betas = [], [], [], []
    for a, b in pairs_df[["stock_1", "stock_2"]].itertuples(index=False):
        s = pd.concat([price_df[a], price_df[b]], axis=1).dropna()
        if len(s) < 500:
            cointegrated.append(False)
            pvals.append(np.nan)
            alphas.append(np.nan) 
            betas.append(np.nan)
            continue
        try:
            c, p, al, be = engle_granger_test(
                s.iloc[:, 0].values, s.iloc[:, 1].values, significance
            )
        except Exception:
            c, p, al, be = False, np.nan, np.nan, np.nan
        cointegrated.append(c)
        pvals.append(p)
        alphas.append(al)
        betas.append(be)

    out = pairs_df.copy()
    out["eg_cointegrated"] = cointegrated
    out["eg_pvalue"] = pvals
    out["eg_alpha"] = alphas
    out["eg_beta"] = betas
    return out
