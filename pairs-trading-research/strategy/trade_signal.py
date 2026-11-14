import numpy as np
import pandas as pd

import config


def add_zscore(pairs_df, price_df, window=config.WINDOW):
    """Append current spread z-score for every candidate pair.

    Parameters
    ----------
    pairs_df : candidate pairs with columns stock_1, stock_2, eg_alpha, eg_beta.
    price_df : wide price panel from massive.py (index=date, columns=ticker).

    Returns
    -------
    A copy of pairs_df with column z_score (latest rolling z-score, NaN if
    insufficient history or missing hedge ratio).
    """
    zscores = []
    for a, b, alpha, beta in pairs_df[["stock_1", "stock_2", "eg_alpha", "eg_beta"]].itertuples(index=False):
        if pd.isna(alpha) or pd.isna(beta):
            zscores.append(np.nan)
            continue

        s = pd.concat([price_df[a], price_df[b]], axis=1).dropna()
        if len(s) < window:
            zscores.append(np.nan)
            continue

        spread = s.iloc[:, 1] - (alpha + beta * s.iloc[:, 0])
        mean = spread.rolling(window).mean()
        std = spread.rolling(window).std()
        z = (spread.iloc[-1] - mean.iloc[-1]) / std.iloc[-1]
        zscores.append(float(z) if pd.notna(z) else np.nan)

    out = pairs_df.copy()
    out["z_score"] = zscores
    return out



