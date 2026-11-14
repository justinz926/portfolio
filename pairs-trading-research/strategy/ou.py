import numpy as np
import pandas as pd
import statsmodels.api as sm

import config

# OU filter thresholds (in trading days). Tune as needed.
MIN_HALF_LIFE = config.OU_MIN_HALF_LIFE
MAX_HALF_LIFE = config.OU_MAX_HALF_LIFE


def calculate_ou_metrics(spread_series):
    """Fit an Ornstein-Uhlenbeck / AR(1) model to a spread and summarise it.

    Regresses spread_t on spread_{t-1}; the slope b gives the mean-reversion
    speed (kappa = -ln b) and half-life (ln 2 / kappa). Also reports the spread
    volatility and the current short-term movement (latest deviation from the
    mean in standard-deviation units).

    Returns a dict of metrics.
    """
    spread_series = pd.Series(spread_series).dropna()

    volatility = float(spread_series.std())
    mean = spread_series.mean()
    st_movement = (
        float((spread_series.iloc[-1] - mean) / volatility)
        if volatility > 0
        else np.nan
    )

    spread_today = spread_series.iloc[1:]
    spread_yesterday = sm.add_constant(spread_series.shift(1).dropna())
    model = sm.OLS(spread_today, spread_yesterday).fit()
    b = float(model.params.iloc[1])

    if b <= 0 or b >= 1:
        return {
            "b": b,
            "kappa": None,
            "half_life": None,
            "volatility": volatility,
            "st_movement": st_movement,
            "status": "Not mean-reverting",
        }

    kappa = -np.log(b)
    half_life = np.log(2) / kappa

    return {
        "b": b,
        "kappa": float(kappa),
        "half_life": float(half_life),
        "volatility": volatility,
        "st_movement": st_movement,
        "status": "Mean-reverting",
    }


def _pair_spread(price_df, stock_1, stock_2, alpha=None, beta=None):
    """OLS spread of a pair: stock_2 - (alpha + beta * stock_1).

    Reuses the Engle-Granger alpha/beta when supplied, otherwise fits the OLS
    hedge ratio directly from the aligned price series.
    """
    s = pd.concat([price_df[stock_1], price_df[stock_2]], axis=1).dropna()
    x = s.iloc[:, 0].values
    y = s.iloc[:, 1].values
    if alpha is None or beta is None or np.isnan(alpha) or np.isnan(beta):
        alpha, beta = np.linalg.lstsq(
            np.column_stack([np.ones(len(x)), x]), y, rcond=None
        )[0]
    return pd.Series(y - (alpha + beta * x), index=s.index)


def _pair_return_vol(price_df, stock_1, stock_2, beta, lookback):
    """Trailing volatility of the pair's per-$1-notional daily return.

    Mirrors the backtest's risk-parity sizing input (bt_signal.pair_return /
    vol_panel). A hedge-ratio position's P&L moves with the spread change (the
    alpha term cancels in the difference), so the return per dollar deployed is
    Delta(spread) / (price_y + beta * price_x); its std over the last `lookback`
    days is the sizing vol. This is a per-dollar P&L volatility -- unlike
    ou_volatility (the spread *level*'s std) -- so it is the right basis for
    inverse-vol position sizing. Causal: uses only past/current prices.
    """
    if beta is None or np.isnan(beta):
        return np.nan
    s = pd.concat([price_df[stock_1], price_df[stock_2]], axis=1).dropna()
    x, y = s.iloc[:, 0], s.iloc[:, 1]
    dspread = y.diff() - beta * x.diff()
    denom = (y + beta * x).where(lambda v: v > 0)
    ret = (dspread / denom).dropna()
    if len(ret) < 2:
        return np.nan
    return float(ret.tail(lookback).std())


def add_ou_metrics(pairs_df, price_df):
    """Append OU metrics for every candidate pair as new columns.

    Uses eg_alpha/eg_beta from the cointegration step when present. Adds
    ou_b, ou_kappa, ou_half_life, ou_volatility, ou_st_movement, ou_status, and
    ou_return_vol (per-dollar return vol used for inverse-vol position sizing).
    """
    metric_keys = ["b", "kappa", "half_life", "volatility", "st_movement", "status"]
    collected = {k: [] for k in metric_keys}
    return_vols = []

    for row in pairs_df.itertuples(index=False):
        alpha = getattr(row, "eg_alpha", None)
        beta = getattr(row, "eg_beta", None)
        spread = _pair_spread(price_df, row.stock_1, row.stock_2, alpha, beta)
        metrics = calculate_ou_metrics(spread)
        for k in metric_keys:
            collected[k].append(metrics[k])
        return_vols.append(
            _pair_return_vol(price_df, row.stock_1, row.stock_2, beta, config.SIZING_VOL_LOOKBACK)
        )

    out = pairs_df.copy()
    for k in metric_keys:
        out[f"ou_{k}"] = collected[k]
    out["ou_return_vol"] = return_vols
    return out


def filter_by_ou(pairs_df, min_half_life=MIN_HALF_LIFE, max_half_life=MAX_HALF_LIFE):
    """Keep mean-reverting pairs whose half-life is within [min, max] days."""
    keep = (
        (pairs_df["ou_status"] == "Mean-reverting")
        & (pairs_df["ou_half_life"] >= min_half_life)
        & (pairs_df["ou_half_life"] <= max_half_life)
    )
    return pairs_df[keep].reset_index(drop=True)
