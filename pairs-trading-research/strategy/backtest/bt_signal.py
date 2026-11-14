"""Spread and rolling z-score for the selected pairs.

Baseline signal: static hedge ratio (the frozen Engle-Granger alpha/beta from
selection) and a fixed-length rolling window -- same math as
`strategy.trade_signal.add_zscore`, but as a full time series over the OOS panel.
"""

import pandas as pd


def pair_id(a, b):
    return f"{a}__{b}"


def spread_zscore(panel, a, b, alpha, beta, window):
    """(spread, zscore) series for one pair, aligned on dates where both trade."""
    s = pd.concat([panel[a], panel[b]], axis=1).dropna()
    spread = s.iloc[:, 1] - (alpha + beta * s.iloc[:, 0])
    z = (spread - spread.rolling(window).mean()) / spread.rolling(window).std()
    return spread, z


def zscore_panel(pairs, panel, p):
    """Daily z-score for every pair -> wide date x pair_id frame."""
    cols = {}
    for a, b, alpha, beta in pairs[["stock_1", "stock_2", "eg_alpha", "eg_beta"]].itertuples(index=False):
        _, z = spread_zscore(panel, a, b, alpha, beta, p.window)
        cols[pair_id(a, b)] = z.reindex(panel.index)
    return pd.DataFrame(cols, index=panel.index)


def pair_return(panel, a, b, beta):
    """Daily return of a unit-notional dollar-neutral position on the pair.

    P&L of a hedge-ratio position is qty_y * Delta(spread) where the alpha term
    cancels in the difference, so Delta(spread) = Delta(y) - beta*Delta(x). Gross
    notional per share-unit is (price_y + beta*price_x), so the return per dollar
    deployed is Delta(spread) / (price_y + beta*price_x). Causal (no lookahead).
    """
    s = pd.concat([panel[a], panel[b]], axis=1).dropna()
    x, y = s.iloc[:, 0], s.iloc[:, 1]
    dspread = y.diff() - beta * x.diff()
    denom = (y + beta * x).where(lambda v: v > 0)
    return dspread / denom


def vol_panel(pairs, panel, p):
    """Trailing realised volatility of each pair's unit-notional return.

    Used for inverse-vol / risk-parity position sizing. The value at date d uses
    returns up to and including d; entries act on d+1, so there is no lookahead.
    """
    cols = {}
    for a, b, beta in pairs[["stock_1", "stock_2", "eg_beta"]].itertuples(index=False):
        r = pair_return(panel, a, b, beta)
        cols[pair_id(a, b)] = r.rolling(p.vol_lookback).std().reindex(panel.index)
    return pd.DataFrame(cols, index=panel.index)
