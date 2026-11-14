"""Daily walk-forward rebuild: rolling-window pair selection, cointegration
AND-gate, and per-pair cointegration re-check for the walk-forward backtest.

Phase 1 of the walk-forward redesign (see
docs/superpowers/specs/2026-07-03-daily-walkforward-backtest-design.md).
Unlike execution.py's OR gate, a pair must pass BOTH Engle-Granger and
Johansen to be selected or to remain open.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from strategy.prescreen.marketcap import market_cap_filter
from strategy.prescreen.sector import sector_pairs
from strategy.prescreen.correlation import add_pearson_correlation, filter_by_correlation
from strategy.prescreen.ssd import top_pairs_by_sector
from strategy.cointegration.engle_granger import engle_granger_test
from strategy.cointegration.johannsen import johansen_test
from strategy.ou import add_ou_metrics, filter_by_ou
import config

ZSCORE_WINDOW = config.WINDOW

WALKFORWARD_WINDOW_DAYS = 500
MIN_COINTEGRATION_OBS = 500


def rolling_window(price_panel, end_date, window_days=WALKFORWARD_WINDOW_DAYS):
    """Trailing `window_days` rows of `price_panel` ending on/before `end_date`."""
    end_pos = price_panel.index.searchsorted(pd.Timestamp(end_date), side="right")
    start_pos = max(0, end_pos - window_days)
    return price_panel.iloc[start_pos:end_pos]


def _test_pair_cointegration(args):
    """Worker: EG + Johansen on one pair's aligned price arrays.

    Runs in a separate process (ProcessPoolExecutor), so args/return must be
    plain picklable data -- no DataFrames.
    """
    x, y, min_obs = args
    if len(x) < min_obs:
        return False, np.nan, np.nan
    try:
        eg_ok, _, alpha, beta = engle_granger_test(x, y)
    except Exception:
        return False, np.nan, np.nan
    try:
        _, johansen_ok, _, _ = johansen_test(np.column_stack([x, y]))
    except Exception:
        johansen_ok = False
    return bool(eg_ok and johansen_ok), alpha, beta


def add_cointegration_and_gate(pairs_df, price_df, min_obs=MIN_COINTEGRATION_OBS, max_workers=None):
    """Append eg_alpha/eg_beta/both_cointegrated, testing every pair in parallel.

    A pair is `both_cointegrated=True` only if it passes BOTH Engle-Granger
    and Johansen on the aligned price series in `price_df` -- unlike
    execution.py's OR gate.
    """
    jobs = []
    for a, b in pairs_df[["stock_1", "stock_2"]].itertuples(index=False):
        s = pd.concat([price_df[a], price_df[b]], axis=1).dropna()
        jobs.append((s.iloc[:, 0].to_numpy(dtype=float), s.iloc[:, 1].to_numpy(dtype=float), min_obs))

    if jobs:
        with ProcessPoolExecutor(max_workers=max_workers or os.cpu_count()) as ex:
            results = list(ex.map(_test_pair_cointegration, jobs))
    else:
        results = []

    out = pairs_df.copy()
    out["both_cointegrated"] = [r[0] for r in results]
    out["eg_alpha"] = [r[1] for r in results]
    out["eg_beta"] = [r[2] for r in results]
    return out


def rebuild_candidates(price_window, shares_outstanding, sic_map, min_obs=MIN_COINTEGRATION_OBS, max_workers=None):
    """Full selection pipeline on one rolling price window -> fresh candidates.

    Mirrors execution.run()'s pipeline (market cap -> sector pairs ->
    correlation -> SSD -> cointegration -> OU) but with the AND cointegration
    gate instead of OR, and config.OU_MAX_HALF_LIFE applied via filter_by_ou.
    Every row's eg_alpha/eg_beta is fit fresh on this window.
    """
    prices = market_cap_filter(price_window, shares_outstanding)

    pairs = sector_pairs(prices, sic_map)
    pairs = add_pearson_correlation(pairs, prices)
    pairs = filter_by_correlation(pairs)
    candidates = top_pairs_by_sector(pairs, prices)

    candidates = add_cointegration_and_gate(candidates, prices, min_obs=min_obs, max_workers=max_workers)
    candidates = candidates[candidates["both_cointegrated"]].reset_index(drop=True)

    candidates = add_ou_metrics(candidates, prices)
    candidates = filter_by_ou(candidates)
    return candidates


def recheck_pair(price_window, stock_1, stock_2, min_obs=MIN_COINTEGRATION_OBS):
    """Independently re-test one held pair's cointegration on the current window.

    Returns (still_cointegrated, alpha, beta). Used to force-close a position
    the moment its pair loses cointegration, and to roll its hedge ratio
    forward while it remains cointegrated.
    """
    s = pd.concat([price_window[stock_1], price_window[stock_2]], axis=1).dropna()
    x, y = s.iloc[:, 0].to_numpy(dtype=float), s.iloc[:, 1].to_numpy(dtype=float)
    return _test_pair_cointegration((x, y, min_obs))


def current_zscore(price_window, stock_1, stock_2, alpha, beta, window=ZSCORE_WINDOW):
    """Latest rolling z-score for one pair's spread within `price_window`.

    Same math as strategy.trade_signal.add_zscore, but operates directly on
    a price-window slice and a specific (possibly freshly re-fit) alpha/beta
    instead of a whole candidate table.
    """
    s = pd.concat([price_window[stock_1], price_window[stock_2]], axis=1).dropna()
    if len(s) < window or pd.isna(alpha) or pd.isna(beta):
        return float("nan")
    spread = s.iloc[:, 1] - (alpha + beta * s.iloc[:, 0])
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    z = (spread.iloc[-1] - mean.iloc[-1]) / std.iloc[-1]
    return float(z) if pd.notna(z) else float("nan")
