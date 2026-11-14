"""Windowed close-price panels for the backtest.

`formation_panel` is what pairs are selected on (2023-06 -> 2025-06); `oos_panel`
is what they are traded on (2025-07 -> 2026-07, plus a short warm-up tail so the
first OOS day has a full rolling z-window). Both read the local `price_cache`.
"""

import pandas as pd

import massive


def _panel(start, end):
    tidy = massive.load(start=pd.Timestamp(start), end=pd.Timestamp(end))
    return massive.panel(tidy, "close")


def formation_panel(p):
    """Universe-screened close panel for the formation window."""
    prices = _panel(p.formation_start, p.formation_end)
    prices = massive.filter_min_days(prices)
    return massive.filter_common_stock(prices)


def oos_panel(p):
    """Close panel for the OOS window plus a warm-up tail (past-only).

    The tail must seed both the z-window AND the risk-parity vol estimate before
    the first OOS day, so it spans max(2*window, vol_lookback) trading days
    (converted to calendar with a margin). Still past-only -- no look-ahead.
    """
    bars = max(2 * p.window, getattr(p, "vol_lookback", 0))
    tail_start = pd.Timestamp(p.oos_start) - pd.Timedelta(days=int(bars * 1.6) + 10)
    return _panel(tail_start, p.oos_end)
