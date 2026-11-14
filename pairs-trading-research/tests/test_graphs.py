import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from interface import graphs
from interface.services import AccountSnapshot, PositionRow


def _synthetic_prices():
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    x = np.linspace(100, 110, 60) + np.random.default_rng(0).normal(0, 0.5, 60)
    y = 2 + 0.9 * x + np.random.default_rng(1).normal(0, 0.5, 60)
    return pd.DataFrame({"AAA": x, "BBB": y}, index=dates)


def test_spread_and_z_figure_builds():
    prices = _synthetic_prices()
    row = {"stock_1": "AAA", "stock_2": "BBB", "eg_alpha": 2.0, "eg_beta": 0.9}
    fig = graphs.spread_and_z_figure(row, prices)
    assert fig is not None
    assert len(fig.axes) == 2


def test_normalized_prices_figure_builds():
    prices = _synthetic_prices()
    fig = graphs.normalized_prices_figure("AAA", "BBB", prices)
    assert fig is not None


def test_z_score_bar_figure_builds():
    df = pd.DataFrame(
        {"stock_1": ["AAA", "CCC"], "stock_2": ["BBB", "DDD"], "z_score": [2.6, -0.4]}
    )
    fig = graphs.z_score_bar_figure(df)
    assert fig is not None


def test_portfolio_summary_figure_builds():
    positions = [
        PositionRow("AAA", 100, "long", 10000, 100, 50, 0.5),
        PositionRow("BBB", -50, "short", 8000, 160, -20, -0.2),
    ]
    account = AccountSnapshot(equity=100000, cash=20000, connected=True)
    fig = graphs.portfolio_summary_figure(positions, account)
    assert fig is not None
