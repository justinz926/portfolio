import numpy as np
import pandas as pd
import pytest

from strategy.backtest import bt_walkforward


def _panel(n=10):
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"AAA": range(n), "BBB": range(100, 100 + n)}, index=dates)


def test_rolling_window_returns_trailing_slice_ending_at_date():
    panel = _panel(10)
    end_date = panel.index[6]  # 7th day (0-indexed 6)

    window = bt_walkforward.rolling_window(panel, end_date, window_days=3)

    assert list(window.index) == list(panel.index[4:7])  # last 3 rows up to end_date inclusive


def test_rolling_window_clips_to_available_history_at_the_start():
    panel = _panel(10)
    end_date = panel.index[1]  # 2nd day: fewer than window_days rows exist before it

    window = bt_walkforward.rolling_window(panel, end_date, window_days=500)

    assert list(window.index) == list(panel.index[0:2])


def _cointegrated_panel(n=520, seed=0, half_life=5.0):
    # Large base offsets keep both series comfortably positive (and above
    # config.MARKET_CAP_THRESHOLD once multiplied by shares_outstanding in
    # the rebuild_candidates tests) despite the random walk's ~sqrt(n) drift.
    #
    # The spread AAA/BBB share (after the 2x hedge ratio) is an explicit
    # AR(1) process with a chosen half-life, so it lands inside
    # config.OU_MIN_HALF_LIFE/OU_MAX_HALF_LIFE (1-20 days) instead of being
    # near-white-noise (half-life ~0) or a random walk (never reverting).
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(0, 1, n))
    kappa = np.log(2) / half_life
    b = np.exp(-kappa)
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = b * spread[t - 1] + rng.normal(0, 0.5)
    x = 500 + common
    y = 1000 + 2.0 * common + spread
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"AAA": x, "BBB": y}, index=dates)


def _noncointegrated_panel(n=520, seed=1):
    rng = np.random.default_rng(seed)
    x = 500 + np.cumsum(rng.normal(0, 1, n))
    y = 500 + np.cumsum(rng.normal(0, 1, n))
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"AAA": x, "BBB": y}, index=dates)


def test_add_cointegration_and_gate_marks_cointegrated_pair_true():
    panel = _cointegrated_panel()
    pairs = pd.DataFrame({"stock_1": ["AAA"], "stock_2": ["BBB"]})

    out = bt_walkforward.add_cointegration_and_gate(pairs, panel, max_workers=1)

    assert out.loc[0, "both_cointegrated"] == True
    assert out.loc[0, "eg_beta"] == pytest.approx(2.0, abs=0.2)


def test_add_cointegration_and_gate_marks_noncointegrated_pair_false():
    panel = _noncointegrated_panel()
    pairs = pd.DataFrame({"stock_1": ["AAA"], "stock_2": ["BBB"]})

    out = bt_walkforward.add_cointegration_and_gate(pairs, panel, max_workers=1)

    assert out.loc[0, "both_cointegrated"] == False


def test_add_cointegration_and_gate_marks_false_below_min_obs():
    panel = _cointegrated_panel(n=50)
    pairs = pd.DataFrame({"stock_1": ["AAA"], "stock_2": ["BBB"]})

    out = bt_walkforward.add_cointegration_and_gate(pairs, panel, min_obs=500, max_workers=1)

    assert out.loc[0, "both_cointegrated"] == False
    assert pd.isna(out.loc[0, "eg_alpha"])


def test_recheck_pair_returns_true_and_hedge_for_cointegrated_pair():
    panel = _cointegrated_panel()

    still_ok, alpha, beta = bt_walkforward.recheck_pair(panel, "AAA", "BBB")

    assert still_ok is True
    assert beta == pytest.approx(2.0, abs=0.2)


def test_recheck_pair_returns_false_for_noncointegrated_pair():
    panel = _noncointegrated_panel()

    still_ok, alpha, beta = bt_walkforward.recheck_pair(panel, "AAA", "BBB")

    assert still_ok is False


def test_current_zscore_matches_hand_computed_value():
    # 19 zero-spread days then one jump day: z = (N-1)/sqrt(N) for N=20.
    dates = pd.bdate_range("2024-01-01", periods=20)
    xxx = [100.0] * 20
    yyy = [100.0] * 19 + [140.0]  # alpha=0, beta=1 -> spread = yyy - xxx
    panel = pd.DataFrame({"XXX": xxx, "YYY": yyy}, index=dates)

    z = bt_walkforward.current_zscore(panel, "XXX", "YYY", alpha=0.0, beta=1.0, window=20)

    expected = 19 / (20 ** 0.5)
    assert z == pytest.approx(expected, rel=1e-6)


def test_current_zscore_is_nan_when_window_exceeds_available_history():
    dates = pd.bdate_range("2024-01-01", periods=5)
    panel = pd.DataFrame({"XXX": [100.0] * 5, "YYY": [100.0] * 5}, index=dates)

    z = bt_walkforward.current_zscore(panel, "XXX", "YYY", alpha=0.0, beta=1.0, window=20)

    assert pd.isna(z)


def test_current_zscore_is_nan_when_alpha_or_beta_missing():
    dates = pd.bdate_range("2024-01-01", periods=25)
    panel = pd.DataFrame({"XXX": [100.0] * 25, "YYY": [100.0] * 25}, index=dates)

    z = bt_walkforward.current_zscore(panel, "XXX", "YYY", alpha=float("nan"), beta=1.0, window=20)

    assert pd.isna(z)


def test_rebuild_candidates_returns_cointegrated_mean_reverting_pair():
    panel = _cointegrated_panel()
    sic_map = {"AAA": "2000", "BBB": "2010"}
    shares_outstanding = {"AAA": 2e7, "BBB": 2e7}

    candidates = bt_walkforward.rebuild_candidates(
        panel, shares_outstanding, sic_map, max_workers=1
    )

    assert len(candidates) == 1
    row = candidates.iloc[0]
    assert {row["stock_1"], row["stock_2"]} == {"AAA", "BBB"}
    assert row["both_cointegrated"] == True
    assert 0 < row["ou_half_life"] <= 20


def test_rebuild_candidates_excludes_noncointegrated_pair():
    panel = _noncointegrated_panel()
    sic_map = {"AAA": "2000", "BBB": "2010"}
    shares_outstanding = {"AAA": 2e7, "BBB": 2e7}

    candidates = bt_walkforward.rebuild_candidates(
        panel, shares_outstanding, sic_map, max_workers=1
    )

    assert len(candidates) == 0
