import pandas as pd
import pytest

from strategy.backtest import bt_walkforward_engine


def _panel_with_jump_and_revert():
    """25 business days: flat spread for 20 days, a jump on day index 20
    (triggers entry), reverted back to flat on day index 21 (triggers exit).
    XXX is held constant so alpha/beta don't affect the spread's *level* in
    these tests -- only rebuild_fn/recheck_fn's return values are exercised.
    """
    dates = pd.bdate_range("2024-01-01", periods=25)
    xxx = [100.0] * 25
    yyy = [100.0] * 20 + [140.0] + [100.0] * 4
    return pd.DataFrame({"XXX": xxx, "YYY": yyy}, index=dates), dates


def _one_pair_candidates(beta=1.0, alpha=0.0):
    return pd.DataFrame({
        "stock_1": ["XXX"], "stock_2": ["YYY"],
        "eg_alpha": [alpha], "eg_beta": [beta],
    })


def _panel_for_break_persistence(day22_yyy=100.0, day23_yyy=100.0):
    """26 business days: flat spread for 20 days, a jump on day index 20
    (triggers entry), fill day at index 21 back at the entry baseline price,
    then two controllable post-entry days (index 22, 23) used to test the
    cointegration-break persistence/underwater rule in isolation. exit_z=0.0
    and stoploss_z=1e6 are used by the tests below to disable the normal
    z-based decision entirely, so only the cointegration-break path can act.
    """
    dates = pd.bdate_range("2024-01-01", periods=26)
    xxx = [100.0] * 26
    yyy = [100.0] * 20 + [140.0] + [100.0] + [day22_yyy, day23_yyy] + [day23_yyy] * 2
    return pd.DataFrame({"XXX": xxx, "YYY": yyy}, index=dates), dates


def test_enters_on_jump_and_exits_on_reversion_with_correct_sizing():
    panel, dates = _panel_with_jump_and_revert()
    call_count = {"n": 0}

    def fake_rebuild(window, shares_outstanding, sic_map):
        return _one_pair_candidates(beta=1.0)

    def fake_recheck(window, s1, s2):
        call_count["n"] += 1
        return True, 0.0, 1.0

    result = bt_walkforward_engine.run_walkforward_backtest(
        panel, shares_outstanding={}, sic_map={},
        oos_start=dates[20], oos_end=dates[22],
        initial_capital=10000, zscore_window=20,
        rebuild_fn=fake_rebuild, recheck_fn=fake_recheck,
    )

    trades = result["trades"]
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["exit_reason"] == "reversion"
    assert trade["qty_x"] == 50   # compute_qty(100, 100, beta=1.0, alloc=10000) -> (50, 50), long X
    assert trade["qty_y"] == -50  # short Y
    assert call_count["n"] >= 1   # recheck_fn was invoked for the held position


def test_cointegration_break_force_exits_when_persisted_and_underwater():
    # Break every day starting the day after entry. Streak reaches the
    # persistence threshold (2) on day22; the position is underwater there
    # (entered at 100/100 long X short Y, YYY jumps to 110 -> short leg
    # loses) so it force-exits, filled the following day.
    panel, dates = _panel_for_break_persistence(day22_yyy=110.0, day23_yyy=110.0)

    def fake_rebuild(window, shares_outstanding, sic_map):
        return _one_pair_candidates(beta=1.0)

    def fake_recheck(window, s1, s2):
        return False, float("nan"), float("nan")

    result = bt_walkforward_engine.run_walkforward_backtest(
        panel, shares_outstanding={}, sic_map={},
        oos_start=dates[20], oos_end=dates[23],
        initial_capital=10000, exit_z=0.0, stoploss_z=1e6, zscore_window=20,
        rebuild_fn=fake_rebuild, recheck_fn=fake_recheck,
    )

    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "cointegration_break"


def test_cointegration_break_does_not_force_exit_when_position_profitable():
    # Same persistent break, but YYY drops to 90 instead of rising -- the
    # short Y leg is now profitable. A persisted break on a profitable
    # position must NOT force-exit; it falls through to the (disabled here)
    # normal z-decision and is only closed by the end-of-test force-close.
    panel, dates = _panel_for_break_persistence(day22_yyy=90.0, day23_yyy=90.0)

    def fake_rebuild(window, shares_outstanding, sic_map):
        return _one_pair_candidates(beta=1.0)

    def fake_recheck(window, s1, s2):
        return False, float("nan"), float("nan")

    result = bt_walkforward_engine.run_walkforward_backtest(
        panel, shares_outstanding={}, sic_map={},
        oos_start=dates[20], oos_end=dates[22],
        initial_capital=10000, exit_z=0.0, stoploss_z=1e6, zscore_window=20,
        rebuild_fn=fake_rebuild, recheck_fn=fake_recheck,
    )

    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "end_of_test"
    assert trades.iloc[0]["pnl"] > 0


def test_cointegration_break_single_day_does_not_force_exit():
    # Only one recheck happens (oos_end is the fill day itself), so the
    # streak never reaches the persistence threshold -- no forced exit even
    # though the position would be underwater if checked.
    panel, dates = _panel_for_break_persistence(day22_yyy=110.0, day23_yyy=110.0)

    def fake_rebuild(window, shares_outstanding, sic_map):
        return _one_pair_candidates(beta=1.0)

    def fake_recheck(window, s1, s2):
        return False, float("nan"), float("nan")

    result = bt_walkforward_engine.run_walkforward_backtest(
        panel, shares_outstanding={}, sic_map={},
        oos_start=dates[20], oos_end=dates[21],
        initial_capital=10000, exit_z=0.0, stoploss_z=1e6, zscore_window=20,
        rebuild_fn=fake_rebuild, recheck_fn=fake_recheck,
    )

    trades = result["trades"]
    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "end_of_test"


def test_new_entries_use_freshly_rebuilt_beta_for_sizing():
    panel, dates = _panel_with_jump_and_revert()

    def fake_rebuild(window, shares_outstanding, sic_map):
        return _one_pair_candidates(beta=3.0)

    def fake_recheck(window, s1, s2):
        return True, 0.0, 3.0

    result = bt_walkforward_engine.run_walkforward_backtest(
        panel, shares_outstanding={}, sic_map={},
        oos_start=dates[20], oos_end=dates[21],
        initial_capital=10000, zscore_window=20,
        rebuild_fn=fake_rebuild, recheck_fn=fake_recheck,
    )

    trades = result["trades"]
    assert len(trades) == 1
    # compute_qty(100, 100, beta=3.0, alloc=10000): denom=400, qty_y=25, qty_x=75
    assert trades.iloc[0]["qty_x"] == 75
    assert trades.iloc[0]["qty_y"] == -25


def test_held_position_qty_not_resized_when_hedge_ratio_changes():
    panel, dates = _panel_with_jump_and_revert()

    def fake_rebuild(window, shares_outstanding, sic_map):
        return _one_pair_candidates(beta=1.0)  # entry beta

    def fake_recheck(window, s1, s2):
        return True, 0.0, 2.0  # hedge "rolls" to a different beta after entry

    result = bt_walkforward_engine.run_walkforward_backtest(
        panel, shares_outstanding={}, sic_map={},
        oos_start=dates[20], oos_end=dates[22],
        initial_capital=10000, zscore_window=20,
        rebuild_fn=fake_rebuild, recheck_fn=fake_recheck,
    )

    trades = result["trades"]
    assert len(trades) == 1
    # Entry sizing used beta=1.0 (compute_qty(100,100,1.0,10000) -> 50,50),
    # NOT beta=2.0 from the later recheck -- proves qty isn't resized.
    assert trades.iloc[0]["qty_x"] == 50
    assert trades.iloc[0]["qty_y"] == -50
