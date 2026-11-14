"""Portfolio-level walk-forward backtest: same day-by-day simulation as
bt_engine.run_backtest, but rebuilds the candidate universe and re-checks
every held pair's cointegration from scratch on every OOS trading day
(strategy/backtest/bt_walkforward.py), instead of trading one pair table
frozen at formation.

Reuses the live decision + sizing logic verbatim, same as bt_engine:
  - interface/brokerapi/trading.decide_action
  - interface/brokerapi/trading.compute_qty

Look-ahead guard is identical to bt_engine: a signal observed at close[t] is
acted on at close[t+1]. A position whose pair fails today's cointegration
recheck is force-closed the same way -- decided at close[t], filled at
close[t+1] -- rather than same-day, so cointegration_break exits obey the
same lag as every other exit.

Cointegration-break exits require the break to PERSIST for
`break_persistence_days` consecutive daily rechecks (default 2), and only
fire if the position is currently underwater (unrealized PnL < 0) once that
persistence threshold is met. A single noisy day failing the AND-gate does
not force an exit, and a break on a position that's currently profitable is
left to the normal z-based decision instead -- a smoke test on real data
showed cointegration_break exits firing on day one of any break, mostly on
positions where the divergence that triggered entry was still widening,
which made this exit reason lose money on ~75% of its trades.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import config
from interface.brokerapi.trading import (
    decide_action,
    compute_qty,
    ACTION_EXIT,
    ACTION_ENTER_SHORT_Y,
    ACTION_ENTER_LONG_Y,
)
from strategy.backtest import bt_data
from strategy.backtest.bt_run import Params

_DEFAULT_PARAMS = Params()
from strategy.backtest.bt_walkforward import (
    WALKFORWARD_WINDOW_DAYS,
    rolling_window,
    rebuild_candidates,
    recheck_pair,
    current_zscore,
    ZSCORE_WINDOW,
)


def _pair_id(stock_1, stock_2):
    return f"{stock_1}__{stock_2}"


def _transact(cash, delta_q, price, commission):
    """Apply one leg trade of signed delta_q shares at `price`; return new cash."""
    cash -= delta_q * price
    cash -= commission * abs(delta_q) * price
    return cash


DEFAULT_BREAK_PERSISTENCE_DAYS = 2


def run_walkforward_backtest(
    price_panel,
    shares_outstanding,
    sic_map,
    oos_start=pd.Timestamp(_DEFAULT_PARAMS.oos_start),
    oos_end=pd.Timestamp(_DEFAULT_PARAMS.oos_end),
    window_days=WALKFORWARD_WINDOW_DAYS,
    initial_capital=config.ALPACA_PORTFOLIO_VALUE,
    commission=_DEFAULT_PARAMS.commission,
    entry_z=config.ALPACA_ENTRY_Z,
    exit_z=config.ALPACA_EXIT_Z,
    stoploss_z=config.ALPACA_STOPLOSS_Z,
    zscore_window=ZSCORE_WINDOW,
    break_persistence_days=DEFAULT_BREAK_PERSISTENCE_DAYS,
    rebuild_fn=rebuild_candidates,
    recheck_fn=recheck_pair,
):
    """Simulate the OOS window, rebuilding pairs and hedge ratios every day.

    Returns dict with 'equity' (Series), 'trades' (DataFrame), 'open_counts'
    (Series of concurrent open pairs per day) -- same shape as
    bt_engine.run_backtest's result.
    """
    px = price_panel.ffill()
    dates = [d for d in price_panel.index if oos_start <= d <= oos_end]

    cash = float(initial_capital)
    positions = {}   # pid -> dict(stock_1, stock_2, qty_x, qty_y, entry_date, entry_z, px_entry, py_entry, alpha, beta)
    pending = {}      # pid -> dict(type="exit"/"enter", ...)
    equity_curve = {}
    open_counts = {}
    trades = []

    def price_ok(s1, s2, d):
        return not (pd.isna(px.at[d, s1]) or pd.isna(px.at[d, s2]))

    for d in dates:
        window = rolling_window(price_panel, d, window_days)

        # --- 1. Execute actions decided at the previous close, filling at close[d]
        for pid, act in pending.items():
            s1, s2 = act["stock_1"], act["stock_2"]
            if not price_ok(s1, s2, d):
                continue
            price_x, price_y = float(px.at[d, s1]), float(px.at[d, s2])

            if act["type"] == "exit" and pid in positions:
                p = positions.pop(pid)
                cash = _transact(cash, -p["qty_x"], price_x, commission)
                cash = _transact(cash, -p["qty_y"], price_y, commission)
                gross = p["qty_x"] * (price_x - p["px_entry"]) + p["qty_y"] * (price_y - p["py_entry"])
                comm = commission * (abs(p["qty_x"]) * (price_x + p["px_entry"])
                                     + abs(p["qty_y"]) * (price_y + p["py_entry"]))
                trades.append({
                    "pair": pid, "entry_date": p["entry_date"], "exit_date": d,
                    "days_held": (d - p["entry_date"]).days,
                    "entry_z": p["entry_z"], "exit_z": act.get("z", np.nan),
                    "qty_x": p["qty_x"], "qty_y": p["qty_y"],
                    "pnl": gross - comm, "exit_reason": act["reason"],
                })

            elif act["type"] == "enter" and pid not in positions:
                qty_x, qty_y = compute_qty(price_x, price_y, act["beta"], act["alloc"])
                if qty_x == 0 or qty_y == 0:
                    continue
                if act["side"] == ACTION_ENTER_SHORT_Y:      # z>0: long x, short y
                    sx, sy = qty_x, -qty_y
                else:                                         # z<0: short x, long y
                    sx, sy = -qty_x, qty_y
                cash = _transact(cash, sx, price_x, commission)
                cash = _transact(cash, sy, price_y, commission)
                positions[pid] = {
                    "stock_1": s1, "stock_2": s2, "qty_x": sx, "qty_y": sy,
                    "entry_date": d, "entry_z": act["z"],
                    "px_entry": price_x, "py_entry": price_y,
                    "alpha": act["alpha"], "beta": act["beta"],
                    "break_streak": 0,
                }
        pending = {}

        # --- 2. Mark to market at close[d]
        holdings_value = 0.0
        for p in positions.values():
            holdings_value += p["qty_x"] * float(px.at[d, p["stock_1"]])
            holdings_value += p["qty_y"] * float(px.at[d, p["stock_2"]])
        equity = cash + holdings_value
        equity_curve[d] = equity
        open_counts[d] = len(positions)

        # --- 3. Re-check every held pair's cointegration on today's window.
        #        A break must PERSIST for `break_persistence_days` consecutive
        #        rechecks, and the position must be underwater at that point,
        #        before it force-closes ahead of the normal z-based decision.
        #        A single noisy day, or a break on a currently-profitable
        #        position, falls through to the normal z-based decision below.
        exiting_pids = set()
        for pid, p in positions.items():
            still_ok, alpha, beta = recheck_fn(window, p["stock_1"], p["stock_2"])
            if still_ok:
                p["break_streak"] = 0
                p["alpha"], p["beta"] = alpha, beta   # rolling hedge; qty untouched
                continue

            p["break_streak"] += 1
            if p["break_streak"] < break_persistence_days:
                continue
            if not price_ok(p["stock_1"], p["stock_2"], d):
                continue
            price_x, price_y = float(px.at[d, p["stock_1"]]), float(px.at[d, p["stock_2"]])
            unrealized = p["qty_x"] * (price_x - p["px_entry"]) + p["qty_y"] * (price_y - p["py_entry"])
            if unrealized < 0:
                pending[pid] = {
                    "type": "exit", "reason": "cointegration_break",
                    "stock_1": p["stock_1"], "stock_2": p["stock_2"],
                }
                exiting_pids.add(pid)

        # --- 4. Rebuild the candidate universe fresh for today.
        candidates = rebuild_fn(window, shares_outstanding, sic_map)

        # --- 5. Decide actions for held (non-broken) positions from live z.
        for pid, p in positions.items():
            if pid in exiting_pids:
                continue
            z = current_zscore(window, p["stock_1"], p["stock_2"], p["alpha"], p["beta"], zscore_window)
            action = decide_action(z, True, entry_z, exit_z, stoploss_z)
            if action == ACTION_EXIT:
                reason = "stoploss" if abs(z) >= stoploss_z else "reversion"
                pending[pid] = {
                    "type": "exit", "reason": reason, "z": z,
                    "stock_1": p["stock_1"], "stock_2": p["stock_2"],
                }
                exiting_pids.add(pid)

        # --- 6. Decide new entries from today's freshly rebuilt candidates.
        entering = []
        for row in candidates.itertuples(index=False):
            pid = _pair_id(row.stock_1, row.stock_2)
            if pid in positions:
                continue
            z = current_zscore(window, row.stock_1, row.stock_2, row.eg_alpha, row.eg_beta, zscore_window)
            action = decide_action(z, False, entry_z, exit_z, stoploss_z)
            if action in (ACTION_ENTER_SHORT_Y, ACTION_ENTER_LONG_Y):
                entering.append((pid, row.stock_1, row.stock_2, action, z, row.eg_alpha, row.eg_beta))

        active = (len(positions) - len(exiting_pids)) + len(entering)
        alloc = equity / active if active else 0.0
        for pid, s1, s2, action, z, alpha, beta in entering:
            pending[pid] = {
                "type": "enter", "side": action, "alloc": alloc, "z": z,
                "alpha": alpha, "beta": beta, "stock_1": s1, "stock_2": s2,
            }

    # --- 7. Force-close any positions still open at the final OOS close.
    if dates:
        d = dates[-1]
        for pid, p in list(positions.items()):
            price_x, price_y = float(px.at[d, p["stock_1"]]), float(px.at[d, p["stock_2"]])
            gross = p["qty_x"] * (price_x - p["px_entry"]) + p["qty_y"] * (price_y - p["py_entry"])
            comm = commission * (abs(p["qty_x"]) * (price_x + p["px_entry"])
                                 + abs(p["qty_y"]) * (price_y + p["py_entry"]))
            trades.append({
                "pair": pid, "entry_date": p["entry_date"], "exit_date": d,
                "days_held": (d - p["entry_date"]).days, "entry_z": p["entry_z"],
                "exit_z": np.nan, "qty_x": p["qty_x"], "qty_y": p["qty_y"],
                "pnl": gross - comm, "exit_reason": "end_of_test",
            })
        positions.clear()

    return {
        "equity": pd.Series(equity_curve).sort_index(),
        "open_counts": pd.Series(open_counts).sort_index(),
        "trades": pd.DataFrame(trades),
        "initial_capital": float(initial_capital),
    }
