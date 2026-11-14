"""Day-by-day OOS portfolio simulation.

Reuses the live decision and sizing logic (`decide_action`, `compute_qty`). A
z-score seen at close[t] is acted on at close[t+1]. Hedge ratio is static (the
pair's Engle-Granger beta). Capital is allocated across the pairs open or
entering each day either equally or by inverse-vol risk parity
(`p.alloc_scheme`), with an optional per-stock exposure cap (`p.max_stock_frac`).
Positions still open on the last OOS day are closed there.
"""

import numpy as np
import pandas as pd

from interface.brokerapi.trading import (
    decide_action, compute_qty,
    ACTION_EXIT, ACTION_ENTER_SHORT_Y, ACTION_ENTER_LONG_Y,
)
from strategy.backtest.bt_signal import pair_id


def _weights(active, d, vol, p):
    """Portfolio weights (summing to 1) over the active pair set for date `d`.

    "equal": every open-or-entering pair gets 1/N (the baseline dynamic split).
    "risk_parity": weight proportional to 1/trailing-vol, so each pair contributes
    roughly equal risk. Pairs with no vol estimate yet fall back to the median.
    """
    n = len(active)
    if n == 0:
        return {}
    if p.alloc_scheme != "risk_parity" or vol is None:
        return {pid: 1.0 / n for pid in active}

    vals = {pid: (vol.at[d, pid] if pid in vol.columns else np.nan) for pid in active}
    finite = [v for v in vals.values() if np.isfinite(v) and v > 0]
    fallback = float(np.median(finite)) if finite else np.nan
    inv = {}
    for pid, v in vals.items():
        v = v if (np.isfinite(v) and v > 0) else fallback
        inv[pid] = 1.0 / v if (v and np.isfinite(v)) else 0.0
    tot = sum(inv.values())
    if tot <= 0:
        return {pid: 1.0 / n for pid in active}
    return {pid: w / tot for pid, w in inv.items()}


def _stock_cap(alloc, s1, s2, beta, price_x, price_y, positions, px, d, eq, p):
    """Shrink `alloc` so neither leg pushes a stock's gross notional past the cap.

    Cap is `max_stock_frac` of equity per stock (0 disables). Prevents a name that
    appears in several pairs (e.g. BKH in 3) from dominating portfolio exposure.
    """
    if not getattr(p, "max_stock_frac", 0.0):
        return alloc
    denom = price_y + beta * price_x
    if denom <= 0:
        return alloc
    frac = {s1: beta * price_x / denom, s2: price_y / denom}   # leg share of this alloc
    existing = {s1: 0.0, s2: 0.0}
    for pos in positions.values():
        for stk, qty in ((pos["s1"], pos["qx"]), (pos["s2"], pos["qy"])):
            if stk in existing:
                existing[stk] += abs(qty) * float(px.at[d, stk])
    cap = p.max_stock_frac * eq
    for stk in (s1, s2):
        f = frac[stk]
        if f > 0:
            alloc = min(alloc, max(0.0, (cap - existing[stk]) / f))
    return alloc


def _transact(cash, dq, price, cost):
    """Trade `dq` signed shares at `price`; return new cash (`cost` = per-leg rate)."""
    return cash - dq * price - cost * abs(dq) * price


def _close(cash, pos, price_x, price_y, cost):
    """Close a position; return (new_cash, realized_pnl)."""
    cash = _transact(cash, -pos["qx"], price_x, cost)
    cash = _transact(cash, -pos["qy"], price_y, cost)
    pnl = (pos["qx"] * (price_x - pos["px"]) + pos["qy"] * (price_y - pos["py"])
           - cost * (abs(pos["qx"]) * (price_x + pos["px"])
                     + abs(pos["qy"]) * (price_y + pos["py"])))
    return cash, pnl


def run(pairs, panel, z, p, vol=None):
    """Simulate the pairs over the OOS window. Returns equity, open_counts, trades.

    `vol` is an optional date x pair_id panel of trailing volatilities; when
    `p.alloc_scheme == "risk_parity"` it drives inverse-vol position sizing.
    """
    px = panel.ffill()
    meta = {pair_id(r.stock_1, r.stock_2): (r.stock_1, r.stock_2, float(r.eg_beta))
            for r in pairs.itertuples(index=False)}
    dates = [d for d in panel.index if d >= pd.Timestamp(p.oos_start)]

    cost = p.commission + p.slippage_bps / 1e4   # per-leg cost: commission + slippage
    cash = float(p.capital)
    positions, pending = {}, {}
    equity, open_counts, trades = {}, {}, []

    for d in dates:
        # 1. execute yesterday's decisions at today's close
        for pid, act in pending.items():
            s1, s2, beta = meta[pid]
            price_x, price_y = float(px.at[d, s1]), float(px.at[d, s2])
            if act[0] == "exit" and pid in positions:
                pos = positions.pop(pid)
                cash, pnl = _close(cash, pos, price_x, price_y, cost)
                trades.append({"pair": pid, "entry": pos["entry"], "exit": d,
                               "days": (d - pos["entry"]).days, "pnl": pnl, "reason": act[1]})
            elif act[0] == "enter" and pid not in positions:
                qx, qy = compute_qty(price_x, price_y, beta, act[2])
                if qx == 0 or qy == 0:
                    continue
                sx, sy = (qx, -qy) if act[1] == ACTION_ENTER_SHORT_Y else (-qx, qy)
                cash = _transact(cash, sx, price_x, cost)
                cash = _transact(cash, sy, price_y, cost)
                positions[pid] = {"s1": s1, "s2": s2, "qx": sx, "qy": sy,
                                  "px": price_x, "py": price_y, "entry": d}
        pending = {}

        # 2. mark to market
        held = sum(pos["qx"] * float(px.at[d, pos["s1"]]) + pos["qy"] * float(px.at[d, pos["s2"]])
                   for pos in positions.values())
        eq = cash + held
        equity[d], open_counts[d] = eq, len(positions)

        # 3. decide from today's z; split equity across pairs open-or-entering
        entering = []
        for pid in meta:
            zt = z.at[d, pid] if pid in z.columns else np.nan
            action = decide_action(zt, pid in positions, p.entry_z, p.exit_z, p.stoploss_z)
            if action == ACTION_EXIT:
                pending[pid] = ("exit", "stoploss" if abs(zt) >= p.stoploss_z else "reversion")
            elif action in (ACTION_ENTER_SHORT_Y, ACTION_ENTER_LONG_Y):
                entering.append((pid, action))
        active = list(positions.keys()) + [pid for pid, _ in entering]
        weights = _weights(active, d, vol, p)
        for pid, action in entering:
            s1, s2, beta = meta[pid]
            alloc = eq * weights.get(pid, 0.0)
            alloc = _stock_cap(alloc, s1, s2, beta,
                               float(px.at[d, s1]), float(px.at[d, s2]),
                               positions, px, d, eq, p)
            pending[pid] = ("enter", action, alloc)

    # 4. close whatever is still open on the final day
    d = dates[-1]
    for pid, pos in positions.items():
        cash, pnl = _close(cash, pos, float(px.at[d, pos["s1"]]), float(px.at[d, pos["s2"]]), cost)
        trades.append({"pair": pid, "entry": pos["entry"], "exit": d,
                       "days": (d - pos["entry"]).days, "pnl": pnl, "reason": "end_of_test"})

    return {"equity": pd.Series(equity), "open_counts": pd.Series(open_counts),
            "trades": pd.DataFrame(trades), "capital": float(p.capital)}
