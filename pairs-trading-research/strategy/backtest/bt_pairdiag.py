"""Per-pair diagnostics: are the pairs profitable, or is portfolio construction the issue?

Runs on baseline_v0 (94 pairs, OOS 2025-07 -> 2026-06) at 0 slippage to isolate the
pair signal. Four diagnostics:
  1  per-pair expectancy + significance
  2  signal-predictive event study (does |z|>=2 predict reversion, cost/sizing-free)
  4  standalone-pair vs actual-portfolio Sharpe
  5  pair-return correlation + optimization ceiling (equal / inverse-vol / max-Sharpe)

    python -m strategy.backtest.bt_pairdiag
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
warnings.filterwarnings("ignore", message="Casting complex values")

from strategy.backtest import bt_engine, bt_run
from strategy.backtest.bt_signal import pair_id, spread_zscore
from strategy.backtest.bt_run import Params, RESULTS

TRADING_DAYS = 252


def _sharpe(returns):
    r = returns.dropna()
    return np.sqrt(TRADING_DAYS) * r.mean() / r.std() if r.std() > 0 else 0.0


# --- 1. per-pair expectancy + significance -------------------------------------
def expectancy(trades):
    g = trades.groupby("pair")["pnl"]
    tab = pd.DataFrame({
        "trades": g.size(), "pnl": g.sum(), "mean": g.mean(),
        "win_rate": g.apply(lambda s: (s > 0).mean() * 100),
        "t_stat": g.apply(lambda s: s.mean() / (s.std() / np.sqrt(len(s))) if len(s) > 1 and s.std() > 0 else np.nan),
    }).sort_values("pnl")

    n = len(tab)
    pooled = trades.pnl
    pooled_t = pooled.mean() / (pooled.std() / np.sqrt(len(pooled)))
    pos = tab.pnl > 0
    top5 = tab.pnl[tab.pnl > 0].sort_values().tail(5).sum() / tab.pnl[tab.pnl > 0].sum()
    print("\n=== 1. per-pair expectancy ===")
    print(f"    pairs traded            : {n}")
    print(f"    net-positive pairs      : {pos.sum()} ({pos.mean()*100:.0f}%)")
    print(f"    pairs with t-stat > 1   : {(tab.t_stat > 1).sum()} ({(tab.t_stat > 1).mean()*100:.0f}%)")
    print(f"    pooled per-trade t-stat : {pooled_t:.2f}   (mean pnl ${pooled.mean():.2f}, n={len(pooled)})")
    print(f"    top-5 pairs' share of gross wins : {top5*100:.0f}%")
    return tab


# --- 2. signal-predictive event study ------------------------------------------
def signal_event_study(pairs, panel, p, k=30):
    oos = pd.Timestamp(p.oos_start)
    pooled_pnl, pooled_hit, rows = [], [], []
    for r in pairs.itertuples(index=False):
        _, z = spread_zscore(panel, r.stock_1, r.stock_2, r.eg_alpha, r.eg_beta, p.window)
        z = z.reindex(panel.index)
        zv, idx = z.values, z.index
        ev_pnl, ev_hit = [], []
        for j in range(1, len(idx) - k):
            if idx[j] < oos or not np.isfinite(zv[j]) or not np.isfinite(zv[j - 1]):
                continue
            if abs(zv[j]) >= p.entry_z and abs(zv[j - 1]) < p.entry_z and np.isfinite(zv[j + k]):
                ev_pnl.append(np.sign(zv[j]) * (zv[j] - zv[j + k]))       # reversion pnl in z-units
                ev_hit.append(bool(np.any(np.abs(zv[j + 1:j + 1 + k]) <= p.exit_z)))
        if ev_pnl:
            rows.append({"pair": pair_id(r.stock_1, r.stock_2), "events": len(ev_pnl),
                         "mean_rev": np.mean(ev_pnl), "hit_rate": np.mean(ev_hit) * 100})
            pooled_pnl += ev_pnl
            pooled_hit += ev_hit
    a = np.array(pooled_pnl)
    print("\n=== 2. signal event study (|z|>=2 entry, k=30d forward, z-units) ===")
    print(f"    entry events (all pairs): {len(a)}")
    print(f"    mean reversion pnl      : {a.mean():.3f} z   pooled t-stat: {a.mean()/(a.std()/np.sqrt(len(a))):.2f}")
    print(f"    reversion hit-rate (|z|<={p.exit_z} within {k}d): {np.mean(pooled_hit)*100:.0f}%")
    return pd.DataFrame(rows).set_index("pair")


# --- 4 + 5. standalone returns, portfolio ladder, correlation ------------------
def pair_return_matrix(pairs, panel, z, p):
    cols = {}
    for i, r in enumerate(pairs.itertuples(index=False)):
        pid = pair_id(r.stock_1, r.stock_2)
        if pid not in z.columns:
            continue
        res = bt_engine.run(pairs.iloc[[i]], panel, z[[pid]], p)
        cols[pid] = res["equity"].pct_change()
    return pd.DataFrame(cols).dropna(how="all")


def portfolio_ladder(ret_matrix, actual_equity):
    R = ret_matrix.loc[:, ret_matrix.std() > 0].dropna(how="all").fillna(0.0)
    mu, cov = R.mean().values, R.cov().values

    eq_w = R.mean(axis=1)                                   # equal weight
    iv = 1.0 / R.std()
    iv_w = (R * (iv / iv.sum())).sum(axis=1)                # inverse-vol / risk parity
    ridge = cov + np.eye(len(cov)) * np.trace(cov) / len(cov) * 1e-2
    max_sharpe_daily = float(np.sqrt(max(mu @ np.linalg.solve(ridge, mu), 0)))  # ex-post ceiling

    corr = R.corr().values
    mean_corr = corr[np.triu_indices_from(corr, 1)].mean()

    print("\n=== 4 + 5. portfolio ladder (Sharpe) & correlation ===")
    print(f"    pairs with variance     : {R.shape[1]}   mean pairwise corr: {mean_corr:.2f}")
    print(f"    ACTUAL portfolio        : {_sharpe(actual_equity.pct_change()):.2f}")
    print(f"    equal-weight standalone : {_sharpe(eq_w):.2f}")
    print(f"    inverse-vol (risk parity): {_sharpe(iv_w):.2f}")
    print(f"    max-Sharpe CEILING (overfit): {max_sharpe_daily*np.sqrt(TRADING_DAYS):.2f}")
    return {"actual": _sharpe(actual_equity.pct_change()), "equal": _sharpe(eq_w),
            "inv_vol": _sharpe(iv_w), "ceiling": max_sharpe_daily * np.sqrt(TRADING_DAYS),
            "mean_corr": mean_corr}


def main():
    p = Params(slippage_bps=0.0, out_dir="pairdiag_base")
    pairs, panel, z, result = bt_run.main(p)

    tab = expectancy(result["trades"])
    ev = signal_event_study(pairs, panel, p)
    ladder = portfolio_ladder(pair_return_matrix(pairs, panel, z, p), result["equity"])

    out = os.path.join(RESULTS, "pairdiag")
    os.makedirs(out, exist_ok=True)
    tab.join(ev[["events", "mean_rev", "hit_rate"]]).to_csv(os.path.join(out, "per_pair.csv"))
    print(f"\n    per-pair table -> {out}/per_pair.csv")
    return tab, ev, ladder


if __name__ == "__main__":
    main()
