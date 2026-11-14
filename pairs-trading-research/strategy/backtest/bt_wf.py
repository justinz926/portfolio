"""Walk-forward validation: rolling 2-year formation, semi-annual test folds.

Each fold re-selects pairs on its own 2-year formation window and trades the next
6 months -- the whole clean pipeline (bt_data/bt_select/bt_signal/bt_engine) run
once per fold with different date params. Folds are compounded into one 3-year
stitched equity curve. Slippage defaults to 0 here (per the walk-forward plan).

    python -m strategy.backtest.bt_wf
"""

import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import warnings
warnings.filterwarnings("ignore", message="Casting complex values")

from strategy.backtest import bt_data, bt_select, bt_signal, bt_engine, bt_report
from strategy.backtest.bt_run import Params, RESULTS
from strategy.backtest.bt_signal import pair_id

WF_START = "2023-07-01"   # first test day (2 yr after data start 2021-07)
WF_END = "2026-06-30"     # last test day
N_FOLDS = 6               # semi-annual
FORM_YEARS = 2


def make_folds(start=WF_START, end=WF_END, n=N_FOLDS, form_years=FORM_YEARS):
    """n equal test windows tiling [start, end]; each preceded by a rolling form_years formation."""
    edges = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1), periods=n + 1)
    folds = []
    for i in range(n):
        test_start = edges[i].normalize()
        test_end = (edges[i + 1] - pd.Timedelta(days=1)).normalize()
        form_end = test_start - pd.Timedelta(days=1)
        form_start = test_start - pd.DateOffset(years=form_years)
        folds.append((form_start, form_end, test_start, test_end))
    return folds


def run(base=Params(), folds=None):
    """Run every fold, compounding equity across folds. Returns (rows, stitched, pairs_by_fold)."""
    folds = folds or make_folds()
    rows, equity_chain, pairs_by_fold = [], [], []
    running = base.capital

    for i, (fs, fe, ts, te) in enumerate(folds, 1):
        p = replace(base, formation_start=str(fs.date()), formation_end=str(fe.date()),
                    oos_start=str(ts.date()), oos_end=str(te.date()),
                    capital=running, slippage_bps=0.0)
        print(f"[fold {i}] form {fs.date()}->{fe.date()}  test {ts.date()}->{te.date()}")
        pairs = bt_select.select_pairs(bt_data.formation_panel(p), p)
        panel = bt_data.oos_panel(p)
        z = bt_signal.zscore_panel(pairs, panel, p)
        vol = bt_signal.vol_panel(pairs, panel, p) if p.alloc_scheme == "risk_parity" else None
        result = bt_engine.run(pairs, panel, z, p, vol=vol)

        m = bt_report.metrics(result)
        rows.append({"fold": i, "form": f"{fs.date()}->{fe.date()}",
                     "test": f"{ts.date()}->{te.date()}", "pairs": len(pairs),
                     "return_%": m["Total Return %"], "sharpe": m["Sharpe"],
                     "maxDD_%": m["Max Drawdown %"], "trades": int(m["Trades"])})
        equity_chain.append(result["equity"])
        pairs_by_fold.append({pair_id(r.stock_1, r.stock_2) for r in pairs.itertuples(index=False)})
        running = float(result["equity"].iloc[-1])

    stitched = pd.concat(equity_chain)
    stitched = stitched[~stitched.index.duplicated(keep="first")].sort_index()
    return pd.DataFrame(rows), stitched, pairs_by_fold


def summarize(rows, stitched, pairs_by_fold, capital):
    daily = stitched.pct_change().dropna()
    total_ret = stitched.iloc[-1] / capital * 100 - 100
    sharpe = np.sqrt(252) * daily.mean() / daily.std() if daily.std() > 0 else 0.0
    maxdd = ((stitched.cummax() - stitched) / stitched.cummax()).max() * 100

    print("\n=== per-fold ===")
    print(rows.to_string(index=False))
    print("\n=== stitched full period (2023-07 -> 2026-06, compounded) ===")
    print(f"    Total Return %  : {total_ret:,.2f}")
    print(f"    Sharpe          : {sharpe:.2f}")
    print(f"    Max Drawdown %  : {maxdd:.2f}")
    print(f"    Folds positive  : {(rows['return_%'] > 0).sum()} / {len(rows)}")
    print(f"    Worst fold ret %: {rows['return_%'].min():.2f}")
    print(f"    Median fold Shp : {rows['sharpe'].median():.2f}")

    print("\n=== pair-set turnover (Jaccard overlap of consecutive folds) ===")
    for i in range(1, len(pairs_by_fold)):
        a, b = pairs_by_fold[i - 1], pairs_by_fold[i]
        jac = len(a & b) / len(a | b) if (a | b) else 0.0
        print(f"    fold {i}->{i+1}: overlap {jac:.0%}  ({len(a & b)} shared)")


def main(base=Params()):
    rows, stitched, pairs_by_fold = run(base)
    summarize(rows, stitched, pairs_by_fold, base.capital)

    out = os.path.join(RESULTS, "walkforward")
    os.makedirs(out, exist_ok=True)
    rows.to_csv(os.path.join(out, "folds.csv"), index=False)
    stitched.rename("equity").to_csv(os.path.join(out, "stitched_equity.csv"))
    bt_report.plot_equity({"equity": stitched}, path=os.path.join(out, "equity_drawdown.png"))
    print(f"\n    results -> {out}/")
    return rows, stitched


if __name__ == "__main__":
    main()
