"""Baseline pairs-trading backtest -- run end to end.

    python -m strategy.backtest.bt_run

Every knob is in PARAMS below. The pipeline is one straight line:
    formation panel -> select pairs -> OOS z-scores -> simulate -> report.
Pairs are re-selected every run (not frozen), so expect ~2 min of cointegration.
"""

import os
import sys
import warnings
from dataclasses import dataclass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# Johansen (statsmodels VECM) casts complex eigenvalues to real -- harmless, but noisy.
warnings.filterwarnings("ignore", message="Casting complex values")

from strategy.backtest import bt_data, bt_select, bt_signal, bt_engine, bt_report

RESULTS = os.path.join(os.path.dirname(__file__), "results")


@dataclass
class Params:
    # windows
    formation_start: str = "2023-06-30"
    formation_end: str = "2025-06-30"
    oos_start: str = "2025-07-01"
    oos_end: str = "2026-07-01"
    # selection (original strategy defaults; baseline keeps a pair only if BOTH
    # Engle-Granger AND Johansen agree)
    market_cap: float = 5e8
    corr_limit: float = 0.80
    top_n: int = 50
    eg_significance: float = 0.05
    hl_min: float = 1
    hl_max: float = 30
    # signal + trading (static beta, fixed window; thresholds fixed at baseline)
    window: int = 20
    entry_z: float = 2.0
    exit_z: float = 0.5
    stoploss_z: float = 3.0
    capital: float = 100_000
    commission: float = 0.0
    slippage_bps: float = 2.5   # per-leg slippage in basis points
    # portfolio construction
    alloc_scheme: str = "equal"     # "equal" (dynamic $-split) or "risk_parity" (inverse-vol)
    vol_lookback: int = 60          # trailing window for the risk-parity vol estimate
    max_stock_frac: float = 0.0     # per-stock gross-notional cap (fraction of equity; 0 = off)
    out_dir: str = "baseline_v0"   # results subfolder


PARAMS = Params()


def main(p=PARAMS):
    print("[1] selecting pairs (formation 2023-06 -> 2025-06)")
    pairs = bt_select.select_pairs(bt_data.formation_panel(p), p)
    if len(pairs) == 0:
        print("    no pairs selected -- stop.")
        return None

    print(f"[2] building OOS z-scores for {len(pairs)} pairs")
    panel = bt_data.oos_panel(p)
    z = bt_signal.zscore_panel(pairs, panel, p)
    vol = bt_signal.vol_panel(pairs, panel, p) if p.alloc_scheme == "risk_parity" else None

    print(f"[3] simulating OOS (2025-07 -> 2026-07)  [alloc: {p.alloc_scheme}]")
    result = bt_engine.run(pairs, panel, z, p, vol=vol)

    bt_report.print_report(result)

    out = os.path.join(RESULTS, p.out_dir)
    bt_report.save(result, out)
    top = bt_report.per_pair(result).index[-1]   # biggest-PnL pair, as a spread/z example
    bt_report.plot_pair(pairs, panel, p, top, result, path=os.path.join(out, f"pair_{top}.png"))
    print(f"\n    results + plots -> {out}/")
    return pairs, panel, z, result


if __name__ == "__main__":
    main()
