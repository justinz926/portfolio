"""Compare allocation schemes on the single-OOS baseline: equal vs risk-parity.

Selects pairs once, then re-simulates under each scheme so the only thing that
changes is position sizing. Runs at both 0 and 2.5 bps slippage.

    python -m strategy.backtest.bt_riskparity
"""

import os
import sys
import warnings
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
warnings.filterwarnings("ignore", message="Casting complex values")

from strategy.backtest import bt_data, bt_select, bt_signal, bt_engine, bt_report
from strategy.backtest.bt_run import Params


def sim(pairs, panel, p):
    z = bt_signal.zscore_panel(pairs, panel, p)
    vol = bt_signal.vol_panel(pairs, panel, p) if p.alloc_scheme == "risk_parity" else None
    return bt_report.metrics(bt_engine.run(pairs, panel, z, p, vol=vol))


def main():
    base = Params()
    print(f"selecting pairs (formation {base.formation_start} -> {base.formation_end})")
    pairs = bt_select.select_pairs(bt_data.formation_panel(base), base)
    panel = bt_data.oos_panel(base)
    print(f"{len(pairs)} pairs\n")

    schemes = [
        ("equal        ", dict(alloc_scheme="equal")),
        ("risk_parity  ", dict(alloc_scheme="risk_parity")),
        ("risk_parity+cap25", dict(alloc_scheme="risk_parity", max_stock_frac=0.25)),
    ]
    hdr = f"{'scheme':18} {'slip':>5} {'ret%':>8} {'sharpe':>7} {'maxDD%':>7} {'trades':>7}"
    print(hdr)
    print("-" * len(hdr))
    for slip in (0.0, 2.5):
        for name, kw in schemes:
            p = replace(base, slippage_bps=slip, **kw)
            m = sim(pairs, panel, p)
            print(f"{name:18} {slip:5.1f} {m['Total Return %']:8.2f} "
                  f"{m['Sharpe']:7.2f} {m['Max Drawdown %']:7.2f} {int(m['Trades']):7d}")
        print()


if __name__ == "__main__":
    main()
