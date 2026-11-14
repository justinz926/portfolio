"""Metrics, per-pair PnL decomposition, and plots for a backtest result."""

import os

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def metrics(result):
    eq, tr, cap = result["equity"], result["trades"], result["capital"]
    daily = eq.pct_change().dropna()
    dd = ((eq.cummax() - eq) / eq.cummax()).max()
    wins = tr[tr.pnl > 0]
    gross_loss = -tr.loc[tr.pnl <= 0, "pnl"].sum()
    return {
        "Total Return %": eq.iloc[-1] / cap * 100 - 100,
        "Sharpe": np.sqrt(TRADING_DAYS) * daily.mean() / daily.std() if daily.std() > 0 else 0.0,
        "Max Drawdown %": dd * 100,
        "Trades": len(tr),
        "Win Rate %": len(wins) / len(tr) * 100 if len(tr) else 0.0,
        "Profit Factor": wins.pnl.sum() / gross_loss if gross_loss > 0 else np.inf,
        "Avg Concurrent": result["open_counts"].mean(),
    }


def per_pair(result):
    """PnL decomposition: one row per pair (trades, total pnl, win rate)."""
    tr = result["trades"]
    return (tr.groupby("pair")
              .agg(trades=("pnl", "size"), pnl=("pnl", "sum"),
                   win_rate=("pnl", lambda s: (s > 0).mean() * 100))
              .sort_values("pnl"))


def print_report(result):
    print("\n=== metrics (OOS) ===")
    for k, v in metrics(result).items():
        print(f"    {k:16}: {v:,.2f}")
    pp = per_pair(result)
    print(f"\n=== per-pair PnL ({len(pp)} pairs traded) ===")
    print(pp.round(2).to_string())


def save(result, out_dir):
    """Write metrics.csv, trades.csv, per_pair.csv, and the equity/drawdown figure."""
    os.makedirs(out_dir, exist_ok=True)
    pd.Series(metrics(result)).to_csv(os.path.join(out_dir, "metrics.csv"))
    result["trades"].to_csv(os.path.join(out_dir, "trades.csv"), index=False)
    per_pair(result).to_csv(os.path.join(out_dir, "per_pair.csv"))
    plot_equity(result, path=os.path.join(out_dir, "equity_drawdown.png"))


def plot_equity(result, path=None):
    plt = _plt(path)
    eq = result["equity"]
    dd = (eq.cummax() - eq) / eq.cummax()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(eq.index, eq.values); a1.set_title("Equity"); a1.grid(True)
    a2.fill_between(dd.index, dd.values, 0, color="red", alpha=0.3); a2.set_title("Drawdown"); a2.grid(True)
    _finish(plt, fig, path)


def plot_pair(pairs, panel, p, pid, result=None, path=None):
    """Spread + z-score (with threshold lines and entry/exit markers) for one pair."""
    from strategy.backtest.bt_signal import pair_id, spread_zscore
    plt = _plt(path)
    row = next(r for r in pairs.itertuples(index=False) if pair_id(r.stock_1, r.stock_2) == pid)
    spread, z = spread_zscore(panel, row.stock_1, row.stock_2, row.eg_alpha, row.eg_beta, p.window)
    oos = z.index[z.index >= pd.Timestamp(p.oos_start)]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    a1.plot(oos, spread.loc[oos].values); a1.set_title(f"{pid} spread"); a1.grid(True)
    a2.plot(oos, z.loc[oos].values, color="black"); a2.set_title("z-score"); a2.grid(True)
    for lvl, c in [(p.entry_z, "red"), (-p.entry_z, "red"), (p.exit_z, "green"),
                   (-p.exit_z, "green"), (p.stoploss_z, "orange"), (-p.stoploss_z, "orange")]:
        a2.axhline(lvl, color=c, ls="--", lw=0.8)
    if result is not None:
        for t in result["trades"][result["trades"].pair == pid].itertuples(index=False):
            a2.axvline(t.entry, color="blue", lw=0.6)
            a2.axvline(t.exit, color="grey", lw=0.6)
    _finish(plt, fig, path)


def _plt(path):
    import matplotlib
    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _finish(plt, fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    else:
        plt.show()
