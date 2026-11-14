"""Matplotlib chart builders for the pairs trading dashboard (no tkinter except embed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

import config


def _pair_spread_series(stock_1: str, stock_2: str, price_df: pd.DataFrame, alpha: float, beta: float):
    s = pd.concat([price_df[stock_1], price_df[stock_2]], axis=1).dropna()
    if s.empty:
        return pd.Series(dtype=float)
    spread = s.iloc[:, 1] - (alpha + beta * s.iloc[:, 0])
    spread.name = "spread"
    return spread


def _rolling_z(spread: pd.Series, window: int = config.WINDOW) -> pd.Series:
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return (spread - mean) / std


def spread_and_z_figure(
    pair_row,
    price_df: pd.DataFrame,
    window: int = config.WINDOW,
) -> Figure:
    """Spread series with rolling z-score and entry/exit/stop reference lines."""
    stock_1 = pair_row["stock_1"] if isinstance(pair_row, dict) else pair_row.stock_1
    stock_2 = pair_row["stock_2"] if isinstance(pair_row, dict) else pair_row.stock_2
    alpha = pair_row["eg_alpha"] if isinstance(pair_row, dict) else pair_row.eg_alpha
    beta = pair_row["eg_beta"] if isinstance(pair_row, dict) else pair_row.eg_beta

    fig, (ax_spread, ax_z) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    if price_df is None or stock_1 not in price_df.columns or stock_2 not in price_df.columns:
        ax_spread.set_title(f"{stock_1}/{stock_2} — no price data")
        fig.tight_layout()
        return fig

    if pd.isna(alpha) or pd.isna(beta):
        ax_spread.set_title(f"{stock_1}/{stock_2} — missing hedge ratio")
        fig.tight_layout()
        return fig

    spread = _pair_spread_series(stock_1, stock_2, price_df, alpha, beta)
    z = _rolling_z(spread, window)

    ax_spread.plot(spread.index, spread.values, color="#2563eb", linewidth=1.2, label="spread")
    ax_spread.axhline(spread.mean(), color="gray", linestyle="--", alpha=0.5, label="mean")
    ax_spread.set_ylabel("Spread")
    ax_spread.set_title(f"{stock_1}/{stock_2} spread & z-score")
    ax_spread.legend(loc="upper left", fontsize=8)
    ax_spread.grid(True, alpha=0.3)

    ax_z.plot(z.index, z.values, color="#7c3aed", linewidth=1.2, label="z")
    for level, color, label in [
        (config.ALPACA_ENTRY_Z, "#16a34a", f"entry ±{config.ALPACA_ENTRY_Z}"),
        (-config.ALPACA_ENTRY_Z, "#16a34a", None),
        (config.ALPACA_EXIT_Z, "#6b7280", f"exit ±{config.ALPACA_EXIT_Z}"),
        (-config.ALPACA_EXIT_Z, "#6b7280", None),
        (config.ALPACA_STOPLOSS_Z, "#dc2626", f"stop ±{config.ALPACA_STOPLOSS_Z}"),
        (-config.ALPACA_STOPLOSS_Z, "#dc2626", None),
    ]:
        ax_z.axhline(level, color=color, linestyle="--", alpha=0.7, label=label if label else None)
    ax_z.set_ylabel("Z-score")
    ax_z.set_xlabel("Date")
    ax_z.legend(loc="upper left", fontsize=7, ncol=2)
    ax_z.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def normalized_prices_figure(stock_1: str, stock_2: str, price_df: pd.DataFrame) -> Figure:
    """Both price series rebased to 1 at the first common observation."""
    fig, ax = plt.subplots(figsize=(10, 4))

    if price_df is None or stock_1 not in price_df.columns or stock_2 not in price_df.columns:
        ax.set_title("Normalized prices — no data")
        fig.tight_layout()
        return fig

    s = pd.concat([price_df[stock_1], price_df[stock_2]], axis=1).dropna()
    if s.empty:
        ax.set_title("Normalized prices — no overlapping data")
        fig.tight_layout()
        return fig

    norm = s / s.iloc[0]
    ax.plot(norm.index, norm.iloc[:, 0], label=stock_1, linewidth=1.2)
    ax.plot(norm.index, norm.iloc[:, 1], label=stock_2, linewidth=1.2)
    ax.set_title(f"Normalized prices: {stock_1} vs {stock_2}")
    ax.set_ylabel("Rebased to 1.0")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def z_score_bar_figure(candidates_df: pd.DataFrame, max_bars: int = 30) -> Figure:
    """Horizontal bar chart of |z_score| per pair, colored by trade zone."""
    fig, ax = plt.subplots(figsize=(8, max(4, min(max_bars, len(candidates_df)) * 0.25 + 1)))

    if candidates_df is None or candidates_df.empty or "z_score" not in candidates_df.columns:
        ax.set_title("Z-scores — no candidates")
        fig.tight_layout()
        return fig

    df = candidates_df.dropna(subset=["z_score"]).copy()
    df["abs_z"] = df["z_score"].abs()
    df = df.sort_values("abs_z", ascending=True).tail(max_bars)

    colors = []
    for z in df["z_score"]:
        az = abs(z)
        if az >= config.ALPACA_ENTRY_Z:
            colors.append("#16a34a")
        elif az >= config.ALPACA_STOPLOSS_Z:
            colors.append("#dc2626")
        else:
            colors.append("#9ca3af")

    labels = [f"{r.stock_1}/{r.stock_2}" for r in df.itertuples()]
    ax.barh(labels, df["z_score"], color=colors)
    ax.axvline(config.ALPACA_ENTRY_Z, color="#16a34a", linestyle="--", alpha=0.7, label=f"entry {config.ALPACA_ENTRY_Z}")
    ax.axvline(-config.ALPACA_ENTRY_Z, color="#16a34a", linestyle="--", alpha=0.7)
    ax.axvline(config.ALPACA_STOPLOSS_Z, color="#dc2626", linestyle="--", alpha=0.7, label=f"stop {config.ALPACA_STOPLOSS_Z}")
    ax.axvline(-config.ALPACA_STOPLOSS_Z, color="#dc2626", linestyle="--", alpha=0.7)
    ax.set_xlabel("Z-score")
    ax.set_title("Candidate z-scores")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def portfolio_summary_figure(positions, account) -> Figure:
    """Long vs short gross notional breakdown."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    long_notional = sum(abs(p.market_value) for p in positions if p.qty > 0)
    short_notional = sum(abs(p.market_value) for p in positions if p.qty < 0)
    gross = long_notional + short_notional

    if gross > 0:
        axes[0].bar(["Long", "Short"], [long_notional, short_notional], color=["#16a34a", "#dc2626"])
        axes[0].set_ylabel("Gross notional ($)")
        axes[0].set_title("Exposure by side")
    else:
        axes[0].text(0.5, 0.5, "No open positions", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("Exposure by side")

    if account and account.connected:
        labels = ["Equity", "Cash"]
        values = [account.equity, account.cash]
        axes[1].bar(labels, values, color=["#2563eb", "#6b7280"])
        axes[1].set_ylabel("$")
        axes[1].set_title("Account snapshot")
    else:
        axes[1].text(0.5, 0.5, "Alpaca not connected", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("Account snapshot")

    fig.tight_layout()
    return fig


def metrics_table_figure(pair_row) -> Figure:
    """Read-only metrics panel for a single pair."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axis("off")

    if isinstance(pair_row, pd.Series):
        data = pair_row.to_dict()
    elif isinstance(pair_row, dict):
        data = pair_row
    else:
        data = pair_row._asdict() if hasattr(pair_row, "_asdict") else {}

    skip = {"action_explanation"}
    lines = []
    for k, v in data.items():
        if k in skip:
            continue
        if isinstance(v, float):
            if pd.isna(v):
                lines.append(f"{k}: —")
            else:
                lines.append(f"{k}: {v:.4g}")
        else:
            lines.append(f"{k}: {v}")

    text = "\n".join(lines[:25])
    if len(lines) > 25:
        text += f"\n... (+{len(lines) - 25} more)"
    ax.text(0.02, 0.98, text, va="top", ha="left", fontsize=8, family="monospace", transform=ax.transAxes)
    ax.set_title("Pair metrics", fontsize=10)
    fig.tight_layout()
    return fig


def embed_figure(canvas_parent, figure: Figure):
    """Embed a matplotlib Figure in a tkinter widget; returns (canvas, toolbar optional)."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    canvas = FigureCanvasTkAgg(figure, master=canvas_parent)
    canvas.draw()
    widget = canvas.get_tk_widget()
    widget.pack(fill="both", expand=True)
    return canvas


def destroy_embedded(parent):
    """Remove all matplotlib canvases from a frame to avoid leaks."""
    for child in parent.winfo_children():
        child.destroy()
