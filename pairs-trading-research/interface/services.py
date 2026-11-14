"""Backend services for the tkinter dashboard (no GUI imports)."""

from __future__ import annotations

import io
import os
import queue
import threading
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import pandas as pd

import config
from interface.brokerapi import trading as broker_trading
from massive import load, panel


@dataclass
class AccountSnapshot:
    equity: float = 0.0
    cash: float = 0.0
    buying_power: float = 0.0
    portfolio_value: float = 0.0
    day_pl: float = 0.0
    day_pl_pct: float = 0.0
    connected: bool = False
    error: str | None = None


@dataclass
class PositionRow:
    symbol: str
    qty: float
    side: str
    market_value: float
    avg_entry: float
    unrealized_pl: float
    unrealized_plpc: float


class AlpacaService:
    """Read-only Alpaca account and position data."""

    def __init__(self):
        self._trading_client = None
        self._data_client = None

    @staticmethod
    def has_keys() -> bool:
        return bool(os.environ.get("ALPACA_API_KEY") and os.environ.get("ALPACA_SECRET_KEY"))

    def _clients(self):
        if self._trading_client is None:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.trading.client import TradingClient

            api_key = os.environ["ALPACA_API_KEY"]
            secret_key = os.environ["ALPACA_SECRET_KEY"]
            self._trading_client = TradingClient(api_key, secret_key, paper=True)
            self._data_client = StockHistoricalDataClient(api_key, secret_key)
        return self._trading_client, self._data_client

    @property
    def trading_client(self):
        return self._clients()[0]

    @property
    def data_client(self):
        return self._clients()[1]

    def get_account(self) -> AccountSnapshot:
        if not self.has_keys():
            return AccountSnapshot(error="ALPACA_API_KEY / ALPACA_SECRET_KEY not set")
        try:
            acct = self.trading_client.get_account()
            equity = float(acct.equity or 0)
            last_equity = float(acct.last_equity or equity or 1)
            day_pl = equity - last_equity
            day_pl_pct = (day_pl / last_equity * 100) if last_equity else 0.0
            return AccountSnapshot(
                equity=equity,
                cash=float(acct.cash or 0),
                buying_power=float(acct.buying_power or 0),
                portfolio_value=float(acct.portfolio_value or equity),
                day_pl=day_pl,
                day_pl_pct=day_pl_pct,
                connected=True,
            )
        except Exception as exc:
            return AccountSnapshot(error=str(exc))

    def get_positions(self) -> list[PositionRow]:
        if not self.has_keys():
            return []
        try:
            positions = self.trading_client.get_all_positions()
        except Exception:
            return []
        rows = []
        for pos in positions:
            qty = float(pos.qty)
            rows.append(
                PositionRow(
                    symbol=pos.symbol,
                    qty=qty,
                    side="long" if qty > 0 else "short",
                    market_value=float(pos.market_value or 0),
                    avg_entry=float(pos.avg_entry_price or 0),
                    unrealized_pl=float(pos.unrealized_pl or 0),
                    unrealized_plpc=float(pos.unrealized_plpc or 0) * 100,
                )
            )
        return rows

    def position_qty_map(self) -> dict[str, float]:
        return {p.symbol: p.qty for p in self.get_positions()}


class PairPositionMatcher:
    """Map candidate pairs to Alpaca leg positions."""

    @staticmethod
    def leg_status(qty: float) -> str:
        if qty == 0:
            return "flat"
        return "long" if qty > 0 else "short"

    @classmethod
    def pair_status(cls, stock_1: str, stock_2: str, qty_map: dict[str, float]) -> str:
        q1 = qty_map.get(stock_1, 0.0)
        q2 = qty_map.get(stock_2, 0.0)
        if q1 == 0 and q2 == 0:
            return "flat"
        if q1 != 0 and q2 != 0:
            return "open"
        return "partial"

    @classmethod
    def pair_notional(cls, stock_1: str, stock_2: str, positions: list[PositionRow]) -> float:
        pos_map = {p.symbol: p for p in positions}
        total = 0.0
        for sym in (stock_1, stock_2):
            if sym in pos_map:
                total += abs(pos_map[sym].market_value)
        return total

    @classmethod
    def pair_unrealized_pl(cls, stock_1: str, stock_2: str, positions: list[PositionRow]) -> float:
        pos_map = {p.symbol: p for p in positions}
        total = 0.0
        for sym in (stock_1, stock_2):
            if sym in pos_map:
                total += pos_map[sym].unrealized_pl
        return total

    @classmethod
    def orphan_legs(cls, candidates_df: pd.DataFrame, qty_map: dict[str, float]) -> list[dict]:
        """Symbols with open positions not part of any candidate pair."""
        if not qty_map:
            return []
        pair_tickers = set()
        if candidates_df is not None and not candidates_df.empty:
            pair_tickers |= set(candidates_df["stock_1"])
            pair_tickers |= set(candidates_df["stock_2"])
        orphans = []
        for sym, qty in qty_map.items():
            if qty != 0 and sym not in pair_tickers:
                orphans.append({"symbol": sym, "qty": qty})
        return orphans

    @classmethod
    def mapped_pairs(cls, candidates_df: pd.DataFrame, positions: list[PositionRow]) -> list[dict]:
        qty_map = {p.symbol: p.qty for p in positions}
        out = []
        for row in candidates_df.itertuples(index=False):
            status = cls.pair_status(row.stock_1, row.stock_2, qty_map)
            if status == "flat":
                continue
            out.append(
                {
                    "pair": f"{row.stock_1}/{row.stock_2}",
                    "stock_1": row.stock_1,
                    "stock_2": row.stock_2,
                    "status": status,
                    "notional": cls.pair_notional(row.stock_1, row.stock_2, positions),
                    "unrealized_pl": cls.pair_unrealized_pl(row.stock_1, row.stock_2, positions),
                    "z_score": getattr(row, "z_score", float("nan")),
                }
            )
        return out


def action_explanation(z: float, action: str, has_position: bool) -> str:
    if pd.isna(z):
        return "z-score unavailable"
    az = abs(z)
    if has_position:
        if action == broker_trading.ACTION_EXIT:
            if az <= config.ALPACA_EXIT_Z:
                return f"|z|={az:.2f} <= exit {config.ALPACA_EXIT_Z} — spread reverted"
            return f"|z|={az:.2f} >= stop {config.ALPACA_STOPLOSS_Z} — force exit"
        return f"|z|={az:.2f} between exit and stop — hold position"
    if action in broker_trading.ENTRY_ACTIONS:
        return f"|z|={az:.2f} >= entry {config.ALPACA_ENTRY_Z} — enter"
    return f"|z|={az:.2f} < entry {config.ALPACA_ENTRY_Z} — hold flat"


class CandidateService:
    """Load candidates and enrich with trade / position state."""

    def __init__(self, alpaca: AlpacaService | None = None):
        self.alpaca = alpaca or AlpacaService()
        self._price_panel: pd.DataFrame | None = None

    def load_candidates(self, path: str | None = None) -> pd.DataFrame:
        path = path or config.FINAL_OUTPUT
        if not os.path.exists(path):
            return pd.DataFrame()
        return pd.read_csv(path)

    def get_cached_prices(self, force_reload: bool = False) -> pd.DataFrame | None:
        if self._price_panel is not None and not force_reload:
            return self._price_panel
        try:
            self._price_panel = panel(load(), config.PRICE_FIELD)
            return self._price_panel
        except Exception:
            return None

    def enrich(
        self,
        candidates_df: pd.DataFrame,
        qty_map: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        if candidates_df.empty:
            return candidates_df.copy()

        if qty_map is None:
            qty_map = self.alpaca.position_qty_map() if self.alpaca.has_keys() else {}

        rows = []
        classified = []
        for row in candidates_df.itertuples(index=False):
            has_pos = (
                qty_map.get(row.stock_1, 0.0) != 0 or qty_map.get(row.stock_2, 0.0) != 0
            )
            action = broker_trading.decide_action(row.z_score, has_pos)
            classified.append((row, action))

        entry_candidates = [
            (r, a) for r, a in classified if a in broker_trading.ENTRY_ACTIONS
        ]
        selected, skipped_overlap = broker_trading.select_non_overlapping_entries(
            entry_candidates
        )
        selected_keys = {(r.stock_1, r.stock_2) for r, _ in selected}
        skipped_keys = {(r.stock_1, r.stock_2) for r, _ in skipped_overlap}
        alloc_map = {}
        for idx, (r, _) in enumerate(selected):
            allocs = broker_trading.z_weighted_allocations(selected)
            alloc_map[(r.stock_1, r.stock_2)] = allocs[idx] if idx < len(allocs) else 0.0

        for row, action in classified:
            key = (row.stock_1, row.stock_2)
            has_pos = (
                qty_map.get(row.stock_1, 0.0) != 0 or qty_map.get(row.stock_2, 0.0) != 0
            )
            trade_action = action
            if key in skipped_keys and action in broker_trading.ENTRY_ACTIONS:
                trade_action = "skip_overlap"

            d = row._asdict() if hasattr(row, "_asdict") else dict(zip(candidates_df.columns, row))
            d["abs_z"] = abs(row.z_score) if pd.notna(row.z_score) else float("nan")
            d["trade_action"] = trade_action
            d["position_status"] = PairPositionMatcher.pair_status(
                row.stock_1, row.stock_2, qty_map
            )
            d["target_allocation"] = alloc_map.get(key, 0.0)
            d["action_explanation"] = action_explanation(row.z_score, action, has_pos)
            rows.append(d)

        return pd.DataFrame(rows)

    def summary_stats(self, enriched: pd.DataFrame) -> dict:
        if enriched.empty:
            return {
                "candidate_count": 0,
                "entry_signals": 0,
                "selected_entries": 0,
                "skip_overlap": 0,
                "open_pairs": 0,
            }
        entry_mask = enriched["trade_action"].isin(broker_trading.ENTRY_ACTIONS)
        return {
            "candidate_count": len(enriched),
            "entry_signals": int(
                enriched["trade_action"].isin(broker_trading.ENTRY_ACTIONS).sum()
                + (enriched["trade_action"] == "skip_overlap").sum()
            ),
            "selected_entries": int(entry_mask.sum()),
            "skip_overlap": int((enriched["trade_action"] == "skip_overlap").sum()),
            "open_pairs": int((enriched["position_status"] == "open").sum()),
        }


@dataclass
class PipelineRunState:
    running: bool = False
    phase: str = "idle"
    message: str = ""
    log_lines: list[str] = field(default_factory=list)
    error: str | None = None
    finished_at: datetime | None = None


class _QueueWriter(io.TextIOBase):
    def __init__(self, q: queue.Queue, prefix: str = ""):
        self._q = q
        self._prefix = prefix
        self._buf = ""

    def write(self, s: str) -> int:
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self._q.put(("log", self._prefix + line))
        return len(s)

    def flush(self) -> None:
        if self._buf.strip():
            self._q.put(("log", self._prefix + self._buf.strip()))
            self._buf = ""


class PipelineRunner:
    """Run execution pipeline in a background thread."""

    def __init__(self):
        self.state = PipelineRunState()
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self.state.running

    def start(
        self,
        *,
        trade: bool | None = None,
        progress_callback: Callable[[str, str], None] | None = None,
    ):
        if self.state.running:
            return

        self.state = PipelineRunState(running=True, phase="starting", message="Starting...")
        self._thread = threading.Thread(
            target=self._run,
            kwargs={"trade": trade, "progress_callback": progress_callback},
            daemon=True,
        )
        self._thread.start()

    def poll_events(self) -> list[tuple]:
        events = []
        while True:
            try:
                events.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return events

    def _emit(self, kind: str, payload):
        self._queue.put((kind, payload))

    def _run(self, trade: bool | None, progress_callback: Callable | None):
        import execution

        def on_progress(phase: str, message: str):
            self.state.phase = phase
            self.state.message = message
            self._emit("progress", (phase, message))
            if progress_callback:
                progress_callback(phase, message)

        stdout_writer = _QueueWriter(self._queue)
        stderr_writer = _QueueWriter(self._queue, prefix="[stderr] ")

        try:
            with redirect_stdout(stdout_writer), redirect_stderr(stderr_writer):
                execution.run(trade=trade, progress_callback=on_progress)
            self._emit("done", None)
        except Exception as exc:
            self.state.error = str(exc)
            self._emit("error", str(exc))
        finally:
            stdout_writer.flush()
            stderr_writer.flush()
            self.state.running = False
            self.state.finished_at = datetime.now()
            self.state.phase = "idle"
            self._emit("finished", None)


def flatten_pair(alpaca: AlpacaService, stock_1: str, stock_2: str):
    """Close both legs of a pair via broker API."""
    broker_trading.exit_pair(alpaca.trading_client, stock_1, stock_2)
