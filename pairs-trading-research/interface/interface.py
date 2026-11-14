"""Tkinter desktop dashboard for the pairs trading pipeline."""

from __future__ import annotations

import os
import sys
import tkinter as tk
from datetime import datetime, timedelta
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
import pandas as pd

import config
from interface import graphs
from interface.brokerapi import trading as broker_trading
from interface.services import (
    AlpacaService,
    CandidateService,
    PairPositionMatcher,
    PipelineRunner,
    flatten_pair,
)

PHASE_ORDER = [
    "starting",
    "download",
    "reference",
    "prescreen",
    "sector",
    "cointegration",
    "ou",
    "save",
    "trade",
    "done",
    "idle",
]


class TradingDashboardApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Pairs Trading Dashboard")
        self.geometry(config.GUI_WINDOW_GEOMETRY)

        self.alpaca = AlpacaService()
        self.candidates_svc = CandidateService(self.alpaca)
        self.pipeline = PipelineRunner()

        self._candidates_df = pd.DataFrame()
        self._enriched_df = pd.DataFrame()
        self._positions = []
        self._account = None
        self._last_refresh: datetime | None = None
        self._last_pipeline_finish: datetime | None = None
        self._auto_refresh_enabled = tk.BooleanVar(value=True)
        self._refresh_minutes = tk.IntVar(value=config.GUI_REFRESH_MINUTES)
        self._next_refresh_at: datetime | None = None
        self._selected_pair: tuple[str, str] | None = None
        self._chart_canvases: list = []

        self._build_menu()
        self._build_notebook()
        self._schedule_pipeline_poll()
        self._schedule_auto_refresh_tick()

        self.after(200, self.refresh_all)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_menu(self):
        menubar = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Refresh now", command=self.refresh_all)
        file_menu.add_separator()
        file_menu.add_command(label="Quit", command=self.destroy)
        menubar.add_cascade(label="File", menu=file_menu)
        self.config(menu=menubar)

    def _build_notebook(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)

        self.tab_dashboard = ttk.Frame(self.notebook)
        self.tab_candidates = ttk.Frame(self.notebook)
        self.tab_positions = ttk.Frame(self.notebook)
        self.tab_pair_detail = ttk.Frame(self.notebook)
        self.tab_controls = ttk.Frame(self.notebook)
        self.tab_logs = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_dashboard, text="Dashboard")
        self.notebook.add(self.tab_candidates, text="Candidates")
        self.notebook.add(self.tab_positions, text="Positions")
        self.notebook.add(self.tab_pair_detail, text="Pair Detail")
        self.notebook.add(self.tab_controls, text="Controls")
        self.notebook.add(self.tab_logs, text="Logs")

        self._build_dashboard_tab()
        self._build_candidates_tab()
        self._build_positions_tab()
        self._build_pair_detail_tab()
        self._build_controls_tab()
        self._build_logs_tab()

    def _build_dashboard_tab(self):
        top = ttk.Frame(self.tab_dashboard, padding=8)
        top.pack(fill="x")

        self.lbl_banner = ttk.Label(top, text="", foreground="red")
        self.lbl_banner.pack(anchor="w")

        grid = ttk.Frame(self.tab_dashboard, padding=8)
        grid.pack(fill="x")

        self.dash_vars = {}
        labels = [
            ("equity", "Equity"),
            ("cash", "Cash"),
            ("buying_power", "Buying Power"),
            ("day_pl", "Day P&L"),
            ("candidates", "Candidates"),
            ("entry_signals", "Entry signals"),
            ("selected", "Selected entries"),
            ("open_pairs", "Open pairs"),
            ("deployed", "Deployed notional"),
            ("last_refresh", "Last refresh"),
            ("next_refresh", "Next auto-refresh"),
        ]
        for i, (key, title) in enumerate(labels):
            ttk.Label(grid, text=f"{title}:").grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=4, pady=2)
            var = tk.StringVar(value="—")
            self.dash_vars[key] = var
            ttk.Label(grid, textvariable=var).grid(row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=4, pady=2)

        self.dash_chart_frame = ttk.Frame(self.tab_dashboard, padding=8)
        self.dash_chart_frame.pack(fill="both", expand=True)

        z_frame = ttk.LabelFrame(self.tab_dashboard, text="Z-score overview", padding=4)
        z_frame.pack(fill="both", expand=True, padx=8, pady=4)
        self.dash_z_chart_frame = ttk.Frame(z_frame)
        self.dash_z_chart_frame.pack(fill="both", expand=True)

    def _build_candidates_tab(self):
        toolbar = ttk.Frame(self.tab_candidates, padding=4)
        toolbar.pack(fill="x")

        ttk.Label(toolbar, text="Sector:").pack(side="left", padx=4)
        self.filter_sector = tk.StringVar(value="All")
        self.sector_combo = ttk.Combobox(toolbar, textvariable=self.filter_sector, width=20, state="readonly")
        self.sector_combo.pack(side="left", padx=4)
        self.sector_combo.bind("<<ComboboxSelected>>", lambda e: self._populate_candidates_table())

        self.filter_entry_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            toolbar, text=f"|z| >= {config.ALPACA_ENTRY_Z}", variable=self.filter_entry_only,
            command=self._populate_candidates_table,
        ).pack(side="left", padx=8)

        self.filter_open_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            toolbar, text="Open positions only", variable=self.filter_open_only,
            command=self._populate_candidates_table,
        ).pack(side="left", padx=8)

        ttk.Button(toolbar, text="Refresh", command=self.refresh_all).pack(side="right", padx=4)

        tree_frame = ttk.Frame(self.tab_candidates)
        tree_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self.candidates_tree = ttk.Treeview(tree_frame, show="headings", selectmode="browse")
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.candidates_tree.yview)
        hsb = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.candidates_tree.xview)
        self.candidates_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.candidates_tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        self.candidates_tree.tag_configure("enter", background="#dcfce7")
        self.candidates_tree.tag_configure("exit", background="#ffedd5")
        self.candidates_tree.tag_configure("hold", background="#f3f4f6")
        self.candidates_tree.tag_configure("skip", background="#fef9c3")
        self.candidates_tree.bind("<Double-1>", self._on_candidate_double_click)

    def _build_positions_tab(self):
        toolbar = ttk.Frame(self.tab_positions, padding=4)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Refresh", command=self.refresh_all).pack(side="left", padx=4)
        self.btn_flatten = ttk.Button(toolbar, text="Flatten selected pair", command=self._flatten_selected_pair)
        self.btn_flatten.pack(side="left", padx=4)

        paned = ttk.Panedwindow(self.tab_positions, orient="vertical")
        paned.pack(fill="both", expand=True, padx=4, pady=4)

        raw_frame = ttk.LabelFrame(paned, text="Alpaca positions", padding=4)
        mapped_frame = ttk.LabelFrame(paned, text="Pair-mapped view", padding=4)
        orphan_frame = ttk.LabelFrame(paned, text="Orphan legs", padding=4)
        paned.add(raw_frame, weight=2)
        paned.add(mapped_frame, weight=2)
        paned.add(orphan_frame, weight=1)

        self.positions_tree = self._make_tree(raw_frame, ["symbol", "qty", "side", "market_value", "unrealized_pl", "unrealized_plpc"])
        self.mapped_tree = self._make_tree(
            mapped_frame,
            ["pair", "status", "notional", "unrealized_pl", "z_score"],
        )
        self.orphan_tree = self._make_tree(orphan_frame, ["symbol", "qty"])

        self.mapped_tree.bind("<<TreeviewSelect>>", self._on_mapped_pair_select)

    def _build_pair_detail_tab(self):
        top = ttk.Frame(self.tab_pair_detail, padding=8)
        top.pack(fill="x")

        ttk.Label(top, text="Pair:").pack(side="left")
        self.pair_var = tk.StringVar()
        self.pair_combo = ttk.Combobox(top, textvariable=self.pair_var, width=40, state="readonly")
        self.pair_combo.pack(side="left", padx=8)
        self.pair_combo.bind("<<ComboboxSelected>>", lambda e: self._show_pair_detail())

        ttk.Button(top, text="Refresh z from cache", command=self._refresh_pair_from_cache).pack(side="left", padx=4)

        self.pair_explanation = tk.StringVar(value="")
        ttk.Label(self.tab_pair_detail, textvariable=self.pair_explanation, wraplength=900).pack(anchor="w", padx=8)

        charts = ttk.Panedwindow(self.tab_pair_detail, orient="vertical")
        charts.pack(fill="both", expand=True, padx=8, pady=4)

        self.spread_chart_frame = ttk.LabelFrame(charts, text="Spread & z-score", padding=4)
        self.price_chart_frame = ttk.LabelFrame(charts, text="Normalized prices", padding=4)
        self.metrics_chart_frame = ttk.LabelFrame(charts, text="Metrics", padding=4)
        charts.add(self.spread_chart_frame, weight=3)
        charts.add(self.price_chart_frame, weight=2)
        charts.add(self.metrics_chart_frame, weight=2)

    def _build_controls_tab(self):
        frame = ttk.Frame(self.tab_controls, padding=12)
        frame.pack(fill="both", expand=True)

        api_status = "API keys set" if self.alpaca.has_keys() else "API keys missing (set ALPACA_API_KEY / ALPACA_SECRET_KEY)"
        ttk.Label(frame, text=api_status).pack(anchor="w", pady=4)

        btn_row = ttk.Frame(frame)
        btn_row.pack(anchor="w", pady=8)
        self.btn_run_full = ttk.Button(btn_row, text="Run full pipeline", command=self._run_full_pipeline)
        self.btn_run_full.pack(side="left", padx=4)
        self.btn_run_screen = ttk.Button(btn_row, text="Screen only", command=lambda: self._run_pipeline(trade=False))
        self.btn_run_screen.pack(side="left", padx=4)
        self.btn_run_trade = ttk.Button(
            btn_row, text="Trade only", command=self._run_trade_only,
            state="normal" if self.alpaca.has_keys() else "disabled",
        )
        self.btn_run_trade.pack(side="left", padx=4)

        prog_frame = ttk.Frame(frame)
        prog_frame.pack(fill="x", pady=8)
        self.pipeline_phase_var = tk.StringVar(value="Idle")
        ttk.Label(prog_frame, textvariable=self.pipeline_phase_var).pack(anchor="w")
        self.pipeline_progress = ttk.Progressbar(prog_frame, mode="determinate", maximum=len(PHASE_ORDER) - 1)
        self.pipeline_progress.pack(fill="x", pady=4)

        refresh_frame = ttk.LabelFrame(frame, text="Auto-refresh", padding=8)
        refresh_frame.pack(anchor="w", fill="x", pady=8)
        ttk.Checkbutton(
            refresh_frame, text="Enable auto-refresh", variable=self._auto_refresh_enabled,
            command=self._reset_auto_refresh_timer,
        ).pack(anchor="w")
        interval_row = ttk.Frame(refresh_frame)
        interval_row.pack(anchor="w", pady=4)
        ttk.Label(interval_row, text="Interval (minutes):").pack(side="left")
        spin = ttk.Spinbox(
            interval_row, from_=1, to=120, width=5, textvariable=self._refresh_minutes,
            command=self._reset_auto_refresh_timer,
        )
        spin.pack(side="left", padx=4)
        spin.bind("<FocusOut>", lambda e: self._reset_auto_refresh_timer())

        ttk.Label(
            frame,
            text="Future: live z-score quotes, trade journal, backtest tab, launchd helper",
            foreground="gray",
        ).pack(anchor="w", pady=16)

    def _build_logs_tab(self):
        toolbar = ttk.Frame(self.tab_logs, padding=4)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Save log", command=self._save_log).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Clear", command=self._clear_log).pack(side="left", padx=4)

        self.log_text = tk.Text(self.tab_logs, wrap="word", height=30)
        log_scroll = ttk.Scrollbar(self.tab_logs, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        log_scroll.pack(side="right", fill="y")

    def _make_tree(self, parent, columns: list[str]) -> ttk.Treeview:
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse")
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100, anchor="w")
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        return tree

    # ------------------------------------------------------------------
    # Data refresh
    # ------------------------------------------------------------------

    def refresh_all(self):
        self._account = self.alpaca.get_account()
        self._positions = self.alpaca.get_positions()
        self._candidates_df = self.candidates_svc.load_candidates()
        qty_map = {p.symbol: p.qty for p in self._positions}
        self._enriched_df = self.candidates_svc.enrich(self._candidates_df, qty_map)
        self._last_refresh = datetime.now()
        self._reset_auto_refresh_timer()
        self._update_dashboard()
        self._populate_candidates_table()
        self._populate_positions_tables()
        self._update_pair_combo()
        self._show_pair_detail()
        self._update_banner()

    def _update_banner(self):
        if not self.alpaca.has_keys():
            self.lbl_banner.config(text="Alpaca API keys not set — trading disabled; screening still works.")
        elif self._account and self._account.error:
            self.lbl_banner.config(text=f"Alpaca error: {self._account.error}")
        else:
            self.lbl_banner.config(text="")

    def _update_dashboard(self):
        acct = self._account
        stats = self.candidates_svc.summary_stats(self._enriched_df)

        if acct and acct.connected:
            self.dash_vars["equity"].set(f"${acct.equity:,.2f}")
            self.dash_vars["cash"].set(f"${acct.cash:,.2f}")
            self.dash_vars["buying_power"].set(f"${acct.buying_power:,.2f}")
            sign = "+" if acct.day_pl >= 0 else ""
            self.dash_vars["day_pl"].set(f"{sign}${acct.day_pl:,.2f} ({acct.day_pl_pct:+.2f}%)")
        else:
            for k in ("equity", "cash", "buying_power", "day_pl"):
                self.dash_vars[k].set("—")

        self.dash_vars["candidates"].set(str(stats["candidate_count"]))
        self.dash_vars["entry_signals"].set(str(stats["entry_signals"]))
        self.dash_vars["selected"].set(str(stats["selected_entries"]))
        self.dash_vars["open_pairs"].set(str(stats["open_pairs"]))

        deployed = sum(abs(p.market_value) for p in self._positions)
        cap = config.ALPACA_PORTFOLIO_VALUE
        self.dash_vars["deployed"].set(f"${deployed:,.0f} / ${cap:,.0f}")

        if self._last_refresh:
            self.dash_vars["last_refresh"].set(self._last_refresh.strftime("%Y-%m-%d %H:%M:%S"))
        if self._next_refresh_at:
            self.dash_vars["next_refresh"].set(self._next_refresh_at.strftime("%H:%M:%S"))
        else:
            self.dash_vars["next_refresh"].set("—")

        self._embed_chart(self.dash_chart_frame, graphs.portfolio_summary_figure(self._positions, acct))
        self._embed_chart(self.dash_z_chart_frame, graphs.z_score_bar_figure(self._enriched_df))

    def _populate_candidates_table(self):
        df = self._enriched_df
        if df.empty:
            self._fill_tree(self.candidates_tree, [], [])
            return

        sector = self.filter_sector.get()
        if sector and sector != "All":
            df = df[df["sector"] == sector]
        if self.filter_entry_only.get():
            df = df[df["abs_z"] >= config.ALPACA_ENTRY_Z]
        if self.filter_open_only.get():
            df = df[df["position_status"].isin(["open", "partial"])]

        extra_cols = ["trade_action", "position_status", "target_allocation", "abs_z", "action_explanation"]
        columns = list(self._candidates_df.columns) + [c for c in extra_cols if c not in self._candidates_df.columns]
        self._setup_tree_columns(self.candidates_tree, columns)

        sectors = sorted(self._enriched_df["sector"].dropna().unique()) if "sector" in self._enriched_df.columns else []
        self.sector_combo["values"] = ["All"] + sectors

        rows = []
        tags = []
        for _, row in df.iterrows():
            values = [self._fmt_cell(row.get(c)) for c in columns]
            rows.append(values)
            action = row.get("trade_action", "")
            if action in broker_trading.ENTRY_ACTIONS:
                tags.append("enter")
            elif action == broker_trading.ACTION_EXIT:
                tags.append("exit")
            elif action == "skip_overlap":
                tags.append("skip")
            else:
                tags.append("hold")
        self._fill_tree(self.candidates_tree, columns, rows, tags)

    def _populate_positions_tables(self):
        raw_rows = [
            [p.symbol, f"{p.qty:.0f}", p.side, f"${p.market_value:,.0f}", f"${p.unrealized_pl:,.2f}", f"{p.unrealized_plpc:.2f}%"]
            for p in self._positions
        ]
        self._fill_tree(self.positions_tree, ["symbol", "qty", "side", "market_value", "unrealized_pl", "unrealized_plpc"], raw_rows)

        mapped = PairPositionMatcher.mapped_pairs(self._enriched_df, self._positions)
        mapped_rows = [
            [m["pair"], m["status"], f"${m['notional']:,.0f}", f"${m['unrealized_pl']:,.2f}", f"{m['z_score']:.2f}"]
            for m in mapped
        ]
        self._fill_tree(self.mapped_tree, ["pair", "status", "notional", "unrealized_pl", "z_score"], mapped_rows)

        qty_map = {p.symbol: p.qty for p in self._positions}
        orphans = PairPositionMatcher.orphan_legs(self._enriched_df, qty_map)
        orphan_rows = [[o["symbol"], f"{o['qty']:.0f}"] for o in orphans]
        self._fill_tree(self.orphan_tree, ["symbol", "qty"], orphan_rows)

    def _update_pair_combo(self):
        if self._enriched_df.empty:
            self.pair_combo["values"] = []
            return
        pairs = [f"{r.stock_1}/{r.stock_2}" for r in self._enriched_df.itertuples()]
        self.pair_combo["values"] = pairs
        if pairs and not self.pair_var.get():
            self.pair_var.set(pairs[0])

    def _get_selected_pair_row(self) -> pd.Series | None:
        label = self.pair_var.get()
        if not label or self._enriched_df.empty:
            return None
        s1, s2 = label.split("/", 1)
        mask = (self._enriched_df["stock_1"] == s1) & (self._enriched_df["stock_2"] == s2)
        hits = self._enriched_df[mask]
        return hits.iloc[0] if not hits.empty else None

    def _show_pair_detail(self):
        row = self._get_selected_pair_row()
        if row is None:
            self.pair_explanation.set("")
            return
        self.pair_explanation.set(row.get("action_explanation", ""))
        prices = self.candidates_svc.get_cached_prices()
        fig1 = graphs.spread_and_z_figure(row, prices)
        fig2 = graphs.normalized_prices_figure(row["stock_1"], row["stock_2"], prices)
        fig3 = graphs.metrics_table_figure(row)
        self._embed_chart(self.spread_chart_frame, fig1)
        self._embed_chart(self.price_chart_frame, fig2)
        self._embed_chart(self.metrics_chart_frame, fig3)

    def _refresh_pair_from_cache(self):
        self.candidates_svc.get_cached_prices(force_reload=True)
        self._show_pair_detail()
        self._append_log("Reloaded cached prices for pair detail charts.")

    # ------------------------------------------------------------------
    # Tree helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fmt_cell(val):
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return ""
        if isinstance(val, float):
            return f"{val:.4g}"
        if isinstance(val, bool):
            return str(val)
        return str(val)

    def _setup_tree_columns(self, tree: ttk.Treeview, columns: list[str]):
        tree["columns"] = columns
        for col in columns:
            tree.heading(col, text=col, command=lambda c=col: self._sort_tree(tree, c, False))
            tree.column(col, width=max(80, len(col) * 9), anchor="w")

    def _fill_tree(self, tree: ttk.Treeview, columns: list[str], rows: list, tags: list | None = None):
        tree.delete(*tree.get_children())
        if columns:
            self._setup_tree_columns(tree, columns)
        for i, row in enumerate(rows):
            tag = tags[i] if tags else ()
            tree.insert("", "end", values=row, tags=(tag,) if tag else ())

    def _sort_tree(self, tree: ttk.Treeview, col: str, reverse: bool):
        data = [(tree.set(k, col), k) for k in tree.get_children("")]
        try:
            data.sort(key=lambda t: float(t[0].replace("$", "").replace("%", "")), reverse=reverse)
        except ValueError:
            data.sort(reverse=reverse)
        for index, (_, k) in enumerate(data):
            tree.move(k, "", index)
        tree.heading(col, command=lambda: self._sort_tree(tree, col, not reverse))

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _on_candidate_double_click(self, _event):
        sel = self.candidates_tree.selection()
        if not sel:
            return
        vals = self.candidates_tree.item(sel[0], "values")
        if len(vals) >= 2:
            self.pair_var.set(f"{vals[0]}/{vals[1]}")
            self.notebook.select(self.tab_pair_detail)
            self._show_pair_detail()

    def _on_mapped_pair_select(self, _event):
        sel = self.mapped_tree.selection()
        if not sel:
            return
        pair_label = self.mapped_tree.item(sel[0], "values")[0]
        self.pair_var.set(pair_label)
        self._show_pair_detail()

    def _flatten_selected_pair(self):
        sel = self.mapped_tree.selection()
        if not sel:
            messagebox.showinfo("Flatten", "Select a mapped pair first.")
            return
        if not self.alpaca.has_keys():
            messagebox.showerror("Flatten", "Alpaca API keys not set.")
            return
        pair_label = self.mapped_tree.item(sel[0], "values")[0]
        s1, s2 = pair_label.split("/", 1)
        if not messagebox.askyesno("Confirm", f"Flatten pair {pair_label}?"):
            return
        try:
            flatten_pair(self.alpaca, s1, s2)
            self._append_log(f"Flattened pair {pair_label}")
            self.refresh_all()
        except Exception as exc:
            messagebox.showerror("Flatten failed", str(exc))
            self._append_log(f"Flatten error: {exc}")

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------

    def _set_pipeline_buttons(self, running: bool):
        state = "disabled" if running else "normal"
        self.btn_run_full.config(state=state)
        self.btn_run_screen.config(state=state)
        trade_state = state if self.alpaca.has_keys() else "disabled"
        self.btn_run_trade.config(state=trade_state)

    def _run_full_pipeline(self):
        self._run_pipeline(trade=None)

    def _run_pipeline(self, trade):
        if self.pipeline.is_running:
            return
        self._set_pipeline_buttons(True)
        self.pipeline_progress["value"] = 0
        self.pipeline_phase_var.set("Starting pipeline...")
        self._append_log("Pipeline started.")
        self.pipeline.start(trade=trade)

    def _run_trade_only(self):
        if self.pipeline.is_running:
            return
        self._set_pipeline_buttons(True)
        self.pipeline_phase_var.set("Trade only...")
        self._append_log("Trade-only run started.")

        def worker():
            try:
                broker_trading.trade_candidates()
                self.after(0, lambda: self._append_log("Trade-only run complete."))
            except Exception as exc:
                self.after(0, lambda: self._append_log(f"Trade-only error: {exc}"))
            finally:
                self.after(0, lambda: self._set_pipeline_buttons(False))
                self.after(0, self.refresh_all)

        import threading
        threading.Thread(target=worker, daemon=True).start()

    def _schedule_pipeline_poll(self):
        for kind, payload in self.pipeline.poll_events():
            if kind == "log":
                self._append_log(payload)
            elif kind == "progress":
                phase, message = payload
                self.pipeline_phase_var.set(message)
                if phase in PHASE_ORDER:
                    self.pipeline_progress["value"] = PHASE_ORDER.index(phase)
            elif kind == "error":
                self._append_log(f"ERROR: {payload}")
            elif kind == "finished":
                self._set_pipeline_buttons(False)
                self._last_pipeline_finish = datetime.now()
                self.refresh_all()
        self.after(300, self._schedule_pipeline_poll)

    # ------------------------------------------------------------------
    # Auto-refresh
    # ------------------------------------------------------------------

    def _reset_auto_refresh_timer(self):
        if self._auto_refresh_enabled.get():
            minutes = max(1, int(self._refresh_minutes.get() or config.GUI_REFRESH_MINUTES))
            self._next_refresh_at = datetime.now() + timedelta(minutes=minutes)
        else:
            self._next_refresh_at = None

    def _schedule_auto_refresh_tick(self):
        if self._auto_refresh_enabled.get() and self._next_refresh_at and datetime.now() >= self._next_refresh_at:
            csv_path = config.FINAL_OUTPUT
            if os.path.exists(csv_path):
                self.refresh_all()
            else:
                self._reset_auto_refresh_timer()
        elif self._next_refresh_at and self._last_refresh:
            remaining = (self._next_refresh_at - datetime.now()).total_seconds()
            if remaining > 0:
                self.dash_vars["next_refresh"].set(f"{int(remaining // 60)}m {int(remaining % 60)}s")
        self.after(1000, self._schedule_auto_refresh_tick)

    # ------------------------------------------------------------------
    # Charts / logs
    # ------------------------------------------------------------------

    def _embed_chart(self, parent, figure):
        graphs.destroy_embedded(parent)
        canvas = graphs.embed_figure(parent, figure)
        self._chart_canvases.append(canvas)
        plt.close(figure)

    def _append_log(self, line: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{ts}] {line}\n")
        self.log_text.see("end")

    def _clear_log(self):
        self.log_text.delete("1.0", "end")

    def _save_log(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.log_text.get("1.0", "end"))


def main():
    app = TradingDashboardApp()
    app.mainloop()


if __name__ == "__main__":
    main()
