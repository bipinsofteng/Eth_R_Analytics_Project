from __future__ import annotations

import csv
import os
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from datetime import datetime, timedelta
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

try:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
except ImportError:
    FigureCanvasTkAgg = None
    Figure = None


APP_TITLE = "Stock vs ETF Investing Analytics"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# Ticker, asset type. Edit this list to change the default universe.
DEFAULT_ASSETS = [
    # 5 individual stocks + 5 diversified ETFs = 10 assets total.
    ("AAPL", "Stock"), ("MSFT", "Stock"), ("NVDA", "Stock"),
    ("AMZN", "Stock"), ("GOOGL", "Stock"),
    ("SPY", "ETF"), ("QQQ", "ETF"), ("VOO", "ETF"),
    ("VTI", "ETF"), ("SCHD", "ETF"),
]


def generate_sample_universe(period_days: int = 365 * 5) -> dict:
    """Generate reproducible demo price history without an internet connection."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=period_days)
    history = []
    fundamentals = []
    for ticker, kind in DEFAULT_ASSETS:
        start = float(rng.uniform(60, 350))
        daily_returns = rng.normal(0.00035 if kind == "Stock" else 0.00028,
                                   0.014 if kind == "Stock" else 0.010,
                                   len(dates))
        prices = start * np.cumprod(1 + daily_returns)
        for date, price in zip(dates, prices):
            history.append({"date": date, "ticker": ticker, "type": kind,
                            "close": float(price)})
        fundamentals.append({
            "ticker": ticker, "type": kind,
            "current_ratio": np.nan if kind == "ETF" else round(float(rng.uniform(0.8, 3.0)), 2),
            "debt_equity": np.nan if kind == "ETF" else round(float(rng.uniform(0.05, 2.0)), 2),
            "pe_ratio": np.nan if kind == "ETF" else round(float(rng.uniform(12, 38)), 2),
            "roe": np.nan if kind == "ETF" else round(float(rng.uniform(4, 35)), 2),
        })
    return {
        "history": pd.DataFrame(history),
        "fundamentals": pd.DataFrame(fundamentals),
        "data_source": "SYNTHETIC DEMO DATA",
        "warnings": [],
    }


def fetch_universe(period: str = "5y", progress_callback=None) -> dict:
    """Download adjusted closing prices from Yahoo Finance."""
    if yf is None:
        raise RuntimeError("Live data requires yfinance. Install it with: pip install yfinance")
    frames, warnings = [], []
    fundamentals = []
    total_tickers = len(DEFAULT_ASSETS)
    for ticker_index, (ticker, kind) in enumerate(DEFAULT_ASSETS, start=1):
        if progress_callback:
            progress_callback(ticker_index - 1, total_tickers, ticker)
        try:
            data = yf.download(ticker, period=period, auto_adjust=True,
                               progress=False, threads=False)
            if data.empty:
                warnings.append(f"No price data returned for {ticker}")
                continue
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            part = close.dropna().rename("close").reset_index()
            if part.empty:
                warnings.append(f"No usable price data returned for {ticker}")
                continue
            part.columns = ["date", "close"]
            part["ticker"], part["type"] = ticker, kind
            frames.append(part[["date", "ticker", "type", "close"]])

            info = {}
            try:
                info = yf.Ticker(ticker).info or {}
            except Exception:
                pass
            fundamentals.append({
                "ticker": ticker, "type": kind,
                "current_ratio": info.get("currentRatio"),
                "debt_equity": info.get("debtToEquity"),
                # Yahoo Finance may provide either/both; prefer trailing P/E.
                "pe_ratio": info.get("trailingPE") or info.get("forwardPE"),
                "roe": (info.get("returnOnEquity") or 0) * 100
                       if info.get("returnOnEquity") is not None else np.nan,
            })
        except Exception as exc:
            warnings.append(f"{ticker}: {exc}")
        finally:
            if progress_callback:
                progress_callback(ticker_index, total_tickers, ticker)
    if not frames:
        raise RuntimeError("No market data could be downloaded. Check your internet connection.")
    return {
        "history": pd.concat(frames, ignore_index=True),
        "fundamentals": pd.DataFrame(fundamentals),
        "data_source": "Yahoo Finance LIVE DATA",
        "warnings": warnings,
    }


def calculate_metrics(history: pd.DataFrame, risk_free_rate: float = 0.04) -> pd.DataFrame:
    """Calculate total return, annualized return, volatility and Sharpe ratio."""
    rows = []
    for (ticker, kind), group in history.groupby(["ticker", "type"]):
        prices = group.sort_values("date")["close"].astype(float).dropna()
        if len(prices) < 2:
            continue
        daily = prices.pct_change().dropna()
        total = prices.iloc[-1] / prices.iloc[0] - 1
        years = max(len(daily) / 252, 1 / 252)
        annual_return = (1 + total) ** (1 / years) - 1 if total > -1 else -1
        volatility = daily.std() * np.sqrt(252)
        sharpe = ((daily.mean() * 252) - risk_free_rate) / volatility if volatility else np.nan
        rows.append({
            "ticker": ticker, "type": kind, "observations": len(prices),
            "current_price": float(prices.iloc[-1]),
            "total_return": total * 100, "annual_return": annual_return * 100,
            "volatility": volatility * 100, "sharpe": sharpe,
        })
    return pd.DataFrame(rows)


def calculate_health_score(row: pd.Series) -> float:
    """Transparent 0-100 heuristic; this is calculated, not a Yahoo Finance field."""
    # Performance contributes 60 points; available company fundamentals contribute 40.
    annual = float(row.get("annual_return", 0) or 0)
    sharpe = row.get("sharpe", np.nan)
    sharpe = float(sharpe) if pd.notna(sharpe) else 0.0
    volatility = float(row.get("volatility", 0) or 0)
    performance = (
        np.clip((annual + 10) / 30, 0, 1) * 25
        + np.clip((sharpe + 0.5) / 2.0, 0, 1) * 20
        + (1 - np.clip(volatility / 60, 0, 1)) * 15
    )

    current = row.get("current_ratio", np.nan)
    debt = row.get("debt_equity", np.nan)
    pe = row.get("pe_ratio", np.nan)
    roe = row.get("roe", np.nan)
    available = []
    if pd.notna(current):
        available.append(np.clip(float(current) / 2.0, 0, 1) * 10)
    if pd.notna(debt):
        available.append((1 - np.clip(float(debt) / 300, 0, 1)) * 10)
    if pd.notna(pe):
        available.append((1 - np.clip((float(pe) - 10) / 50, 0, 1)) * 10)
    if pd.notna(roe):
        available.append(np.clip(float(roe) / 25, 0, 1) * 10)
    fundamentals = (sum(available) / len(available) * 4) if available else 20.0
    return round(float(np.clip(performance + fundamentals, 0, 100)), 1)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1450x900")
        self.minsize(1180, 720)
        self.configure(bg="#f3f4f6")
        self.history = pd.DataFrame()
        self.fundamentals = pd.DataFrame()
        self.metrics = pd.DataFrame()
        self.data_source = None
        self.last_updated = None
        self.result_path = None
        self._queue = queue.Queue()
        self._build()
        self.after(150, self._poll_queue)

    def _build(self):
        """Build a modern, single-progress-bar investment analytics dashboard."""
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        self.colors = {
            "page": "#f4f7fb", "surface": "#ffffff", "navy": "#14243a",
            "muted": "#718096", "text": "#1e293b", "line": "#e5eaf1",
            "green": "#16a36a", "green_light": "#e8f7ef",
            "blue": "#3977d5", "blue_light": "#edf4ff",
            "red": "#d65b63", "track": "#e8edf3",
        }
        self.configure(bg=self.colors["page"])

        style.configure("TFrame", background=self.colors["page"])
        style.configure("Card.TFrame", background=self.colors["surface"])
        style.configure("TLabel", background=self.colors["page"],
                        foreground=self.colors["text"], font=("Segoe UI", 9))
        style.configure("Card.TLabel", background=self.colors["surface"],
                        foreground=self.colors["text"], font=("Segoe UI", 9))
        style.configure("Muted.TLabel", background=self.colors["surface"],
                        foreground=self.colors["muted"], font=("Segoe UI", 8))
        style.configure("TButton", font=("Segoe UI", 9, "bold"), padding=(12, 8))
        style.configure("Accent.TButton", background=self.colors["green"],
                        foreground="#ffffff", padding=(14, 9))
        style.map("Accent.TButton",
                  background=[("active", "#128455"), ("disabled", "#a8cdbb")],
                  foreground=[("disabled", "#f5f7f6")])
        style.configure("TNotebook", background=self.colors["page"], borderwidth=0)
        style.configure("TNotebook.Tab", font=("Segoe UI", 9, "bold"),
                        padding=(18, 10), background="#e9eef5")
        style.map("TNotebook.Tab",
                  background=[("selected", self.colors["surface"])],
                  foreground=[("selected", self.colors["navy"])])
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=34,
                        background="#ffffff", fieldbackground="#ffffff",
                        foreground=self.colors["text"], borderwidth=0)
        style.configure("Treeview.Heading", font=("Segoe UI", 8, "bold"),
                        padding=(8, 11), background="#f0f4f8",
                        foreground="#526174", relief="flat")
        style.map("Treeview",
                  background=[("selected", "#e5f2eb")],
                  foreground=[("selected", self.colors["navy"])])
        style.configure("Horizontal.TProgressbar",
                        troughcolor=self.colors["track"],
                        background=self.colors["green"], bordercolor=self.colors["track"],
                        lightcolor=self.colors["green"], darkcolor=self.colors["green"])

        # Header
        header = tk.Frame(self, bg=self.colors["navy"], height=86)
        header.pack(fill="x")
        header.pack_propagate(False)
        brand = tk.Frame(header, bg=self.colors["navy"])
        brand.pack(side="left", padx=24, pady=15)
        tk.Label(brand, text="MARKET INSIGHTS", bg=self.colors["navy"],
                 fg="#8fb5d9", font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(brand, text="Investment Analytics", bg=self.colors["navy"],
                 fg="#ffffff", font=("Segoe UI", 19, "bold")).pack(anchor="w", pady=(2, 0))
        self.source_badge = tk.Label(header, text="●  DEMO MODE",
                 bg="#203b56", fg="#b9e8d0", padx=12, pady=7,
                 font=("Segoe UI", 8, "bold"))
        self.source_badge.pack(side="right", padx=24, pady=25)

        body = tk.Frame(self, bg=self.colors["page"])
        body.pack(fill="both", expand=True, padx=20, pady=16)

        # Controls card
        controls = tk.Frame(body, bg=self.colors["surface"],
                            highlightbackground=self.colors["line"], highlightthickness=1)
        controls.pack(fill="x", pady=(0, 14))
        top = tk.Frame(controls, bg=self.colors["surface"])
        top.pack(fill="x", padx=16, pady=(13, 8))
        tk.Label(top, text="DATA & ANALYSIS", bg=self.colors["surface"],
                 fg=self.colors["muted"], font=("Segoe UI", 8, "bold")).pack(side="left")
        self.fetch_mode = tk.StringVar(value="sample")
        mode_box = tk.Frame(top, bg=self.colors["surface"])
        mode_box.pack(side="right")
        ttk.Radiobutton(mode_box, text="Demo data", variable=self.fetch_mode,
                        value="sample", command=self._on_mode_selected).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(mode_box, text="Yahoo Finance live", variable=self.fetch_mode,
                        value="real", command=self._on_mode_selected).pack(side="left")

        stocks = ", ".join(t for t, k in DEFAULT_ASSETS if k == "Stock")
        etfs = ", ".join(t for t, k in DEFAULT_ASSETS if k == "ETF")
        asset_strip = tk.Frame(controls, bg=self.colors["surface"])
        asset_strip.pack(fill="x", padx=16, pady=(0, 11))
        stock_group = tk.Frame(asset_strip, bg=self.colors["surface"])
        stock_group.pack(side="left", fill="x", expand=True, anchor="w")
        tk.Label(stock_group, text="STOCKS", bg=self.colors["surface"],
                 fg="#3977d5", font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(stock_group, text=stocks, bg=self.colors["surface"],
                 fg="#526174", font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 0))
        tk.Frame(asset_strip, bg=self.colors["line"], width=1).pack(
            side="left", fill="y", padx=18, pady=2)
        etf_group = tk.Frame(asset_strip, bg=self.colors["surface"])
        etf_group.pack(side="left", fill="x", expand=True, anchor="w")
        tk.Label(etf_group, text="ETFs", bg=self.colors["surface"],
                 fg="#16a36a", font=("Segoe UI", 8, "bold")).pack(anchor="w")
        tk.Label(etf_group, text=etfs, bg=self.colors["surface"],
                 fg="#526174", font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 0))

        action_row = tk.Frame(controls, bg=self.colors["surface"])
        action_row.pack(fill="x", padx=12, pady=(0, 10))
        self.fetch_btn = ttk.Button(action_row, text="↻  Fetch market data",
                                    style="Accent.TButton", command=self.fetch)
        self.fetch_btn.pack(side="left", padx=4)
        self.analyze_btn = ttk.Button(action_row, text="Run analysis",
                                      command=self.analyze, state="disabled")
        self.analyze_btn.pack(side="left", padx=4)
        self.export_btn = ttk.Button(action_row, text="Export CSV",
                                     command=self.export_csv, state="disabled")
        self.export_btn.pack(side="left", padx=4)
        self.log_btn = ttk.Button(action_row, text="Log to Sepolia",
                                  command=self.log_to_chain, state="disabled")
        self.log_btn.pack(side="left", padx=4)

        # One progress treatment only: no duplicate circular indicator.
        progress_area = tk.Frame(controls, bg="#f7f9fc")
        progress_area.pack(fill="x", padx=16, pady=(0, 14))
        progress_head = tk.Frame(progress_area, bg="#f7f9fc")
        progress_head.pack(fill="x", padx=10, pady=(8, 5))
        self.progress_label = tk.Label(progress_head, text="Ready when you are",
                    bg="#f7f9fc", fg="#526174", font=("Segoe UI", 8, "bold"))
        self.progress_label.pack(side="left")
        self.progress_percent = tk.Label(progress_head, text="0%",
                    bg="#f7f9fc", fg=self.colors["green"],
                    font=("Segoe UI", 9, "bold"))
        self.progress_percent.pack(side="right")
        self.progress = ttk.Progressbar(progress_area, mode="determinate",
                    maximum=len(DEFAULT_ASSETS), style="Horizontal.TProgressbar")
        self.progress.pack(fill="x", padx=10, pady=(0, 9))

        # KPI cards
        self.kpi_area = tk.Frame(body, bg=self.colors["page"])
        self.kpi_area.pack(fill="x", pady=(0, 14))
        self.kpi_vars = {}
        for key, title, value, accent in [
            ("assets", "ASSETS TRACKED", "—", self.colors["blue"]),
            ("stocks", "STOCKS", "—", self.colors["navy"]),
            ("etfs", "ETFs", "0", self.colors["green"]),
            ("best", "TOP ANNUAL RETURN", "—", self.colors["green"]),
        ]:
            card = tk.Frame(self.kpi_area, bg=self.colors["surface"],
                            highlightbackground=self.colors["line"], highlightthickness=1)
            card.pack(side="left", fill="both", expand=True, padx=(0, 9))
            tk.Frame(card, bg=accent, height=3).pack(fill="x")
            tk.Label(card, text=title, bg=self.colors["surface"], fg=self.colors["muted"],
                     font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=13, pady=(10, 3))
            var = tk.StringVar(value=value)
            self.kpi_vars[key] = var
            tk.Label(card, textvariable=var, bg=self.colors["surface"],
                     fg=self.colors["navy"], font=("Segoe UI", 17, "bold")).pack(
                         anchor="w", padx=13, pady=(0, 11))

        self.tabs = ttk.Notebook(body)
        self.tabs.pack(fill="both", expand=True)

        results_frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(results_frame, text="  Performance & fundamentals  ")
        table_top = tk.Frame(results_frame, bg=self.colors["surface"])
        table_top.pack(fill="x", pady=(0, 8))
        tk.Label(table_top, text="Asset comparison", bg=self.colors["surface"],
                 fg=self.colors["navy"], font=("Segoe UI", 12, "bold")).pack(side="left")
        self.filter_var = tk.StringVar(value="All assets")
        filter_box = ttk.Combobox(table_top, textvariable=self.filter_var,
                    values=("All assets", "Stocks only", "ETFs only"),
                    state="readonly", width=16)
        filter_box.pack(side="right")
        filter_box.bind("<<ComboboxSelected>>", lambda _e: (self._apply_filter(), self._draw_chart()))

        cols = ("ticker", "type", "current_price", "observations", "total_return", "annual_return",
                "volatility", "sharpe", "current_ratio", "debt_equity",
                "pe_ratio", "health_score")
        # The Treeview must be a child of table_container because it is managed
        # with grid(). The container itself is packed into results_frame.
        table_container = ttk.Frame(results_frame)
        table_container.pack(fill="both", expand=True)
        table_container.rowconfigure(0, weight=1)
        table_container.columnconfigure(0, weight=1)

        self.results = ttk.Treeview(table_container, columns=cols, show="headings", height=10)
        headings = {
            "ticker": "TICKER", "type": "TYPE", "current_price": "CURRENT PRICE ($)",
            "observations": "TRADING DAYS", "total_return": "TOTAL RETURN %",
            "annual_return": "ANNUAL RETURN %",
            "volatility": "VOLATILITY %", "sharpe": "SHARPE RATIO",
            "current_ratio": "CURRENT RATIO", "debt_equity": "DEBT / EQUITY",
            "pe_ratio": "P/E RATIO", "health_score": "HEALTH SCORE",
        }
        widths = {"ticker": 82, "type": 72, "current_price": 125, "observations": 100,
                  "total_return": 115, "annual_return": 125, "volatility": 105, "sharpe": 100,
                  "current_ratio": 100, "debt_equity": 105, "pe_ratio": 85,
                  "health_score": 105}
        for col in cols:
            self.results.heading(col, text=headings[col],
                                 command=lambda c=col: self._sort_results(c))
            self.results.column(col, width=widths[col], minwidth=65,
                                anchor="center", stretch=True)

        # Both scrollbars and the Treeview share the same grid-managed parent.
        y_scroll = ttk.Scrollbar(table_container, orient="vertical",
                                 command=self.results.yview)
        x_scroll = ttk.Scrollbar(table_container, orient="horizontal",
                                 command=self.results.xview)
        self.y_scroll = y_scroll
        self.results.configure(yscrollcommand=self._sync_vertical_scrollbar,
                               xscrollcommand=x_scroll.set)

        self.results.grid(row=0, column=0, sticky="nsew")
        # The vertical scrollbar is shown only when the Treeview content
        # extends beyond the visible area.
        y_scroll.grid_remove()
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.results.tag_configure("even", background="#ffffff")
        self.results.tag_configure("odd", background="#f5f8fb")

        chart_frame = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(chart_frame, text="  Growth comparison  ")
        self.chart_frame = chart_frame
        self.chart_message = ttk.Label(chart_frame,
                    text="Fetch market data and run the analysis to explore performance.",
                    anchor="center")
        self.chart_message.pack(fill="x", pady=20)

        footer = tk.Frame(body, bg=self.colors["page"])
        footer.pack(fill="x", pady=(9, 0))
        self.status = tk.StringVar(value="Ready · Demo mode works offline")
        self.status_label = tk.Label(footer, textvariable=self.status,
                    bg=self.colors["page"], fg=self.colors["muted"],
                    font=("Segoe UI", 8), anchor="w")
        self.status_label.pack(side="left", fill="x", expand=True)

    def _draw_circle_progress(self, percent, label=None):
        # Retained as a harmless compatibility shim; the dashboard now has one bar.
        return

    def _apply_filter(self):
        if self.metrics.empty:
            return
        for item in self.results.get_children():
            self.results.delete(item)
        view = self.metrics.copy()
        choice = self.filter_var.get()
        if choice == "Stocks only":
            view = view[view["type"] == "Stock"]
        elif choice == "ETFs only":
            view = view[view["type"] == "ETF"]
        for _, row in view.iterrows():
            values = []
            for col in self.results["columns"]:
                value = row.get(col, "")
                if pd.isna(value):
                    values.append("")
                elif col == "current_price":
                    values.append(f"${value:,.2f}")
                elif isinstance(value, (float, np.floating)):
                    values.append(f"{value:.2f}")
                else:
                    values.append(value)
            tag = "even" if len(self.results.get_children()) % 2 == 0 else "odd"
            self.results.insert("", "end", values=values, tags=(tag,))

    def _sync_vertical_scrollbar(self, first, last):
        """Auto-hide the vertical scrollbar when every result row is visible."""
        self.y_scroll.set(first, last)
        try:
            needs_scroll = float(first) > 0.0 or float(last) < 1.0
        except (TypeError, ValueError):
            needs_scroll = True
        if needs_scroll:
            if not self.y_scroll.winfo_manager():
                self.y_scroll.grid(row=0, column=1, sticky="ns")
        else:
            if self.y_scroll.winfo_manager():
                self.y_scroll.grid_remove()

    def _sort_results(self, column):
        items = [(self.results.set(item, column), item)
                 for item in self.results.get_children("")]
        try:
            items.sort(key=lambda pair: float(pair[0]), reverse=True)
        except (ValueError, TypeError):
            items.sort(key=lambda pair: pair[0].lower())
        if getattr(self, "_sort_column", None) == column:
            items.reverse()
        self._sort_column = column
        for index, (_, item) in enumerate(items):
            self.results.move(item, "", index)

    def _busy(self, busy, message="", is_error=False):
        """Synchronize button states and the single progress indicator."""
        self.fetch_btn.configure(state="disabled" if busy else "normal")
        self.analyze_btn.configure(
            state="disabled" if busy or self.history.empty else "normal"
        )
        if busy:
            self.progress.configure(maximum=len(DEFAULT_ASSETS), value=0)
            self.progress_label.configure(text="Working…")
            self.progress_percent.configure(text="0%")
        elif is_error:
            self.progress.configure(value=0)
            self.progress_label.configure(text="Something went wrong · Try again")
            self.progress_percent.configure(text="0%")
        elif self.progress["value"] >= len(DEFAULT_ASSETS):
            self.progress_label.configure(text="Market data loaded successfully")
            self.progress_percent.configure(text="100%")
        else:
            self.progress_label.configure(text="Ready for the next update")
        if message:
            self.status.set(message)
        self.status_label.configure(
            fg=self.colors["red"] if is_error else self.colors["muted"]
        )

    def _run_bg(self, worker, callback):
        def run():
            try:
                result = worker()
                self._queue.put(("done", callback, result))
            except Exception as exc:
                self._queue.put(("error", None, exc))
        threading.Thread(target=run, daemon=True).start()

    def _poll_queue(self):
        try:
            while True:
                kind, callback, payload = self._queue.get_nowait()
                if kind == "done":
                    try:
                        callback(payload)
                    except Exception as exc:
                        self._handle_operation_error(exc)
                elif kind == "progress":
                    completed, total, ticker = payload
                    self.progress.configure(maximum=total, value=completed)
                    percent = int((completed / total) * 100) if total else 0
                    self.progress_percent.configure(text=f"{percent}%")
                    self.progress_label.configure(
                        text=f"Fetching {ticker}  ·  {completed} of {total} assets"
                    )
                else:
                    self._handle_operation_error(payload)
        except queue.Empty:
            pass
        self.after(150, self._poll_queue)

    def _handle_operation_error(self, error):
        """Show failures in the application window and always allow another fetch."""
        self._fetch_in_progress = False
        message = str(error).strip() or "An unknown error occurred."
        live_requested = self.fetch_mode.get() == "real"
        if live_requested:
            self.source_badge.configure(
                text="●  LIVE DATA UNAVAILABLE",
                bg="#6b2730",
                fg="#ffe0e0",
            )
        self._busy(False, f"Fetch/operation failed: {message}", is_error=True)
        source_name = "Yahoo Finance live" if live_requested else "demo"
        self._show_chart_message(f"Unable to load {source_name} data.\\n{message}")
        self.fetch_btn.configure(state="normal")

    def _report_progress(self, completed, total, ticker):
        # Called by the worker thread; Tk widgets are updated safely in _poll_queue.
        self._queue.put(("progress", None, (completed, total, ticker)))

    def _on_mode_selected(self):
        """Load the newly selected source immediately so the badge cannot go stale."""
        if getattr(self, "_fetch_in_progress", False):
            return
        self.fetch()

    def fetch(self):
        is_live_requested = self.fetch_mode.get() == "real"
        self._fetch_in_progress = True
        if is_live_requested:
            self.source_badge.configure(text="●  CONNECTING TO YAHOO FINANCE", bg="#203b56", fg="#ffe4a3")
            status_message = "Connecting to Yahoo Finance and fetching live market data..."
            chart_message = "Connecting to Yahoo Finance... Please wait."
        else:
            self.source_badge.configure(text="●  LOADING DEMO DATA", bg="#203b56", fg="#b9e8d0")
            status_message = "Loading offline demo market data..."
            chart_message = "Loading demo data... Please wait."
        self._busy(True, status_message)
        self.status_label.configure(foreground="#1d4ed8")
        self._show_chart_message(chart_message)

        if not is_live_requested:
            def worker():
                self._report_progress(0, len(DEFAULT_ASSETS), "Demo data")
                result = generate_sample_universe()
                self._report_progress(len(DEFAULT_ASSETS), len(DEFAULT_ASSETS), "Complete")
                return result
        else:
            def worker():
                # Live mode must never silently fall back to synthetic demo prices.
                # If Yahoo Finance fails, report the error to the user.
                return fetch_universe(progress_callback=self._report_progress)
        self._run_bg(worker, self._on_fetched)

    def _on_fetched(self, data):
        if not isinstance(data, dict) or data.get("history") is None:
            raise RuntimeError("Yahoo Finance returned an invalid or empty response.")
        if data["history"].empty:
            raise RuntimeError(
                "Yahoo Finance did not return any price data. Check the ticker symbols "
                "and your internet connection, then try again."
            )
        self.history = data["history"]
        self.fundamentals = data["fundamentals"]
        # Always return to the full universe after a refresh so ETFs are not
        # accidentally hidden by a previously selected Stocks-only filter.
        self.filter_var.set("All assets")
        self.data_source = data["data_source"]
        self.last_updated = datetime.now().strftime("%d %b %Y, %I:%M:%S %p")
        self.metrics = pd.DataFrame()
        self.result_path = None
        self.export_btn.configure(state="disabled")
        self.log_btn.configure(state="disabled")
        self.analyze_btn.configure(state="normal")
        self._show_chart_message("Data loaded. Click Analyze.")
        self.title(f"{APP_TITLE} - {self.data_source}")
        self.progress.configure(value=len(DEFAULT_ASSETS))
        self.progress_percent.configure(text="100%")
        self.progress_label.configure(text="Market data loaded successfully")
        is_live_data = str(self.data_source).startswith("Yahoo Finance")
        self.source_badge.configure(
            text="●  LIVE DATA" if is_live_data else "●  DEMO MODE",
            bg="#123f35" if is_live_data else "#203b56",
            fg="#b9f6d3" if is_live_data else "#b9e8d0",
        )
        self._fetch_in_progress = False
        self._busy(
            False,
            f"Loaded {len(self.history):,} daily prices. Source: {self.data_source}"
        )
        if data.get("warnings"):
            messagebox.showwarning("Data coverage", "\n".join(data["warnings"][:15]))

    def analyze(self):
        # Fixed 4% annual assumption is kept internally for a consistent Sharpe ratio.
        # It is intentionally not exposed as a dashboard setting.
        self._busy(True, "Calculating performance metrics…")
        self._run_bg(lambda: calculate_metrics(self.history, 0.04), self._on_analyzed)

    def _on_analyzed(self, metrics):
        self.metrics = metrics.merge(self.fundamentals, on=["ticker", "type"], how="left")
        self.metrics["health_score"] = self.metrics.apply(calculate_health_score, axis=1)
        # Keep the full universe: one row per successfully downloaded ticker.
        self.metrics = self.metrics.sort_values(["type", "ticker"], kind="stable")
        self.kpi_vars["assets"].set(f"{len(self.metrics)}")
        self.kpi_vars["stocks"].set(f"{int((self.metrics['type'] == 'Stock').sum())}")
        self.kpi_vars["etfs"].set(f"{int((self.metrics['type'] == 'ETF').sum())}")
        if not self.metrics.empty:
            best = self.metrics.loc[self.metrics["annual_return"].idxmax()]
            self.kpi_vars["best"].set(f"{best['ticker']}  {best['annual_return']:+.1f}%")
        self._apply_filter()
        self._draw_chart()
        self.export_btn.configure(state="normal")
        self.log_btn.configure(state="normal")
        self._busy(False, f"Analysis complete for {len(self.metrics)} assets.")

    def _show_chart_message(self, message):
        for child in self.chart_frame.winfo_children():
            child.destroy()
        ttk.Label(self.chart_frame, text=message, anchor="center").pack(fill="x", pady=20)

    def _draw_chart(self):
        """Draw clean, full-width growth and drawdown comparisons for stocks and ETFs."""
        for child in self.chart_frame.winfo_children():
            child.destroy()
        if Figure is None or FigureCanvasTkAgg is None:
            ttk.Label(
                self.chart_frame,
                text="Install matplotlib to display charts: pip install matplotlib",
                anchor="center"
            ).pack(fill="x", pady=20)
            return
        if self.history.empty:
            ttk.Label(self.chart_frame, text="Fetch market data to display the charts.",
                      anchor="center").pack(fill="x", pady=20)
            return

        choice = self.filter_var.get()
        visible_types = {"Stock", "ETF"} if choice == "All assets" else (
            {"Stock"} if choice == "Stocks only" else {"ETF"}
        )
        visible_history = self.history[
            self.history["type"].isin(visible_types)
        ].copy()
        if visible_history.empty:
            ttk.Label(self.chart_frame, text="No assets match the selected filter.",
                      anchor="center").pack(fill="x", pady=20)
            return

        from matplotlib import colormaps
        import matplotlib.dates as mdates

        # Two wide panels are easier to read than four cramped subplots.
        fig = Figure(figsize=(13.5, 8.0), dpi=100, facecolor="#f4f7fb")
        growth_ax = fig.add_subplot(211)
        drawdown_ax = fig.add_subplot(212)
        palettes = {"Stock": "Blues", "ETF": "Greens"}
        class_counts = {
            kind: int(visible_history.loc[visible_history["type"] == kind, "ticker"].nunique())
            for kind in ("Stock", "ETF")
        }

        for kind in ("Stock", "ETF"):
            if kind not in visible_types:
                continue
            subset = visible_history[visible_history["type"] == kind]
            tickers = sorted(subset["ticker"].dropna().unique())
            palette = colormaps[palettes[kind]]
            count = max(len(tickers), 1)

            for index, ticker in enumerate(tickers):
                group = subset[subset["ticker"] == ticker].sort_values("date")
                group = group.dropna(subset=["close"])
                if len(group) < 2:
                    continue

                prices = group["close"].astype(float)
                growth = prices / prices.iloc[0] * 100
                drawdown = (prices / prices.cummax() - 1) * 100
                # Darker shades improve contrast while preserving the class palette.
                color = palette(0.42 + 0.50 * index / max(count - 1, 1))
                label = f"{ticker}  ·  {kind}"

                growth_ax.plot(
                    group["date"], growth, label=label, color=color,
                    linewidth=2.0, alpha=0.98, solid_capstyle="round"
                )
                drawdown_ax.plot(
                    group["date"], drawdown, label=label, color=color,
                    linewidth=1.65, alpha=0.95, solid_capstyle="round"
                )

        growth_ax.axhline(100, color="#64748b", linewidth=1.15,
                          linestyle=(0, (5, 3)), alpha=0.9, label="$100 baseline")
        growth_ax.set_title("GROWTH OF $100 INVESTED", loc="left",
                            fontsize=12, fontweight="bold", color="#14243a", pad=13)
        growth_ax.set_ylabel("Portfolio value ($)", fontsize=9, color="#475569")
        growth_ax.legend(
            loc="upper left", ncol=5, frameon=True, fancybox=True,
            framealpha=0.92, facecolor="#ffffff", edgecolor="#e2e8f0",
            fontsize=8, handlelength=2.3, columnspacing=1.2
        )

        drawdown_ax.axhline(0, color="#64748b", linewidth=1.1, alpha=0.9)
        drawdown_ax.set_title("DRAWDOWN FROM PREVIOUS PEAK", loc="left",
                              fontsize=11, fontweight="bold", color="#14243a", pad=12)
        drawdown_ax.set_ylabel("Drawdown (%)", fontsize=9, color="#475569")
        drawdown_ax.set_xlabel("Trading date", fontsize=9, color="#475569")

        locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
        for ax in (growth_ax, drawdown_ax):
            ax.set_facecolor("#ffffff")
            ax.grid(axis="both", color="#e7edf4", linewidth=0.85)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", colors="#526174", labelsize=8, pad=5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#dbe3ec")
            ax.spines["bottom"].set_color("#dbe3ec")
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            ax.margins(x=0.015)

        source = self.data_source or "Market data"
        refreshed = self.last_updated or "Not yet fetched"
        fig.suptitle(
            f"MARKET PERFORMANCE  |  {source}  |  Updated {refreshed}",
            x=0.055, y=0.985, ha="left", fontsize=9,
            fontweight="bold", color="#526174"
        )
        fig.text(
            0.055, 0.012,
            "Growth is normalized to $100 at each asset's first available trading day. "
            "Stocks are shown in blue; ETFs are shown in green.",
            fontsize=8, color="#718096"
        )
        fig.subplots_adjust(left=0.075, right=0.985, top=0.91,
                            bottom=0.09, hspace=0.42)

        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)
        canvas.draw()

        def resize_chart(_event=None):
            width = max(self.chart_frame.winfo_width(), 820)
            height = max(self.chart_frame.winfo_height(), 560)
            fig.set_size_inches(width / fig.dpi, height / fig.dpi, forward=False)
            canvas.draw_idle()

        self.chart_frame.bind("<Configure>", resize_chart, add="+")
        self.chart_frame.after_idle(resize_chart)

    def export_csv(self):
        if self.metrics.empty:
            return
        path = filedialog.asksaveasfilename(
            initialdir=OUTPUT_DIR, defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")], initialfile="stock_etf_analysis.csv")
        if not path:
            return
        self.metrics.to_csv(path, index=False)
        self.result_path = path
        self.status.set(f"Results exported to {path}")
        messagebox.showinfo("Export complete", f"Saved results to:\n{path}")

    def log_to_chain(self):
        """Optional Sepolia transaction; requires WEB3_PROVIDER_URI and PRIVATE_KEY."""
        if self.metrics.empty:
            return
        if not messagebox.askyesno("Blockchain transaction",
                                   "This sends a transaction on Sepolia and may consume test ETH. Continue?"):
            return
        provider = os.getenv("WEB3_PROVIDER_URI")
        private_key = os.getenv("PRIVATE_KEY")
        if not provider or not private_key:
            messagebox.showwarning(
                "Configuration required",
                "Set WEB3_PROVIDER_URI and PRIVATE_KEY environment variables first.")
            return
        try:
            from web3 import Web3
            w3 = Web3(Web3.HTTPProvider(provider))
            account = w3.eth.account.from_key(private_key)
            payload = self.metrics.to_json(orient="records").encode()
            tx = {
                "from": account.address,
                "to": account.address,
                "value": 0,
                "nonce": w3.eth.get_transaction_count(account.address),
                "gas": 100000,
                "gasPrice": w3.eth.gas_price,
                "chainId": 11155111,
                "data": "0x" + payload.hex()[:4000],
            }
            signed = account.sign_transaction(tx)
            tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
            messagebox.showinfo("Transaction submitted", f"Sepolia transaction:\n{tx_hash.hex()}")
        except ImportError:
            messagebox.showerror("Missing package", "Install web3 with: pip install web3")
        except Exception as exc:
            messagebox.showerror("Blockchain error", str(exc))


if __name__ == "__main__":
    App().mainloop()
