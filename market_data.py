"""Yahoo Finance market-data acquisition for stock and ETF comparisons.

Live mode uses Yahoo Finance's chart and quoteSummary endpoints.  If you need
an offline demonstration, generate_sample_universe() creates clearly-labelled
synthetic data; it is not real market data.
"""

import json
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from datetime import date, datetime, timedelta, timezone


DEFAULT_ASSETS = [
    ("AAPL", "Stock"), ("MSFT", "Stock"), ("AMZN", "Stock"),
    ("GOOGL", "Stock"), ("META", "Stock"), ("NVDA", "Stock"),
    ("JPM", "Stock"), ("JNJ", "Stock"), ("XOM", "Stock"),
    ("WMT", "Stock"), ("SPY", "ETF"), ("QQQ", "ETF"),
    ("VTI", "ETF"), ("IVV", "ETF"),
]

# (illustrative starting price, annual drift, annual volatility)
SAMPLE_ASSET_MODELS = {
    "AAPL": (185.0, 0.12, 0.24), "MSFT": (370.0, 0.11, 0.22),
    "AMZN": (155.0, 0.14, 0.30), "GOOGL": (140.0, 0.12, 0.25),
    "META": (350.0, 0.16, 0.34), "NVDA": (50.0, 0.24, 0.52),
    "JPM": (170.0, 0.08, 0.21), "JNJ": (155.0, 0.07, 0.16),
    "XOM": (105.0, 0.09, 0.24), "WMT": (160.0, 0.08, 0.17),
    "SPY": (450.0, 0.10, 0.15), "QQQ": (380.0, 0.13, 0.22),
    "VTI": (230.0, 0.10, 0.15), "IVV": (450.0, 0.10, 0.15),
}

# (current ratio, debt/equity, return on equity)
SAMPLE_STOCK_FUNDAMENTALS = {
    "AAPL": (0.95, 4.5, 1.45), "MSFT": (1.8, 0.45, 0.36),
    "AMZN": (1.05, 0.82, 0.22), "GOOGL": (2.1, 0.12, 0.28),
    "META": (2.5, 0.18, 0.35), "NVDA": (4.0, 0.40, 0.90),
    "JPM": (1.1, 1.1, 0.14), "JNJ": (1.2, 0.55, 0.19),
    "XOM": (1.3, 0.22, 0.17), "WMT": (0.85, 0.90, 0.20),
}

SAMPLE_ETF_HOLDINGS = {
    "SPY": [("MSFT", .07), ("AAPL", .065), ("NVDA", .06),
            ("AMZN", .04), ("GOOGL", .035), ("META", .025),
            ("JPM", .013), ("JNJ", .01), ("XOM", .008), ("WMT", .008)],
    "QQQ": [("MSFT", .09), ("AAPL", .08), ("NVDA", .08),
            ("AMZN", .05), ("GOOGL", .04), ("META", .035),
            ("JPM", .01), ("JNJ", .005), ("XOM", .003), ("WMT", .004)],
    "VTI": [("MSFT", .06), ("AAPL", .055), ("NVDA", .05),
            ("AMZN", .035), ("GOOGL", .03), ("META", .02),
            ("JPM", .012), ("JNJ", .01), ("XOM", .008), ("WMT", .008)],
    "IVV": [("MSFT", .07), ("AAPL", .065), ("NVDA", .06),
            ("AMZN", .04), ("GOOGL", .035), ("META", .025),
            ("JPM", .013), ("JNJ", .01), ("XOM", .008), ("WMT", .008)],
}

FUNDAMENTAL_MODULES = (
    "balanceSheetHistory,incomeStatementHistory,topHoldings"
)
FIVE_YEARS_SECONDS = int(5 * 365.25 * 24 * 60 * 60)
SAMPLE_DATA_SOURCE = "SYNTHETIC DEMO - not real market data"


class YahooFinanceClient:
    """Small standard-library client for Yahoo Finance endpoints."""

    def __init__(self, timeout=20):
        self.timeout = timeout
        self.cookies = CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.cookies)
        )
        self.opener.addheaders = [
            ("User-Agent", "Mozilla/5.0 (compatible; StockEtfAnalytics/1.0)")
        ]
        self._crumb = None

    def _read_url(self, url):
        try:
            with self.opener.open(url, timeout=self.timeout) as response:
                return response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Yahoo Finance returned HTTP {exc.code}: {body[:200]}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise ConnectionError(
                f"Unable to reach Yahoo Finance "
                f"({urllib.parse.urlsplit(url).hostname}): {exc}"
            ) from exc

    def _json_url(self, url):
        try:
            return json.loads(self._read_url(url))
        except json.JSONDecodeError as exc:
            raise RuntimeError("Yahoo Finance returned invalid JSON.") from exc

    def _get_crumb(self):
        if self._crumb is not None:
            return self._crumb
        try:
            self._read_url("https://fc.yahoo.com")
        except RuntimeError as exc:
            # fc.yahoo.com commonly responds with 404 after issuing the session cookie.
            if "HTTP 404" not in str(exc):
                raise
        crumb = self._read_url(
            "https://query1.finance.yahoo.com/v1/test/getcrumb"
        ).strip()
        if not crumb or "\n" in crumb:
            raise RuntimeError("Yahoo Finance did not provide an API session crumb.")
        self._crumb = crumb
        return crumb

    def get_prices(self, ticker):
        end = int(time.time())
        start = end - FIVE_YEARS_SECONDS
        query = urllib.parse.urlencode({
            "period1": start, "period2": end, "interval": "1d",
            "events": "div,splits",
        })
        url = (
            "https://query1.finance.yahoo.com/v8/finance/chart/"
            f"{urllib.parse.quote(ticker)}?{query}"
        )
        payload = self._json_url(url)
        chart = payload.get("chart", {})
        if chart.get("error"):
            raise RuntimeError(
                f"{ticker}: {chart['error'].get('description', 'price history unavailable')}"
            )
        results = chart.get("result") or []
        if not results:
            raise RuntimeError(f"{ticker}: Yahoo Finance returned no price history.")
        result = results[0]
        timestamps = result.get("timestamp") or []
        indicators = result.get("indicators") or {}
        quote = (indicators.get("quote") or [{}])[0]
        adjusted = (indicators.get("adjclose") or [{}])[0].get("adjclose") or []
        closes = quote.get("close") or []
        history = []
        for index, (stamp, close) in enumerate(zip(timestamps, closes)):
            if close is None or not math.isfinite(float(close)) or float(close) <= 0:
                continue
            adjusted_close = adjusted[index] if index < len(adjusted) else close
            if adjusted_close is None or not math.isfinite(float(adjusted_close)):
                adjusted_close = close
            history.append({
                "date": datetime.fromtimestamp(stamp, timezone.utc).date().isoformat(),
                "ticker": ticker,
                "asset_type": "",
                "adjusted_close": round(float(adjusted_close), 4),
                "data_source": "Yahoo Finance",
            })
        if not history:
            raise RuntimeError(f"{ticker}: no valid closing prices were returned.")
        return history

    def _quote_summary(self, ticker):
        modules = urllib.parse.quote(FUNDAMENTAL_MODULES)
        crumb = urllib.parse.quote(self._get_crumb())
        query = urllib.parse.urlencode({"modules": FUNDAMENTAL_MODULES, "crumb": self._crumb})
        url = (
            "https://query1.finance.yahoo.com/v10/finance/quoteSummary/"
            f"{urllib.parse.quote(ticker)}?{query}"
        )
        payload = self._json_url(url)
        summary = (payload.get("quoteSummary") or {})
        if summary.get("error"):
            raise RuntimeError(
                f"{ticker}: {summary['error'].get('description', 'fundamentals unavailable')}"
            )
        results = summary.get("result") or []
        if not results:
            raise RuntimeError(f"{ticker}: Yahoo Finance returned no fundamentals.")
        return results[0]

    @staticmethod
    def _raw(value):
        try:
            if isinstance(value, dict):
                value = value.get("raw")
            result = float(value)
            return result if math.isfinite(result) else None
        except (TypeError, ValueError):
            return None

    @classmethod
    def _statement_value(cls, statement, *names):
        for name in names:
            if name in statement:
                return cls._raw(statement[name])
        return None

    def get_stock_fundamentals(self, ticker):
        summary = self._quote_summary(ticker)
        balance_module = summary.get("balanceSheetHistory") or {}
        income_module = summary.get("incomeStatementHistory") or {}
        balances = balance_module.get("balanceSheetStatements") or []
        incomes = income_module.get("incomeStatementHistory") or []
        if not balances:
            raise RuntimeError(f"{ticker}: annual balance-sheet statements are unavailable.")
        balance = balances[0]
        income = incomes[0] if incomes else {}
        current_assets = self._statement_value(
            balance, "totalCurrentAssets", "currentAssets"
        )
        current_liabilities = self._statement_value(
            balance, "totalCurrentLiabilities", "currentLiabilities"
        )
        liabilities = self._statement_value(
            balance, "totalLiab", "totalLiabilities"
        )
        equity = self._statement_value(
            balance, "totalStockholderEquity", "stockholdersEquity"
        )
        net_income = self._statement_value(income, "netIncome")
        current_ratio = (
            current_assets / current_liabilities
            if current_assets is not None and current_liabilities
            else None
        )
        debt_to_equity = (
            liabilities / equity if liabilities is not None and equity else None
        )
        roe = (
            net_income / equity
            if net_income is not None and equity is not None and equity > 0
            else None
        )
        return {
            "ticker": ticker, "asset_type": "Stock",
            "current_ratio": current_ratio,
            "debt_to_equity": debt_to_equity,
            "roe": roe,
            "health_score": self._health_score(current_ratio, debt_to_equity, roe),
            "fundamental_source": "Latest annual statements",
        }

    def get_top_holdings(self, ticker):
        summary = self._quote_summary(ticker)
        holdings = ((summary.get("topHoldings") or {}).get("holdings") or [])
        parsed = []
        for holding in holdings[:10]:
            symbol = holding.get("symbol")
            weight = self._raw(holding.get("holdingPercent"))
            if symbol and weight is not None and weight > 0:
                parsed.append((symbol, weight))
        return parsed

    @staticmethod
    def _health_score(current_ratio, debt_to_equity, roe):
        checks = []
        if current_ratio is not None:
            checks.append(current_ratio >= 1.5)
        if debt_to_equity is not None:
            checks.append(debt_to_equity <= 1.0)
        if roe is not None:
            checks.append(roe > 0.15)
        return 100.0 * sum(checks) / len(checks) if checks else None


def _weighted_average(values):
    eligible = [
        (value, weight) for value, weight in values
        if value is not None and weight > 0
    ]
    total_weight = sum(weight for _, weight in eligible)
    if not total_weight:
        return None
    return sum(value * weight for value, weight in eligible) / total_weight


def generate_sample_universe(seed=20261119, today=None):
    """Create reproducible synthetic five-year prices and illustrative fundamentals."""
    end_date = today or date.today()
    start_date = end_date - timedelta(days=FIVE_YEARS_SECONDS // (24 * 60 * 60))
    dates = []
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:
            dates.append(current)
        current += timedelta(days=1)

    market_rng = random.Random(seed)
    market_returns = [market_rng.gauss(0.0003, 0.011) for _ in dates]
    history = []
    stock_data = {}

    for index, (ticker, asset_type) in enumerate(DEFAULT_ASSETS):
        initial_price, annual_drift, annual_volatility = SAMPLE_ASSET_MODELS[ticker]
        beta = 0.78 if asset_type == "ETF" else 0.85
        idiosyncratic_volatility = math.sqrt(
            max(0.0, annual_volatility ** 2 - (beta * 0.011) ** 2)
        )
        rng = random.Random(seed + index + 1)
        price = initial_price
        for day, market_return in zip(dates, market_returns):
            daily_log_return = (
                annual_drift / 252
                - annual_volatility ** 2 / (2 * 252)
                + beta * market_return
                + rng.gauss(0.0, idiosyncratic_volatility / math.sqrt(252))
            )
            price *= math.exp(daily_log_return)
            history.append({
                "date": day.isoformat(), "ticker": ticker,
                "asset_type": asset_type,
                "adjusted_close": round(price, 4),
                "data_source": SAMPLE_DATA_SOURCE,
            })

        if asset_type == "Stock":
            current_ratio, debt_to_equity, roe = SAMPLE_STOCK_FUNDAMENTALS[ticker]
            stock_data[ticker] = {
                "ticker": ticker, "asset_type": "Stock",
                "current_ratio": current_ratio,
                "debt_to_equity": debt_to_equity, "roe": roe,
                "health_score": YahooFinanceClient._health_score(
                    current_ratio, debt_to_equity, roe
                ),
                "fundamental_source": "Synthetic demo values",
            }

    fundamentals = list(stock_data.values())
    for ticker, asset_type in DEFAULT_ASSETS:
        if asset_type != "ETF":
            continue
        holdings = SAMPLE_ETF_HOLDINGS[ticker]
        components = [(stock_data[symbol], weight) for symbol, weight in holdings]
        fundamentals.append({
            "ticker": ticker, "asset_type": "ETF",
            "current_ratio": _weighted_average(
                [(row["current_ratio"], weight) for row, weight in components]
            ),
            "debt_to_equity": _weighted_average(
                [(row["debt_to_equity"], weight) for row, weight in components]
            ),
            "roe": _weighted_average(
                [(row["roe"], weight) for row, weight in components]
            ),
            "health_score": _weighted_average(
                [(row["health_score"], weight) for row, weight in components]
            ),
            "fundamental_source": "Synthetic demo (weighted top holdings)",
        })

    return {
        "history": sorted(history, key=lambda row: (row["ticker"], row["date"])),
        "fundamentals": fundamentals,
        "warnings": [],
        "data_source": SAMPLE_DATA_SOURCE,
    }


def fetch_universe():
    """Fetch five-year adjusted prices and available balance-sheet health data."""
    client = YahooFinanceClient()
    warnings = []
    history = []
    fundamentals = []
    stock_data = {}

    for ticker, asset_type in DEFAULT_ASSETS:
        try:
            rows = client.get_prices(ticker)
            for row in rows:
                row["asset_type"] = asset_type
                row["data_source"] = "Yahoo Finance"
            history.extend(rows)
        except ConnectionError as exc:
            raise RuntimeError(
                "The connection to Yahoo Finance was reset before price data "
                "could be downloaded. This usually means the network, proxy, "
                "or firewall is blocking its endpoints. If your organization "
                "provides an HTTPS proxy, configure HTTPS_PROXY locally and retry. "
                "Otherwise ask the network administrator to allow "
                "query1.finance.yahoo.com and fc.yahoo.com. "
                "Do not disable TLS certificate verification.\n"
                f"Details: {exc}"
            ) from exc
        except Exception as exc:
            warnings.append(f"Price history for {ticker}: {exc}")

        if asset_type == "Stock":
            try:
                stock_data[ticker] = client.get_stock_fundamentals(ticker)
                fundamentals.append(stock_data[ticker])
            except Exception as exc:
                warnings.append(f"Balance-sheet data for {ticker}: {exc}")

    for ticker, asset_type in DEFAULT_ASSETS:
        if asset_type != "ETF":
            continue
        try:
            holdings = client.get_top_holdings(ticker)
            if not holdings:
                raise RuntimeError("No top holdings were returned.")
        except Exception as exc:
            warnings.append(f"Top holdings for {ticker}: {exc}")
            fundamentals.append({
                "ticker": ticker, "asset_type": "ETF", "current_ratio": None,
                "debt_to_equity": None, "roe": None, "health_score": None,
                "fundamental_source": "Top holdings unavailable",
            })
            continue

        components = []
        for holding, weight in holdings:
            if holding not in stock_data:
                try:
                    stock_data[holding] = client.get_stock_fundamentals(holding)
                except Exception as exc:
                    warnings.append(
                        f"Top-holding fundamental for {holding} ({ticker}): {exc}"
                    )
                    stock_data[holding] = None
            data = stock_data[holding]
            if data and data["health_score"] is not None:
                components.append((data, weight))

        total_weight = sum(weight for _, weight in components)
        if total_weight:
            fundamentals.append({
                "ticker": ticker, "asset_type": "ETF",
                "current_ratio": _weighted_average(
                    [(row["current_ratio"], weight) for row, weight in components]
                ),
                "debt_to_equity": _weighted_average(
                    [(row["debt_to_equity"], weight) for row, weight in components]
                ),
                "roe": _weighted_average(
                    [(row["roe"], weight) for row, weight in components]
                ),
                "health_score": _weighted_average(
                    [(row["health_score"], weight) for row, weight in components]
                ),
                "fundamental_source": f"Weighted top holdings ({len(components)})",
            })
        else:
            warnings.append(
                f"Balance-sheet health for {ticker}: no top holdings had usable fundamentals."
            )
            fundamentals.append({
                "ticker": ticker, "asset_type": "ETF", "current_ratio": None,
                "debt_to_equity": None, "roe": None, "health_score": None,
                "fundamental_source": "Top holdings unavailable",
            })

    if not history:
        detail = "\n".join(warnings[:10])
        raise RuntimeError(
            f"No price histories could be fetched from Yahoo Finance.\n{detail}"
        )
    return {
        "history": sorted(history, key=lambda row: (row["ticker"], row["date"])),
        "fundamentals": fundamentals,
        "warnings": warnings,
        "data_source": "Yahoo Finance",
    }


if __name__ == "__main__":
    # Run with --demo to avoid network access.
    import argparse
    parser = argparse.ArgumentParser(description="Fetch stock and ETF market data.")
    parser.add_argument("--demo", action="store_true",
                        help="Generate synthetic offline demo data.")
    args = parser.parse_args()
    result = generate_sample_universe() if args.demo else fetch_universe()
    print(f"Source: {result['data_source']}")
    print(f"Price rows: {len(result['history'])}")
    print(f"Fundamental rows: {len(result['fundamentals'])}")
    print(f"Warnings: {len(result['warnings'])}")
