"""Central configuration for the pairs-trading pipeline.
"""

import os
import pandas as pd

# ---------------------------------------------------------------------------
# Massive data source: flat files (S3) + REST reference API
# ---------------------------------------------------------------------------
ACCESS_KEY_ID = os.environ.get("MASSIVE_ACCESS_KEY_ID", "")
SECRET_ACCESS_KEY = os.environ.get("MASSIVE_SECRET_ACCESS_KEY", "")
S3_ENDPOINT = "https://files.massive.com"
API_BASE = "https://api.massive.com"
API_KEY = SECRET_ACCESS_KEY  # the S3 secret also authenticates the REST API

BUCKET = "flatfiles"
PREFIX = "us_stocks_sip"  # all US stocks on the SIP feed (NYSE, Nasdaq, ...)
PRODUCT = "day_aggs_v1"   # daily OHLCV aggregate flat files
TZ = "Asia/Singapore"     # timezone used to stamp each trading day

# ---------------------------------------------------------------------------
# Data window & local caches
# ---------------------------------------------------------------------------
PRICE_LOOKBACK_DAYS = 850     # calendar days of history to pull each run (~2.3yr;
                              # buffer above the 500-trading-day cointegration minimum
                              # since weekends/holidays eat into calendar days)
END = pd.Timestamp.now().normalize()          # rolling: always "today" at run time
START = END - pd.Timedelta(days=PRICE_LOOKBACK_DAYS)  # inclusive start of the price history
PRICE_FIELD = "close"        # which OHLCV field to build the price panel from
PRICE_CACHE_DIR = "price_cache"   # where raw daily CSVs are cached
REFERENCE_CACHE = "reference.csv"  # where ticker reference data is cached
WINDOW = 20                        # rolling window for spread z-score

# ---------------------------------------------------------------------------
# Reference fetch (shares outstanding + SIC from the REST API)
# ---------------------------------------------------------------------------
REFERENCE_MAX_WORKERS = 32   # parallel requests when fetching ticker details

# ---------------------------------------------------------------------------
# Universe filter (applied in massive.py while building the price panel)
# ---------------------------------------------------------------------------
COMMON_STOCK_ONLY = True   # keep only type == 'CS' (drop ETFs, funds, warrants, units, ...)
MIN_TRADING_DAYS = 500     # drop tickers with fewer than this many days of price data

# ---------------------------------------------------------------------------
# Prescreen: market-cap elimination
# ---------------------------------------------------------------------------
MARKET_CAP_THRESHOLD = 5e8   # drop tickers below this market cap (USD)

# ---------------------------------------------------------------------------
# Prescreen: stationarity elimination (ADF on each stock's prices)
# ---------------------------------------------------------------------------
STATIONARITY_SIGNIFICANCE = 0.05  # ADF p-value cutoff to keep a stock

# ---------------------------------------------------------------------------
# Prescreen: sector pairing
# ---------------------------------------------------------------------------
DROP_UNKNOWN_SECTOR = True   # exclude tickers with no valid SIC ('K') from pairing

# ---------------------------------------------------------------------------
# Prescreen: correlation
# ---------------------------------------------------------------------------
CORRELATION_LIMIT = 0.80     # keep pairs with Pearson correlation >= this

# ---------------------------------------------------------------------------
# Prescreen: SSD ranking
# ---------------------------------------------------------------------------
TOP_N_PER_SECTOR = 50        # keep the N lowest-SSD pairs within each sector

# ---------------------------------------------------------------------------
# Cointegration
# ---------------------------------------------------------------------------
EG_SIGNIFICANCE = 0.05       # Engle-Granger cointegration p-value cutoff
JOHANSEN_DET_ORDER = 0       # deterministic trend order for the Johansen test
JOHANSEN_MAX_LAGS = 10       # max lags considered when selecting the VECM order

# ---------------------------------------------------------------------------
# OU / mean-reversion filter (half-life in trading days)
# ---------------------------------------------------------------------------
OU_MIN_HALF_LIFE = 1
OU_MAX_HALF_LIFE = 30

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
FINAL_OUTPUT = "final_candidate_pairs.csv"

# ---------------------------------------------------------------------------
# Alpaca auto-trade
# ---------------------------------------------------------------------------
ALPACA_ENTRY_Z = 2.0          # |z| at/above this opens a new pair position
ALPACA_EXIT_Z = 0.5           # |z| at/below this closes an open position (reverted)
ALPACA_STOPLOSS_Z = 3.0       # |z| at/above this force-closes an open position
ALPACA_PORTFOLIO_VALUE = 1000000  # max total gross notional for new entries in one run (USD)
ALPACA_AUTO_TRADE = True         # run Alpaca orders at end of execution.py (needs API keys)
ALPACA_ALLOC_SCHEME = "risk_parity"  # split the cap across new entries by "risk_parity"
                                     # (inverse-vol, validated) or "z_weighted" (previous)
SIZING_VOL_LOOKBACK = 60          # trailing days for the inverse-vol (risk-parity) sizing estimate

# ---------------------------------------------------------------------------
# GUI dashboard
# ---------------------------------------------------------------------------
GUI_REFRESH_MINUTES = 5
GUI_WINDOW_GEOMETRY = "1400x1400"
