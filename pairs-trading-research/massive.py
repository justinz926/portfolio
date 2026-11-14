"""Pull two years of daily flat files from Massive and build the price DataFrame.

Downstream steps (prescreen/cointegration) consume a price panel: a wide frame
indexed by trading date with one column per ticker. This module handles the full
job of fetching the raw daily aggregate CSVs for the window and returning that
frame, caching downloads locally so it can be re-run cheaply.
"""

import glob
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import boto3
import pandas as pd
from botocore.config import Config

import config

BUCKET = config.BUCKET
PREFIX = config.PREFIX
PRODUCT = config.PRODUCT
TZ = config.TZ
CACHE_DIR = config.PRICE_CACHE_DIR

ACCESS_KEY_ID = config.ACCESS_KEY_ID
SECRET_ACCESS_KEY = config.SECRET_ACCESS_KEY
ENDPOINT = config.S3_ENDPOINT

API_BASE = config.API_BASE
API_KEY = config.API_KEY
REFERENCE_CACHE = config.REFERENCE_CACHE

START = pd.Timestamp(config.START)
END = pd.Timestamp(config.END)


def client():
    session = boto3.Session(
        aws_access_key_id=ACCESS_KEY_ID,
        aws_secret_access_key=SECRET_ACCESS_KEY,
    )
    return session.client(
        "s3",
        endpoint_url=ENDPOINT,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def download_range(start=START, end=END, product=PRODUCT, dest_dir=CACHE_DIR):
    """Download every daily flat file in [start, end] into `dest_dir`.

    Lists the bucket per month, filters by the date in each filename, and skips
    files already present so it can be re-run to resume. Returns local paths.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    os.makedirs(dest_dir, exist_ok=True)
    s3 = client()
    paginator = s3.get_paginator("list_objects_v2")
    out = []
    for month in pd.date_range(start.to_period("M").to_timestamp(), end, freq="MS"):
        prefix = f"{PREFIX}/{product}/{month:%Y/%m}/"
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                day = pd.Timestamp(key.split("/")[-1].split(".")[0])
                if start <= day <= end:
                    dest = os.path.join(dest_dir, key.split("/")[-1])
                    if not os.path.exists(dest):
                        s3.download_file(BUCKET, key, dest)
                    out.append(dest)
    return sorted(out)


def read_flat_file(path):
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["window_start"], unit="ns", utc=True).dt.tz_convert(TZ)
    df["date"] = ts.dt.tz_localize(None).dt.normalize()
    return df


def load(paths=None, start=START, end=END):
    """Read the cached flat files into one tidy long frame clipped to [start, end].

    Columns: ticker, date, open, high, low, close, volume, transactions.
    """
    if paths is None:
        paths = sorted(glob.glob(os.path.join(CACHE_DIR, "*.csv.gz")))
    df = pd.concat((read_flat_file(p) for p in paths), ignore_index=True)
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    cols = ["ticker", "date", "open", "high", "low", "close", "volume", "transactions"]
    return df[cols].sort_values(["date", "ticker"]).reset_index(drop=True)


def panel(df, field="close"):
    """Pivot the tidy frame into a wide date x ticker panel for one field."""
    agg = "sum" if field in ("volume", "transactions") else "last"
    return (
        df.sort_values(["date", "ticker"])
        .pivot_table(index="date", columns="ticker", values=field, aggfunc=agg)
        .sort_index()
    )


def filter_min_days(price_df, min_days=config.MIN_TRADING_DAYS):
    """Drop tickers with fewer than `min_days` actual observations in the window.

    A purely price-based screen (counts non-NaN closes per ticker). Run before
    any reference API calls so we never fetch details for thinly-traded or
    short-history tickers we're going to discard anyway.
    """
    counts = price_df.notna().sum()
    keep = counts[counts >= min_days].index
    return price_df[keep]


def filter_common_stock(price_df, cache_path=REFERENCE_CACHE):
    """Keep only common stock (type == 'CS'); drop ETFs, funds, warrants, units, ...

    Ticker type comes from the reference API, so this fetches reference details --
    but only for whatever survived `filter_min_days`, keeping the fetch small.
    """
    ref = reference_details(list(price_df.columns), cache_path=cache_path)
    keep = set(ref.index[ref["type"] == "CS"])
    return price_df[[t for t in price_df.columns if t in keep]]


def price_dataframe(field=config.PRICE_FIELD, start=START, end=END):
    """End-to-end: download the window, read it, and return the price panel.

    Only individual common stocks with at least `config.MIN_TRADING_DAYS` days of
    data are kept. The cheap min-days screen runs first so the (API-backed)
    common-stock screen only ever fetches reference data for the survivors.

    This is the DataFrame the later strategy steps operate on.
    """
    download_range(start, end)
    prices = panel(load(start=start, end=end), field)
    prices = filter_min_days(prices)
    if config.COMMON_STOCK_ONLY:
        prices = filter_common_stock(prices)
    return prices


REFERENCE_COLUMNS = ["type", "sic_code", "shares_outstanding", "market_cap"]


def ticker_details(ticker):
    """Fetch one ticker's reference row from the Massive REST API.

    Returns a dict with type (e.g. 'CS' common stock, 'ETF', ...), sic_code,
    shares_outstanding (weighted, falling back to share-class), and market_cap.
    Missing/unknown tickers come back as None.
    """
    url = f"{API_BASE}/v3/reference/tickers/{ticker}?apiKey={API_KEY}"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            res = json.load(resp).get("results", {})
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        res = {}
    shares = res.get("weighted_shares_outstanding") or res.get(
        "share_class_shares_outstanding"
    )
    return {
        "ticker": ticker,
        "type": res.get("type"),
        "sic_code": res.get("sic_code"),
        "shares_outstanding": shares,
        "market_cap": res.get("market_cap"),
    }


def reference_details(tickers, max_workers=config.REFERENCE_MAX_WORKERS, cache_path=REFERENCE_CACHE):
    """Reference table (sic_code, shares_outstanding, market_cap) for `tickers`.

    Results are cached to `cache_path`; only tickers missing from the cache are
    fetched from the API, so re-runs are cheap. Returns a DataFrame indexed by
    ticker.
    """
    tickers = list(dict.fromkeys(tickers))

    if cache_path and os.path.exists(cache_path):
        cached = pd.read_csv(cache_path).set_index("ticker")
    else:
        cached = pd.DataFrame(columns=REFERENCE_COLUMNS)
        cached.index.name = "ticker"

    # Ensure every expected column exists (older caches predate the `type` column).
    for col in REFERENCE_COLUMNS:
        if col not in cached.columns:
            cached[col] = pd.NA

    # Fetch tickers we've never seen, plus any cached before `type` was tracked.
    missing = [
        t for t in tickers
        if t not in cached.index or pd.isna(cached.at[t, "type"])
    ]
    if missing:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            rows = list(ex.map(ticker_details, missing))
        fetched = pd.DataFrame(rows).set_index("ticker")
        stale = [t for t in missing if t in cached.index]
        cached = pd.concat([cached.drop(index=stale), fetched])[REFERENCE_COLUMNS]
        if cache_path:
            cached.reset_index().to_csv(cache_path, index=False)

    return cached.loc[[t for t in tickers if t in cached.index]]


def reference_maps(tickers, cache_path=REFERENCE_CACHE):
    """Convenience: return (shares_outstanding, sic_map) dicts for `tickers`."""
    ref = reference_details(tickers, cache_path=cache_path)
    shares_outstanding = ref["shares_outstanding"].dropna().to_dict()
    sic_map = ref["sic_code"].dropna().to_dict()
    return shares_outstanding, sic_map


if __name__ == "__main__":
    # Build the price DataFrame in-memory. Other steps import `price_dataframe`
    # (or `load` for the tidy long frame) and consume the returned DataFrame
    # directly, so nothing is written to disk here.
    prices = price_dataframe()
    print(f"price panel: {prices.shape[0]} trading days x {prices.shape[1]} tickers")
    print(f"date range: {prices.index.min().date()} -> {prices.index.max().date()}")
    print(prices.iloc[:5, :5])