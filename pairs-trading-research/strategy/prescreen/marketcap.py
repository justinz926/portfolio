import pandas as pd

import config

MARKET_CAP_THRESHOLD = config.MARKET_CAP_THRESHOLD


def market_cap_filter(price_df, shares_outstanding, threshold=MARKET_CAP_THRESHOLD):
    """Drop tickers whose market cap is below `threshold`.

    Parameters
    ----------
    price_df : wide price panel from massive.py -- index=date, columns=ticker,
               values=close price.
    shares_outstanding : mapping / Series of ticker -> shares outstanding.
               Market cap can't be derived from closes alone, so shares are
               required; market cap is estimated as (latest close x shares).
    threshold : minimum market cap to keep (default 5e8).

    Returns
    -------
    The price panel with the failing tickers (columns) removed.
    """
    shares = pd.Series(shares_outstanding, dtype="float64")
    latest_close = price_df.ffill().iloc[-1]
    market_cap = latest_close * shares.reindex(latest_close.index)
    keep = market_cap[market_cap >= threshold].index
    return price_df[keep]
