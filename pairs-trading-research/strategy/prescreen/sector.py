import pandas as pd
from itertools import combinations

import config


def sector_grouping(sic):
    """Map a SIC code to a coarse sector letter using the SIC division ranges.

    Returns 'K' when the SIC is missing/unparseable (unknown sector).
    """
    try:
        first_two_digits = int(str(int(sic))[:2])
    except Exception:
        return "K"

    if 1 <= first_two_digits <= 9:
        # Agriculture, Forestry, and Fishing
        return "A"
    elif 10 <= first_two_digits <= 14:
        # Mining
        return "B"
    elif 15 <= first_two_digits <= 17:
        # Construction
        return "C"
    elif 20 <= first_two_digits <= 39:
        # Manufacturing
        return "D"
    elif 40 <= first_two_digits <= 49:
        # Transportation, Communications, Electric, Gas, and Sanitary Services
        return "E"
    elif 50 <= first_two_digits <= 51:
        # Wholesale Trade
        return "F"
    elif 52 <= first_two_digits <= 59:
        # Retail Trade
        return "G"
    elif 60 <= first_two_digits <= 67:
        # Finance, Insurance, and Real Estate
        return "H"
    elif 70 <= first_two_digits <= 89:
        # Services
        return "I"
    elif 91 <= first_two_digits <= 99:
        # Public Administration
        return "J"
    else:
        return "K"


def sector_pairs(price_df, sic_map, drop_unknown=config.DROP_UNKNOWN_SECTOR):
    """Pair up surviving stocks that share a common sector.

    This is a pairwise prescreen: instead of testing individual stocks, it takes
    the tickers that survived the market-cap and stationarity elimination and
    forms every within-sector combination.

    Parameters
    ----------
    price_df : wide price panel (from massive.py, post market-cap/stationarity)
               whose columns are the surviving tickers.
    sic_map  : mapping / Series of ticker -> SIC code. Sector can't be derived
               from prices, so the SIC per ticker is required.
    drop_unknown : if True, tickers with no valid SIC ('K') are excluded rather
               than paired together under a meaningless "unknown" sector.

    Returns
    -------
    DataFrame with columns stock_1, stock_2, sector -- one row per eligible pair.
    """
    sic = pd.Series(sic_map)
    tickers = list(price_df.columns)

    sector_groups = {}
    for ticker in tickers:
        sector = sector_grouping(sic.get(ticker))
        if drop_unknown and sector == "K":
            continue
        sector_groups.setdefault(sector, []).append(ticker)

    rows = []
    for sector, stocks in sector_groups.items():
        for stock_1, stock_2 in combinations(stocks, 2):
            rows.append({"stock_1": stock_1, "stock_2": stock_2, "sector": sector})

    return pd.DataFrame(rows, columns=["stock_1", "stock_2", "sector"])
