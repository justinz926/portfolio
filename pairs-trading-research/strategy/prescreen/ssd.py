import pandas as pd

import config

# Number of best (lowest-SSD) pairs to keep per sector.
TOP_N_PER_SECTOR = config.TOP_N_PER_SECTOR


def calculate_ssd(stock1_prices, stock2_prices):
    price_difference = stock1_prices - stock2_prices
    squared_difference = price_difference ** 2
    return squared_difference.sum()


def _pair_ssd(price_df, stock_1, stock_2):
    """SSD between two normalized (start=1) price series pulled from the panel."""
    joined = pd.concat([price_df[stock_1], price_df[stock_2]], axis=1).dropna()
    if len(joined) < 2:
        return float("nan")
    a = joined.iloc[:, 0] / joined.iloc[:, 0].iloc[0]
    b = joined.iloc[:, 1] / joined.iloc[:, 1].iloc[0]
    return calculate_ssd(a, b)


def add_ssd(pairs_df: pd.DataFrame,
            price_df: pd.DataFrame,
            ssd_col: str = "ssd") -> pd.DataFrame:
    """Append the normalized SSD for each candidate pair as a new column."""
    out = pairs_df.copy()
    if out.empty:
        # DataFrame.apply(axis=1) on an empty frame returns an empty
        # DataFrame instead of a Series, which breaks column assignment.
        out[ssd_col] = pd.Series(dtype="float64")
        return out
    out[ssd_col] = out.apply(
        lambda row: _pair_ssd(price_df, row["stock_1"], row["stock_2"]), axis=1
    )
    return out


def top_pairs_by_sector(pairs_df: pd.DataFrame,
                        price_df: pd.DataFrame,
                        n: int = TOP_N_PER_SECTOR,
                        ssd_col: str = "ssd") -> pd.DataFrame:
    """Rank pairs by SSD and keep the top `n` (lowest SSD) within each sector.

    Parameters
    ----------
    pairs_df : candidate pairs with columns stock_1, stock_2, sector (after the
               correlation prescreen).
    price_df : wide price panel from massive.py used to compute SSD.
    n        : how many best pairs to keep per sector (default 50).

    Returns
    -------
    The candidate-pairs DataFrame with an `ssd` column, restricted to the top
    `n` lowest-SSD pairs in each sector (up to n x number-of-sectors rows).
    """
    ranked = add_ssd(pairs_df, price_df, ssd_col)
    ranked = ranked.sort_values(ssd_col, ascending=True)
    top = ranked.groupby("sector", group_keys=False).head(n)
    return top.reset_index(drop=True)
