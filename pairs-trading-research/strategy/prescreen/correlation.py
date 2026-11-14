import pandas as pd

import config

# Easily tuned: pairs with correlation below this are dropped.
CORRELATION_LIMIT = config.CORRELATION_LIMIT


def add_pearson_correlation(pairs_df: pd.DataFrame,
                            price_df: pd.DataFrame,
                            corr_col: str = "pearson_correlation") -> pd.DataFrame:
    """Append each pair's Pearson correlation as a new column.

    Parameters
    ----------
    pairs_df : DataFrame of candidate pairs with columns stock_1, stock_2
               (e.g. the output of sector.sector_pairs).
    price_df : wide price panel from massive.py -- index=date, columns=ticker,
               values=close price. The two tickers' series are pulled from here.
    corr_col : name of the correlation column to add.

    Returns
    -------
    A copy of pairs_df with the correlation column appended.

    Computes the full ticker x ticker correlation matrix once (vectorized) and
    indexes into it per pair, instead of recomputing pearsonr row-by-row --
    the row-wise version takes minutes at sector-pair fan-out (10^5-10^6 rows).
    """
    corr_matrix = price_df.corr()
    col_index = {ticker: i for i, ticker in enumerate(corr_matrix.columns)}
    values = corr_matrix.to_numpy()

    i = pairs_df["stock_1"].map(col_index).to_numpy()
    j = pairs_df["stock_2"].map(col_index).to_numpy()

    out = pairs_df.copy()
    out[corr_col] = values[i, j]
    return out


def filter_by_correlation(pairs_df: pd.DataFrame,
                          limit: float = CORRELATION_LIMIT,
                          corr_col: str = "pearson_correlation") -> pd.DataFrame:
    """Drop pairs whose correlation is below `limit`. Change `limit` to tune."""
    kept = pairs_df[pairs_df[corr_col] >= limit]
    return kept.reset_index(drop=True)
