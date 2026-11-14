import math

import statsmodels.api as sm

import config

SIGNIFICANCE = config.STATIONARITY_SIGNIFICANCE

# ADF needs a reasonable number of observations to be meaningful/stable.
MIN_OBS = 20


def stationary_test(series, significance=SIGNIFICANCE):
    """Augmented Dickey-Fuller test on a single price series.

    Returns (is_stationary, test_statistic, p_value). NaNs are dropped first.
    Series that are too short or that make ADF fail are treated as
    non-stationary so a single bad ticker can't crash a full run.
    """
    s = series.dropna()
    if len(s) < MIN_OBS:
        return False, float("nan"), float("nan")
    try:
        result = sm.tsa.adfuller(s, autolag="AIC")
    except Exception:
        return False, float("nan"), float("nan")
    test_statistic = result[0]
    p_value = result[1]
    is_stationary = p_value < significance
    return is_stationary, test_statistic, p_value


def stationary_filter(price_df, significance=SIGNIFICANCE):
    """Drop tickers whose close-price series fails the ADF stationarity test.

    Parameters
    ----------
    price_df : wide price panel from massive.py -- index=date, columns=ticker,
               values=close price.
    significance : p-value cutoff; series with p < significance are kept.

    Returns
    -------
    The price panel with only the stationary tickers (columns) retained.
    """
    keep = [
        ticker
        for ticker in price_df.columns
        if stationary_test(price_df[ticker], significance)[0]
    ]
    return price_df[keep]


def non_stationary_filter(price_df, significance=SIGNIFICANCE):
    """Keep only tickers whose price series is NON-stationary (has a unit root).

    Pairs trading needs each leg to be individually non-stationary (I(1)); the
    tradable mean-reversion should come from a cointegrated pair's *spread*, not
    from a single leg that is already stationary on its own. A stock that is
    stationary by itself is a poor candidate and is dropped here.

    Parameters
    ----------
    price_df : wide price panel from massive.py -- index=date, columns=ticker,
               values=close price.
    significance : ADF p-value cutoff. A ticker is kept when the test runs and
               FAILS to reject the unit-root null (p_value >= significance).

    Returns
    -------
    The price panel with only the non-stationary tickers (columns) retained.
    Series that are too short or make ADF error out are dropped rather than
    assumed non-stationary.
    """
    keep = []
    for ticker in price_df.columns:
        is_stationary, _, p_value = stationary_test(price_df[ticker], significance)
        if not math.isnan(p_value) and not is_stationary:
            keep.append(ticker)
    return price_df[keep]
