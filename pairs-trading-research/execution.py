import config
from massive import price_dataframe, reference_maps
from strategy.prescreen.marketcap import market_cap_filter
from strategy.prescreen.stationarytest import non_stationary_filter
from strategy.prescreen.sector import sector_pairs
from strategy.prescreen.correlation import add_pearson_correlation, filter_by_correlation
from strategy.prescreen.ssd import top_pairs_by_sector
from strategy.cointegration.engle_granger import add_engle_granger
from strategy.cointegration.johannsen import add_johansen
from strategy.ou import add_ou_metrics, filter_by_ou
from strategy.trade_signal import add_zscore
from interface.brokerapi.trading import trade_candidates


def run(trade=None, progress_callback=None):
    def _progress(phase, message):
        if progress_callback:
            progress_callback(phase, message)

    _progress("download", "Loading price data...")
    prices = price_dataframe()

    _progress("reference", "Loading reference data...")
    # Reference data (shares outstanding, SIC) isn't in the price flat files;
    # pull it from the Massive REST API for the tickers we actually have.
    shares_outstanding, sic_map = reference_maps(prices.columns)

    _progress("prescreen", "Market cap and stationarity filters...")
    prices = market_cap_filter(prices, shares_outstanding)
    # Keep only individually NON-stationary (I(1)) stocks. Mean-reversion should
    # come from a cointegrated pair's spread, not from a single leg that is
    # already stationary on its own, so drop any stock that is stationary here.
    prices = non_stationary_filter(prices)

    _progress("sector", "Building sector pairs...")
    pairs = sector_pairs(prices, sic_map)                 # stock_1, stock_2, sector
    pairs = add_pearson_correlation(pairs, prices)        # + pearson_correlation
    pairs = filter_by_correlation(pairs)                  # config.CORRELATION_LIMIT
    candidates = top_pairs_by_sector(pairs, prices)       # config.TOP_N_PER_SECTOR

    _progress("cointegration", "Engle-Granger and Johansen tests...")
    # Cointegration: test each pair with Engle-Granger and Johansen; keep only
    # pairs where BOTH tests say cointegrated.
    candidates = add_engle_granger(candidates, prices)     # + eg_cointegrated
    candidates = add_johansen(candidates, prices)          # + johansen_cointegrated
    candidates = candidates[
        candidates["eg_cointegrated"] & candidates["johansen_cointegrated"]
    ].reset_index(drop=True)

    _progress("ou", "OU metrics and z-scores...")
    # OU screen: fit the spread's mean-reversion (half-life), volatility and
    # short-term movement, then keep only tradable mean-reverting pairs.
    candidates = add_ou_metrics(candidates, prices)        # + ou_* columns
    candidates = add_zscore(candidates, prices)            # + z_score
    candidates = filter_by_ou(candidates)                  # keep mean-reverting

    _progress("save", f"Saving {config.FINAL_OUTPUT}...")
    candidates.to_csv(config.FINAL_OUTPUT, index=False)

    if trade is None:
        trade = config.ALPACA_AUTO_TRADE
    if trade:
        _progress("trade", "Executing Alpaca trades...")
        try:
            trade_candidates(candidates)
        except RuntimeError as exc:
            print(f"Alpaca trading skipped: {exc}")
    else:
        _progress("done", "Pipeline complete (no trading).")

    _progress("done", "Pipeline complete.")
    return candidates


if __name__ == "__main__":
    candidates = run()
    print(f"final candidate pairs: {len(candidates)} -> {config.FINAL_OUTPUT}")
    print(candidates.head(20).to_string(index=False))


