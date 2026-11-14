"""Pair selection on the formation panel: prescreen -> cointegration -> OU.

Reuses the live strategy pipeline verbatim. Baseline rule: keep a pair only if
it passes BOTH Engle-Granger AND Johansen. Re-runs on every call (pairs are not
frozen) and prints the funnel so the selection is fully visible.
"""

import massive
from strategy.prescreen.marketcap import market_cap_filter
from strategy.prescreen.sector import sector_pairs
from strategy.prescreen.correlation import add_pearson_correlation, filter_by_correlation
from strategy.prescreen.ssd import top_pairs_by_sector
from strategy.cointegration.engle_granger import add_engle_granger
from strategy.cointegration.johannsen import add_johansen
from strategy.ou import add_ou_metrics, filter_by_ou


def select_pairs(panel, p):
    """Return the candidate pairs selected on `panel`, printing the funnel."""
    shares, sic = massive.reference_maps(panel.columns)
    prices = market_cap_filter(panel, shares, threshold=p.market_cap)

    pairs = sector_pairs(prices, sic)
    print(f"    sector pairs          : {len(pairs)}")

    pairs = add_pearson_correlation(pairs, prices)
    pairs = filter_by_correlation(pairs, limit=p.corr_limit)
    print(f"    corr >= {p.corr_limit:<4}         : {len(pairs)}")

    pairs = top_pairs_by_sector(pairs, prices, n=p.top_n)
    print(f"    SSD top-{p.top_n}/sector     : {len(pairs)}")

    pairs = add_engle_granger(pairs, prices, significance=p.eg_significance)
    pairs = add_johansen(pairs, prices)
    pairs = pairs[pairs.eg_cointegrated & pairs.johansen_cointegrated].reset_index(drop=True)
    print(f"    cointegrated (both)   : {len(pairs)}")

    pairs = add_ou_metrics(pairs, prices)
    pairs = filter_by_ou(pairs, min_half_life=p.hl_min, max_half_life=p.hl_max)
    print(f"    OU mean-reverting     : {len(pairs)}")
    return pairs
