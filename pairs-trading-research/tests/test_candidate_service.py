import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from interface.brokerapi import trading as broker_trading
from interface.services import CandidateService


def _fixture_df():
    return pd.DataFrame(
        [
            {
                "stock_1": "AAA",
                "stock_2": "BBB",
                "sector": "Tech",
                "z_score": 3.0,
                "eg_alpha": 0.0,
                "eg_beta": 1.0,
            },
            {
                "stock_1": "AAA",
                "stock_2": "CCC",
                "sector": "Tech",
                "z_score": 2.8,
                "eg_alpha": 0.0,
                "eg_beta": 1.0,
            },
            {
                "stock_1": "DDD",
                "stock_2": "EEE",
                "sector": "Finance",
                "z_score": 0.5,
                "eg_alpha": 0.0,
                "eg_beta": 1.0,
            },
        ]
    )


class _FakeAlpaca:
    def has_keys(self):
        return False

    def position_qty_map(self):
        return {}


def test_enrich_adds_trade_columns():
    svc = CandidateService(_FakeAlpaca())
    enriched = svc.enrich(_fixture_df())
    for col in ("trade_action", "position_status", "target_allocation", "abs_z", "action_explanation"):
        assert col in enriched.columns


def test_overlap_skips_second_pair_sharing_ticker():
    svc = CandidateService(_FakeAlpaca())
    enriched = svc.enrich(_fixture_df())
    actions = dict(zip(enriched["stock_2"], enriched["trade_action"]))
    # Higher |z| AAA/BBB should win; AAA/CCC should be skip_overlap
    assert actions["BBB"] in broker_trading.ENTRY_ACTIONS
    assert actions["CCC"] == "skip_overlap"


def test_summary_stats_counts():
    svc = CandidateService(_FakeAlpaca())
    enriched = svc.enrich(_fixture_df())
    stats = svc.summary_stats(enriched)
    assert stats["candidate_count"] == 3
    assert stats["selected_entries"] == 1
    assert stats["skip_overlap"] == 1
