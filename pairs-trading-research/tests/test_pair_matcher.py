import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from interface.services import PairPositionMatcher, PositionRow


def test_pair_status_flat_when_no_legs():
    assert PairPositionMatcher.pair_status("AAPL", "MSFT", {}) == "flat"


def test_pair_status_open_when_both_legs():
    qty = {"AAPL": 100.0, "MSFT": -50.0}
    assert PairPositionMatcher.pair_status("AAPL", "MSFT", qty) == "open"


def test_pair_status_partial_when_one_leg():
    qty = {"AAPL": 100.0, "MSFT": 0.0}
    assert PairPositionMatcher.pair_status("AAPL", "MSFT", qty) == "partial"


def test_pair_notional_sums_abs_market_values():
    positions = [
        PositionRow("AAPL", 100, "long", 15000.0, 150.0, 100.0, 0.5),
        PositionRow("MSFT", -50, "short", 12000.0, 240.0, -80.0, -0.3),
    ]
    assert PairPositionMatcher.pair_notional("AAPL", "MSFT", positions) == 27000.0


def test_orphan_legs_detects_unmapped_symbols():
    candidates = pd.DataFrame({"stock_1": ["AAPL"], "stock_2": ["MSFT"]})
    qty = {"AAPL": 10.0, "MSFT": -5.0, "ORPH": 3.0}
    orphans = PairPositionMatcher.orphan_legs(candidates, qty)
    assert len(orphans) == 1
    assert orphans[0]["symbol"] == "ORPH"
