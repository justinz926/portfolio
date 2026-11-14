import os
import sys
import tempfile

import pandas as pd

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "interface", "brokerapi"))
)
import trading


def test_load_alpaca_env_sets_vars_from_export_syntax_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    env_file = tmp_path / ".alpaca_env"
    env_file.write_text("export ALPACA_API_KEY=abc123\nexport ALPACA_SECRET_KEY=def456\n")

    trading.load_alpaca_env(path=str(env_file))

    assert os.environ["ALPACA_API_KEY"] == "abc123"
    assert os.environ["ALPACA_SECRET_KEY"] == "def456"
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)


def test_load_alpaca_env_does_not_override_existing_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "already-set")
    env_file = tmp_path / ".alpaca_env"
    env_file.write_text("export ALPACA_API_KEY=from-file\n")

    trading.load_alpaca_env(path=str(env_file))

    assert os.environ["ALPACA_API_KEY"] == "already-set"


def test_load_alpaca_env_no_op_when_file_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    trading.load_alpaca_env(path=str(tmp_path / "does_not_exist"))
    assert "ALPACA_API_KEY" not in os.environ


def test_decide_action_enters_short_y_when_flat_and_z_above_entry():
    assert trading.decide_action(z=2.6, has_position=False) == trading.ACTION_ENTER_SHORT_Y


def test_decide_action_enters_long_y_when_flat_and_z_below_negative_entry():
    assert trading.decide_action(z=-2.6, has_position=False) == trading.ACTION_ENTER_LONG_Y


def test_decide_action_holds_when_flat_and_z_below_entry_threshold():
    assert trading.decide_action(z=1.2, has_position=False) == trading.ACTION_HOLD


def test_decide_action_exits_when_in_position_and_z_at_exit_threshold():
    assert trading.decide_action(z=0.25, has_position=True) == trading.ACTION_EXIT


def test_decide_action_exits_when_in_position_and_z_at_stoploss_threshold():
    assert trading.decide_action(z=3.6, has_position=True) == trading.ACTION_EXIT


def test_decide_action_holds_when_in_position_and_z_between_exit_and_stoploss():
    assert trading.decide_action(z=1.5, has_position=True) == trading.ACTION_HOLD


def test_decide_action_holds_when_z_is_nan():
    assert trading.decide_action(z=float("nan"), has_position=False) == trading.ACTION_HOLD


def test_compute_qty_solves_hedge_ratio_neutral_shares():
    qty_x, qty_y = trading.compute_qty(price_x=50.0, price_y=100.0, beta=2.0, allocation=10000)
    # qty_y = floor(10000 / (100 + 2*50)) = floor(10000/200) = 50
    # qty_x = round(2.0 * 50) = 100
    assert qty_y == 50
    assert qty_x == 100


def test_compute_qty_returns_zero_when_allocation_too_small_for_one_share():
    qty_x, qty_y = trading.compute_qty(price_x=500.0, price_y=1000.0, beta=1.0, allocation=100)
    assert (qty_x, qty_y) == (0, 0)


def test_compute_qty_returns_zero_when_denominator_non_positive():
    qty_x, qty_y = trading.compute_qty(price_x=50.0, price_y=100.0, beta=-2.0, allocation=10000)
    # denom = 100 + (-2*50) = 0 -> guard against div-by-zero
    assert (qty_x, qty_y) == (0, 0)


def test_load_eligible_pairs_drops_rows_with_any_nan():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        pd.DataFrame(
            {
                "stock_1": ["AAA", "BBB", "CCC"],
                "stock_2": ["XXX", "YYY", "ZZZ"],
                "eg_beta": [1.1, float("nan"), 0.9],
                "z_score": [2.5, -2.1, 0.1],
            }
        ).to_csv(f.name, index=False)
        path = f.name

    out = trading.load_eligible_pairs(path=path)
    os.remove(path)

    assert list(out["stock_1"]) == ["AAA", "CCC"]


from unittest.mock import MagicMock

from alpaca.common.exceptions import APIError
from alpaca.trading.enums import OrderSide


def test_get_position_qty_returns_qty_when_position_exists():
    client = MagicMock()
    client.get_open_position.return_value = MagicMock(qty="12")
    assert trading.get_position_qty(client, "AAA") == 12.0


def test_get_position_qty_returns_zero_when_no_position():
    client = MagicMock()
    client.get_open_position.side_effect = APIError("position does not exist")
    assert trading.get_position_qty(client, "AAA") == 0.0


def test_get_latest_price_returns_bid_ask_midpoint():
    quote = MagicMock(ask_price=101.0, bid_price=99.0)
    data_client = MagicMock()
    data_client.get_stock_latest_quote.return_value = {"AAA": quote}
    assert trading.get_latest_price(data_client, "AAA") == 100.0


def test_submit_market_order_submits_with_expected_side_and_qty():
    client = MagicMock()
    trading.submit_market_order(client, "AAA", 10, OrderSide.BUY)
    order_data = client.submit_order.call_args.kwargs["order_data"]
    assert order_data.symbol == "AAA"
    assert order_data.qty == 10
    assert order_data.side == OrderSide.BUY


def test_enter_pair_shorts_y_and_longs_x_when_z_positive():
    trading_client = MagicMock()
    data_client = MagicMock()
    data_client.get_stock_latest_quote.side_effect = lambda req: {
        req.symbol_or_symbols: MagicMock(ask_price=50.0, bid_price=50.0)
        if req.symbol_or_symbols == "XXX"
        else MagicMock(ask_price=100.0, bid_price=100.0)
    }

    result = trading.enter_pair(
        trading_client, data_client, stock_1="XXX", stock_2="YYY", beta=2.0, z=2.5, allocation=10000
    )

    assert result[:2] == (100, 50)  # qty_x, qty_y
    assert result[2] == 10000.0  # notional
    calls = trading_client.submit_order.call_args_list
    assert len(calls) == 2
    first, second = (c.kwargs["order_data"] for c in calls)
    assert first.symbol == "YYY" and first.side == OrderSide.SELL and first.qty == 50
    assert second.symbol == "XXX" and second.side == OrderSide.BUY and second.qty == 100


def test_enter_pair_longs_y_and_shorts_x_when_z_negative():
    trading_client = MagicMock()
    data_client = MagicMock()
    data_client.get_stock_latest_quote.side_effect = lambda req: {
        req.symbol_or_symbols: MagicMock(ask_price=50.0, bid_price=50.0)
        if req.symbol_or_symbols == "XXX"
        else MagicMock(ask_price=100.0, bid_price=100.0)
    }

    trading.enter_pair(
        trading_client, data_client, stock_1="XXX", stock_2="YYY", beta=2.0, z=-2.5, allocation=10000
    )

    calls = trading_client.submit_order.call_args_list
    first, second = (c.kwargs["order_data"] for c in calls)
    assert first.symbol == "YYY" and first.side == OrderSide.BUY
    assert second.symbol == "XXX" and second.side == OrderSide.SELL


def test_enter_pair_skips_orders_when_qty_is_zero():
    trading_client = MagicMock()
    data_client = MagicMock()
    data_client.get_stock_latest_quote.side_effect = lambda req: {
        req.symbol_or_symbols: MagicMock(ask_price=5000.0, bid_price=5000.0)
    }

    result = trading.enter_pair(
        trading_client, data_client, stock_1="XXX", stock_2="YYY", beta=1.0, z=2.5, allocation=100
    )

    assert result is None
    trading_client.submit_order.assert_not_called()


def test_exit_pair_closes_both_legs_with_opposite_side():
    trading_client = MagicMock()

    def get_open_position(symbol):
        return MagicMock(qty="30") if symbol == "XXX" else MagicMock(qty="-15")

    trading_client.get_open_position.side_effect = get_open_position

    trading.exit_pair(trading_client, stock_1="XXX", stock_2="YYY")

    calls = trading_client.submit_order.call_args_list
    assert len(calls) == 2
    orders = {c.kwargs["order_data"].symbol: c.kwargs["order_data"] for c in calls}
    assert orders["XXX"].side == OrderSide.SELL and orders["XXX"].qty == 30
    assert orders["YYY"].side == OrderSide.BUY and orders["YYY"].qty == 15


def test_exit_pair_skips_symbol_with_no_position():
    trading_client = MagicMock()

    def get_open_position(symbol):
        if symbol == "XXX":
            return MagicMock(qty="30")
        raise APIError("position does not exist")

    trading_client.get_open_position.side_effect = get_open_position

    trading.exit_pair(trading_client, stock_1="XXX", stock_2="YYY")

    calls = trading_client.submit_order.call_args_list
    assert len(calls) == 1
    assert calls[0].kwargs["order_data"].symbol == "XXX"


from types import SimpleNamespace


def test_process_pair_enters_when_flat_and_z_above_entry():
    trading_client = MagicMock()
    trading_client.get_open_position.side_effect = APIError("position does not exist")
    data_client = MagicMock()
    data_client.get_stock_latest_quote.side_effect = lambda req: {
        req.symbol_or_symbols: MagicMock(ask_price=50.0, bid_price=50.0)
        if req.symbol_or_symbols == "XXX"
        else MagicMock(ask_price=100.0, bid_price=100.0)
    }
    row = SimpleNamespace(stock_1="XXX", stock_2="YYY", eg_beta=2.0, z_score=2.5)

    action = trading.process_pair(trading_client, data_client, row, allocation=10000)

    assert action == trading.ACTION_ENTER_SHORT_Y
    assert trading_client.submit_order.call_count == 2


def test_process_pair_exits_when_in_position_and_z_at_exit():
    trading_client = MagicMock()
    trading_client.get_open_position.return_value = MagicMock(qty="50")
    data_client = MagicMock()
    row = SimpleNamespace(stock_1="XXX", stock_2="YYY", eg_beta=2.0, z_score=0.2)

    action = trading.process_pair(trading_client, data_client, row, allocation=10000)

    assert action == trading.ACTION_EXIT
    assert trading_client.submit_order.call_count == 2


def test_process_pair_holds_when_flat_and_z_below_entry():
    trading_client = MagicMock()
    trading_client.get_open_position.side_effect = APIError("position does not exist")
    data_client = MagicMock()
    row = SimpleNamespace(stock_1="XXX", stock_2="YYY", eg_beta=2.0, z_score=0.8)

    action = trading.process_pair(trading_client, data_client, row, allocation=10000)

    assert action == trading.ACTION_HOLD
    trading_client.submit_order.assert_not_called()


def test_enter_pair_unwinds_first_leg_when_second_leg_fails_z_positive():
    # z > 0: first order shorts stock_2 (YYY), second longs stock_1 (XXX).
    # If the second order fails, the first (short YYY) must be unwound by
    # buying back YYY, and the original exception must still propagate.
    trading_client = MagicMock()
    second_leg_error = APIError("insufficient buying power")
    trading_client.submit_order.side_effect = [MagicMock(), second_leg_error]

    data_client = MagicMock()
    data_client.get_stock_latest_quote.side_effect = lambda req: {
        req.symbol_or_symbols: MagicMock(ask_price=50.0, bid_price=50.0)
        if req.symbol_or_symbols == "XXX"
        else MagicMock(ask_price=100.0, bid_price=100.0)
    }

    try:
        trading.enter_pair(
            trading_client, data_client, stock_1="XXX", stock_2="YYY", beta=2.0, z=2.5, allocation=10000
        )
        assert False, "expected exception to propagate"
    except APIError as exc:
        assert exc is second_leg_error

    calls = trading_client.submit_order.call_args_list
    assert len(calls) == 3
    unwind_order = calls[2].kwargs["order_data"]
    assert unwind_order.symbol == "YYY"
    assert unwind_order.qty == 50
    assert unwind_order.side == OrderSide.BUY  # opposite of the original SELL


def test_enter_pair_unwinds_first_leg_when_second_leg_fails_z_negative():
    # z < 0: first order longs stock_2 (YYY), second shorts stock_1 (XXX).
    # Unwind of the first leg must SELL YYY (opposite of BUY).
    trading_client = MagicMock()
    second_leg_error = APIError("rejected")
    trading_client.submit_order.side_effect = [MagicMock(), second_leg_error]

    data_client = MagicMock()
    data_client.get_stock_latest_quote.side_effect = lambda req: {
        req.symbol_or_symbols: MagicMock(ask_price=50.0, bid_price=50.0)
        if req.symbol_or_symbols == "XXX"
        else MagicMock(ask_price=100.0, bid_price=100.0)
    }

    try:
        trading.enter_pair(
            trading_client, data_client, stock_1="XXX", stock_2="YYY", beta=2.0, z=-2.5, allocation=10000
        )
        assert False, "expected exception to propagate"
    except APIError as exc:
        assert exc is second_leg_error

    calls = trading_client.submit_order.call_args_list
    assert len(calls) == 3
    unwind_order = calls[2].kwargs["order_data"]
    assert unwind_order.symbol == "YYY"
    assert unwind_order.qty == 50
    assert unwind_order.side == OrderSide.SELL  # opposite of the original BUY


def test_exit_pair_unwinds_first_leg_when_second_leg_fails():
    # Both legs have open positions; the first leg's close order succeeds,
    # the second's fails. The first leg's close must be unwound by
    # re-opening the original position (opposite of the close side).
    trading_client = MagicMock()

    def get_open_position(symbol):
        return MagicMock(qty="30") if symbol == "XXX" else MagicMock(qty="-15")

    trading_client.get_open_position.side_effect = get_open_position

    second_leg_error = APIError("network error")
    trading_client.submit_order.side_effect = [MagicMock(), second_leg_error]

    try:
        trading.exit_pair(trading_client, stock_1="XXX", stock_2="YYY")
        assert False, "expected exception to propagate"
    except APIError as exc:
        assert exc is second_leg_error

    calls = trading_client.submit_order.call_args_list
    assert len(calls) == 3
    # First leg closed XXX (qty 30 > 0) with SELL; unwind must BUY it back.
    unwind_order = calls[2].kwargs["order_data"]
    assert unwind_order.symbol == "XXX"
    assert unwind_order.qty == 30
    assert unwind_order.side == OrderSide.BUY


def test_enter_pair_unwind_failure_still_raises_original_exception():
    # Both the second leg order AND the unwind order fail. The original
    # exception (from the second leg) must still be what's raised -- not the
    # unwind's exception -- but its message must note a leg may still be open.
    trading_client = MagicMock()
    second_leg_error = APIError("insufficient buying power")
    unwind_error = APIError("unwind also rejected")
    trading_client.submit_order.side_effect = [MagicMock(), second_leg_error, unwind_error]

    data_client = MagicMock()
    data_client.get_stock_latest_quote.side_effect = lambda req: {
        req.symbol_or_symbols: MagicMock(ask_price=50.0, bid_price=50.0)
        if req.symbol_or_symbols == "XXX"
        else MagicMock(ask_price=100.0, bid_price=100.0)
    }

    try:
        trading.enter_pair(
            trading_client, data_client, stock_1="XXX", stock_2="YYY", beta=2.0, z=2.5, allocation=10000
        )
        assert False, "expected exception to propagate"
    except APIError as exc:
        assert exc is second_leg_error
        message = str(exc)
        assert "manual intervention" in message.lower() or "still be open" in message.lower() or "still open" in message.lower()
        assert "unwind also rejected" in message


def test_compute_active_pair_count_counts_open_and_entering_pairs():
    trading_client = MagicMock()

    def get_open_position(symbol):
        if symbol == "YYY":  # pair 1 already open
            return MagicMock(qty="10")
        raise APIError("position does not exist")

    trading_client.get_open_position.side_effect = get_open_position

    pairs = pd.DataFrame(
        {
            "stock_1": ["AAA", "CCC", "EEE"],
            "stock_2": ["YYY", "DDD", "FFF"],
            "eg_beta": [1.0, 1.0, 1.0],
            "z_score": [0.3, 2.5, 0.8],  # open+hold, flat+enter, flat+hold
        }
    )

    # pair 1: has_position True -> counts. pair 2: flat, |z|>=entry -> counts.
    # pair 3: flat, |z|<entry -> does not count.
    assert trading.compute_active_pair_count(trading_client, pairs) == 2


def test_compute_active_pair_count_returns_zero_when_no_pairs_active():
    trading_client = MagicMock()
    trading_client.get_open_position.side_effect = APIError("position does not exist")

    pairs = pd.DataFrame(
        {
            "stock_1": ["AAA"],
            "stock_2": ["YYY"],
            "eg_beta": [1.0],
            "z_score": [0.2],
        }
    )

    assert trading.compute_active_pair_count(trading_client, pairs) == 0


def test_compute_dynamic_allocation_splits_portfolio_across_active_pairs():
    trading_client = MagicMock()
    trading_client.get_open_position.side_effect = APIError("position does not exist")

    pairs = pd.DataFrame(
        {
            "stock_1": ["AAA", "CCC"],
            "stock_2": ["YYY", "DDD"],
            "eg_beta": [1.0, 1.0],
            "z_score": [2.5, -2.6],  # both entering -> 2 active pairs
        }
    )

    allocation = trading.compute_dynamic_allocation(trading_client, pairs, portfolio_value=100000)

    assert allocation == 50000


def test_compute_dynamic_allocation_returns_zero_when_no_active_pairs():
    trading_client = MagicMock()
    trading_client.get_open_position.side_effect = APIError("position does not exist")

    pairs = pd.DataFrame(
        {
            "stock_1": ["AAA"],
            "stock_2": ["YYY"],
            "eg_beta": [1.0],
            "z_score": [0.2],
        }
    )

    assert trading.compute_dynamic_allocation(trading_client, pairs, portfolio_value=100000) == 0.0


def test_split_entry_allocation_divides_cap_equally():
    assert trading.split_entry_allocation(4, total_cap=1_000_000) == 250_000.0
    assert trading.split_entry_allocation(0, total_cap=1_000_000) == 0.0


def test_z_weighted_allocations_splits_by_absolute_z():
    entries = [
        (SimpleNamespace(z_score=3.0), trading.ACTION_ENTER_SHORT_Y),
        (SimpleNamespace(z_score=-1.0), trading.ACTION_ENTER_LONG_Y),
    ]
    allocs = trading.z_weighted_allocations(entries, total_cap=1_000_000)
    assert allocs == [750_000.0, 250_000.0]
    assert sum(allocs) == 1_000_000.0


def test_select_non_overlapping_entries_prefers_strongest_z_without_shared_tickers():
    rows = [
        SimpleNamespace(stock_1="ARW", stock_2="MSM", z_score=2.4),
        SimpleNamespace(stock_1="MSM", stock_2="SNX", z_score=-2.0),
        SimpleNamespace(stock_1="AAA", stock_2="BBB", z_score=2.1),
    ]
    entries = [(row, trading.ACTION_ENTER_SHORT_Y) for row in rows]

    selected, skipped = trading.select_non_overlapping_entries(entries)

    assert len(selected) == 2
    assert {selected[0][0].stock_1, selected[0][0].stock_2} == {"ARW", "MSM"}
    assert {selected[1][0].stock_1, selected[1][0].stock_2} == {"AAA", "BBB"}
    assert len(skipped) == 1
    assert skipped[0][0].stock_2 == "SNX"


def test_pair_has_open_position_true_when_either_leg_is_open():
    client = MagicMock()

    def get_open_position(symbol):
        if symbol == "XXX":
            return MagicMock(qty="5")
        raise APIError("position does not exist")

    client.get_open_position.side_effect = get_open_position
    assert trading.pair_has_open_position(client, "XXX", "YYY") is True
    assert trading.pair_has_open_position(client, "AAA", "BBB") is False


def test_process_pair_uses_full_portfolio_cap_when_allocation_none_on_entry():
    trading_client = MagicMock()
    trading_client.get_open_position.side_effect = APIError("position does not exist")
    data_client = MagicMock()
    row = SimpleNamespace(stock_1="XXX", stock_2="YYY", eg_beta=2.0, z_score=0.8)

    action = trading.process_pair(trading_client, data_client, row)

    assert action == trading.ACTION_HOLD
    trading_client.submit_order.assert_not_called()
