"""Automatically trade candidate pairs from final_candidate_pairs.csv via Alpaca.

One-shot: run() evaluates every fully-populated candidate pair once against
live Alpaca positions and the pair's current z-score, then enters, exits, or
holds. No internal scheduler -- invoke this on an interval externally (cron).
"""

import math
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import config

_ENV_FILE = os.path.expanduser("~/.alpaca_env")
_EXPORT_LINE = re.compile(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def load_alpaca_env(path=_ENV_FILE):
    """Load ALPACA_API_KEY/ALPACA_SECRET_KEY from ~/.alpaca_env (shell `export` syntax).

    Only fills in vars not already set in the environment, so an explicit
    `source ~/.alpaca_env` or externally-set env var still takes precedence.
    """
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            match = _EXPORT_LINE.match(line)
            if not match:
                continue
            key, value = match.group(1), match.group(2).strip().strip("'\"")
            os.environ.setdefault(key, value)

from alpaca.common.exceptions import APIError
from alpaca.data.requests import StockLatestQuoteRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

ACTION_ENTER_SHORT_Y = "enter_short_y_long_x"  # z > 0: y rich vs x
ACTION_ENTER_LONG_Y = "enter_long_y_short_x"   # z < 0: y cheap vs x
ACTION_EXIT = "exit"
ACTION_HOLD = "hold"
ENTRY_ACTIONS = frozenset({ACTION_ENTER_SHORT_Y, ACTION_ENTER_LONG_Y})


def decide_action(
    z,
    has_position,
    entry_z=config.ALPACA_ENTRY_Z,
    exit_z=config.ALPACA_EXIT_Z,
    stoploss_z=config.ALPACA_STOPLOSS_Z,
):
    """Pure entry/exit/stoploss decision for one pair.

    No position: enter once |z| >= entry_z (side depends on sign of z).
    Open position: exit once |z| <= exit_z (reverted) or |z| >= stoploss_z
    (ran away). Otherwise hold.
    """
    if pd.isna(z):
        return ACTION_HOLD

    az = abs(z)
    if has_position:
        if az <= exit_z or az >= stoploss_z:
            return ACTION_EXIT
        return ACTION_HOLD

    if az >= entry_z:
        return ACTION_ENTER_SHORT_Y if z > 0 else ACTION_ENTER_LONG_Y
    return ACTION_HOLD


def compute_qty(price_x, price_y, beta, allocation):
    """Solve integer share counts so qty_x = beta * qty_y and total notional ~= allocation.

    Returns (0, 0) if the allocation can't afford at least one share of y, or
    if the hedge ratio makes the notional denominator non-positive.
    """
    denom = price_y + beta * price_x
    if denom <= 0:
        return 0, 0

    qty_y = math.floor(allocation / denom)
    qty_x = round(beta * qty_y)
    if qty_y < 1 or qty_x < 1:
        return 0, 0
    return qty_x, qty_y


def z_weighted_allocations(entries, total_cap=None):
    """Allocate portfolio cap across entries proportional to each pair's |z_score|.

    Returns a list of dollar allocations parallel to ``entries``.
    """
    if not entries:
        return []
    if total_cap is None:
        total_cap = config.ALPACA_PORTFOLIO_VALUE

    weights = [abs(row.z_score) for row, _ in entries]
    total_weight = sum(weights)
    if total_weight <= 0:
        return [0.0] * len(entries)
    return [total_cap * (weight / total_weight) for weight in weights]


def inverse_vol_allocations(entries, total_cap=None):
    """Allocate portfolio cap across entries by inverse volatility (risk parity).

    Each pair's weight is proportional to 1 / ou_return_vol (its per-dollar
    return vol from the OU step), so every pair contributes roughly equal risk --
    the sizing scheme validated in the backtest. Pairs missing a vol estimate
    fall back to the median; if none has one, the cap is split equally.
    Returns a list of dollar allocations parallel to ``entries``.
    """
    if not entries:
        return []
    if total_cap is None:
        total_cap = config.ALPACA_PORTFOLIO_VALUE

    vols = [getattr(row, "ou_return_vol", float("nan")) for row, _ in entries]
    finite = [v for v in vols if v is not None and math.isfinite(v) and v > 0]
    if not finite:
        return [total_cap / len(entries)] * len(entries)

    fallback = float(pd.Series(finite).median())
    weights = [1.0 / (v if (v is not None and math.isfinite(v) and v > 0) else fallback)
               for v in vols]
    total_weight = sum(weights)
    if total_weight <= 0:
        return [total_cap / len(entries)] * len(entries)
    return [total_cap * (weight / total_weight) for weight in weights]


def split_entry_allocation(num_entries, total_cap=None):
    """Split the portfolio cap equally across all pairs that will enter.

    Returns 0.0 when there are no entry signals so callers can skip orders.
    """
    if num_entries <= 0:
        return 0.0
    if total_cap is None:
        total_cap = config.ALPACA_PORTFOLIO_VALUE
    return total_cap / num_entries


def select_non_overlapping_entries(entries):
    """Greedy subset of entry pairs with no shared tickers (strongest |z| first).

    Parameters
    ----------
    entries : list of (row, action) where action is an ENTRY_ACTION.

    Returns
    -------
    (selected, skipped) — both are lists of (row, action).
    """
    ranked = sorted(entries, key=lambda item: abs(item[0].z_score), reverse=True)
    selected = []
    skipped = []
    used_tickers = set()

    for row, action in ranked:
        tickers = {row.stock_1, row.stock_2}
        if tickers & used_tickers:
            skipped.append((row, action))
            continue
        selected.append((row, action))
        used_tickers |= tickers

    return selected, skipped


def pair_has_open_position(trading_client, stock_1, stock_2):
    """True if either leg of the pair already has an open Alpaca position."""
    return (
        get_position_qty(trading_client, stock_1) != 0
        or get_position_qty(trading_client, stock_2) != 0
    )


def load_eligible_pairs(path=config.FINAL_OUTPUT):
    """Load final_candidate_pairs.csv and keep only rows with no NaN in any column."""
    return pd.read_csv(path).dropna().reset_index(drop=True)


def get_position_qty(trading_client, symbol):
    """Signed open quantity for `symbol` (positive=long, negative=short), 0.0 if flat."""
    try:
        position = trading_client.get_open_position(symbol)
    except APIError:
        return 0.0
    return float(position.qty)


def get_latest_price(data_client, symbol):
    """Bid/ask midpoint from Alpaca's latest quote for `symbol`."""
    request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
    quote = data_client.get_stock_latest_quote(request)[symbol]
    return (quote.ask_price + quote.bid_price) / 2


def submit_market_order(trading_client, symbol, qty, side):
    order = MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY)
    return trading_client.submit_order(order_data=order)


_OPPOSITE_SIDE = {OrderSide.BUY: OrderSide.SELL, OrderSide.SELL: OrderSide.BUY}


def _unwind_leg(trading_client, symbol, qty, opposite_side, original_exc):
    """Best-effort unwind of an already-filled leg after its partner order failed.

    Submits an opposite-side order for `symbol`/`qty` to close out the naked
    leg immediately (rather than leaving it open indefinitely). Regardless of
    whether the unwind succeeds, `original_exc` is always re-raised so the
    caller still learns the pair-trade failed. If the unwind order itself
    also fails, `original_exc`'s message is amended to make clear a leg may
    still be open and needs manual intervention -- the unwind failure is
    never allowed to silently replace or mask the original error.
    """
    try:
        submit_market_order(trading_client, symbol, qty, opposite_side)
    except Exception as unwind_exc:
        note = (
            f" [unwind of {symbol} qty={qty} also failed: {unwind_exc!r} -- "
            f"leg may still be open, manual intervention required]"
        )
        if original_exc.args:
            original_exc.args = (str(original_exc.args[0]) + note,) + tuple(original_exc.args[1:])
        else:
            original_exc.args = (note.strip(),)
        raise original_exc from unwind_exc

    raise original_exc


def enter_pair(trading_client, data_client, stock_1, stock_2, beta, z, allocation):
    """Open a hedge-ratio-neutral position.

    Returns (qty_x, qty_y, notional) on success, or None if too small to size.
    """
    price_x = get_latest_price(data_client, stock_1)
    price_y = get_latest_price(data_client, stock_2)
    qty_x, qty_y = compute_qty(price_x, price_y, beta, allocation)
    if qty_x == 0 or qty_y == 0:
        return None

    notional = qty_x * price_x + qty_y * price_y

    if z > 0:
        first_symbol, first_qty, first_side = stock_2, qty_y, OrderSide.SELL  # short y (rich)
        second_symbol, second_qty, second_side = stock_1, qty_x, OrderSide.BUY  # long x
    else:
        first_symbol, first_qty, first_side = stock_2, qty_y, OrderSide.BUY  # long y (cheap)
        second_symbol, second_qty, second_side = stock_1, qty_x, OrderSide.SELL  # short x

    submit_market_order(trading_client, first_symbol, first_qty, first_side)
    try:
        submit_market_order(trading_client, second_symbol, second_qty, second_side)
    except Exception as exc:
        _unwind_leg(trading_client, first_symbol, first_qty, _OPPOSITE_SIDE[first_side], exc)

    return qty_x, qty_y, notional


def exit_pair(trading_client, stock_1, stock_2):
    """Close whatever position exists on either leg."""
    legs = []
    for symbol in (stock_1, stock_2):
        qty = get_position_qty(trading_client, symbol)
        if qty == 0:
            continue
        side = OrderSide.SELL if qty > 0 else OrderSide.BUY
        legs.append((symbol, abs(qty), side))

    if not legs:
        return

    first_symbol, first_qty, first_side = legs[0]
    submit_market_order(trading_client, first_symbol, first_qty, first_side)

    for symbol, qty, side in legs[1:]:
        try:
            submit_market_order(trading_client, symbol, qty, side)
        except Exception as exc:
            _unwind_leg(trading_client, first_symbol, first_qty, _OPPOSITE_SIDE[first_side], exc)


def compute_active_pair_count(trading_client, pairs):
    """Count pairs that are open now or trigger entry this run, given current z-scores."""
    count = 0
    for row in pairs.itertuples(index=False):
        has_position = get_position_qty(trading_client, row.stock_2) != 0
        action = decide_action(row.z_score, has_position)
        if has_position or action in (ACTION_ENTER_SHORT_Y, ACTION_ENTER_LONG_Y):
            count += 1
    return count


def compute_dynamic_allocation(trading_client, pairs, portfolio_value=config.ALPACA_PORTFOLIO_VALUE):
    """Split portfolio_value evenly across pairs open or entering this run. 0.0 if none active."""
    count = compute_active_pair_count(trading_client, pairs)
    if count == 0:
        return 0.0
    return portfolio_value / count


def process_pair(trading_client, data_client, row, allocation=None):
    """Evaluate one candidate pair row and act on it. Returns the action taken."""
    has_position = pair_has_open_position(trading_client, row.stock_1, row.stock_2)
    action = decide_action(row.z_score, has_position)

    if action == ACTION_EXIT:
        exit_pair(trading_client, row.stock_1, row.stock_2)
    elif action in ENTRY_ACTIONS:
        if allocation is None:
            allocation = config.ALPACA_PORTFOLIO_VALUE
        enter_pair(trading_client, data_client, row.stock_1, row.stock_2, row.eg_beta, row.z_score, allocation)

    return action


def trade_candidates(candidates_df):
    """Evaluate every fully-populated candidate pair and submit Alpaca orders.

    New entries are filtered to a non-overlapping set (no ticker in two pairs),
    ranked by |z_score|, then ``config.ALPACA_PORTFOLIO_VALUE`` is split across
    only those selected pairs in proportion to |z_score| so stronger signals get
    more capital and total gross notional never exceeds the cap.
    Exits are processed first; holds and overlap-skipped entries are logged only.

    Requires ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables.
    """
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.trading.client import TradingClient

    load_alpaca_env()
    api_key = os.environ.get("ALPACA_API_KEY")
    secret_key = os.environ.get("ALPACA_SECRET_KEY")
    if not api_key or not secret_key:
        raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")

    trading_client = TradingClient(api_key, secret_key, paper=True)
    data_client = StockHistoricalDataClient(api_key, secret_key)
    total_cap = config.ALPACA_PORTFOLIO_VALUE

    pairs = candidates_df.dropna().reset_index(drop=True)
    classified = []
    for row in pairs.itertuples(index=False):
        has_position = pair_has_open_position(trading_client, row.stock_1, row.stock_2)
        action = decide_action(row.z_score, has_position)
        classified.append((row, action))

    exits = [(row, action) for row, action in classified if action == ACTION_EXIT]
    entry_candidates = [(row, action) for row, action in classified if action in ENTRY_ACTIONS]
    holds = [(row, action) for row, action in classified if action == ACTION_HOLD]
    entries, skipped_overlap = select_non_overlapping_entries(entry_candidates)

    if config.ALPACA_ALLOC_SCHEME == "risk_parity":
        entry_allocations = inverse_vol_allocations(entries, total_cap)
    else:
        entry_allocations = z_weighted_allocations(entries, total_cap)
    remaining = total_cap
    deployed = 0.0

    print(
        f"Alpaca budget: ${total_cap:,.0f} max across {len(entries)} selected entry pair(s)"
        f" ({len(entry_candidates)} signaled, {len(skipped_overlap)} skipped for overlap)"
        f" — {config.ALPACA_ALLOC_SCHEME} allocation"
    )

    for row, action in exits:
        try:
            exit_pair(trading_client, row.stock_1, row.stock_2)
            print(f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> {action}")
        except Exception as exc:
            print(f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> ERROR: {exc}")

    for row, action in holds:
        print(f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> {action}")

    for row, action in skipped_overlap:
        print(
            f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> skipped"
            f" (overlaps a stronger entry signal)"
        )

    for idx, (row, action) in enumerate(entries):
        if remaining <= 0:
            print(
                f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> skipped"
                f" (portfolio cap ${total_cap:,.0f} exhausted)"
            )
            continue

        allocation = min(entry_allocations[idx], remaining)
        try:
            result = enter_pair(
                trading_client,
                data_client,
                row.stock_1,
                row.stock_2,
                row.eg_beta,
                row.z_score,
                allocation,
            )
            if result is None:
                print(
                    f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> skipped"
                    f" (allocation ${allocation:,.2f} too small to size)"
                )
                continue

            _, _, notional = result
            remaining -= notional
            deployed += notional
            print(
                f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> {action}"
                f" (target ${allocation:,.2f}, ${notional:,.2f} notional,"
                f" ${remaining:,.2f} budget left)"
            )
        except Exception as exc:
            print(f"{row.stock_1}/{row.stock_2}: z={row.z_score:.2f} -> ERROR: {exc}")

    print(f"Alpaca deployed: ${deployed:,.2f} / ${total_cap:,.0f}")


def run():
    trade_candidates(load_eligible_pairs())


if __name__ == "__main__":
    run()
