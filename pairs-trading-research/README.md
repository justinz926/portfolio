# Pairs Trading Research

A Python research snapshot of an equity pairs-trading project associated with a FlexTrade internship team, with cointegration screening, mean-reversion signals, portfolio sizing, and historical backtests.

## Method

1. Form a stock universe and screen within sectors using size, correlation, and normalized price-path distance.
2. Estimate hedge ratios and test for cointegration with Engle-Granger and Johansen tests.
3. Filter mean-reversion half-lives and form trailing spread z-scores.
4. Compare equal-dollar and inverse-volatility portfolio allocations.
5. Evaluate held-out and rolling-window simulations, including slippage sensitivity.

The backtest selection rule requires both cointegration tests. Other entry points may use a different rule; inspect their configuration before comparing outputs. Inverse-volatility sizing is not a full covariance-based equal-risk-contribution optimizer.

## Saved results

The following metrics were read from the original saved CSV files. They have not been independently regenerated from market data in this portfolio preparation.

| One-year simulation | Return | Sharpe | Maximum drawdown |
|---|---:|---:|---:|
| Equal-dollar, zero slippage | 4.35% | 1.16 | 2.15% |
| Inverse-volatility, zero slippage | 4.88% | 1.74 | 1.29% |
| Inverse-volatility, 2.5 bps slippage per leg | 3.71% | 1.34 | 1.32% |

Formation dates in the saved baseline configuration: June 30, 2023-June 30, 2025. Evaluation dates: July 1, 2025-July 1, 2026. These are simulated results, not live trading returns. The slippage scenario is not an all-in cost model; borrow, financing, spread variability, and market impact require further assessment. Parameter comparisons on a held-out year can themselves introduce selection bias. Universe survivorship, corporate actions, and historical sector and market-cap availability also need review before making claims about a tradable edge.

## Structure

- `strategy/prescreen/`, `strategy/cointegration/`, `strategy/ou.py`: candidate selection and modeling.
- `strategy/backtest/`: historical simulation and reporting.
- `tests/`: inherited tests and synthetic walk-forward utilities.
- `saved-results/`: selected original summary outputs; no market-data cache.
- `interface/` and `execution.py`: inherited integration code retained for dependency compatibility. These entry points can connect to a broker and are not part of the reproduction instructions below.

## Setup and research commands

```sh
pip install -r requirements.txt
pytest -q
```

For data-backed research, export `MASSIVE_ACCESS_KEY_ID` and `MASSIVE_SECRET_ACCESS_KEY` in your environment. `.env.example` documents the names; no automatic `.env` loading is configured. Historical runs require a licensed Massive data subscription and the relevant date coverage. No credentials, raw vendor market data, account files, or Git history are included in this snapshot.

```sh
python -m strategy.backtest.bt_run
python -m strategy.backtest.bt_riskparity
python -m strategy.backtest.bt_wf
```

## Attribution

Original team repository: https://github.com/flextradeinterns/PairsTradingStrategy

This project originated in a FlexTrade internship team. Jingtian (Justin) Zhang's contribution focused on portfolio optimization and risk analysis, including covariance matrices and Euler risk contributions. The team pipeline and its inherited modules are credited collectively; this portfolio snapshot does not claim sole authorship of the project. The backtest's inverse-volatility allocation is described separately from the covariance-based risk framework.

Portfolio preparation replaced embedded data credentials with environment variables and added this documentation and selected saved summaries. It also moved two misplaced daily-walk-forward helper modules from `tests/` into their expected `strategy/backtest/` location, linked their defaults to the current `Params` configuration, corrected the statsmodels import for `mackinnonp`, and replaced a test pinned to obsolete parameter values with checks of threshold ordering and valid ranges. Strategy calculations and parameter values were preserved. The original project files were not changed.
