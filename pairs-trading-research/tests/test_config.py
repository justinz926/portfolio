import config


def test_strategy_configuration_has_coherent_thresholds():
    # Research parameters may change; guard the relationships the strategy needs.
    assert 0 <= config.ALPACA_EXIT_Z < config.ALPACA_ENTRY_Z < config.ALPACA_STOPLOSS_Z
    assert config.ALPACA_PORTFOLIO_VALUE > 0
    assert -1 <= config.CORRELATION_LIMIT <= 1
    assert 0 < config.EG_SIGNIFICANCE < 1
    assert 0 < config.OU_MIN_HALF_LIFE <= config.OU_MAX_HALF_LIFE
    assert config.WINDOW >= 2
