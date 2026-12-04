"""The 20 BRAIN calibration expressions (public Alpha101 formulas, verbatim BRAIN FASTEXPR; no BRAIN metrics)."""

CALIB_EXPRESSIONS: dict[str, str] = {
    "A002": "-ts_corr(rank(ts_delta(log(volume), 2)), rank((close - open) / open), 6)",
    "A003": "-ts_corr(rank(open), rank(volume), 10)",
    "A005": "-rank(open - ts_mean(vwap, 10)) * abs(rank(close - vwap))",
    "A006": "-ts_corr(open, volume, 10)",
    "A007": "if_else(volume > adv20, -ts_rank(abs(ts_delta(close, 7)), 60) * sign(ts_delta(close, 7)), -1)",
    "A008": "-rank(ts_delta(ts_sum(open, 5) * ts_sum(returns, 5), 10))",
    "A009": "d = ts_delta(close, 1); if_else(abs(ts_sum(sign(d), 5)) == 5, d, -d)",
    "A012": "-sign(ts_delta(volume, 1)) * ts_delta(close, 1)",
    "A013": "-rank(ts_covariance(rank(close), rank(volume), 5))",
    "A014": "-rank(ts_delta(returns, 3)) * ts_corr(open, volume, 10)",
    "A018": "-rank(ts_std_dev(abs(close - open), 5) + (close - open) + ts_corr(close, open, 10))",
    "A020": "-rank(open - ts_delay(high, 1)) * rank(open - ts_delay(close, 1)) * rank(open - ts_delay(low, 1))",
    "A033": "rank(open / close - 1)",
    "A041": "sqrt(high * low) - vwap",
    "A042": "rank(vwap - close) / rank(vwap + close)",
    "A053": "-ts_delta(((close - low) - (high - close)) / (close - low), 9)",
    "A054": "-((low - close) * power(open, 5)) / ((low - high) * power(close, 5))",
    "A056": "-rank(ts_sum(returns, 10) / ts_sum(ts_sum(returns, 2), 3)) * rank(returns * cap)",
    "A058": "-ts_rank(ts_decay_linear(ts_corr(group_neutralize(vwap, sector), volume, 3), 7), 5)",
    "A101": "(close - open) / (high - low + 0.001)",
}
