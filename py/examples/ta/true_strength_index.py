import pandas as pd
from ta.momentum import tsi
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window_slow: int=25, window_fast: int=13) -> pd.Series:
    '''
    True Strength Index (TSI) of each ticker: the direction and strength of its momentum, from -100 to 100.

    TSI = 100 * EMA(EMA(change, window_slow), window_fast) / EMA(EMA(|change|, window_slow), window_fast), where
    change is close - previous close and EMA(x, n) is the exponential moving average of x with a span of n bars.
    Positive values mean upward momentum, negative values downward momentum.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window_slow: the span of the first smoothing in bars (default 25), normally the longer one.
        window_fast: the span of the second smoothing in bars (default 13).

    Returns:
        A series indexed by (timestamp, id) with each ticker's TSI on each of its bars, from -100 to 100. The first
        window_slow + window_fast - 1 bars of each ticker (37 with the defaults) are NaN.
    '''
    per_ticker.check_window('ta.true_strength_index', 'window_slow', window_slow)
    per_ticker.check_window('ta.true_strength_index', 'window_fast', window_fast)

    return per_ticker.indicator(
        ts,
        lambda prices: tsi(prices['close'], window_slow=window_slow, window_fast=window_fast),
        ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
