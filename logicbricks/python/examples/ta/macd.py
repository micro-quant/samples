import pandas as pd
from ta.trend import MACD
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window_slow: int=26, window_fast: int=12, window_sign: int=9) -> pd.Series:
    '''
    Moving Average Convergence Divergence (MACD) of each ticker, with its signal line and histogram, returned next to
    its prices so that a Stock Chart can draw them.

    MACD = EMA(close, window_fast) - EMA(close, window_slow), MACD Signal = EMA(MACD, window_sign) and
    MACD Histogram = MACD - MACD Signal, where EMA(x, n) is the exponential moving average of x with a span of n
    bars. A MACD crossing above its signal line is usually read as bullish, and below it as bearish.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window_slow: the span of the slow EMA in bars (default 26).
        window_fast: the span of the fast EMA in bars (default 12), normally shorter than window_slow.
        window_sign: the span of the signal line's EMA in bars (default 9).

    Returns:
        A series named "value" and indexed by (timestamp, "id.field"): every input field of each ticker, unchanged,
        followed by the fields MACD, MACD Signal and MACD Histogram, in the ticker's price currency. MACD is NaN on
        the first max(window_slow, window_fast) - 1 bars (25 with the defaults), and MACD Signal and MACD Histogram
        on window_sign - 1 more (33 with the defaults).
    '''
    per_ticker.check_window('ta.macd', 'window_slow', window_slow)
    per_ticker.check_window('ta.macd', 'window_fast', window_fast)
    per_ticker.check_window('ta.macd', 'window_sign', window_sign)

    def compute(prices):
        lines = MACD(prices['close'], window_slow=window_slow, window_fast=window_fast, window_sign=window_sign)
        return {'MACD': lines.macd(), 'MACD Signal': lines.macd_signal(), 'MACD Histogram': lines.macd_diff()}

    return per_ticker.with_fields(ts, compute, ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
