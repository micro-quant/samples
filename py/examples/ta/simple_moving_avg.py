import pandas as pd
from ta.trend import sma_indicator
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=12) -> pd.Series:
    '''
    Simple Moving Average (SMA) of each ticker's close, the mean of its last `window` closes, returned next to its
    prices so that a Stock Chart can draw both.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window: the number of closes to average (default 12).

    Returns:
        A series named "value" and indexed by (timestamp, "id.field"): every input field of each ticker, unchanged,
        followed by the field SMA, in the ticker's price currency. The first window - 1 bars of SMA (11 with the
        default) are NaN.
    '''
    per_ticker.check_window('ta.simple_moving_avg', 'window', window)

    return per_ticker.with_fields(
        ts,
        lambda prices: {'SMA': sma_indicator(prices['close'], window=window)},
        ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
