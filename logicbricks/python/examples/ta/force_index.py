import pandas as pd
from ta.volume import force_index
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=13) -> pd.Series:
    '''
    Force Index of each ticker: the force behind its price moves, combining their direction, size and volume.

    The force of a bar is (close - previous close) * Volume; the Force Index is its exponential moving average with
    a span of `window` bars. Positive values mean buying pressure, negative values selling pressure. The unit is
    price currency times shares.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the fields close and Volume.
        window: the span of the moving average in bars (default 13).

    Returns:
        A series named "fi_<window>" (for example "fi_13") and indexed by (timestamp, id), with each ticker's Force
        Index on each of its bars. The first `window` bars of each ticker (13 with the default) are NaN.
    '''
    per_ticker.check_window('ta.force_index', 'window', window)

    return per_ticker.indicator(
        ts,
        lambda prices: force_index(prices['close'], prices['Volume'], window=window),
        ['close', 'Volume'],
        name=f'fi_{window}')

input_fixtures = dict(ts=per_ticker.sample_prices())
