import pandas as pd
from ta.volatility import ulcer_index
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=14) -> pd.Series:
    '''
    Ulcer Index of each ticker: how deep and how long its drawdowns have been over the last `window` bars, in
    percent.

    The drawdown of a bar is 100 * (close / highest of the last `window` closes - 1), zero or negative. The Ulcer
    Index is the square root of the mean squared drawdown over the last `window` bars: 0 means no drawdown, and
    higher means deeper or longer drawdowns.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window: the lookback in bars, 2 or more (default 14).

    Returns:
        A series indexed by (timestamp, id) with each ticker's Ulcer Index on each of its bars, in percent (5 = 5%).
        The first window - 1 bars of each ticker (13 with the default) are NaN.
    '''
    per_ticker.check_window('ta.ulcer_index', 'window', window, 2)

    return per_ticker.indicator(
        ts,
        lambda prices: ulcer_index(prices['close'], window=window),
        ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
