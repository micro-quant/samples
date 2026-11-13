import pandas as pd
from ta.momentum import roc
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=12) -> pd.Series:
    '''
    Rate of Change (ROC) of each ticker: the percent change of its close over the last `window` bars.

    ROC = 100 * (close / close `window` bars earlier - 1).

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window: how many bars back to compare with (default 12).

    Returns:
        A series indexed by (timestamp, id) with each ticker's ROC on each of its bars, in percent (5 = 5%). The
        first `window` bars of each ticker (12 with the default) are NaN.
    '''
    per_ticker.check_window('ta.rate_of_change', 'window', window)

    return per_ticker.indicator(
        ts,
        lambda prices: roc(prices['close'], window=window),
        ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
