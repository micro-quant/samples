import pandas as pd
from ta.volatility import average_true_range
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=14) -> pd.Series:
    '''
    Average True Range (ATR) of each ticker: how far its price typically moves in one bar, in its price currency.

    The true range of a bar is the largest of high - low, |high - previous close| and |low - previous close|
    (high - low on the first bar). The ATR is Wilder's average of it: the mean of the first `window` true ranges,
    then ATR = (previous ATR * (window - 1) + true range) / window.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the fields high, low and close.
        window: the averaging period in bars (default 14).

    Returns:
        A series indexed by (timestamp, id) with each ticker's ATR on each of its bars, in the ticker's price
        currency. The first window - 1 bars of each ticker (13 with the default) are NaN; a ticker with no more bars
        than that is NaN throughout.
    '''
    per_ticker.check_window('ta.avg_true_range', 'window', window)

    return per_ticker.indicator(
        ts,
        per_ticker.nan_warm_up(
            lambda prices: average_true_range(prices['high'], prices['low'], prices['close'], window=window),
            window - 1),
        ['high', 'low', 'close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
