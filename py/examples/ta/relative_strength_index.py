import pandas as pd
from ta.momentum import rsi
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=14) -> pd.Series:
    '''
    Relative Strength Index (RSI) of each ticker: the speed and size of its recent price moves, from 0 to 100.

    RSI = 100 - 100 / (1 + average gain / average loss), where the gains and losses are the bar-to-bar changes of
    the close, averaged with Wilder's smoothing (an exponential average with alpha = 1 / window). As in the ta
    library, the averages start from the first bar rather than from the mean of the first `window` changes, so the
    first hundred or so values can differ from the classic Wilder RSI by a few points. Above 70 is usually read as
    overbought, below 30 as oversold.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window: the smoothing period in bars (default 14).

    Returns:
        A series indexed by (timestamp, id) with each ticker's RSI on each of its bars, from 0 to 100. The first
        window - 1 bars of each ticker (13 with the default) are NaN.
    '''
    per_ticker.check_window('ta.relative_strength_index', 'window', window)

    return per_ticker.indicator(
        ts,
        lambda prices: rsi(prices['close'], window=window),
        ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
