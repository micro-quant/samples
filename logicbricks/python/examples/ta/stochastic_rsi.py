import pandas as pd
from ta.momentum import stochrsi
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=14) -> pd.Series:
    '''
    Stochastic RSI of each ticker: where its RSI sits within the RSI's own range over the last `window` bars, from 0
    to 1.

    StochRSI = (RSI - lowest RSI) / (highest RSI - lowest RSI) over the last `window` bars, with the RSI of
    relative_strength_index for the same window. This is the raw StochRSI on a 0 to 1 scale (0.8 = 80%), not the
    smoothed %K or %D line that some charting tools show. Above 0.8 is usually read as overbought, below 0.2 as
    oversold.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window: the period of the RSI and of its range, in bars, 2 or more (default 14).

    Returns:
        A series indexed by (timestamp, id) with each ticker's StochRSI on each of its bars, from 0 to 1. The first
        2 * window - 2 bars of each ticker (26 with the default) are NaN, and so is a bar whose RSI did not change
        over the window.
    '''
    per_ticker.check_window('ta.stochastic_rsi', 'window', window, 2)

    return per_ticker.indicator(
        ts,
        lambda prices: stochrsi(prices['close'], window=window),
        ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
