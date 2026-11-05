import pandas as pd
from ta.trend import adx
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=14) -> pd.Series:
    '''
    Average Directional Index (ADX) of each ticker: how strong its trend is, up or down, from 0 to 100.

    This is Wilder's ADX. +DI and -DI compare the bar-to-bar rise of the highs and fall of the lows with the true
    range, each smoothed over `window` bars; the directional index DX = 100 * |+DI - -DI| / (+DI + -DI) is then
    smoothed over `window` bars again. ADX measures the strength of a trend, not its direction: above 25 is usually
    read as a trending market, below 20 as a weak or absent trend.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the fields high, low and close.
        window: the smoothing period in bars, 2 or more (default 14).

    Returns:
        A series indexed by (timestamp, id) with each ticker's ADX on each of its bars, from 0 to 100. The first
        2 * window - 1 bars of each ticker (27 with the default) are NaN while the two smoothings fill; a ticker
        with no more bars than that is NaN throughout.
    '''
    per_ticker.check_window('ta.avg_directional_movement', 'window', window, 2)

    return per_ticker.indicator(
        ts,
        per_ticker.nan_warm_up(lambda prices: adx(prices['high'], prices['low'], prices['close'], window=window),
                               2 * window - 1),
        ['high', 'low', 'close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
