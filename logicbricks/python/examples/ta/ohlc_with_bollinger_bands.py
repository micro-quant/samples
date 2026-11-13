import pandas as pd
from ta.volatility import BollingerBands
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=20, window_dev: float=2.0) -> pd.Series:
    '''
    Bollinger Bands of each ticker, returned next to its prices so that a Stock Chart can draw both.

    BB Middle is the simple moving average of the last `window` closes. BB High and BB Low sit `window_dev`
    standard deviations of those closes above and below it; the standard deviation is the population one
    (divided by window, not window - 1).

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window: the number of closes in the moving average and the standard deviation, 2 or more (default 20).
        window_dev: how many standard deviations the bands sit from the middle, 0 or more (default 2).

    Returns:
        A series named "value" and indexed by (timestamp, "id.field"): every input field of each ticker, unchanged,
        followed by the fields BB High, BB Low and BB Middle, in the ticker's price currency. The first window - 1
        bars of the three bands (19 with the default) are NaN.
    '''
    per_ticker.check_window('ta.ohlc_with_bollinger_bands', 'window', window, 2)
    if window_dev is None or window_dev < 0:
        raise ValueError(f'ta.ohlc_with_bollinger_bands: window_dev is {window_dev}; '
                         'give 0 or more standard deviations.')

    def compute(prices):
        bands = BollingerBands(prices['close'], window=window, window_dev=window_dev)
        return {'BB High': bands.bollinger_hband(), 'BB Low': bands.bollinger_lband(),
                'BB Middle': bands.bollinger_mavg()}

    return per_ticker.with_fields(ts, compute, ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
