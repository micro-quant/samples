import pandas as pd
from ta.volume import volume_price_trend
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series) -> pd.Series:
    '''
    Volume-Price Trend (VPT) of each ticker: a running total of its volume, in shares, weighted by its percent price
    changes.

    VPT = previous VPT + Volume * (close / previous close - 1), starting from the second bar. Only the changes and
    the trend of VPT matter: its level depends on where the data starts.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the fields close and Volume.

    Returns:
        A series indexed by (timestamp, id) with each ticker's VPT on each of its bars, in shares. The first bar of
        each ticker is NaN, because it has no previous close.
    '''
    return per_ticker.indicator(
        ts,
        lambda prices: volume_price_trend(prices['close'], prices['Volume']),
        ['close', 'Volume'])

input_fixtures = dict(ts=per_ticker.sample_prices())
