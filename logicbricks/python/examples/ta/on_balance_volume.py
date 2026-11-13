import pandas as pd
from ta.volume import on_balance_volume
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series) -> pd.Series:
    '''
    On-Balance Volume (OBV) of each ticker: a running total of its volume, in shares, that rises on up bars and falls
    on down bars.

    Each bar adds its Volume when its close is at or above the previous close, and subtracts it when the close is
    lower; the first bar adds its Volume. Only the changes and the trend of OBV matter: its level depends on where
    the data starts.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the fields close and Volume.

    Returns:
        A series indexed by (timestamp, id) with each ticker's OBV on each of its bars, in shares. There is no
        warm-up: every bar has a value.
    '''
    return per_ticker.indicator(
        ts,
        lambda prices: on_balance_volume(prices['close'], prices['Volume']),
        ['close', 'Volume'])

input_fixtures = dict(ts=per_ticker.sample_prices())
