import pandas as pd
from ta.volume import money_flow_index
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=14) -> pd.Series:
    '''
    Money Flow Index (MFI) of each ticker: a volume-weighted RSI, from 0 to 100.

    The typical price of a bar is (high + low + close) / 3, and its money flow is typical price * Volume, counted as
    positive when the typical price rose from the previous bar, and negative when it fell (the first bar has no
    flow). MFI = 100 - 100 / (1 + positive flow / negative flow), with each flow summed over the last `window`
    bars. Above 80 is usually read as overbought, below 20 as oversold.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the fields high, low, close and Volume.
        window: the number of bars to sum the flows over (default 14).

    Returns:
        A series named "mfi_<window>" (for example "mfi_14") and indexed by (timestamp, id), with each ticker's MFI
        on each of its bars, from 0 to 100. The first window - 1 bars of each ticker (13 with the default) are NaN.
    '''
    per_ticker.check_window('ta.money_flow_index', 'window', window)

    return per_ticker.indicator(
        ts,
        lambda prices: money_flow_index(prices['high'], prices['low'], prices['close'], prices['Volume'],
                                        window=window),
        ['high', 'low', 'close', 'Volume'],
        name=f'mfi_{window}')

input_fixtures = dict(ts=per_ticker.sample_prices())
