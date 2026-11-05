import pandas as pd
from ta.trend import ema_indicator
import examples.ta.per_ticker as per_ticker

def handle(ts: pd.Series, window: int=12) -> pd.Series:
    '''
    Exponential Moving Average (EMA) of each ticker's close, returned next to its prices so that a Stock Chart can
    draw both.

    EMA = alpha * close + (1 - alpha) * previous EMA, with alpha = 2 / (window + 1), starting from the first close.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.
        window: the EMA's span in bars (default 12).

    Returns:
        A series named "value" and indexed by (timestamp, "id.field"): every input field of each ticker, unchanged,
        followed by the field EMA, in the ticker's price currency. The first window - 1 bars of EMA (11 with the
        default) are NaN.
    '''
    per_ticker.check_window('ta.exponential_moving_avg', 'window', window)

    return per_ticker.with_fields(
        ts,
        lambda prices: {'EMA': ema_indicator(prices['close'], window=window)},
        ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
