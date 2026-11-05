import numpy as np
import pandas as pd
from ta.momentum import rsi
from ta.trend import macd_diff
from ta.volatility import bollinger_pband

import examples.ta.per_ticker as per_ticker
import examples.utils.selected as selected_

ROWS = ['Days', 'First close', 'Last close', 'Change (%)', 'High', 'Low', 'Volatility (%, a year)',
        'Max drawdown (%)', 'RSI (14) at the end', 'MACD histogram at the end', 'Bollinger %B at the end']


def handle(ts: pd.Series, selected: pd.Series = None, decimals: int = None) -> pd.DataFrame:
    '''
    A summary of each ticker's prices and indicators over a window: the range a viewer selected
    on a Stock Chart, or every bar.

    The indicators are computed on all of ts and read at the window's last bar, so the window
    needs no warm-up of its own: RSI over 14 bars, MACD (12, 26, 9)'s histogram, the MACD line
    minus its signal, and Bollinger %B (20 bars, 2 deviations), where the close sits in its bands,
    0 at the lower band and 1 at the upper one.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the mock and
            yfinance feeds emit them, or by (timestamp, id, field). Needs the fields close, high
            and low.
        selected: a Stock Chart's Selected Range, whose first and last timestamps bound the
            window; None or empty for every bar.
        decimals: how many decimals to round each value to, as a table shows them; None, the
            default, leaves them unrounded.

    Returns:
        A DataFrame indexed by the measure, in this order: Days (bars in the window), First
        close, Last close, Change (%), High, Low, Volatility (%, a year: the standard deviation
        of the daily returns times the square root of 252), Max drawdown (%: the largest fall
        of the close from a previous high, 0 or less), RSI (14) at the end, MACD histogram at
        the end and Bollinger %B at the end, with one column of numbers per ticker. A ticker
        with no bar in the window has NaN.
    '''
    bounds = selected_.span(selected)
    columns = {}
    for ticker, frame in per_ticker.ticker_frames(ts, ['close', 'high', 'low']):
        frame = frame.copy()
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame = frame.sort_index()
        close = frame['close']
        indicators = pd.DataFrame({
            'rsi': rsi(close, window=14),
            'macd': macd_diff(close, window_slow=26, window_fast=12, window_sign=9),
            'pband': bollinger_pband(close, window=20, window_dev=2),
        })
        inside = frame if bounds is None else frame[(frame.index >= bounds[0]) & (frame.index <= bounds[1])]
        columns[ticker or 'value'] = _summary(inside, indicators)
    table = pd.DataFrame(columns, index=pd.Index(ROWS, name='measure'))
    return table if decimals is None else table.round(decimals)


def _summary(window, indicators):
    if window.empty:
        return [0.0] + [np.nan] * (len(ROWS) - 1)
    close = window['close']
    returns = close.pct_change().dropna()
    last = indicators.loc[window.index[-1]]
    return [
        float(len(window)),
        float(close.iloc[0]),
        float(close.iloc[-1]),
        float((close.iloc[-1] / close.iloc[0] - 1) * 100),
        float(window['high'].max()),
        float(window['low'].min()),
        float(returns.std(ddof=1) * np.sqrt(252) * 100) if len(returns) > 1 else np.nan,
        float(((close / close.cummax()) - 1).min() * 100),
        float(last['rsi']),
        float(last['macd']),
        float(last['pband']),
    ]


input_fixtures = dict(ts=per_ticker.sample_prices())
