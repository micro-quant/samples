import numpy as np
import pandas as pd
import examples.ta.per_ticker as per_ticker

LOOKBACK = 4  # a TD setup compares each close with the close this many bars earlier
SETUP = 9  # bars in a row that complete a TD setup


def td_setup_count(close):
    """Returns the signed TD setup count of a series of closes in time order; see handle."""
    values = close.to_numpy(dtype=float)
    counts = np.full(len(values), np.nan)
    count = 0
    for i in range(LOOKBACK, len(values)):
        now, before = values[i], values[i - LOOKBACK]
        if np.isnan(now) or np.isnan(before):
            count = 0
            continue
        if now > before:
            count = count + 1 if 0 < count < SETUP else 1
        elif now < before:
            count = count - 1 if -SETUP < count < 0 else -1
        else:
            count = 0
        counts[i] = count
    return pd.Series(counts, index=close.index)


def handle(ts:pd.Series) -> pd.Series:
    '''
    TD Setup count of each ticker, the first phase of Tom DeMark's TD Sequential: how many bars in a row have closed
    above, or below, the close 4 bars earlier.

    On each bar the count is:
    - 1, 2, ... 9 while each close is higher than the close 4 bars earlier (a TD sell setup, a rise that may be
      running out of steam);
    - -1, -2, ... -9 while each close is lower than the close 4 bars earlier (a TD buy setup);
    - 0 when the close equals the close 4 bars earlier.
    A count of 9 or -9 completes a setup; if the run goes on, the count starts again at 1 or -1. Each bar uses only
    its own close and earlier ones.

    Args:
        ts: prices of one or more tickers, indexed by (timestamp, "id.field") as the yfinance feeds emit them, for
            example "AAPL.close", or by (timestamp, id, field). Needs the field close.

    Returns:
        A series indexed by (timestamp, id) with each ticker's count on each of its bars, from -9 to 9. The first 4
        bars of each ticker are NaN, because they have no close 4 bars earlier, and so is a bar without a close,
        which also restarts the count.
    '''
    return per_ticker.indicator(ts, lambda prices: td_setup_count(prices['close']), ['close'])

input_fixtures = dict(ts=per_ticker.sample_prices())
