import numpy as np
import pandas as pd
import examples.performance.returns_math as retmath

def handle(ts: pd.Series) -> pd.Series:
    '''
    Returns of each id's prices from one period to the next: price / previous price - 1.

    Args:
        ts: prices indexed by (timestamp, id), at any frequency.

    Returns:
        A series indexed by (timestamp, id) with returns as fractions (0.01 = 1%), one per period of
        the input: daily returns for daily prices, hourly returns for hourly prices. A missing price
        is carried forward, so it gives a return of 0. Each id's first period, and periods after a
        price of zero, have no return and are left out.
    '''
    prices = ts.groupby(level='id').ffill()
    returns = prices.groupby(level='id').pct_change(fill_method=None)
    return returns.replace([np.inf, -np.inf], np.nan).dropna()

input_fixtures = dict(ts=retmath.sample_prices())
