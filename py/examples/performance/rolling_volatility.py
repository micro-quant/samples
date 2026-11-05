import pandas as pd
import examples.performance.returns_math as retmath

def handle(returns:pd.Series, rolling_period:int=14, periods_per_year:int=252) -> pd.Series:
    '''
    Rolling volatility of each id: the standard deviation of its returns over each window, annualised.

    Args:
        returns: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).
        rolling_period: the window length in periods, 2 or more (default 14).
        periods_per_year: how many periods make a year, used to annualise: 252 for daily returns
            (default), 52 weekly, 12 monthly. Use 1 to keep the per-period volatility.

    Returns:
        A series with the same index as returns: standard deviation * sqrt(periods_per_year), as a
        fraction (0.2 = 20% a year). It is NaN until a window is full, and where the id has no
        return. A window is the last rolling_period returns the id has, so an id with gaps, such as
        a stock's weekends beside a crypto after series.merge, gets the values it gets on its own.
    '''
    retmath.check_periods('performance.rolling_volatility', rolling_period, periods_per_year)
    return returns.groupby(level='id', group_keys=False).apply(lambda x: retmath.rolling_volatility(x, rolling_period, periods_per_year))

input_fixtures = dict(returns=retmath.sample_returns())
