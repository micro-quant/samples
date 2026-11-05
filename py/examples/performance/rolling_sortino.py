import pandas as pd
import examples.performance.returns_math as retmath

def handle(returns: pd.Series, rolling_period:int=14, periods_per_year:int=252, annualize:bool=True, risk_free_rate:float=0.0) -> pd.Series:
    '''
    Rolling Sortino ratio of each id: the mean of its excess returns over each window divided by
    their downside deviation, sqrt(sum(min(excess return, 0) ** 2) / rolling_period).

    Args:
        returns: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).
        rolling_period: the window length in periods, 2 or more (default 14).
        periods_per_year: how many periods make a year: 252 for daily returns (default), 52 weekly,
            12 monthly.
        annualize: when True (default), multiply the ratio by sqrt(periods_per_year).
        risk_free_rate: the annual risk-free rate as a fraction (0.04 = 4%, default 0). It is converted
            to a per-period rate, (1 + rate) ** (1 / periods_per_year) - 1, and subtracted from each return.

    Returns:
        A series indexed by (timestamp, id) with the ratio (a number, not percent). A window is the
        last rolling_period returns the id has, so an id with gaps, such as a stock's weekends beside
        a crypto after series.merge, gets the values it gets on its own. Windows that are not full
        are left out, and so are windows without a negative excess return, which have no
        downside deviation.
    '''
    retmath.check_periods('performance.rolling_sortino', rolling_period, periods_per_year)
    grouping = returns.groupby(level='id', group_keys=False)
    return grouping.apply(lambda x: retmath.rolling_sortino(x, rolling_period, periods_per_year, annualize, risk_free_rate).dropna())

input_fixtures = dict(returns=retmath.sample_returns())
