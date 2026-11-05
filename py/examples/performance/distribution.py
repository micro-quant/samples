import pandas as pd
import examples.performance.returns_math as retmath

# (name, pandas frequency) of the periods returns are compounded over; weeks end on Mondays
PERIODS = (
    ('weekly', 'W-MON'),
    ('monthly', 'ME'),
    ('quarterly', 'QE'),
    ('yearly', 'YE'),
)

def get_outliers(data):
    # https://datascience.stackexchange.com/a/57199
    Q1, Q2, Q3 = data.quantile([0.25, 0.5, 0.75])
    IQR = Q3 - Q1  # IQR is interquartile range.
    LOWWER_LIM = Q1 - 1.5 * IQR
    UPPER_LIM = Q3 + 1.5 * IQR
    filtered = (data >= LOWWER_LIM) & (data <= UPPER_LIM)
    return {
        "quantiles": [float(x) for x in (LOWWER_LIM, Q1, Q2, Q3, UPPER_LIM)],
        "outliers": [float(x) for x in data.loc[~filtered]],
    }

def compound(returns: pd.Series, freq: str) -> pd.Series:
    '''Compounds returns over the periods of freq; periods without returns are left out'''
    grouped = returns.groupby([pd.Grouper(level='timestamp', freq=freq)])
    return grouped.apply(lambda x: x.add(1).prod(min_count=1) - 1).dropna()

def distributions(returns: pd.Series, ticker: str) -> dict[str, list[float]]:
    '''
    The box-plot statistics of one id's returns, compounded daily, weekly, monthly, quarterly and yearly.
    Every key is always present: '<period>-quantiles' and '<period>-outliers' for each period.
    '''
    returns = retmath.datetime_timestamps(returns)
    if not ticker:
        ids = retmath.ids_of(returns)
        ticker = ids[0] if ids else ticker
    daily = retmath.select_id(returns, ticker).dropna()
    series = {'daily': daily, **{name: compound(daily, freq) for name, freq in PERIODS}}
    return {
        f'{name}-{key}': val
        for name, data in series.items()
        for key, val in get_outliers(data).items()
    }

def handle(returns: pd.Series, id: str = '') -> dict[str, list[float]]:
    '''
    Box-plot statistics of one id's returns, compounded daily, weekly (weeks ending on Monday),
    monthly, quarterly and yearly, for the Box Plot widget.

    Args:
        returns: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).
        id: the id to describe. Empty (the default) uses the first id in returns.

    Returns:
        A multimap of fractions, in this key order for each period (daily, weekly, monthly,
        quarterly, yearly):
        '<period>-quantiles': [Q1 - 1.5 * IQR, Q1, median, Q3, Q3 + 1.5 * IQR], where IQR = Q3 - Q1;
        '<period>-outliers': each compounded return outside that range.
        It is sent as (key, value) pairs, the form faasd-worker sends as a multimap (a returned
        dict would be read as several outputs). A multimap can't hold an empty list, so a period
        without outliers has no '<period>-outliers' pairs.
    '''
    dist = distributions(returns, id)
    return [(k, i) for k, v in dist.items() for i in v]

input_fixtures = dict(returns=retmath.sample_returns())
