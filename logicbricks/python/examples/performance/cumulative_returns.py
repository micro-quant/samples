import pandas as pd
import examples.performance.returns_math as retmath

def handle(returns: pd.Series) -> pd.Series:
    '''
    Cumulative return of each id since its first return: (1 + r1) * ... * (1 + rt) - 1, in percent.

    Args:
        returns: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).

    Returns:
        A series with the same index, in percent (12.5 = up 12.5% since the start). Missing returns stay NaN.
    '''
    return (1+returns).groupby(level='id').cumprod()*100-100

input_fixtures = dict(returns=retmath.sample_returns())
