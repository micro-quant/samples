import pandas as pd
import examples.performance.returns_math as retmath

def handle(returns: pd.Series) -> pd.Series:
    '''
    Drawdown of each id: how far its value is below the highest value reached so far.

    Args:
        returns: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).

    Returns:
        A series indexed by (timestamp, id) with drawdowns as fractions (-0.05 = 5% below the peak,
        0 at a new peak). The value starts at the starting capital, which counts as the first peak,
        so a first return of -5% is a drawdown of -0.05. Each id starts at its first return;
        timestamps without a return are left out.
    '''
    grouping = returns.groupby(level='id', group_keys=False)
    return grouping.apply(lambda x: retmath.drawdowns(x.dropna()).dropna())

input_fixtures = dict(returns=retmath.sample_returns())
