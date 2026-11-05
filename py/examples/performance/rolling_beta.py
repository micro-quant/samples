import numpy as np
import pandas as pd
import examples.performance.returns_math as retmath

def handle(returns:pd.Series, main:str, regressor:str, rolling_period: int=14) -> pd.Series:
    '''
    Rolling beta of one id's returns against another's: cov(main, regressor) / var(regressor) over each window.

    Args:
        returns: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).
        main: the id whose beta is computed.
        regressor: the id it is measured against, such as a market index.
        rolling_period: the window length in periods, 2 or more (default 14; 252 is about a year of daily returns).

    Returns:
        A series indexed by (timestamp, main) with the beta, a ratio (1.2 = moves 1.2 times as much as
        the regressor). Windows use only the timestamps where both ids have a return; windows that are
        not full, or where the regressor doesn't move, are left out.
    '''
    retmath.check_periods('performance.rolling_beta', rolling_period)
    window = int(rolling_period)
    pair = pd.concat(
        [retmath.select_id(returns, main), retmath.select_id(returns, regressor)],
        axis=1, join='inner', keys=['main', 'regressor'],
    ).dropna()
    beta = pair['main'].rolling(window).cov(pair['regressor']) / pair['regressor'].rolling(window).var()
    beta = beta.replace([np.inf, -np.inf], np.nan).dropna()
    beta.index = pd.MultiIndex.from_arrays([beta.index, [main] * len(beta)], names=['timestamp', 'id'])
    return beta.rename(None)

input_fixtures = dict(returns=retmath.sample_returns(), main='BBB', regressor='AAA')
