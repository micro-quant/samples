from typing import TypedDict
import pandas as pd

class DagboardNavigator(TypedDict):
    _target: str
    tickers: list[str]

def handle(df: pd.DataFrame, namespace: str) -> DagboardNavigator:
    '''
    An example of navigation between dagboards: picks the dagboard to open from the
    'portfolio' column of the first row of `df`, such as the row clicked in a table.

    :param df: The selected rows. Only the 'portfolio' value of the first row is used.
    :param namespace: The namespace that holds the target dagboards.
    :return: _target, the dagboard to open ("<namespace>/Market Movers",
        "<namespace>/Performance vs Benchmark", or "<namespace>/Correlation Analysis" when
        `df` is empty, has no 'portfolio' column, or names another portfolio); and tickers,
        the tickers passed to Market Movers or Correlation Analysis (absent for
        Performance vs Benchmark).
    '''
    default_target = {'_target': f'{namespace}/Correlation Analysis', 'tickers': ['MSFT', 'AAPL']}
    if len(df) == 0 or 'portfolio' not in df.columns:
        return default_target

    if(df.iloc[0]['portfolio'] == 'Market Movers'):
        return {'_target': f'{namespace}/Market Movers', 'tickers': ['MSFT', 'AAPL']}
    if(df.iloc[0]['portfolio'] == 'Performance vs Benchmark'):
        return {'_target': f'{namespace}/Performance vs Benchmark'}

    return default_target

input_fixtures = {
    'df': pd.DataFrame({'portfolio': ['Market Movers'], 'strategy': ['S1']}),
    'namespace': 'test.mq',
}
