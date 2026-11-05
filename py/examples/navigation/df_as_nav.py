from typing import TypedDict
import pandas as pd

class DagboardNavigator(TypedDict):
    _target: str

def handle(df: pd.DataFrame, namespace: str, dashboard: str) -> DagboardNavigator:
    '''
    Opens a dagboard with the values of the first row of `df` as its inputs, such as the
    row clicked in a table.

    :param df: The selected rows. Only the first row is used.
    :param namespace: The namespace of the dagboard to open.
    :param dashboard: The name of the dagboard to open.
    :return: _target, "<namespace>/<dashboard>", plus one output per column and per named
        index level of the first row, holding its value. An unnamed index, such as the
        default 0-based one, is left out. Only _target when `df` is empty.
    '''
    namespaced_dashboard = f'{namespace}/{dashboard}'
    if(len(df) == 0):
        return { '_target': namespaced_dashboard }

    row = df.iloc[[0]]
    named = [name for name in row.index.names if name is not None]
    if named:
        row = row.reset_index(named)
    d = {str(k): v for k, v in row.iloc[0].to_dict().items()}
    d['_target'] = namespaced_dashboard
    return d

input_fixtures = {
    'df': pd.DataFrame({'symbol': ['AAPL', 'MSFT'], 'quantity': [100, 50]}),
    'namespace': 'test.mq',
    'dashboard': 'Position Detail',
}
