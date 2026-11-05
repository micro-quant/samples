import pandas as pd
import examples.utils.df.replace_values as replace_values

def handle(df: pd.DataFrame, colName: str, replaceValues: dict[str,str]) -> pd.DataFrame:
    '''
    Replaces values in one column, or one index level, of a DataFrame.
    Kept for existing dagboards: new ones should use utils.df.replace_values, which does the
    same with snake_case input names.

    :param df: Input DataFrame
    :param colName: The column, or index level, whose values to replace
    :param replaceValues: A dictionary mapping old values to new values. Other values are kept.
    :return: A copy of `df` with the values replaced and the same index. `df` is not changed.
    '''
    return replace_values.handle(df, colName, replaceValues)

input_fixtures = dict(
    df=pd.DataFrame({
        'symbol': ['AAPL', 'MSFT', 'XOM'],
        'sector': ['Tech', 'Tech', 'Energy'],
    }),
    colName='sector',
    replaceValues={'Tech': 'Technology'},
)
