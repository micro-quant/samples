import pandas as pd

def handle(df: pd.DataFrame, col_name: str, replace_values: dict[str, str]) -> pd.DataFrame:
    '''
    Replaces values in one column, or one index level, of a DataFrame.

    :param df: Input DataFrame.
    :param col_name: The column, or index level, whose values to replace.
    :param replace_values: Maps each old value to its new value. Other values are kept.
    :return: A copy of `df` with the values replaced and the same index. `df` is not changed.
    '''
    out = df.copy()
    if col_name in out.columns:
        out[col_name] = out[col_name].replace(replace_values)
    elif col_name in out.index.names:
        levels = [out.index.get_level_values(i) for i in range(out.index.nlevels)]
        i = out.index.names.index(col_name)
        levels[i] = pd.Index(pd.Series(levels[i]).replace(replace_values), name=col_name)
        out.index = pd.MultiIndex.from_arrays(levels) if len(levels) > 1 else levels[0]
    else:
        raise KeyError(f"replace_values: no column or index level named {col_name!r}")
    return out

input_fixtures = dict(
    df=pd.DataFrame({
        'symbol': ['AAPL', 'MSFT', 'XOM'],
        'sector': ['Tech', 'Tech', 'Energy'],
    }),
    col_name='sector',
    replace_values={'Tech': 'Technology'},
)
