import pandas as pd

def handle(df: pd.DataFrame, cols: [str], exclude: bool = False) -> pd.DataFrame:
    '''
    Keeps or removes some columns of a DataFrame.

    :param df: Input DataFrame. A name in `cols` can be a column or an index level.
    :param cols: The names of the columns to keep, or to remove when `exclude` is set.
    :param exclude: When False (the default), returns the distinct combinations of `cols`,
        one per row, as columns with a fresh 0-based index; duplicate rows are removed.
        When True, returns every row of `df` without `cols`, and no row is removed. The
        index is kept, unless `cols` names some of its levels: then the other levels become
        columns and the index is a fresh 0-based one.
    :return: A new DataFrame. `df` is not changed.
    '''
    cols = list(cols)
    missing = [col for col in cols if col not in df.columns and col not in df.index.names]
    if missing:
        raise KeyError(f"filter_cols: no column or index level named {missing}")
    levels = [col for col in cols if col not in df.columns]

    if exclude:
        out = df.drop(columns=[col for col in cols if col in df.columns])
        if levels:
            # Without some of its levels the index may hold duplicates, so the other levels
            # become columns
            named = [name for name in out.index.names if name is not None]
            out = out.reset_index(named).drop(columns=levels).reset_index(drop=True)
        return out

    # Move the requested index levels into columns, then keep the distinct rows
    flat = df.reset_index(levels) if levels else df
    return flat[cols].drop_duplicates().reset_index(drop=True)

input_fixtures = dict(
    df=pd.DataFrame({
        'fund': ['AlphaFund', 'AlphaFund', 'AlphaFund', 'BetaFund'],
        'manager': ['Smith', 'Smith', 'Johnson', 'Smith'],
        'symbol': ['AAPL', 'MSFT', 'AAPL', 'AAPL'],
        'quantity': [100, 50, 20, 70],
    }),
    cols=['fund', 'manager'],
)
