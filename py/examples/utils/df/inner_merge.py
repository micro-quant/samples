import pandas as pd

def handle(df_full: pd.DataFrame, df_sub: pd.DataFrame, on: [str]) -> pd.DataFrame:
    '''
    Keeps the rows of `df_full` that match a row of `df_sub` (an inner merge), for example
    to narrow a positions table down to the selection made in another widget.

    :param df_full: The DataFrame to filter.
    :param df_sub: The rows to match. Its other columns are added to the result.
    :param on: The key names to match on. Keys that are missing from either frame are
        skipped, so `df_sub` can hold just some of them.
    :return: A new DataFrame with the matching rows of both frames and a fresh 0-based
        index. Named index levels of either frame become columns.
    :raises ValueError: when the frames share none of the keys in `on`.
    '''
    def flat(df):
        named = [name for name in df.index.names if name is not None]
        return df.reset_index(named) if named else df

    full, sub = flat(df_full), flat(df_sub)
    shared = [col for col in on if col in full.columns and col in sub.columns]
    if not shared:
        raise ValueError(
            f"inner_merge: the frames share none of the keys {list(on)}; df_full has "
            f"{list(map(str, full.columns))} and df_sub has {list(map(str, sub.columns))}")

    return pd.merge(full, sub, on=shared, how='inner')

input_fixtures = dict(
    df_full=pd.DataFrame({
        'fund': ['AlphaFund', 'AlphaFund', 'BetaFund', 'BetaFund'],
        'manager': ['Smith', 'Johnson', 'Smith', 'Johnson'],
        'quantity': [100, 50, 20, 70],
    }),
    df_sub=pd.DataFrame({'fund': ['AlphaFund']}),
    on=['fund', 'manager'],
)
