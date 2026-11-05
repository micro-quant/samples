import pandas as pd


def to_times(values):
    '''values as times, as pandas.to_datetime reads them. Times written with offsets that differ,
    as a local time's offset changes when the clocks go forward or back, such as
    2024-03-31T01:00:00+01:00 and 2024-03-31T03:00:00+02:00, are the instants they name, in UTC.'''
    try:
        return pd.to_datetime(values)
    except (TypeError, ValueError) as error:
        # pandas refuses times of several offsets unless it converts them all to UTC
        try:
            return pd.to_datetime(values, utc=True)
        except (TypeError, ValueError):
            raise error from None


def handle(df: pd.DataFrame, ts_col: str, val_cols: [str]) -> pd.Series:
    '''
    Turns columns of a DataFrame into a timeseries.

    :param df: Input DataFrame.
    :param ts_col: The column, or index level, holding the timestamps. Times written with offsets
        that differ, as a local time's offset changes when the clocks go forward or back, are
        converted to UTC.
    :param val_cols: The columns to turn into series; each column name becomes an id.
    :return: A Series indexed by (timestamp, id), sorted by timestamp then id. Rows with the
        same timestamp and id are summed. Missing cells, such as an empty CSV cell or a SQL
        NULL, stay missing (NaN) rather than becoming 0; a timestamp and id with a value in
        any of its rows gets the sum of those values. `df` is not changed.
    '''
    if ts_col not in df.columns and ts_col not in df.index.names:
        has = f'its columns are {_names(df.columns)}'
        levels = [name for name in df.index.names if name is not None]
        if levels:
            has += f', and its index levels {_names(levels)}'
        raise LookupError(f'convert_to_ts: ts_col is {ts_col!r}, which is neither a column nor an index level of df; '
                          f'{has}.')
    missing = [col for col in val_cols if col not in df.columns]
    if missing:
        raise LookupError(f'convert_to_ts: val_cols names {_names(missing)}, which df has no column of; '
                          f'its columns are {_names(df.columns)}.')
    # If ts_col is in the index, reset it; either way work on a copy
    if ts_col in df.index.names:
        df = df.reset_index(ts_col)
    else:
        df = df.copy()

    # ensure the ts_col gets converted to datetime
    df[ts_col] = to_times(df[ts_col])

    df_long = df.melt(
        id_vars=[ts_col],       # Keep timestamp as id
        value_vars=val_cols,    # Columns to melt
        var_name='id',    # Name of the column holding val_cols names
        value_name='value'      # Name of the column holding the actual values
    )
    df_long = df_long.rename(columns={ts_col: 'timestamp'})

    # Group by timestamp and id, summing duplicate entries; min_count=1 keeps an all-missing group NaN
    aggregated = df_long.groupby(['timestamp', 'id'], as_index=False)['value'].sum(min_count=1)

    # Set multi-index and convert to Series
    series = aggregated.set_index(['timestamp', 'id'])['value']

    return series


def _names(names):
    return ', '.join(repr(str(name)) for name in names)

input_fixtures = dict(
    df=pd.DataFrame({
        'date': ['2025-01-02', '2025-01-03', '2025-01-06'],
        'AAPL': [185.6, 184.3, 186.0],
        'MSFT': [418.6, 423.4, 427.9],
    }),
    ts_col='date',
    val_cols=['AAPL', 'MSFT'],
)
