import pandas as pd

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

def handle(ts: pd.Series) -> pd.DataFrame:
    '''
    Lays out each id's values as a calendar, with a row per year and a column per month, so
    that a heatmap of a monthly series shows its seasonal cycle down the columns and its trend
    down the rows, as for CO2 readings.

    :param ts: A timeseries indexed by (timestamp, id), at any frequency. Months are calendar
        months in UTC. Other index levels, such as a field, are kept apart like ids.
    :return: A DataFrame indexed by (Year, id) with the columns Jan to Dec, holding the mean of
        the id's values in that month, so a monthly series keeps its values. Other index levels
        of `ts` follow id, so a (timestamp, id, field) series gives rows indexed by
        (Year, id, field), one per field. A month in which an id has no value is NaN. For returns, use performance.monthly_return_matrix, which
        compounds them instead.
    '''
    names = list(ts.index.names)
    if 'timestamp' not in names or 'id' not in names:
        raise ValueError(f"month_by_year: ts must be indexed by (timestamp, id); its index levels are {names}.")
    others = ['id'] + [name for name in names if name not in ('timestamp', 'id')]
    if len(set(others)) < len(others) or {'Year', 'Month', None} & set(others):
        raise ValueError(f"month_by_year: ts's index levels after the timestamp must have distinct names other "
                         f"than Year and Month; its index levels are {names}.")
    values = ts.dropna()
    timestamps = pd.DatetimeIndex(pd.to_datetime(values.index.get_level_values('timestamp'), utc=True))
    frame = pd.DataFrame({
        'Year': timestamps.year,
        **{name: values.index.get_level_values(name) for name in others},
        'Month': timestamps.month,
        'value': values.to_numpy(dtype=float),
    })
    table = frame.groupby(['Year', *others, 'Month'])['value'].mean().unstack('Month')
    table = table.reindex(columns=range(1, 13))
    table.columns = MONTHS
    return table

input_fixtures = dict(
    ts=pd.Series(
        [315.71, 317.45, 317.51, 317.27, 315.87, 314.93, 313.21, 312.42, 313.33, 314.67, 315.58, 316.49, 316.65, 317.72],
        index=pd.MultiIndex.from_arrays(
            [pd.date_range('1958-03-01', periods=14, freq='MS', tz='UTC'), ['average'] * 14],
            names=['timestamp', 'id'],
        ),
    ),
)
