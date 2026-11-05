import pandas as pd

def handle(ts: pd.Series, periods: int = 1) -> pd.Series:
    '''
    Change of each id's values over a number of periods: the value minus the value `periods`
    timestamps earlier, in the series' own units.

    :param ts: A timeseries indexed by (timestamp, id), such as monthly CO2 readings or
        utils.df.convert_to_ts of a CSV file. Other index levels after the timestamp, such as
        a field, are kept apart like ids.
    :param periods: How many timestamps back to compare with; 1 when left empty. 12 on monthly
        data gives the change over a year, which leaves out a seasonal cycle.
    :return: A series indexed like `ts` with each value's change. Steps count each id's
        timestamps in time order, missing values included, so on a padded timeseries every id
        compares the same dates. Each id's first `periods` timestamps, and changes from or to a
        missing value, have no change and are left out. `ts` is not changed.
    '''
    if periods < 1:
        raise ValueError(f"change: periods is {periods}; it must be 1 or more.")
    names = list(ts.index.names)
    if ts.index.nlevels < 2 or 'timestamp' not in names:
        raise ValueError(f"change: ts must be indexed by (timestamp, id); its index levels are {names}.")
    others = [level for level, name in enumerate(names) if name != 'timestamp']
    ordered = ts.sort_index(level='timestamp', sort_remaining=False)
    return ordered.groupby(level=others, sort=False).diff(periods).dropna()

input_fixtures = dict(
    ts=pd.Series(
        [315.71, 314.44, 317.45, 315.16, 317.51, 314.69, 317.27, 315.15],
        index=pd.MultiIndex.from_product(
            [pd.to_datetime(['1958-03-01', '1958-04-01', '1958-05-01', '1958-06-01'], utc=True),
             ['average', 'deseasonalized']],
            names=['timestamp', 'id'],
        ),
    ),
    periods=2,
)
