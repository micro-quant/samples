import pandas as pd

def handle(s: pd.Series) -> pd.Series:
    '''
    Removes every timestamp at which any value is missing, so that all the ids and fields
    that remain share the same timestamps. Nothing is filled in.

    :param s: A timeseries indexed by (timestamp, id, ...), or a Series with a single index.
        Without a "timestamp" level, the first index level plays its part.
    :return: The rows of `s` at the timestamps where no value is NA. `s` is not changed.
    '''
    timestamps = s.index.get_level_values("timestamp" if "timestamp" in s.index.names else 0)
    with_na = timestamps[s.isna().to_numpy()]
    return s[~timestamps.isin(with_na)]

input_fixtures = dict(
    s=pd.Series(
        [185.6, 418.6, None, 423.4, 186.0, 427.9],
        index=pd.MultiIndex.from_product(
            [pd.to_datetime(['2025-01-02', '2025-01-03', '2025-01-06'], utc=True), ['AAPL.close', 'MSFT.close']],
            names=['timestamp', 'id'],
        ),
    ),
)
