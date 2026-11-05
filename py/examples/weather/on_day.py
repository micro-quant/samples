import datetime

import pandas as pd

import examples.weather.normals as normals


def handle(daily: pd.Series, day: datetime.date = None, variable: str = 'temperature_2m_max') -> float:
    '''
    One value of a daily weather timeseries on one day, such as the day's highest temperature
    from weather.daily, for a gauge or a number.

    Args:
        daily: a timeseries indexed by (timestamp, id) with one value a day per variable, such as
            weather.daily or apis.openmeteo.daily_ts.
        day: the day; the last day of daily when left empty.
        variable: the id to read, such as temperature_2m_max (°C), temperature_2m_min (°C) or
            precipitation_sum (mm); temperature_2m_max when left empty.

    Returns:
        The value, or NaN when daily has none for that day.
    '''
    ids = list(dict.fromkeys(daily.index.get_level_values('id')))
    if variable not in ids:
        raise KeyError(f'weather.on_day: daily has no variable {variable!r}; it has {ids}.')
    values = daily.xs(variable, level='id').dropna()
    if values.empty:
        return float('nan')
    stamps = pd.to_datetime(values.index, utc=True)
    wanted = stamps.max().date() if day is None else normals.as_date(day)
    found = values[stamps.date == wanted]
    return float(found.iloc[0]) if len(found) else float('nan')


input_fixtures = dict(
    daily=pd.Series([24.1, 13.2, 26.3, 15.0],
                    index=pd.MultiIndex.from_product([pd.to_datetime(['2025-06-29', '2025-06-30'], utc=True),
                                                      ['temperature_2m_max', 'temperature_2m_min']], names=['timestamp', 'id'])),
    day=datetime.date(2025, 6, 30),
)
