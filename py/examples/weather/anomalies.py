import datetime

import numpy as np
import pandas as pd

import examples.apis.openmeteo.client as openmeteo
import examples.weather.normals as normals

WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def handle(place: str, day: datetime.date = None, days: int = 30) -> pd.DataFrame:
    '''
    How much warmer or colder than normal each of the days up to a day was at a place, as a
    calendar for a heatmap: the daily mean temperature minus its 1991-2020 normal.

    The normal of a day is the mean temperature of that date over 1991 to 2020, the WMO's
    reference period, smoothed over the 15 days around it, from Open-Meteo's ERA5 archive.

    Editions: multi-user and single-user. In single-user the browser asks Open-Meteo, which
    answers any site.

    Args:
        place: a name, such as Berlin, or a name and a country or region; or coordinates, such
            as 52.52,13.41.
        day: the last day; today when left empty.
        days: how many days up to `day`, it included; 30 when left empty.

    Returns:
        A DataFrame indexed by week (its Monday, as text, 2025-06-02), with the columns Mon to
        Sun: each day's anomaly in °C, to a tenth, above 0 when warmer than normal, and missing
        for the days outside the range. Data from Open-Meteo (CC BY 4.0); answers are kept for an
        hour.
    '''
    first, last = normals.window(day, days, 0)
    recent = openmeteo.weather_ts(place, ['temperature_2m_mean'], first, last, hourly=False)
    values = recent.xs('temperature_2m_mean', level='id')
    stamps = pd.to_datetime(values.index, utc=True)
    normal = normals.mean_temperature_normals(place)
    anomaly = values.to_numpy(dtype=float) - normal.reindex(normals.day_of_year(stamps)).to_numpy()
    mondays = (stamps - pd.to_timedelta(stamps.weekday, unit='D')).strftime('%Y-%m-%d')
    table = pd.DataFrame({'week': mondays, 'weekday': [WEEKDAYS[d] for d in stamps.weekday],
                          'anomaly': np.round(anomaly, 1)})
    calendar = table.pivot(index='week', columns='weekday', values='anomaly').reindex(columns=WEEKDAYS)
    calendar.columns.name = None
    return calendar.astype(float)


brick_kind = 'link'
input_fixtures = dict(place='Berlin', day=datetime.date(2025, 6, 30))
