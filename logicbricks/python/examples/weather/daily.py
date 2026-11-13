import datetime

import pandas as pd

import examples.apis.openmeteo.client as openmeteo
import examples.weather.normals as normals


def handle(place: str, day: datetime.date = None, days: int = 30, ahead: int = 7) -> pd.Series:
    '''
    The weather at a place around a day, from Open-Meteo: each day's highest and lowest
    temperature and its precipitation, over the days up to it and the days after it, as
    forecast when they're still to come.

    Editions: multi-user and single-user. In single-user the browser asks Open-Meteo, which
    answers any site.

    Args:
        place: a name, such as Berlin, or a name and a country or region, such as Paris, France;
            or coordinates, such as 52.52,13.41.
        day: the day to look around; today when left empty, so the days after it are the
            forecast. Days up to a week ago come from the ERA5 reanalysis.
        days: how many days up to `day`, it included; 30 when left empty.
        ahead: how many days after `day`; 7 when left empty, cut to the 16 days Open-Meteo
            forecasts.

    Returns:
        A timeseries indexed by (timestamp, id): each day at 00:00 UTC, as the place lives it,
        with the ids temperature_2m_max and temperature_2m_min (°C) and precipitation_sum (mm).
        Data from Open-Meteo (CC BY 4.0); answers are kept for an hour.
    '''
    first, last = normals.window(day, days, ahead)
    return openmeteo.weather_ts(place, ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum'], first, last,
                                hourly=False)


brick_kind = 'link'
input_fixtures = dict(place='Berlin', day=datetime.date(2025, 6, 30))
