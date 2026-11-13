import datetime

import pandas as pd

import examples.apis.openmeteo.client as openmeteo
import examples.weather.normals as normals


def handle(place: str, day: datetime.date = None, selected: datetime.datetime = None, days: int = 30,
           ahead: int = 7) -> pd.Series:
    '''
    The hourly temperature and precipitation at a place on one day: the day a viewer clicked on a
    chart of weather.daily, or `day`.

    It asks Open-Meteo for every hour of weather.daily's days at once, the same `day`, `days`
    and `ahead`, and keeps the answer for an hour, so clicking from day to day asks nothing more.

    Editions: multi-user and single-user. In single-user the browser asks Open-Meteo, which
    answers any site.

    Args:
        place: a name, such as Berlin, or a name and a country or region; or coordinates, such
            as 52.52,13.41.
        day: the day weather.daily looks around; today when left empty.
        selected: the day to show, such as a daily chart's Selected Timestamp; `day` when left
            empty, as when nothing is selected. A day outside the range is asked for on its own.
        days, ahead: weather.daily's, 30 and 7 when left empty.

    Returns:
        A timeseries indexed by (timestamp, id): each hour of the day in UTC, with the ids
        temperature_2m (°C) and precipitation (mm). Data from Open-Meteo (CC BY 4.0).
    '''
    first, last = normals.window(day, days, ahead)
    shown = normals.as_date(selected) if selected is not None else normals.as_date(day)
    if not first <= shown <= last:
        first = last = shown
    hours = openmeteo.weather_ts(place, ['temperature_2m', 'precipitation'], first, last, hourly=True)
    stamps = pd.to_datetime(hours.index.get_level_values('timestamp'), utc=True)
    return hours[(stamps >= pd.Timestamp(shown, tz='UTC')) & (stamps < pd.Timestamp(shown, tz='UTC') + pd.Timedelta(days=1))]


brick_kind = 'link'
input_fixtures = dict(place='Berlin', day=datetime.date(2025, 6, 30), selected=datetime.datetime(2025, 6, 20, tzinfo=datetime.timezone.utc))
