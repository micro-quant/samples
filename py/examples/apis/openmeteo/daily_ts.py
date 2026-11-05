import pandas as pd
import examples.apis.openmeteo.client as openmeteo
from datetime import date
from typing import List

def handle(place: str, start_date: date, end_date: date, variables: List[str] = None) -> pd.Series:
    '''Returns a timeseries of the daily weather at a place, from 1940 to 16 days ahead.

    Editions: multi-user and single-user. In single-user the browser asks Open-Meteo, which
    answers any site.

    Args:
        place: a name, such as Berlin, or a name and a country or region, such as Paris, France;
            or coordinates, such as 52.52,13.41. A name is the first place Open-Meteo finds for
            it; the places brick lists them.
        start_date, end_date: the first and last day, both included. Days up to a week ago come
            from the ERA5 reanalysis, and later days from the forecast.
        variables: Open-Meteo's daily variables, such as temperature_2m_max (°C),
            temperature_2m_min (°C), precipitation_sum (mm), wind_speed_10m_max (km/h) or
            sunshine_duration (s); see open-meteo.com/en/docs. Default: the highest and lowest
            temperature and the precipitation.

    Returns:
        The values indexed by (timestamp, id), with the variable as the id and each day's date,
        as the place lives it, at 00:00 UTC as the timestamp. Data from Open-Meteo (CC BY 4.0),
        which needs no key for non-commercial use; answers are kept for an hour.
    '''
    variables = openmeteo.variable_names(variables, ['temperature_2m_max', 'temperature_2m_min', 'precipitation_sum'])
    return openmeteo.weather_ts(place, variables, start_date, end_date, hourly=False)


brick_kind = 'link'
input_fixtures = dict(place='Berlin', start_date=date(2024, 1, 1), end_date=date(2024, 3, 31))
