import pandas as pd
import examples.apis.openmeteo.client as openmeteo

def handle(name: str, count: int = 10, country: str = '') -> pd.DataFrame:
    '''Finds places by name, with their coordinates, for the weather bricks.

    Editions: multi-user and single-user. In single-user the browser asks Open-Meteo, which
    answers any site.

    Args:
        name: a place's name, or its start, in any language, such as Berlin or Ber.
        count: the most places to return, up to 100.
        country: a 2-letter country code, such as DE, to find places in that country only.

    Returns:
        One row per place, the best match first: its name, region (admin1), country,
        country code, latitude, longitude, elevation in metres, time zone and population. Data
        from Open-Meteo's geocoding, from GeoNames; answers are kept for an hour.
    '''
    return openmeteo.places(name, count, country)


brick_kind = 'link'
input_fixtures = dict(name='Springfield', count=5, country='US')
