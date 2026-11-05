import datetime
import io
import logging
import re

import pandas as pd

from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# The USGS's earthquake catalog (ComCat), through its FDSN event web service: no account or key,
# and any site may read it. Its data is in the public domain. The text format is the smallest of
# its answers, a line of | separated fields per earthquake. When no earthquake matches, it answers
# 204 with no body, or 200 with the header line alone, and it refuses a query that matches
# more than 20,000.
QUERY_URL = 'https://earthquake.usgs.gov/fdsnws/event/1/query'
COLUMNS = ['id', 'time', 'latitude', 'longitude', 'depth_km', 'magnitude', 'magnitude_type', 'place', 'region']

NAMED = re.compile(r'^\d{4}\s+|\s+Earthquake$')  # a named earthquake's year and suffix

_web = web.Client("The USGS's earthquake catalog", ttl=3600)


def region(place) -> str:
    '''The region of a USGS place, such as Japan for "45 km E of Hachinohe, Japan": what follows
    its last comma, or the whole place, such as "South Sandwich Islands region". A named
    earthquake's place, such as "2025 Kamchatka Peninsula, Russia Earthquake", loses its year and
    "Earthquake" first.'''
    place = NAMED.sub('', (place or '').strip()).strip()
    return place.rsplit(', ', 1)[-1].strip() if place else 'Unknown'


def earthquakes(start, end, min_magnitude=5.0) -> pd.DataFrame:
    start, end = _date(start, 'start'), _date(end, 'end')
    if start > end:
        raise ValueError(f'start {start} is after end {end}.')
    if min_magnitude is None or not -1 <= float(min_magnitude) <= 10:
        raise ValueError(f'min_magnitude {min_magnitude} should be a magnitude from -1 to 10, such as 5.')
    what = f'earthquakes of magnitude {float(min_magnitude):g} or more from {start} to {end}'
    params = {'format': 'text', 'starttime': start.isoformat(), 'endtime': (end + datetime.timedelta(days=1)).isoformat(),
              'minmagnitude': f'{float(min_magnitude):g}', 'eventtype': 'earthquake', 'orderby': 'time-asc'}
    body = _web.request('GET', QUERY_URL, what, params=params, headers={'Accept': 'text/plain'}, parse=_body,
                        accept=(200, 204))
    none = LookupError(f"The USGS's catalog has no {what}.")
    if not body.strip():
        raise none
    try:
        df = pd.read_csv(io.StringIO(body), sep='|', dtype=str, keep_default_na=False)
        df.columns = [c.lstrip('#').strip() for c in df.columns]
        table = pd.DataFrame({
            'id': df['EventID'],
            'time': pd.to_datetime(df['Time'], utc=True, format='ISO8601'),
            'latitude': pd.to_numeric(df['Latitude']),
            'longitude': pd.to_numeric(df['Longitude']),
            'depth_km': pd.to_numeric(df['Depth/km']),
            'magnitude': pd.to_numeric(df['Magnitude']),
            'magnitude_type': df['MagType'].str.strip(),
            'place': df['EventLocationName'].str.strip(),
        })
    except (ValueError, KeyError) as err:
        raise ValueError(f"The USGS's catalog answered with a table that isn't the one it was: {err}") from err
    table['region'] = table['place'].map(region)
    table = table.dropna(subset=['time', 'magnitude', 'latitude', 'longitude']).sort_values('time', kind='stable')
    if table.empty:
        raise none
    return encodable(table.reset_index(drop=True)[COLUMNS])


def _date(value, name) -> datetime.date:
    if value is None or value == '':
        raise ValueError(f'Give {name}, a date such as 2025-01-01.')
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert('UTC')
    return stamp.date()


def _body(response):
    return '' if response.status_code == 204 else response.content.decode('utf-8')
