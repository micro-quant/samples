import datetime

import pandas as pd
import examples.apis.usgs.client as usgs

def handle(start: datetime.date, end: datetime.date, min_magnitude: float = 5.0) -> pd.DataFrame:
    '''Lists the earthquakes in the USGS's catalog between two dates, anywhere in the world.

    Editions: multi-user and single-user. In single-user the browser reads the USGS's catalog,
    which answers any site.

    Args:
        start, end: the first and last day, both included, in UTC.
        min_magnitude: the smallest magnitude to list; 5 when left empty. The catalog refuses a
            query of more than 20,000 earthquakes, about a year of the world's magnitude 4.5 or more.

    Returns:
        One row per earthquake, oldest first, with a 0-based index and the columns id (the USGS's
        event id), time (UTC), latitude, longitude, depth_km, magnitude, magnitude_type (such as
        mww or mb), place (such as "45 km E of Hachinohe, Japan") and region (what follows the
        place's last comma, such as Japan, or the whole place). Data from the USGS's
        Comprehensive Catalog (ComCat), in the public domain, through its FDSN event service,
        which needs no key; answers are kept for an hour. Raises an error when no earthquake
        matches.
    '''
    return usgs.earthquakes(start, end, min_magnitude)


brick_kind = 'link'
input_fixtures = dict(start=datetime.date(2025, 7, 1), end=datetime.date(2025, 7, 31), min_magnitude=6.0)
