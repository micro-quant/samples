import pandas as pd
import examples.apis.global_temp.client as global_temp
from typing import List

def handle(sources: List[str] = None) -> pd.Series:
    '''Returns the global mean surface temperature's anomaly each month, in °C.

    Editions: multi-user and single-user. In single-user the browser reads the dataset from
    GitHub, which answers any site.

    Args:
        sources: GISTEMP, NASA's GISTEMP v4 from 1880, against its 1951-1980 mean, or GCAG,
            NOAA's global component of Climate at a Glance from 1850, against the 20th century's
            mean, or both; GISTEMP when left empty.

    Returns:
        A timeseries indexed by (timestamp, id): each month's first day at 00:00 UTC, and the
        source as the id. Data from the global-temp dataset of Datahub's core datasets on GitHub,
        which copies NASA's and NOAA's monthly releases (public domain; the dataset ODC-PDDL);
        answers are kept for an hour.
    '''
    return global_temp.monthly_ts(sources)


brick_kind = 'link'
input_fixtures = dict(sources=['GISTEMP'])
