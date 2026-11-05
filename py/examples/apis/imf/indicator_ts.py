import pandas as pd
import examples.apis.imf.client as imf
from typing import List

def handle(indicator: str, countries: List[str], start_year: int = 0, end_year: int = 0) -> pd.Series:
    '''Returns a timeseries of an IMF indicator, such as the World Economic Outlook's.

    Editions: multi-user. The single-user app leaves the IMF bricks out until its host is checked
    for the cross-origin reads a browser needs.

    Args:
        indicator: the indicator's code, such as NGDP_RPCH (real GDP growth, in percent),
            PCPIPCH (inflation) or LUR (unemployment); the indicators brick finds them.
        countries: 3-letter ISO codes, such as USA or DEU, or the IMF's groups, such as EURO.
        start_year, end_year: the first and last year, both included; 0 for every year the IMF
            has, the projections of the coming years among them.

    Returns:
        The values indexed by (timestamp, id), with the code as the id and January 1 of each
        year as the timestamp. A country gets NaN in the years it has no value. Data from the
        IMF's DataMapper API, which needs no key; answers are kept for an hour.
    '''
    return imf.indicator_ts(indicator, countries, start_year, end_year)


brick_kind = 'link'
input_fixtures = dict(indicator='NGDP_RPCH', countries=['USA', 'DEU', 'CHN'], start_year=2015, end_year=2025)
