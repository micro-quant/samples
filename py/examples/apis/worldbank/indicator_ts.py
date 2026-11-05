import pandas as pd
import examples.apis.worldbank.client as worldbank
from typing import List

def handle(indicator: str, countries: List[str], start_year: int, end_year: int) -> pd.Series:
    '''Returns a timeseries of a World Bank indicator for countries and regions.

    Editions: multi-user and single-user. In single-user the browser reads the World Bank's API,
    which answers any site.

    Args:
        indicator: the indicator's code, such as NY.GDP.MKTP.CD (GDP in current US dollars) or
            SP.POP.TOTL (population); the indicators brick finds them.
        countries: ISO codes, with 2 or 3 letters, such as US or USA, or the World Bank's codes
            of regions and groups, such as EUU (the European Union) or WLD (the world).
        start_year, end_year: the first and last year, both included.

    Returns:
        The indicator's values indexed by (timestamp, id), with each code as given as the id and
        each period's first day as the timestamp: January 1 for a yearly indicator. A country
        gets NaN in the years it has no value. Data from the World Bank's Indicators API, which
        needs no key; answers are kept for an hour. Raises an error for an unknown indicator or
        code, or when there are no values.
    '''
    return worldbank.indicator_ts(indicator, countries, start_year, end_year)


brick_kind = 'link'
input_fixtures = dict(indicator='NY.GDP.MKTP.CD', countries=['US', 'CN', 'EUU'], start_year=2000, end_year=2023)
