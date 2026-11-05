import pandas as pd
import examples.apis.restcountries.client as restcountries
from typing import List

def handle(region: str = '', codes: List[str] = None) -> pd.DataFrame:
    '''Lists countries, with their codes, capital, population, area and currencies.

    Editions: multi-user and single-user. In single-user the browser asks REST Countries, which
    answers any site.

    Args:
        region: Africa, Americas, Antarctic, Asia, Europe or Oceania, to list the countries of
            that region only.
        codes: ISO codes, with 2 or 3 letters, such as FR or DEU, to list those countries only.

    Returns:
        One row per country, indexed by its 3-letter code, with its 2-letter code, common and
        official names, region, subregion, capital, population, area in km², the latitude and
        longitude of its centre, and the codes of its currencies. Data from restcountries.com;
        answers are kept for a day.
    '''
    return restcountries.countries(region, codes)


brick_kind = 'link'
input_fixtures = dict(region='Europe')
