import pandas as pd
import examples.apis.worldbank.client as worldbank
from typing import List

def handle(indicators: List[str], start_year: int, end_year: int, include_aggregates: bool = False) -> pd.DataFrame:
    '''Returns World Bank indicators for every country and year, one row per country and year.

    Editions: multi-user and single-user. In single-user the browser reads the World Bank's API,
    which answers any site.

    Args:
        indicators: the indicators' codes, such as NY.GDP.PCAP.PP.KD (GDP per capita, PPP, in
            constant 2021 international $) and SP.DYN.LE00.IN (life expectancy at birth); the
            indicators brick finds them.
        start_year, end_year: the first and last year, both included.
        include_aggregates: whether to keep the regions and groups too, such as WLD (the world).

    Returns:
        A DataFrame with a 0-based index and the columns country (the 3-letter code), name,
        region, income_level and year, then a column per indicator, named by its code, NaN where
        a country has no value that year. Only the rows with at least one value, by country and
        year. Data from the World Bank's World Development Indicators (CC BY 4.0), through its
        Indicators API, which needs no key: the values in one request, in JSON-stat, and the
        countries in another; answers are kept for an hour.
    '''
    return worldbank.panel(indicators, start_year, end_year, include_aggregates)


brick_kind = 'link'
input_fixtures = dict(indicators=['NY.GDP.PCAP.PP.KD', 'SP.DYN.LE00.IN'], start_year=2020, end_year=2023)
