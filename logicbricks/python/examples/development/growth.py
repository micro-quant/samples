import numpy as np
import pandas as pd

import examples.development.panel as panel_


def handle(panel: pd.DataFrame, start_year: int = 1990, end_year: int = 2023, income: str = panel_.INCOME,
           population: str = panel_.POPULATION) -> pd.DataFrame:
    '''
    Each country's growth of income per person from one year to another, fastest first, for a
    table whose selected row picks the country development.catch_up follows.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year and income's, and population's, name and region if it has
            them.
        start_year, end_year: the years growth is measured from and to; 1990 and 2023 when left
            empty.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.
        population: the column of population, whose end_year's is shown in millions;
            SP.POP.TOTL when left empty, and none when the panel lacks it.

    Returns:
        A DataFrame with one row per country with income in both years and a 0-based index, the
        fastest first, with the columns name, region, country (its code), start and end (its
        income, rounded), growth (% a year, to two decimals), times (end over start, to one
        decimal) and people (millions in end_year, NaN without population).
    '''
    name = 'development.growth'
    df = panel_.table(panel, [income], name)
    first = panel_.in_year(df, start_year, [income], name).set_index('country')
    last = panel_.in_year(df, end_year, [income], name).set_index('country')
    common = first.index.intersection(last.index)
    years = int(end_year) - int(start_year)
    if years <= 0:
        raise ValueError(f'{name}: end_year {end_year} should be after start_year {start_year}.')
    x0, x1 = first.loc[common, income], last.loc[common, income]
    people = (pd.to_numeric(last.loc[common, population], errors='coerce') / 1e6).round(1) if population in last.columns \
        else pd.Series(np.nan, index=common)
    table = pd.DataFrame({'name': last.loc[common, 'name'].astype(str), 'region': last.loc[common, 'region'].astype(str),
                          'country': common.astype(str), 'start': x0.round(0), 'end': x1.round(0),
                          'growth': (100 * ((x1 / x0) ** (1 / years) - 1)).round(2), 'times': (x1 / x0).round(1),
                          'people': people})
    return table.sort_values('growth', ascending=False, kind='stable').reset_index(drop=True)


input_fixtures = dict(panel=panel_.sample(), start_year=1990, end_year=2020)
