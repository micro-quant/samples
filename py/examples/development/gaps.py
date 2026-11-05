import pandas as pd

import examples.development.panel as panel_


def handle(panel: pd.DataFrame, year: int = 2023, income: str = panel_.INCOME, outcome: str = panel_.LIFE) -> pd.DataFrame:
    '''
    Each country's life expectancy against what its income predicts on the year's Preston curve
    (development.preston): the countries that live longest for their income first, for a table
    whose selected row picks the country development.country follows.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year, and income's and outcome's, and name and region if it has
            them.
        year: the year of the countries' cross-section; 2023 when left empty.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.
        outcome: the column of the outcome; life expectancy at birth (SP.DYN.LE00.IN) when left
            empty.

    Returns:
        A DataFrame with one row per country and a 0-based index, the largest gap first, with
        the columns name, region, country (its code), income (rounded), outcome and expected (by
        the curve, to one decimal) and gap (outcome less expected).
    '''
    name = 'development.gaps'
    df = panel_.in_year(panel_.table(panel, [income, outcome], name), year, [income, outcome], name)
    fit = panel_.curve(df[income], df[outcome])
    expected = panel_.at(fit, df[income])
    table = pd.DataFrame({'name': df['name'].astype(str), 'region': df['region'].astype(str), 'country': df['country'].astype(str),
                          'income': df[income].round(0), 'outcome': df[outcome].round(1), 'expected': expected.round(1),
                          'gap': (df[outcome] - expected).round(1)})
    return table.sort_values('gap', ascending=False, kind='stable').reset_index(drop=True)


input_fixtures = dict(panel=panel_.sample(), year=2020)
