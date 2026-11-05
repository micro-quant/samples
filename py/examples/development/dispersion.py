import numpy as np
import pandas as pd

import examples.development.panel as panel_


def handle(panel: pd.DataFrame, income: str = panel_.INCOME, population: str = panel_.POPULATION) -> pd.Series:
    '''
    How far apart countries' incomes are, year by year, sigma-convergence: the standard
    deviation of the logarithm of income per person across countries, each country counting
    once, and weighted by population, so that China and India count for their people. The two
    can move apart: countries diverging while the world's people converge.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year, and income's and population's.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.
        population: the column of population; SP.POP.TOTL when left empty.

    Returns:
        A timeseries indexed by (timestamp, id), each year on its January 1, with the ids
        "Countries" and "People, by population", the standard deviation of the natural log of
        income, for the years with at least 20 countries with both.
    '''
    name = 'development.dispersion'
    df = panel_.table(panel, [income, population], name).dropna(subset=[income, population])
    df = df[(df[income] > 0) & (df[population] > 0)]
    rows = {}
    for year, group in df.groupby('year'):
        if len(group) < panel_.MIN_COUNTRIES:
            continue
        logs, weights = np.log(group[income].to_numpy()), group[population].to_numpy(float)
        mean = np.average(logs, weights=weights)
        rows[int(year)] = (float(logs.std(ddof=1)), float(np.sqrt(np.average((logs - mean) ** 2, weights=weights))))
    if not rows:
        raise ValueError(f'{name}: no year has {panel_.MIN_COUNTRIES} countries with both {income} and {population}.')
    table = pd.DataFrame.from_dict(rows, orient='index', columns=['Countries', 'People, by population']).sort_index()
    return panel_.yearly(table.round(4))


input_fixtures = dict(panel=panel_.sample())
