from typing import TypedDict

import numpy as np
import pandas as pd

import examples.development.panel as panel_


class Preston(TypedDict):
    income: pd.Series
    outcome: pd.Series
    fitted: pd.Series
    summary: pd.DataFrame


def handle(panel: pd.DataFrame, year: int = 2023, income: str = panel_.INCOME, outcome: str = panel_.LIFE) -> Preston:
    '''
    The Preston curve in one year: each country's life expectancy against its income, and the
    line of life expectancy on the logarithm of income (Preston, 1975), which says how many
    years each doubling of income goes with. For a Regression Chart: X income, Y outcome and
    Estimated Y fitted.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year, and income's and outcome's.
        year: the year of the countries' cross-section; 2023 when left empty.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.
        outcome: the column of the outcome; life expectancy at birth (SP.DYN.LE00.IN) when left
            empty.

    Returns:
        income: each country's income, as its log10, indexed by (timestamp, id): the timestamps
            a day apart from 2000-01-01, which only pair it with outcome, and the id "GDP per
            capita, log10 of $".
        outcome: each country's outcome, with the id "Life expectancy (years)".
        fitted: the line's outcome at each country's income, with the id "Fitted".
        summary: a table of measures and their values: the countries, the years each doubling
            of income goes with, R², and the curve's outcome at $2,000, $10,000 and $50,000.
    '''
    name = 'development.preston'
    df = panel_.in_year(panel_.table(panel, [income, outcome], name), year, [income, outcome], name)
    df = df.sort_values(income, kind='stable')
    fit = panel_.curve(df[income], df[outcome])
    n = len(df)
    rows = [
        (f'Countries in {int(year)}', float(n)),
        ('Years each doubling of income goes with', round(fit[1] * np.log10(2), 2)),
        ('R²', round(fit[2], 3)),
        *[(f'At ${level:,} a person, by the curve', round(float(panel_.at(fit, level)), 1)) for level in (2_000, 10_000, 50_000)],
    ]
    return Preston(income=panel_.pairs(np.log10(df[income]), ['GDP per capita, log10 of $'] * n),
                   outcome=panel_.pairs(df[outcome], ['Life expectancy (years)'] * n),
                   fitted=panel_.pairs(panel_.at(fit, df[income]), ['Fitted'] * n),
                   summary=panel_.summary(rows))


input_fixtures = dict(panel=panel_.sample(), year=2020)
