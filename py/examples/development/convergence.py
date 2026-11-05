import math
from typing import TypedDict

import numpy as np
import pandas as pd
from scipy import stats

import examples.development.panel as panel_


class Convergence(TypedDict):
    initial: pd.Series
    growth: pd.Series
    fitted: pd.Series
    summary: pd.DataFrame


def handle(panel: pd.DataFrame, start_year: int = 1990, end_year: int = 2023, income: str = panel_.INCOME) -> Convergence:
    '''
    Whether poorer countries grew faster and caught up, beta-convergence (Barro and
    Sala-i-Martin, 1992): each country's yearly growth of income per person from one year to
    another against its income at the start, and the line of one on the other's logarithm. A
    slope below 0 means the poorer grew faster; it gives the speed of convergence and the years
    it takes to close half the gap. For a Regression Chart: X initial, Y growth and Estimated Y
    fitted.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year and income's.
        start_year, end_year: the years growth is measured from and to; 1990 and 2023 when left
            empty.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.

    Returns:
        initial: each country's income in start_year, as its log10, indexed by (timestamp, id):
            the timestamps a day apart from 2000-01-01, which only pair it with growth, and the id
            "GDP per capita at the start, log10 of $".
        growth: each country's growth, in % a year, with the id "Growth a year (%)".
        fitted: the line's growth at each country's start, with the id "Fitted".
        summary: a table of measures and their values: the countries, the slope (in points of
            growth a year for a tenfold income), its p-value, R², the speed of convergence a year
            and the years to halve the gap, which are NaN when the countries diverged.
    '''
    name = 'development.convergence'
    if int(end_year) - int(start_year) < 5:
        raise ValueError(f'{name}: end_year {end_year} should be at least 5 years after start_year {start_year}.')
    df = panel_.table(panel, [income], name)
    first = panel_.in_year(df, start_year, [income], name).set_index('country')[income]
    last = panel_.in_year(df, end_year, [income], name).set_index('country')[income]
    common = first.index.intersection(last.index)
    years = int(end_year) - int(start_year)
    x0 = first.loc[common].sort_values(kind='stable')
    rate = np.log(last.loc[x0.index] / x0) / years  # yearly growth, as a log rate
    fit = stats.linregress(np.log(x0), rate)
    slope_ln = float(fit.slope)
    speed = -math.log(1 + slope_ln * years) / years if 1 + slope_ln * years > 0 and slope_ln < 0 else math.nan
    growth = 100 * (np.exp(rate) - 1)
    fitted = 100 * (np.exp(fit.intercept + slope_ln * np.log(x0)) - 1)
    n = len(x0)
    rows = [
        (f'Countries in both {int(start_year)} and {int(end_year)}', float(n)),
        ('Slope: points of growth a year for 10× the income', round(100 * slope_ln * math.log(10), 3)),
        ("Slope's p-value", round(float(fit.pvalue), 4)),
        ('R²', round(float(fit.rvalue) ** 2, 3)),
        ('Speed of convergence, % a year', round(100 * speed, 2) if not math.isnan(speed) else math.nan),
        ('Years to halve the gap', round(math.log(2) / speed, 0) if not math.isnan(speed) and speed > 0 else math.nan),
    ]
    return Convergence(initial=panel_.pairs(np.log10(x0), ['GDP per capita at the start, log10 of $'] * n),
                       growth=panel_.pairs(growth, ['Growth a year (%)'] * n),
                       fitted=panel_.pairs(fitted, ['Fitted'] * n),
                       summary=panel_.summary(rows))


input_fixtures = dict(panel=panel_.sample(), start_year=1990, end_year=2020)
