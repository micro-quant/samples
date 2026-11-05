import math

import numpy as np
import pandas as pd

from examples.apis.series import stacked

# What the development bricks share: a panel of World Bank indicators by country and year, such
# as apis.worldbank.panel gives, the curve of an outcome against the logarithm of income in one
# year's cross-section of countries (Preston, 1975), and a country found by its code or name.

INCOME = 'NY.GDP.PCAP.PP.KD'  # GDP per capita, PPP, constant 2021 international $
LIFE = 'SP.DYN.LE00.IN'  # life expectancy at birth, years
POPULATION = 'SP.POP.TOTL'
MIN_COUNTRIES = 20  # the fewest countries a year's curve is fitted on
EPOCH = pd.Timestamp('2000-01-01', tz='UTC')  # the pairing timestamps of a Regression Chart's X and Y


def table(panel: pd.DataFrame, columns, name: str) -> pd.DataFrame:
    '''panel with its year as an int and the columns asked for as floats.'''
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        raise ValueError(f'{name}: panel is empty; give indicators by country and year, such as apis.worldbank.panel gives.')
    missing = [c for c in ['country', 'year', *columns] if c not in panel.columns]
    if missing:
        raise ValueError(f"{name}: panel has no column {', '.join(missing)}; its columns are {list(panel.columns)}.")
    df = panel.copy()
    df['year'] = pd.to_numeric(df['year'], errors='coerce')
    df = df.dropna(subset=['year'])
    df['year'] = df['year'].astype(int)
    for column in columns:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    for column in ('name', 'region'):
        if column not in df.columns:
            df[column] = df['country']
    return df


def in_year(df: pd.DataFrame, year, columns, name: str) -> pd.DataFrame:
    '''The countries with a positive value of every column in year.'''
    rows = df[df['year'] == int(year)].dropna(subset=list(columns))
    rows = rows[(rows[list(columns)] > 0).all(axis=1)]
    if len(rows) < MIN_COUNTRIES:
        years = sorted(df['year'].unique())
        raise ValueError(f'{name}: {len(rows)} countries have {", ".join(columns)} in {year}; pick a year from '
                         f'{years[0]} to {years[-1]} that more have.')
    return rows


def curve(income, outcome):
    '''The least squares line of outcome on log10(income): (intercept, slope, r squared).'''
    x, y = np.log10(np.asarray(income, dtype=float)), np.asarray(outcome, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (intercept + slope * x)
    total = ((y - y.mean()) ** 2).sum()
    return float(intercept), float(slope), float(1 - (residuals ** 2).sum() / total) if total else math.nan


def curves(df: pd.DataFrame, income: str, outcome: str) -> dict:
    '''Each year's curve, for the years with at least MIN_COUNTRIES countries.'''
    found = {}
    for year, rows in df.dropna(subset=[income, outcome]).groupby('year'):
        rows = rows[(rows[income] > 0)]
        if len(rows) >= MIN_COUNTRIES:
            found[int(year)] = curve(rows[income], rows[outcome])
    return found


def at(fit, income):
    '''A curve's outcome at an income.'''
    intercept, slope, _ = fit
    return intercept + slope * np.log10(np.asarray(income, dtype=float))


def find(df: pd.DataFrame, country: str, name: str) -> str:
    '''The code of a country given by its code or name, in any case.'''
    wanted = (country or '').strip().lower()
    if not wanted:
        raise ValueError(f'{name}: give a country, by its name, such as India, or its code, such as IND.')
    for column in ('country', 'name'):
        hits = df.loc[df[column].astype(str).str.lower() == wanted, 'country']
        if len(hits):
            return str(hits.iloc[0])
    raise LookupError(f'{name}: the panel has no country {country}.')


def name_of(df: pd.DataFrame, code: str) -> str:
    return str(df.loc[df['country'] == code, 'name'].iloc[0])


def pairs(values, ids) -> pd.Series:
    '''A Regression Chart's series: values indexed by (timestamp, id), the timestamps a day apart
    from EPOCH, which only pair X with Y.'''
    stamps = EPOCH + pd.to_timedelta(np.arange(len(values)), unit='D')
    index = pd.MultiIndex.from_arrays([stamps, list(ids)], names=['timestamp', 'id'])
    return pd.Series(np.round(np.asarray(values, dtype=float), 4), index=index)


def yearly(table: pd.DataFrame) -> pd.Series:
    '''A table indexed by year with a column per id as a (timestamp, id) series, each year on its
    January 1.'''
    table = table.copy()
    table.index = [pd.Timestamp(int(year), 1, 1, tz='UTC') for year in table.index]
    return stacked(table)


def summary(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=['measure', 'value'])


def sample(seed: int = 3, countries: int = 60, first: int = 1990, last: int = 2023) -> pd.DataFrame:
    '''A made-up panel of countries' income, life expectancy and population, for the bricks'
    fixtures: incomes that grow, the poorer a little faster, and a curve that rises over time.'''
    rng = np.random.default_rng(seed)
    regions = ['Sub-Saharan Africa', 'South Asia', 'Europe & Central Asia', 'Latin America & Caribbean']
    rows = []
    for i in range(countries):
        start = 10 ** rng.uniform(2.8, 4.8)
        growth = 0.03 - 0.004 * (math.log10(start) - 3) + rng.normal(0, 0.01)
        gap = rng.normal(0, 3)
        population = 10 ** rng.uniform(5.5, 8.5)
        for year in range(first, last + 1):
            income = start * (1 + growth) ** (year - first)
            life = 30 + 9 * math.log10(income) + 0.12 * (year - first) + gap
            rows.append((f'C{i:02d}', f'Country {i:02d}', regions[i % 4], 'Made up', year, round(income, 1), round(life, 2),
                         round(population * 1.015 ** (year - first))))
    return pd.DataFrame(rows, columns=['country', 'name', 'region', 'income_level', 'year', INCOME, LIFE, POPULATION])
