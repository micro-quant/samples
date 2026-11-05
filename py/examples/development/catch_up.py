import math
from typing import TypedDict

import pandas as pd

import examples.development.panel as panel_


class CatchUp(TypedDict):
    path: pd.Series
    summary: pd.DataFrame


def handle(panel: pd.DataFrame, country: str, reference: str = 'USA', income: str = panel_.INCOME) -> CatchUp:
    '''
    One country's income per person as a share of a reference country's, year by year, and how
    long it would take to catch up at the two countries' growth of the period.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year and income's, and name if it has one.
        country: the country, by its name, such as India, or its code, such as IND; such as the
            row a viewer selected in development.growth's table, through utils.selection.row_value.
        reference: the country it's measured against, by name or code; the United States (USA)
            when left empty.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.

    Returns:
        path: a timeseries indexed by (timestamp, id), each year on its January 1 that both
            countries have, with the id "<name>, % of <reference's name>".
        summary: a table of measures and their values: the share in the first and last years,
            each country's growth a year, and the years to reach the reference at those rates,
            NaN when it isn't catching up.
    '''
    name = 'development.catch_up'
    df = panel_.table(panel, [income], name).dropna(subset=[income])
    df = df[df[income] > 0]
    code = panel_.find(df, country, name)
    ref = panel_.find(df, reference or 'USA', name)
    label, ref_label = panel_.name_of(df, code), panel_.name_of(df, ref)
    own = df[df['country'] == code].set_index('year')[income]
    other = df[df['country'] == ref].set_index('year')[income]
    years = own.index.intersection(other.index).sort_values()
    if len(years) < 2:
        raise LookupError(f'{name}: {label} and {ref_label} share fewer than 2 years of {income}.')
    share = (100 * own.loc[years] / other.loc[years]).round(2)
    path = pd.DataFrame({f'{label}, % of {ref_label}': share.to_numpy()}, index=years.to_numpy())
    y0, y1 = int(years[0]), int(years[-1])
    span = y1 - y0
    g_own = (own.loc[y1] / own.loc[y0]) ** (1 / span) - 1
    g_ref = (other.loc[y1] / other.loc[y0]) ** (1 / span) - 1
    ratio = own.loc[y1] / other.loc[y1]
    catch = math.log(1 / ratio) / math.log((1 + g_own) / (1 + g_ref)) if ratio < 1 and g_own > g_ref else math.nan
    rows = [
        (f'% of {ref_label} in {y0}', round(float(share.iloc[0]), 1)),
        (f'% of {ref_label} in {y1}', round(float(share.iloc[-1]), 1)),
        (f'{label}: growth a year, %', round(100 * float(g_own), 2)),
        (f'{ref_label}: growth a year, %', round(100 * float(g_ref), 2)),
        (f'Years to reach {ref_label} at these rates', round(catch, 0) if not math.isnan(catch) else math.nan),
    ]
    return CatchUp(path=panel_.yearly(path), summary=panel_.summary(rows))


input_fixtures = dict(panel=panel_.sample(), country='Country 07', reference='Country 01')
