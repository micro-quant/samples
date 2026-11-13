from typing import List, TypedDict

import numpy as np
import pandas as pd

import examples.development.panel as panel_


class CurveShift(TypedDict):
    levels: pd.Series
    summary: pd.DataFrame


def handle(panel: pd.DataFrame, incomes: List[float] = None, income: str = panel_.INCOME,
           outcome: str = panel_.LIFE) -> CurveShift:
    '''
    How the Preston curve rose: each year's curve (development.preston) at a few fixed incomes,
    and the countries' mean gain from the first year to the last split, as Preston (1975) did,
    into the part that moving along the first year's curve as incomes grew explains, and the
    part the curve's own rise does, from health that costs less at any income.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year, and income's and outcome's.
        incomes: the incomes to read each year's curve at; $2,000, $10,000 and $50,000 a person
            when left empty.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.
        outcome: the column of the outcome; life expectancy at birth (SP.DYN.LE00.IN) when left
            empty.

    Returns:
        levels: a timeseries indexed by (timestamp, id), each year on its January 1, with an id
            per income, such as "At $10,000", and "Countries' mean", the outcome's mean of the
            countries the year's curve is fitted on.
        summary: a table of measures and their values, for the countries with both years: the
            mean outcome in the first and last years, the gain, and the share of it from incomes
            and from the curve's rise.
    '''
    name = 'development.curve_shift'
    levels_at = [float(v) for v in incomes or [2_000, 10_000, 50_000]]
    if any(v <= 0 for v in levels_at):
        raise ValueError(f'{name}: incomes should all be more than 0.')
    df = panel_.table(panel, [income, outcome], name)
    fits = panel_.curves(df, income, outcome)
    if len(fits) < 2:
        raise ValueError(f'{name}: fewer than 2 years have {panel_.MIN_COUNTRIES} countries with both {income} and {outcome}.')
    both = df.dropna(subset=[income, outcome])
    both = both[both[income] > 0]
    means = both.groupby('year')[outcome].mean()
    table = pd.DataFrame({f'At ${v:,.0f}': [float(panel_.at(fits[y], v)) for y in fits] for v in levels_at}, index=list(fits))
    table["Countries' mean"] = means.reindex(list(fits)).to_numpy()
    y0, y1 = min(fits), max(fits)
    first = both[both['year'] == y0].set_index('country')
    last = both[both['year'] == y1].set_index('country')
    common = first.index.intersection(last.index)
    x0, x1 = first.loc[common, income], last.loc[common, income]
    gain = float((last.loc[common, outcome] - first.loc[common, outcome]).mean())
    along = float((panel_.at(fits[y0], x1) - panel_.at(fits[y0], x0)).mean())
    rise = float((panel_.at(fits[y1], x1) - panel_.at(fits[y0], x1)).mean())
    rows = [
        (f'Countries in both {y0} and {y1}', float(len(common))),
        (f'Mean in {y0}', round(float(first.loc[common, outcome].mean()), 1)),
        (f'Mean in {y1}', round(float(last.loc[common, outcome].mean()), 1)),
        ('Mean gain', round(gain, 2)),
        ("% of it from incomes' growth", round(100 * along / gain, 1) if gain else np.nan),
        ("% of it from the curve's rise", round(100 * rise / gain, 1) if gain else np.nan),
    ]
    return CurveShift(levels=panel_.yearly(table.round(2)), summary=panel_.summary(rows))


input_fixtures = dict(panel=panel_.sample())
