from typing import TypedDict

import pandas as pd

import examples.development.panel as panel_


class Country(TypedDict):
    path: pd.Series
    summary: pd.DataFrame


def handle(panel: pd.DataFrame, country: str, income: str = panel_.INCOME, outcome: str = panel_.LIFE) -> Country:
    '''
    One country's life expectancy year by year against what its income predicts on each year's
    Preston curve, and its gain split three ways, as Preston (1975) split the world's: moving
    along the first year's curve as its income grew, the curve's own rise, and its own gap's
    change.

    Args:
        panel: indicators by country and year, such as apis.worldbank.panel gives, with the
            columns country, year, and income's and outcome's, and name if it has one.
        country: the country, by its name, such as India, or its code, such as IND; such as the
            row a viewer selected in development.gaps' table, through utils.selection.row_value.
        income: the column of income per person; GDP per capita at purchasing power parity
            (NY.GDP.PCAP.PP.KD) when left empty.
        outcome: the column of the outcome; life expectancy at birth (SP.DYN.LE00.IN) when left
            empty.

    Returns:
        path: a timeseries indexed by (timestamp, id), each year on its January 1, with the ids
            "<name>" (its outcome) and "Expected at its income", for the years it has both.
        summary: a table of measures and their values: its first and last year's outcome, the
            gain, and the gain from its income's growth, from the curve's rise and from its gap.
    '''
    name = 'development.country'
    df = panel_.table(panel, [income, outcome], name)
    code = panel_.find(df, country, name)
    label = panel_.name_of(df, code)
    fits = panel_.curves(df, income, outcome)
    rows = df[(df['country'] == code) & df['year'].isin(list(fits))].dropna(subset=[income, outcome])
    rows = rows[rows[income] > 0].sort_values('year')
    if len(rows) < 2:
        raise LookupError(f'{name}: {label} has fewer than 2 years with both {income} and {outcome}.')
    expected = [float(panel_.at(fits[y], x)) for y, x in zip(rows['year'], rows[income])]
    path = pd.DataFrame({label: rows[outcome].round(2).to_numpy(), 'Expected at its income': pd.Series(expected).round(2).to_numpy()},
                        index=rows['year'].to_numpy())
    first, last = rows.iloc[0], rows.iloc[-1]
    y0, y1 = int(first['year']), int(last['year'])
    along = float(panel_.at(fits[y0], last[income]) - panel_.at(fits[y0], first[income]))
    rise = float(panel_.at(fits[y1], last[income]) - panel_.at(fits[y0], last[income]))
    gain = float(last[outcome] - first[outcome])
    summary = [
        (f'{label} in {y0}', round(float(first[outcome]), 1)),
        (f'{label} in {y1}', round(float(last[outcome]), 1)),
        ('Gain', round(gain, 1)),
        (f'From its income, ×{last[income] / first[income]:.1f}', round(along, 1)),
        ("From the curve's rise", round(rise, 1)),
        ('From its own gap', round(gain - along - rise, 1)),
    ]
    return Country(path=panel_.yearly(path), summary=panel_.summary(summary))


input_fixtures = dict(panel=panel_.sample(), country='Country 07')
