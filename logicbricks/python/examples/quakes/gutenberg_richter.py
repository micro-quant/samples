from typing import TypedDict

import numpy as np
import pandas as pd

import examples.quakes.catalog as catalog


class GutenbergRichter(TypedDict):
    magnitude: pd.Series
    observed: pd.Series
    fitted: pd.Series
    summary: pd.DataFrame


def handle(events: pd.DataFrame, selected: pd.Series = None, completeness: float = None) -> GutenbergRichter:
    '''
    The Gutenberg-Richter law fitted to a catalog's magnitudes, in the weeks a viewer selected:
    log10 N(>= M) = a - b M, where N(>= M) counts the earthquakes of magnitude M or more. The
    b-value, about 1 for the world's earthquakes, says how much rarer each magnitude is than the
    one below: 10 times for b = 1. It's fitted by maximum likelihood (Aki, 1965, with Utsu's
    correction for magnitudes in tenths) on the earthquakes from the magnitude the catalog is
    complete from, and the fit gives how often the larger ones come.

    For a Regression Chart with a logarithmic y axis: X magnitude, Y observed and Estimated Y
    fitted.

    Args:
        events: one row per earthquake with its time and magnitude, such as
            apis.usgs.earthquakes gives.
        selected: a time chart's Selected Range, such as quakes.weekly's chart's, whose first and
            last weeks bound the earthquakes fitted; None or empty for all of them.
        completeness: the magnitude from which the catalog lists every earthquake (Mc); when
            left empty, the maximum curvature method's estimate, the most frequent magnitude plus
            0.2.

    Returns:
        magnitude: each magnitude, a tenth apart from the smallest to the largest, indexed by
            (timestamp, id) with the id "Magnitude": the timestamps a day apart from 2000-01-01,
            which only pair it with observed and fitted.
        observed: the earthquakes of each magnitude or more, with the id "Earthquakes of M or
            more".
        fitted: 10 ** (a - b M) at each magnitude from completeness, with the id "Fitted".
        summary: a table of measures and their values: the earthquakes and their weeks, the
            completeness magnitude, the b-value with its standard error (Shi and Bolt, 1982),
            the a-value, the largest magnitude, and how many earthquakes of magnitude 6 and 7 or
            more the fit expects a year, and the years between those of 8 or more.
    '''
    name = 'quakes.gutenberg_richter'
    df = catalog.within(catalog.table(events, name), selected)
    if len(df) < 2:
        raise ValueError(f'{name}: the weeks selected have {len(df)} earthquake; select more weeks.')
    m = catalog.binned(df['magnitude'])
    mc = catalog.completeness(m) if completeness is None or pd.isna(completeness) else round(float(completeness), 1)
    b, se, a = catalog.b_value(m, mc)
    if np.isnan(b):
        raise ValueError(f'{name}: fewer than 2 earthquakes of the weeks selected are M{mc:g} or more; '
                         f'give a smaller completeness, or select more weeks.')
    grid = np.round(np.arange(m.min(), m.max() + catalog.BIN / 2, catalog.BIN), 1)
    counts = np.array([(m >= g - catalog.BIN / 2).sum() for g in grid], dtype=float)
    stamps = catalog.EPOCH + pd.to_timedelta(np.arange(len(grid)), unit='D')
    above = grid >= mc - catalog.BIN / 2
    fitted = pd.Series(np.round(10 ** (a - b * grid[above]), 3),
                       index=pd.MultiIndex.from_arrays([stamps[above], ['Fitted'] * int(above.sum())], names=['timestamp', 'id']))
    start, end = catalog.week_start([df['time'].min()])[0], catalog.week_start([df['time'].max()])[0] + pd.Timedelta(days=7)
    years = (end - start) / pd.Timedelta(days=365.25)
    per_year = lambda magnitude: 10 ** (a - b * magnitude) / years
    weeks = int(round((end - start) / pd.Timedelta(days=7)))
    rows = [
        (f'Earthquakes in the {weeks} weeks from {start:%b %-d, %Y}', float(len(df))),
        ('Completeness magnitude, Mc', mc),
        ('Earthquakes from Mc', float((m >= mc - catalog.BIN / 2).sum())),
        ('b-value', round(b, 3)),
        ("b-value's standard error", round(se, 3)),
        ('a-value', round(a, 3)),
        ('Largest magnitude', round(float(df['magnitude'].max()), 2)),
        ('M6 or more a year, by the fit', round(per_year(6), 1)),
        ('M7 or more a year, by the fit', round(per_year(7), 2)),
        ('Years between M8 or more, by the fit', round(1 / per_year(8), 1)),
    ]
    return GutenbergRichter(magnitude=catalog.pairs(grid, ['Magnitude'] * len(grid)),
                            observed=catalog.pairs(counts, ['Earthquakes of M or more'] * len(grid)),
                            fitted=fitted, summary=pd.DataFrame(rows, columns=['measure', 'value']))


input_fixtures = dict(events=catalog.sample())
