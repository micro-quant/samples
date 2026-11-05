from typing import TypedDict

import numpy as np
import pandas as pd

import examples.sites.towns as towns_

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


class ByCount(TypedDict):
    x: pd.Series
    y: pd.Series


def handle(towns: pd.DataFrame, most: int = 8) -> ByCount:
    '''
    How the average distance to a warehouse falls with more of them, for a Regression Chart (X:
    x, Y: y): k-medians' best sites for 1 to `most` warehouses, each count's demand-weighted
    average distance. Where the curve flattens, another warehouse saves little.
    sites.locate describes k-medians.

    Args:
        towns: one row per town with the columns town, x_km and y_km, and optionally demand,
            such as sites.sample_towns gives.
        most: the most warehouses to try, 2 to 12; 8 when left empty.

    Returns:
        x: the counts of warehouses, 1 to `most`, indexed by (timestamp, id): the i-th on the
            i-th day from 2000-01-01, which only pairs it with y, and the id Warehouses.
        y: the average km from a town to its warehouse, at the same timestamps, with the id
            "Average km".
    '''
    table = towns_.towns(towns)
    if not 2 <= most <= min(12, len(table)):
        raise ValueError(f'sites.by_count: most is {most}; give 2 to {min(12, len(table))}.')
    counts = list(range(1, int(most) + 1))
    averages = [round(towns_.average(table, towns_.place(table, k)), 2) for k in counts]
    stamps = EPOCH + pd.to_timedelta(np.arange(len(counts)), unit='D')

    def series(values, name):
        index = pd.MultiIndex.from_arrays([stamps, [name] * len(counts)], names=['timestamp', 'id'])
        return pd.Series(np.asarray(values, dtype=float), index=index)

    return ByCount(x=series(counts, 'Warehouses'), y=series(averages, 'Average km'))


input_fixtures = dict(towns=towns_.sample().head(15), most=4)
