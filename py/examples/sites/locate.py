from typing import TypedDict

import numpy as np
import pandas as pd

import examples.sites.towns as towns_

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


class Located(TypedDict):
    sites: pd.DataFrame
    x: pd.Series
    y: pd.Series
    average_km: float


def handle(towns: pd.DataFrame, warehouses: int = 3) -> Located:
    '''
    Where to put warehouses to serve towns, by k-medians: the sites that make the average
    distance a unit of demand travels the least, each town served from its nearest. A table of
    the warehouses, a map of the towns by warehouse for a Regression Chart (X: x, Y: y), and the
    average distance. k-medians starts from towns picked far apart, by k-means++, then assigns
    each town to its nearest warehouse and moves each warehouse to the weighted geometric median
    of its towns, by Weiszfeld's algorithm, until nothing moves; it keeps the best of 10 starts.

    Args:
        towns: one row per town with the columns town, x_km and y_km, and optionally demand
            (each town counts the same without it), such as sites.sample_towns gives.
        warehouses: how many warehouses, 1 to 12; 3 when left empty.

    Returns:
        sites: a DataFrame with one row per warehouse, west to east, with the columns
            warehouse (W1, ...), near (the nearest town), x_km, y_km, towns, demand,
            average_km (the demand-weighted average distance of its towns) and farthest_km.
        x: each town's x_km, then each warehouse's, indexed by (timestamp, id): the points in
            order from 2000-01-01, a day apart, which only pairs them with y, and the warehouse
            that serves the town as the id, Warehouses for the warehouses.
        y: their y_km, at the same timestamps, with the id "km north".
        average_km: the demand-weighted average distance from a town to its warehouse.
    '''
    table = towns_.towns(towns)
    towns_.check(warehouses, table, 'sites.locate')
    result = towns_.place(table, warehouses)
    names = [f'W{j + 1}' for j in range(len(result['sites']))]
    rows = []
    for j, (x, y) in enumerate(result['sites']):
        mine = result['nearest'] == j
        demand = table.loc[mine, 'demand']
        near = table.loc[np.argmin(np.hypot(table['x_km'] - x, table['y_km'] - y)), 'town']
        rows.append((names[j], near, round(float(x), 1), round(float(y), 1), float(mine.sum()), float(demand.sum()),
                     round(float((result['distance'][mine] * demand).sum() / demand.sum()), 1) if demand.sum() else 0.0,
                     round(float(result['distance'][mine].max()), 1) if mine.any() else 0.0))
    xs = table['x_km'].tolist() + result['sites'][:, 0].round(1).tolist()
    ys = table['y_km'].tolist() + result['sites'][:, 1].round(1).tolist()
    ids = [names[j] for j in result['nearest']] + ['Warehouses'] * len(names)
    stamps = EPOCH + pd.to_timedelta(np.arange(len(xs)), unit='D')

    def series(values, labels):
        index = pd.MultiIndex.from_arrays([stamps, labels], names=['timestamp', 'id'])
        return pd.Series(np.asarray(values, dtype=float), index=index)

    sites = pd.DataFrame(rows, columns=['warehouse', 'near', 'x_km', 'y_km', 'towns', 'demand', 'average_km',
                                       'farthest_km'])
    return Located(sites=sites, x=series(xs, ids), y=series(ys, ['km north'] * len(xs)),
                   average_km=round(towns_.average(table, result), 1))


input_fixtures = dict(towns=towns_.sample().head(15), warehouses=2)
