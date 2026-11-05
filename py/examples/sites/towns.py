'''Shared code for the warehouse site bricks: the sample towns, how the bricks read a table of
towns, and placing warehouses by k-medians. This module has no handle, so the worker doesn't list
it as a brick.

k-medians places k warehouses to make the average distance a unit of demand travels the least,
each town served from its nearest warehouse: it starts from k towns picked far apart, by
k-means++, then repeats two steps until nothing moves, assigning each town to its nearest
warehouse and moving each warehouse to the weighted geometric median of its towns, by Weiszfeld's
algorithm. It runs from 10 starts and keeps the best. Unlike k-means, which minimises squared
distances, it isn't pulled towards far-off towns. Distances are straight lines, in km.

The sample towns are synthetic: 60 made-up towns in a region 200 km by 150 km, with made-up names,
around three cities, each with its weekly demand in pallets, the cities' the largest. They're
generated in code from a fixed seed, using only random.Random's random(), whose sequence Python
keeps the same across versions, so every run gives the same towns and no file ships.
'''
import functools
import math
import random

import numpy as np
import pandas as pd

SEED = 1669
COLUMNS = ['town', 'x_km', 'y_km', 'demand']
STARTS = 10
STARTS_NAMES = ['Ash', 'Bram', 'Cold', 'Dun', 'East', 'Fair', 'Glen', 'High', 'Kings', 'Long', 'Mill', 'New', 'Old',
                'Red', 'Stan', 'West', 'Brook', 'Har', 'Lin', 'Mar']
ENDS = ['bury', 'ford', 'ham', 'ley', 'mouth', 'stead', 'ton', 'wick', 'worth', 'field', 'bridge', 'combe']
# city -> (x, y, spread of its towns, its demand)
CITIES = [(45.0, 95.0, 22.0, 160.0), (120.0, 40.0, 26.0, 140.0), (165.0, 115.0, 20.0, 110.0)]


def sample() -> pd.DataFrame:
    '''The sample towns, with the COLUMNS: town (its made-up name), x_km and y_km (km east and
    north of the region's south-west corner) and demand (pallets a week).'''
    rng = random.Random(SEED)
    names, rows = set(), []
    for number in range(60):
        while True:
            name = STARTS_NAMES[int(rng.random() * len(STARTS_NAMES))] + ENDS[int(rng.random() * len(ENDS))]
            if name not in names:
                names.add(name)
                break
        x, y, spread, demand = CITIES[number % len(CITIES)]
        if number < len(CITIES):  # the cities themselves
            rows.append((name, x, y, demand))
            continue
        if rng.random() < 0.25:  # a rural town anywhere in the region
            place = (5 + 190 * rng.random(), 5 + 140 * rng.random())
        else:
            place = (x + spread * _normal(rng), y + spread * _normal(rng))
        rows.append((name, round(min(max(place[0], 1.0), 199.0), 1), round(min(max(place[1], 1.0), 149.0), 1),
                     float(round(12 * math.exp(0.7 * _normal(rng))))))
    return pd.DataFrame(rows, columns=COLUMNS)


def towns(table: pd.DataFrame) -> pd.DataFrame:
    '''The towns as the bricks use them: town as text, x_km, y_km and demand as floats.'''
    missing = [col for col in ['town', 'x_km', 'y_km'] if col not in table.columns]
    if missing:
        raise KeyError(f'sites: towns has no column {missing}; it needs town, x_km and y_km, and optionally demand, '
                       'one row per town, as sites.sample_towns gives.')
    out = pd.DataFrame({
        'town': table['town'].astype(str),
        'x_km': pd.to_numeric(table['x_km'], errors='coerce').astype(float),
        'y_km': pd.to_numeric(table['y_km'], errors='coerce').astype(float),
        'demand': pd.to_numeric(table['demand'], errors='coerce').fillna(0.0).astype(float) if 'demand' in table.columns
        else 1.0,
    }).dropna(subset=['x_km', 'y_km']).reset_index(drop=True)
    if out['demand'].sum() <= 0:
        raise ValueError('sites: the towns have no demand.')
    return out


def check(warehouses, table, brick):
    '''Raises ValueError for a count of warehouses out of range.'''
    if not 1 <= warehouses <= min(12, len(table)):
        raise ValueError(f'{brick}: warehouses is {warehouses}; give 1 to {min(12, len(table))}.')


def place(table, warehouses):
    '''The best of STARTS k-medians runs: a dict of sites (an array of k (x, y), in the order of
    their x), nearest (each town's site, an index into sites) and distance (each town's km to it).
    Kept per process for the same towns; don't change what it returns.'''
    key = tuple(zip(table['x_km'], table['y_km'], table['demand']))
    return _place(key, int(warehouses))


@functools.lru_cache(maxsize=32)
def _place(key, k):
    points = np.array([(x, y) for x, y, _ in key])
    weights = np.array([w for *_, w in key])
    rng = random.Random(SEED)
    best = None
    for _ in range(STARTS):
        sites = _seed(points, weights, k, rng)
        for _ in range(100):
            nearest = np.argmin(np.linalg.norm(points[:, None, :] - sites[None, :, :], axis=2), axis=1)
            moved = np.array([_median(points[nearest == j], weights[nearest == j], sites[j]) for j in range(k)])
            if np.allclose(moved, sites, atol=1e-6):
                break
            sites = moved
        distance = np.linalg.norm(points - sites[nearest], axis=1)
        cost = float((distance * weights).sum())
        if best is None or cost < best[0] - 1e-9:
            best = (cost, sites)
    sites = best[1][np.argsort(best[1][:, 0], kind='stable')]
    distances = np.linalg.norm(points[:, None, :] - sites[None, :, :], axis=2)
    nearest = np.argmin(distances, axis=1)
    return dict(sites=sites, nearest=nearest, distance=distances[np.arange(len(points)), nearest])


def average(table, result):
    '''The demand-weighted average km from a town to its warehouse.'''
    return float((result['distance'] * table['demand']).sum() / table['demand'].sum())


def _seed(points, weights, k, rng):
    '''k starting sites among the towns by k-means++: each next one picked with a chance in
    proportion to its demand times its squared distance to the nearest picked.'''
    picked = [_draw(weights, rng)]
    while len(picked) < k:
        gap = np.min(np.linalg.norm(points[:, None, :] - points[picked][None, :, :], axis=2), axis=1) ** 2
        picked.append(_draw(weights * gap, rng))
    return points[picked].astype(float)


def _draw(weights, rng):
    total = float(weights.sum())
    if total <= 0:
        return 0
    target, running = rng.random() * total, 0.0
    for at, weight in enumerate(weights):
        running += float(weight)
        if running > target:
            return at
    return len(weights) - 1


def _median(points, weights, start):
    '''The weighted geometric median of the points, by Weiszfeld's algorithm from start, or from
    their weighted mean when start is on one of them; start when there are none.'''
    if len(points) == 0 or weights.sum() <= 0:
        return start
    here = np.asarray(start, dtype=float)
    if np.min(np.linalg.norm(points - here, axis=1)) < 1e-6:  # Weiszfeld sticks on a town: start off it
        here = np.average(points, axis=0, weights=weights)
    for _ in range(200):
        gaps = np.maximum(np.linalg.norm(points - here, axis=1), 1e-9)
        scale = weights / gaps
        moved = (points * scale[:, None]).sum(axis=0) / scale.sum()
        if np.linalg.norm(moved - here) < 1e-7:
            return moved
        here = moved
    return here


def _normal(rng):
    '''A standard normal draw, by Box-Muller from random() alone.'''
    return math.sqrt(-2 * math.log(1 - rng.random())) * math.cos(2 * math.pi * rng.random())
