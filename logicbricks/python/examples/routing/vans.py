'''Shared code for the routing bricks: the sample stops, how the bricks read a table of stops, and
planning the vans' routes. This module has no handle, so the worker doesn't list it as a brick.

A plan splits the stops between the vans by the sweep method: sorted by their bearing from the
depot, then cut into a run of about equal parcels for each van, within its capacity. Then each van's
route, a tour from the depot through its stops and back, is a travelling salesman problem, which
networkx's approximations solve: Christofides' algorithm, whose tours are at most 1.5 times the
shortest, alone or improved by 2-opt, reversing any stretch of the tour that makes it shorter, or
nearest neighbour, always driving to the closest stop left (networkx's greedy_tsp), alone or
improved by 2-opt. Nearest neighbour alone is the baseline the others are compared to. Distances are straight
lines times 1.3 for the roads, driven at 30 km/h, with 4 minutes at each stop and 30 seconds a
parcel, from 08:00.

The sample stops are synthetic: a made-up town's 40 deliveries on Tuesday 3 June 2025, from a
depot on its western edge, at made-up addresses in four neighbourhoods, each with 1 to 9 parcels.
They're generated in code from a fixed seed, using only random.Random's random(), whose sequence
Python keeps the same across versions, so every run gives the same stops and no file ships.
'''
import functools
import math
import random

import networkx as nx
import pandas as pd

SEED = 1669
DEPOT = 'Depot'
COLUMNS = ['stop', 'address', 'x_km', 'y_km', 'parcels']
DAY = pd.Timestamp('2025-06-03 08:00', tz='UTC')
ROADS = 1.3
SPEED = 30.0  # km/h
STOP_MINUTES, PARCEL_MINUTES = 4.0, 0.5
METHODS = ('Christofides and 2-opt', 'Christofides', 'Nearest neighbour and 2-opt', 'Nearest neighbour')
STREETS = ['Mill Lane', 'Station Road', 'Church Street', 'Orchard Way', 'Victoria Road', 'Park Avenue', 'Brook Close',
           'Market Street', 'Elm Grove', 'Bridge Street', 'Queens Road', 'Meadow Lane', 'High Street', 'Cedar Drive',
           'Kings Road', 'Rose Hill', 'Water Lane', 'Chapel Row', 'North Street', 'Willow Walk']
# neighbourhood -> (x, y, spread) in km, the depot at (0, 6)
AREAS = [(4.5, 9.5, 1.3), (7.0, 3.0, 1.5), (10.5, 8.5, 1.4), (13.5, 4.0, 1.6)]


def sample() -> pd.DataFrame:
    '''The sample stops, with the COLUMNS: the depot first, then S01 to S40, each with its address,
    its place (x_km east and y_km north of the town's south-west corner) and its parcels.'''
    rng = random.Random(SEED)
    rows = [(DEPOT, 'Unit 4, Western Trading Estate', 0.0, 6.0, 0)]
    for number in range(1, 41):
        x, y, spread = AREAS[(number - 1) % len(AREAS)]
        street = STREETS[int(rng.random() * len(STREETS))]
        rows.append((f'S{number:02d}', f'{1 + int(rng.random() * 120)} {street}',
                     round(x + spread * _normal(rng), 2), round(y + spread * _normal(rng), 2), 1 + int(rng.random() * 9)))
    return pd.DataFrame(rows, columns=COLUMNS)


def stops(table: pd.DataFrame) -> pd.DataFrame:
    '''The stops as the bricks use them: stop and address as text, x_km and y_km as floats, parcels
    as ints, the depot, the row whose stop is Depot or else the first, first.'''
    missing = [col for col in ['stop', 'x_km', 'y_km'] if col not in table.columns]
    if missing:
        raise KeyError(f'routing: stops has no column {missing}; it needs stop, x_km and y_km, and optionally address '
                       'and parcels, one row per stop with the depot first, as routing.sample_stops gives.')
    out = pd.DataFrame({
        'stop': table['stop'].astype(str),
        'address': table['address'].astype(str) if 'address' in table.columns else table['stop'].astype(str),
        'x_km': pd.to_numeric(table['x_km'], errors='coerce').astype(float),
        'y_km': pd.to_numeric(table['y_km'], errors='coerce').astype(float),
        'parcels': pd.to_numeric(table['parcels'], errors='coerce').fillna(1).astype(int) if 'parcels' in table.columns
        else 1,
    }).dropna(subset=['x_km', 'y_km'])
    if len(out) < 3:
        raise ValueError('routing: stops needs the depot and at least two stops.')
    depot = out.index[out['stop'] == DEPOT]
    first = depot[0] if len(depot) else out.index[0]
    out = pd.concat([out.loc[[first]], out.drop(index=first)]).reset_index(drop=True)
    if out['stop'].duplicated().any():
        raise ValueError('routing: two stops have the same name.')
    return out


def check(vans, capacity, method, brick):
    '''Raises ValueError for inputs out of range.'''
    if not 1 <= vans <= 10:
        raise ValueError(f'{brick}: vans is {vans}; give 1 to 10.')
    if capacity <= 0:
        raise ValueError(f'{brick}: capacity is {capacity}; give the parcels a van carries, above 0.')
    if method not in METHODS:
        raise ValueError(f'{brick}: method is {method!r}; give one of {list(METHODS)}.')


def plan(table, vans, capacity, method):
    '''The plan for the stops: a list of routes, one per van in order of their sector, each a dict
    of van (Van 1, ...), the rows of its stops in visiting order, from and back to the depot (as
    indexes into table), km and baseline_km (its nearest neighbour tour's). Kept per process for
    the same inputs; don't change what it returns.'''
    key = tuple(zip(table['stop'], table['x_km'], table['y_km'], table['parcels']))
    return _plan(key, int(vans), float(capacity), method)


@functools.lru_cache(maxsize=16)
def _plan(key, vans, capacity, method):
    places = [(x, y) for _, x, y, _ in key]
    parcels = [p for *_, p in key]
    total = sum(parcels[1:])
    if total > vans * capacity:
        raise ValueError(f'routing: the stops have {total} parcels, more than {vans} vans of {capacity:g} carry; '
                         'add vans or capacity.')
    depot = places[0]
    order = sorted(range(1, len(key)), key=lambda at: math.atan2(places[at][1] - depot[1], places[at][0] - depot[0]))
    # Each van gets a run of the sweep of about total / vans parcels: a stop goes to the van whose
    # share holds the middle of its parcels
    groups, done = [[] for _ in range(vans)], 0
    for at in order:
        groups[min(vans - 1, int((done + parcels[at] / 2) / (total / vans)))].append(at)
        done += parcels[at]
    groups = [group for group in groups if group]
    for group in groups:
        load = sum(parcels[at] for at in group)
        if load > capacity:
            raise ValueError(f'routing: a van would carry {load} parcels, more than its capacity of {capacity:g}; add '
                             'vans or capacity.')
    routes = []
    for number, group in enumerate(groups, 1):
        tour = _tour([0] + group, places, method)
        routes.append(dict(van=f'Van {number}', rows=tour, km=_length(tour, places),
                           baseline_km=_length(_tour([0] + group, places, 'Nearest neighbour'), places)))
    return routes


def km(a, b):
    '''The road distance between two places, (x, y) in km.'''
    return math.hypot(a[0] - b[0], a[1] - b[1]) * ROADS


def times(table, rows):
    '''A route's arrival time at each of its rows, the depot's the start and the end.'''
    out, now = [DAY], DAY
    for previous, at in zip(rows, rows[1:]):
        now = now + pd.Timedelta(hours=km(_place(table, previous), _place(table, at)) / SPEED)
        out.append(now)
        if at != rows[0]:
            now = now + pd.Timedelta(minutes=STOP_MINUTES + PARCEL_MINUTES * int(table.loc[at, 'parcels']))
    return out


def route_of(routes, van):
    '''The route of `van`, such as Van 2, the longest when it's empty; KeyError for a van not in
    the plan.'''
    name = (van or '').strip()
    if not name:
        return max(routes, key=lambda route: route['km'])
    for route in routes:
        if route['van'] == name:
            return route
    raise KeyError(f'routing: no van {name!r}; the plan has {[route["van"] for route in routes]}.')


def _place(table, at):
    return float(table.loc[at, 'x_km']), float(table.loc[at, 'y_km'])


def _tour(nodes, places, method):
    '''A tour through nodes (the depot first), from and back to the depot.'''
    if len(nodes) <= 3:
        return nodes + [nodes[0]]
    graph = nx.Graph()
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            graph.add_edge(a, b, weight=km(places[a], places[b]))
    if method in ('Nearest neighbour', 'Nearest neighbour and 2-opt'):
        cycle = nx.approximation.greedy_tsp(graph, weight='weight', source=nodes[0])
        return cycle if method == 'Nearest neighbour' else _two_opt(cycle, places)
    cycle = nx.approximation.christofides(graph, weight='weight')
    start = cycle.index(nodes[0])
    cycle = cycle[start:-1] + cycle[:start] + [nodes[0]]
    return _two_opt(cycle, places) if method == 'Christofides and 2-opt' else cycle


def _two_opt(tour, places):
    '''The tour improved by 2-opt: while reversing a stretch of it makes it shorter, reverse it.'''
    tour = list(tour)
    better = True
    while better:
        better = False
        for i in range(1, len(tour) - 2):
            for j in range(i + 1, len(tour) - 1):
                a, b, c, d = (places[tour[at]] for at in (i - 1, i, j, j + 1))
                if km(a, c) + km(b, d) < km(a, b) + km(c, d) - 1e-9:
                    tour[i:j + 1] = reversed(tour[i:j + 1])
                    better = True
    return tour


def _length(tour, places):
    return sum(km(places[a], places[b]) for a, b in zip(tour, tour[1:]))


def _normal(rng):
    '''A standard normal draw, by Box-Muller from random() alone.'''
    return math.sqrt(-2 * math.log(1 - rng.random())) * math.cos(2 * math.pi * rng.random())
