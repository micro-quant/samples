from typing import TypedDict

import numpy as np
import pandas as pd

import examples.routing.vans as vans_

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


class Plan(TypedDict):
    vans: pd.DataFrame
    x: pd.Series
    y: pd.Series
    km: float


def handle(stops: pd.DataFrame, vans: int = 3, capacity: float = 80.0, method: str = 'Christofides and 2-opt') -> Plan:
    '''
    A day's deliveries split between vans and each van's route planned, a vehicle routing
    problem: the stops are swept around the depot into runs of about equal parcels, one per van,
    and each run is a travelling salesman problem, solved by networkx's approximations. A table
    of the vans, a map of the stops by van for a Regression Chart (X: x, Y: y), and the km in
    all. Distances are straight lines times 1.3 for the roads, driven at 30 km/h, with 4 minutes
    at each stop and 30 seconds a parcel, from 08:00.

    Args:
        stops: one row per stop with the columns stop, x_km and y_km, and optionally address and
            parcels, the depot first or named Depot, such as routing.sample_stops gives.
        vans: how many vans, 1 to 10; 3 when left empty.
        capacity: the parcels a van carries; 80 when left empty.
        method: Christofides and 2-opt, Christofides, Nearest neighbour and 2-opt, or Nearest
            neighbour.

    Returns:
        vans: a DataFrame with one row per van, with the columns van (Van 1, ...), stops,
            parcels, km, back (the time it's back at the depot, from 08:00, as text such as
            11:15) and saving (the % fewer km than its nearest neighbour route).
        x: each stop's x_km, indexed by (timestamp, id): the stops in order from 2000-01-01, a
            day apart, which only pairs them with y, and its van as the id, Depot for the depot.
        y: each stop's y_km, at the same timestamps, with the id "km north".
        km: the km all the vans drive.
    '''
    vans_.check(vans, capacity, method, 'routing.plan')
    table = vans_.stops(stops)
    routes = vans_.plan(table, vans, capacity, method)
    rows, xs, ys, ids = [], [table.loc[0, 'x_km']], [table.loc[0, 'y_km']], [vans_.DEPOT]
    for route in routes:
        visits = route['rows'][1:-1]
        rows.append((route['van'], float(len(visits)), float(table.loc[visits, 'parcels'].sum()), round(route['km'], 1),
                     vans_.times(table, route['rows'])[-1].strftime('%H:%M'),
                     round((1 - route['km'] / route['baseline_km']) * 100, 1) if route['baseline_km'] else 0.0))
        xs += table.loc[visits, 'x_km'].tolist()
        ys += table.loc[visits, 'y_km'].tolist()
        ids += [route['van']] * len(visits)
    stamps = EPOCH + pd.to_timedelta(np.arange(len(xs)), unit='D')

    def series(values, names):
        index = pd.MultiIndex.from_arrays([stamps, names], names=['timestamp', 'id'])
        return pd.Series(np.asarray(values, dtype=float), index=index)

    return Plan(vans=pd.DataFrame(rows, columns=['van', 'stops', 'parcels', 'km', 'back', 'saving']),
                x=series(xs, ids), y=series(ys, ['km north'] * len(xs)),
                km=round(sum(route['km'] for route in routes), 1))


input_fixtures = dict(stops=vans_.sample().head(12), vans=2)
