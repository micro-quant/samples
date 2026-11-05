import pandas as pd

import examples.routing.vans as vans_


def handle(stops: pd.DataFrame, vans: int = 3, capacity: float = 80.0, method: str = 'Christofides and 2-opt') -> pd.Series:
    '''
    The vans through the day, for a line chart: the parcels each has left to deliver, after each
    stop at the time it gets there, from 08:00 until it's back at the depot. routing.plan
    describes the plan and the inputs.

    Args:
        stops: one row per stop with the columns stop, x_km and y_km, and optionally address and
            parcels, the depot first or named Depot, such as routing.sample_stops gives.
        vans: how many vans, 1 to 10; 3 when left empty.
        capacity: the parcels a van carries; 80 when left empty.
        method: Christofides and 2-opt, Christofides, Nearest neighbour and 2-opt, or Nearest
            neighbour.

    Returns:
        A timeseries indexed by (timestamp, id): the times of the delivery day, 3 June 2025 in
        the sample, with each van as the id and its parcels left as the value.
    '''
    vans_.check(vans, capacity, method, 'routing.progress')
    table = vans_.stops(stops)
    parts = []
    for route in vans_.plan(table, vans, capacity, method):
        rows = route['rows']
        arrivals = vans_.times(table, rows)
        left = float(table.loc[rows[1:-1], 'parcels'].sum())
        times, values = [arrivals[0]], [left]
        for at, arrive in zip(rows[1:-1], arrivals[1:-1]):
            left -= float(table.loc[at, 'parcels'])
            times.append(arrive)
            values.append(left)
        times.append(arrivals[-1])
        values.append(left)
        parts.append(pd.Series(values, index=pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(times).floor('s'), [route['van']] * len(times)], names=['timestamp', 'id'])))
    return pd.concat(parts).sort_index(level='timestamp', sort_remaining=False)


input_fixtures = dict(stops=vans_.sample().head(12), vans=2)
