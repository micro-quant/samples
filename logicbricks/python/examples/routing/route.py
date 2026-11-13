import pandas as pd

import examples.routing.vans as vans_


def handle(stops: pd.DataFrame, van: str = '', vans: int = 3, capacity: float = 80.0,
           method: str = 'Christofides and 2-opt') -> pd.DataFrame:
    '''
    One van's route, stop by stop, for a table, such as the van selected in routing.plan's table:
    the order it visits its stops in, when it gets to each, and the km. routing.plan describes
    the plan and the inputs.

    Args:
        stops: one row per stop with the columns stop, x_km and y_km, and optionally address and
            parcels, the depot first or named Depot, such as routing.sample_stops gives.
        van: the van, such as Van 2; the one that drives farthest when left empty, as when
            nothing is selected.
        vans: how many vans, 1 to 10; 3 when left empty.
        capacity: the parcels a van carries; 80 when left empty.
        method: Christofides and 2-opt, Christofides, Nearest neighbour and 2-opt, or Nearest
            neighbour.

    Returns:
        A DataFrame with one row per visit, from the depot and back to it, with the columns van,
        order (0 for the start), stop, address, arrive (the time, as text such as 08:12),
        parcels, leg_km and km (so far).
    '''
    vans_.check(vans, capacity, method, 'routing.route')
    table = vans_.stops(stops)
    route = vans_.route_of(vans_.plan(table, vans, capacity, method), van)
    rows = route['rows']
    legs = [0.0] + [vans_.km((table.loc[a, 'x_km'], table.loc[a, 'y_km']), (table.loc[b, 'x_km'], table.loc[b, 'y_km']))
                    for a, b in zip(rows, rows[1:])]
    out = pd.DataFrame({
        'van': route['van'],
        'order': range(len(rows)),
        'stop': table.loc[rows, 'stop'].to_numpy(),
        'address': table.loc[rows, 'address'].to_numpy(),
        'arrive': [time.strftime('%H:%M') for time in vans_.times(table, rows)],
        'parcels': table.loc[rows, 'parcels'].to_numpy().astype(float),
        'leg_km': [round(leg, 2) for leg in legs],
        'km': [round(sum(legs[:at + 1]), 2) for at in range(len(legs))],
    })
    return out


input_fixtures = dict(stops=vans_.sample().head(12), van='Van 1', vans=2)
