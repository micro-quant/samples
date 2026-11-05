import pandas as pd

import examples.routing.vans as vans


def handle() -> pd.DataFrame:
    '''
    A made-up town's deliveries for a day, for the other routing bricks: its depot, then 40 stops
    at made-up addresses in four neighbourhoods, each with its place and its parcels. It's
    generated from a fixed seed, so it's the same on every run.

    Returns:
        One row per stop, the depot first, with the columns stop (Depot, then S01 to S40),
        address, x_km and y_km (km east and north of the town's south-west corner) and parcels.
    '''
    return vans.sample()


input_fixtures = dict()
