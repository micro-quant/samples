import pandas as pd

import examples.sites.towns as towns


def handle() -> pd.DataFrame:
    '''
    A made-up region's towns, for the other sites bricks: 60 towns with made-up names around
    three cities, each with its place and its weekly demand. It's generated from a fixed seed, so
    it's the same on every run.

    Returns:
        One row per town with the columns town, x_km and y_km (km east and north of the region's
        south-west corner) and demand (pallets a week).
    '''
    return towns.sample()


input_fixtures = dict()
