import pandas as pd

import examples.epidemic.seir as seir


def handle() -> pd.DataFrame:
    '''
    A made-up outbreak's cases reported each day, to fit an epidemic model to: 150 days from
    2025-02-01 in a city of a million people, with distancing from 2025-03-23. An SEIR model
    makes it, with an R0 of 2.8 cut by 65% from that day, and a quarter of the cases reported,
    each day's count varying at random; nobody's real health data is in it.

    Returns:
        A DataFrame with one row a day, with the columns date (UTC midnight) and cases.
    '''
    return seir.sample()


input_fixtures = dict()
