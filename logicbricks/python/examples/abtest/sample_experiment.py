import pandas as pd

import examples.abtest.experiment as experiment


def handle() -> pd.DataFrame:
    '''
    A made-up A/B test of an online shop's checkout, for the other abtest bricks: four weeks from
    2025-05-05 of its current checkout (A) against a one-page checkout (B), each day's visitors
    to each, the orders they placed and the revenue. It's generated from a fixed seed, so it's
    the same on every run.

    Returns:
        One row per day and variant with the columns date (UTC midnight), variant (A or B),
        visitors, orders and revenue (in euros).
    '''
    return experiment.sample()


input_fixtures = dict()
