from typing import TypedDict

import numpy as np
import pandas as pd

import examples.cohorts.subscribers as subscribers

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


class Curves(TypedDict):
    x: pd.Series
    y: pd.Series


def handle(customers: str = 'sample', channel: str = '', months: int = 24) -> Curves:
    '''
    Retention curves by plan, for a Regression Chart (X: x, Y: y), such as for the channel
    selected in cohorts.channels' table: the chance a subscriber still pays each month after
    signing up, by the Kaplan-Meier estimate over every cohort, so each month counts everyone
    who signed up long enough before. cohorts.retention describes the subscribers.

    Args:
        customers: "sample" for the sample subscribers of a made-up app, or a CSV file of them,
            as cohorts.retention reads.
        channel: the channel, such as Search; every channel when left empty or All channels.
        months: how many months after signup to show, 1 to 60; 24 when left empty.

    Returns:
        x: the months after signup, 0 to `months`, indexed by (timestamp, id): the points in
            order from 2000-01-01, a day apart, which only pairs them with y, and the plan as the
            id.
        y: the % still subscribed, at the same timestamps, with the id "Still subscribed (%)".
    '''
    if not 1 <= months <= 60:
        raise ValueError(f'cohorts.curves: months is {months}; give 1 to 60.')
    table = subscribers.pick(subscribers.subscribers(customers), channel)
    xs, ys, ids = [], [], []
    for plan, group in sorted(table.groupby('plan'), key=lambda item: item[0]):
        chances = subscribers.survival(group)[:months + 1]
        xs += list(range(len(chances)))
        ys += [round(chance * 100, 2) for chance in chances]
        ids += [plan] * len(chances)
    stamps = EPOCH + pd.to_timedelta(np.arange(len(xs)), unit='D')

    def series(values, names):
        index = pd.MultiIndex.from_arrays([stamps, names], names=['timestamp', 'id'])
        return pd.Series(np.asarray(values, dtype=float), index=index)

    return Curves(x=series(xs, ids), y=series(ys, ['Still subscribed (%)'] * len(xs)))


input_fixtures = dict(customers='sample', channel='Social', months=12)
