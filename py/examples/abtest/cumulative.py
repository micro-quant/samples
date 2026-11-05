from typing import TypedDict

import pandas as pd

import examples.abtest.experiment as experiment_


class Cumulative(TypedDict):
    rates: pd.Series
    p_values: pd.Series


def handle(experiment: pd.DataFrame, confidence: float = 95.0) -> Cumulative:
    '''
    An A/B test day by day, for line charts: each variant's conversion rate so far, and the
    p-value the test would have given had it stopped that day, against the significance
    threshold. Early on the rates wander and the p-value can dip below the threshold by chance,
    which is why a test runs for the days planned before it's read (abtest.plan).

    Args:
        experiment: one row per day and variant with the columns date, variant, visitors and
            orders, such as abtest.sample_experiment gives, with two variants.
        confidence: the confidence level, in %; 95 when left empty.

    Returns:
        rates: a timeseries indexed by (timestamp, id), each day at midnight UTC, with each
            variant as the id (A: current checkout and B: one-page checkout for the sample's)
            and its conversion rate so far, in %.
        p_values: the two-proportion z-test's p-value on the days so far, with the id p-value,
            and the threshold, 1 - confidence / 100, with the id "Significance threshold".
    '''
    experiment_.check(confidence, 'abtest.cumulative')
    table = experiment_.days(experiment)
    names = sorted(table['variant'].unique())
    so_far = table.pivot_table(index='date', columns='variant', values=['visitors', 'orders'], aggfunc='sum')
    so_far = so_far.fillna(0.0).cumsum()
    rates = (so_far['orders'] / so_far['visitors'] * 100).round(3)[names]
    rates.columns = [experiment_.VARIANTS.get(name, name) for name in names]
    p_values = [experiment_.compare(row[('visitors', names[0])], row[('orders', names[0])], row[('visitors', names[1])],
                                    row[('orders', names[1])], confidence)['p_value'] for _, row in so_far.iterrows()]
    tests = pd.DataFrame({'p-value': [round(p, 4) for p in p_values],
                          'Significance threshold': round(1 - confidence / 100, 4)}, index=so_far.index)
    for frame in (rates, tests):
        frame.index.name = 'timestamp'
    return Cumulative(rates=rates.rename_axis(columns='id').stack().astype(float),
                      p_values=tests.rename_axis(columns='id').stack().astype(float))


input_fixtures = dict(experiment=experiment_.sample().head(14))
