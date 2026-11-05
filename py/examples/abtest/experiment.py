'''Shared code for the A/B test bricks: the sample experiment, how the bricks read an experiment's
table, and the tests. This module has no handle, so the worker doesn't list it as a brick.

The sample experiment is synthetic: a made-up online shop's checkout tested for four weeks from
2025-05-05, its current checkout (A) against a one-page checkout (B), each visitor shown one at
random. B converts about a sixth more visitors into orders, with slightly smaller orders. It's
generated in code from a fixed seed, using only random.Random's random(), whose sequence Python
keeps the same across versions, so every run gives the same experiment and no file ships.
'''
import math
import random
from statistics import NormalDist

import numpy as np
import pandas as pd

SEED = 1669
START = pd.Timestamp('2025-05-05', tz='UTC')
DAYS = 28
VARIANTS = {'A': 'A: current checkout', 'B': 'B: one-page checkout'}
COLUMNS = ['date', 'variant', 'visitors', 'orders', 'revenue']
VISITORS = 2800  # a day, on a Monday
WEEKDAYS = [1.0, 0.97, 0.95, 1.0, 1.08, 1.25, 1.15]
# variant -> (conversion rate, mean order value)
TRUTH = {'A': (0.030, 62.0), 'B': (0.035, 59.5)}
ORDER_SD = 35.0


def sample() -> pd.DataFrame:
    '''The sample experiment, one row per day and variant with the COLUMNS: date (UTC midnight),
    variant (A or B), visitors, orders and revenue (in euros).'''
    rng = random.Random(SEED)
    rows = []
    for day in range(DAYS):
        date = START + pd.Timedelta(days=day)
        total = _poisson(rng, VISITORS * WEEKDAYS[date.dayofweek])
        first = int(round(total / 2 + math.sqrt(total) / 2 * _normal(rng)))
        for variant, visitors in (('A', first), ('B', total - first)):
            rate, basket = TRUTH[variant]
            orders = _poisson(rng, visitors * rate * math.exp(0.05 * _normal(rng)))
            revenue = max(0.0, orders * basket + math.sqrt(orders) * ORDER_SD * _normal(rng))
            rows.append((date, variant, visitors, orders, round(revenue, 2)))
    return pd.DataFrame(rows, columns=COLUMNS)


def days(experiment: pd.DataFrame, until=None) -> pd.DataFrame:
    '''The experiment's table as the bricks use it: one row per day and variant, date as UTC
    midnights, sorted, the counts as floats, up to `until` (a date or datetime) when given.'''
    missing = [col for col in ['date', 'variant', 'visitors', 'orders'] if col not in experiment.columns]
    if missing:
        raise KeyError(f'abtest: experiment has no column {missing}; it needs date, variant, visitors and orders, '
                       'and revenue for the revenue, one row per day and variant, as abtest.sample_experiment gives.')
    out = experiment.copy()
    out['date'] = pd.to_datetime(out['date'], utc=True).dt.normalize()
    out['variant'] = out['variant'].astype(str)
    if 'revenue' not in out.columns:
        out['revenue'] = np.nan
    for column in ['visitors', 'orders', 'revenue']:
        out[column] = pd.to_numeric(out[column], errors='coerce').astype(float)
    variants = sorted(out['variant'].unique())
    if len(variants) != 2:
        raise ValueError(f'abtest: the experiment has the variants {variants}; it needs two.')
    if until is not None:
        when = pd.Timestamp(until)
        when = (when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')).normalize()
        out = out[out['date'] <= max(when, out['date'].min())]
    if (out['orders'] > out['visitors']).any():
        raise ValueError('abtest: some rows have more orders than visitors.')
    return out.sort_values(['date', 'variant'], kind='stable').reset_index(drop=True)


def check(confidence, brick):
    '''Raises ValueError for a confidence out of range.'''
    if not 50 <= confidence < 100:
        raise ValueError(f'{brick}: confidence is {confidence}; give a % from 50 to under 100, such as 95.')


def compare(visitors_a, orders_a, visitors_b, orders_b, confidence):
    '''The second variant against the first: a dict of rate_a, rate_b, uplift (B's rate over A's,
    - 1), uplift_from and uplift_to (its confidence interval, from the difference's, unpooled),
    p_value (the two-sided pooled two-proportion z-test) and chance (the chance that B's rate is
    higher, with uniform priors, by the normal approximation to the Beta posteriors). A variant
    with no visitors has no rate, and then the uplift, the p-value and the chance are nan too.'''
    if not (visitors_a > 0 and visitors_b > 0):
        return dict(rate_a=orders_a / visitors_a if visitors_a > 0 else math.nan,
                    rate_b=orders_b / visitors_b if visitors_b > 0 else math.nan,
                    uplift=math.nan, uplift_from=math.nan, uplift_to=math.nan, p_value=math.nan, chance=math.nan)
    rate_a, rate_b = orders_a / visitors_a, orders_b / visitors_b
    z = NormalDist().inv_cdf(0.5 + confidence / 200)
    spread = math.sqrt(rate_a * (1 - rate_a) / visitors_a + rate_b * (1 - rate_b) / visitors_b)
    pooled = (orders_a + orders_b) / (visitors_a + visitors_b)
    error = math.sqrt(pooled * (1 - pooled) * (1 / visitors_a + 1 / visitors_b))
    p_value = math.erfc(abs(rate_b - rate_a) / error / math.sqrt(2)) if error > 0 else 1.0
    means = [(o + 1) / (n + 2) for o, n in ((orders_a, visitors_a), (orders_b, visitors_b))]
    variances = [m * (1 - m) / (n + 3) for m, n in zip(means, (visitors_a, visitors_b))]
    chance = NormalDist().cdf((means[1] - means[0]) / math.sqrt(sum(variances)))
    return dict(rate_a=rate_a, rate_b=rate_b, uplift=rate_b / rate_a - 1 if rate_a else math.nan,
                uplift_from=(rate_b - rate_a - z * spread) / rate_a if rate_a else math.nan,
                uplift_to=(rate_b - rate_a + z * spread) / rate_a if rate_a else math.nan,
                p_value=p_value, chance=chance)


def _poisson(rng, rate):
    '''A Poisson draw from random() alone: by Knuth's method up to a rate of 30, and by the normal
    approximation above it.'''
    if rate <= 0:
        return 0
    if rate > 30:
        return max(0, int(round(rate + math.sqrt(rate) * _normal(rng))))
    limit, count, product = math.exp(-rate), 0, rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count


def _normal(rng):
    '''A standard normal draw, by Box-Muller from random() alone.'''
    return math.sqrt(-2 * math.log(1 - rng.random())) * math.cos(2 * math.pi * rng.random())
