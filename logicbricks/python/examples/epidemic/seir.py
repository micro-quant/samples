'''Shared code for the epidemic bricks: the SIR and SEIR models, the sample outbreak, and fitting a
model to reported cases. This module has no handle, so the worker doesn't list it as a brick.

SEIR splits a population into the susceptible (S), the exposed, infected but not yet infectious
(E), the infectious (I) and the removed, recovered or dead (R). Each day, beta × S × I / N of the
susceptible are infected, a share sigma of the exposed become infectious (1 / sigma days of
incubation) and a share gamma of the infectious are removed (1 / gamma days infectious). SIR
leaves out E: the infected are infectious at once. R0 = beta / gamma is how many people one case
infects in a population with no immunity; an intervention, such as distancing, multiplies beta by
1 - its effect from its day on. The population is the bricks' population input, a million by
default, as in the sample.

The sample outbreak is synthetic: an SEIR epidemic in a made-up city of a million people from
2025-02-01, started by 100 infections, with an R0 of 2.8, 5 days of incubation and 7 infectious,
and distancing from 2025-03-23 that cut transmission by 65%. A quarter of the cases are reported,
a day's count varying at random. It's generated in code from a fixed seed, using only
random.Random's random(), whose sequence Python keeps the same across versions, so every run gives
the same outbreak and no file ships.
'''
import functools
import math
import random

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

SEED = 1669
POPULATION = 1_000_000  # the sample city's, and the bricks' default
MIN_POPULATION = 1_000
START = pd.Timestamp('2025-02-01', tz='UTC')
DAYS = 150
INCUBATION = 5.0
INFECTIOUS = 7.0
INTERVENTION = pd.Timestamp('2025-03-23', tz='UTC')
TRUTH = dict(r0=2.8, effect=0.65, seeds=100.0, reported=0.25)
MODELS = ('SEIR', 'SIR')
STEPS = 2  # Runge-Kutta steps a day
COMPARTMENTS = ['Susceptible', 'Exposed', 'Infectious', 'Removed']


def run(model, r0, effect, day, seeds, days, population=POPULATION):
    '''`model` (SEIR or SIR) in `population` people over `days` days from `seeds` infected on day 0,
    with an intervention of `effect` (0 to 1) from `day` on, by Runge-Kutta with STEPS steps a day:
    a list of each day's new cases, those that become infectious, and a list of each day's end
    state, (S, E, I, R).'''
    gamma, sigma, n = 1 / INFECTIOUS, 1 / INCUBATION, float(population)
    seir = model == 'SEIR'
    s, e, i = n - seeds, (seeds if seir else 0.0), (0.0 if seir else seeds)
    h = 1 / STEPS

    def change(s, e, i, beta):
        infected = beta * s * i / n
        if seir:
            return -infected, infected - sigma * e, sigma * e - gamma * i, sigma * e
        return -infected, 0.0, infected - gamma * i, infected

    cases, states = [], []
    for today in range(days):
        beta = r0 * gamma * (1 - effect if day is not None and today >= day else 1.0)
        new = 0.0
        for _ in range(STEPS):
            a = change(s, e, i, beta)
            b = change(s + h / 2 * a[0], e + h / 2 * a[1], i + h / 2 * a[2], beta)
            c = change(s + h / 2 * b[0], e + h / 2 * b[1], i + h / 2 * b[2], beta)
            d = change(s + h * c[0], e + h * c[1], i + h * c[2], beta)
            s += h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
            e += h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
            i += h / 6 * (a[2] + 2 * b[2] + 2 * c[2] + d[2])
            new += h / 6 * (a[3] + 2 * b[3] + 2 * c[3] + d[3])
        cases.append(new)
        states.append((s, e, i, n - s - e - i))
    return cases, states


def sample() -> pd.DataFrame:
    '''The sample outbreak: date (UTC midnight) and cases, the cases reported each day.'''
    rng = random.Random(SEED)
    cases, _ = run('SEIR', TRUTH['r0'], TRUTH['effect'], (INTERVENTION - START).days, TRUTH['seeds'], DAYS)
    reported = [_poisson(rng, TRUTH['reported'] * new * math.exp(0.15 * _normal(rng))) for new in cases]
    return pd.DataFrame({'date': START + pd.to_timedelta(np.arange(DAYS), unit='D'), 'cases': reported})


def daily(cases: pd.DataFrame) -> pd.DataFrame:
    '''A table of daily cases as the bricks use it: date as UTC midnights, sorted, one row a day
    from the first to the last (missing days 0), and cases as floats.'''
    missing = [col for col in ['date', 'cases'] if col not in cases.columns]
    if missing:
        raise KeyError(f'epidemic: cases has no column {missing}; it needs date and cases, one row a day, as '
                       'epidemic.sample_outbreak gives.')
    out = pd.DataFrame({'date': pd.to_datetime(cases['date'], utc=True).dt.normalize(),
                        'cases': pd.to_numeric(cases['cases'], errors='coerce').fillna(0.0).astype(float)})
    out = out.groupby('date')['cases'].sum()
    if len(out) < 14:
        raise ValueError(f'epidemic: cases has {len(out)} days; give at least 14 to fit a model.')
    every = pd.date_range(out.index.min(), out.index.max(), freq='D', name='date')
    return out.reindex(every, fill_value=0.0).reset_index()


def intervention_day(table, intervention):
    '''The day of the outbreak, from 0, that `intervention` falls on, a date or datetime; None
    for no intervention or one outside the cases' days.'''
    if intervention is None:
        return None
    when = pd.Timestamp(intervention)
    when = (when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')).normalize()
    day = (when - table['date'].iloc[0]).days
    return day if 0 < day < len(table) else None


def check(model, reported, brick, population=POPULATION):
    '''Raises ValueError for inputs out of range.'''
    if population is None or not population >= MIN_POPULATION:
        raise ValueError(f'{brick}: population is {population}; give the people the outbreak is in, '
                         f'{MIN_POPULATION:,} or more.')
    if model not in MODELS:
        raise ValueError(f'{brick}: model is {model!r}; give SEIR or SIR.')
    if not 0 < reported <= 100:
        raise ValueError(f'{brick}: reported is {reported}; give the % of infections reported, above 0 and up to 100.')


def fit(table, model, day, reported, population=POPULATION):
    '''The model fitted to the daily cases in `population` people by least squares on
    log(1 + cases), with the share of infections reported fixed at `reported` (0 to 1): a dict of
    r0, effect (0 without an intervention), seeds and rmse, the fit's root mean squared error on
    log(1 + cases).'''
    return dict(_fit(tuple(table['cases']), model, day, reported, float(population)))


@functools.lru_cache(maxsize=16)
def _fit(cases, model, day, reported, population):
    days = len(cases)
    target = np.log1p(np.asarray(cases))
    with_effect = day is not None

    def residuals(params):
        r0, effect, seeds = params if with_effect else (params[0], 0.0, params[1])
        new, _ = run(model, r0, effect, day, seeds, days, population)
        return np.log1p(reported * np.asarray(new)) - target

    start = [2.0, 0.3, 10.0] if with_effect else [2.0, 10.0]
    low = [0.5, 0.0, 0.1] if with_effect else [0.5, 0.1]
    most = min(100000.0, population / 10)  # the infections on the first day
    high = [10.0, 0.95, most] if with_effect else [10.0, most]
    result = least_squares(residuals, start, bounds=(low, high), x_scale=[1, 0.1, 10] if with_effect else [1, 10])
    r0, effect, seeds = result.x if with_effect else (result.x[0], 0.0, result.x[1])
    return (('r0', float(r0)), ('effect', float(effect)), ('seeds', float(seeds)),
            ('rmse', float(np.sqrt(np.mean(result.fun ** 2)))))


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
