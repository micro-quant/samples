'''Shared code for the staffing bricks: the Erlang C model of a call centre's queue, the sample
week, and how the bricks read a table of intervals. This module has no handle, so the worker
doesn't list it as a brick.

The sample week is synthetic: a made-up call centre's calls per half hour from Monday 2025-06-02
to Sunday 2025-06-08, open from 08:00 to 20:00, with a busy Monday, quiet weekends, a peak in the
late morning and another after lunch, and the agents its roster puts on each half hour: three
shifts on weekdays and two at weekends, the same every weekday. It's generated in code from a
fixed seed, using only random.Random's random(), whose sequence Python keeps the same across
versions, so every run gives the same week and no file ships.

Erlang C models a queue of calls that arrive at random (a Poisson process) and wait for the
first of N agents: with A = calls × handle time / interval length, the traffic in Erlangs, the
chance that a call waits is C(N, A), and the share answered within T seconds is
1 - C(N, A) × exp(-(N - A) × T / handle time).
'''
import math
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

SEED = 1669
START = datetime(2025, 6, 2, 8, tzinfo=timezone.utc)
INTERVAL_SECONDS = 1800
COLUMNS = ['timestamp', 'calls', 'rostered']
# Calls a day, Monday first
DAILY = [2700, 2350, 2250, 2250, 2150, 1150, 700]
# Each half hour's share of a day's calls, from 08:00 to 19:30
PROFILE = [1.6, 2.6, 3.8, 4.9, 5.6, 6.0, 5.9, 5.4, 4.8, 4.4, 4.6, 5.2, 5.5, 5.3, 4.9, 4.5, 4.1, 3.7, 3.3, 2.9,
           2.5, 2.1, 1.6, 1.1]
# (first half hour, last half hour, agents) from 08:00 = 0: a weekday's and a weekend day's shifts
WEEKDAY_SHIFTS = [(0, 16, 20), (3, 19, 20), (8, 23, 16)]
WEEKEND_SHIFTS = [(0, 13, 14), (10, 23, 12)]


def sample_week() -> pd.DataFrame:
    '''The sample week as a DataFrame with the COLUMNS: timestamp (each half hour's start, UTC),
    calls and rostered, the agents the roster puts on that half hour.'''
    rng = random.Random(SEED)
    total = sum(PROFILE)
    rows = []
    for day in range(7):
        shifts = WEEKDAY_SHIFTS if day < 5 else WEEKEND_SHIFTS
        for slot, share in enumerate(PROFILE):
            expected = DAILY[day] * share / total * math.exp(0.08 * _normal(rng))
            rostered = sum(agents for first, last, agents in shifts if first <= slot <= last)
            start = START + timedelta(days=day, seconds=slot * INTERVAL_SECONDS)
            rows.append((start, _poisson(rng, expected), rostered))
    return pd.DataFrame(rows, columns=COLUMNS)


def intervals(table: pd.DataFrame) -> pd.DataFrame:
    '''A table of intervals as the bricks use it: timestamp as UTC, sorted, and calls and rostered
    as floats.'''
    missing = [col for col in COLUMNS if col not in table.columns]
    if missing:
        raise KeyError(f'staffing: intervals has no column {missing}; it needs {COLUMNS}, one row per half hour, '
                       'as staffing.sample_week gives.')
    out = pd.DataFrame({
        'timestamp': pd.to_datetime(table['timestamp'], utc=True),
        'calls': pd.to_numeric(table['calls'], errors='coerce').fillna(0.0).astype(float),
        'rostered': pd.to_numeric(table['rostered'], errors='coerce').fillna(0.0).astype(float),
    })
    return out.sort_values('timestamp', kind='stable').reset_index(drop=True)


def check(aht, answer_seconds, service_level, shrinkage, brick):
    '''Raises ValueError for inputs out of range.'''
    if aht <= 0:
        raise ValueError(f'{brick}: aht is {aht}; the average handle time must be more than 0 seconds.')
    if answer_seconds < 0:
        raise ValueError(f'{brick}: answer_seconds is {answer_seconds}; it must be 0 or more.')
    if not 0 < service_level < 100:
        raise ValueError(f'{brick}: service_level is {service_level}; give a % between 0 and 100, such as 80.')
    if not 0 <= shrinkage < 100:
        raise ValueError(f'{brick}: shrinkage is {shrinkage}; give a % from 0 up to, not including, 100, such as 30.')


def traffic(calls, aht):
    '''The traffic in Erlangs of `calls` in an interval: the agents the calls would keep busy.'''
    return calls * aht / INTERVAL_SECONDS


def erlang_c(agents, erlangs):
    '''The chance that a call waits, with `agents` answering `erlangs` of traffic: 1 when they
    can't keep up.'''
    if erlangs <= 0:
        return 0.0
    if agents <= erlangs:
        return 1.0
    blocked = 1.0  # Erlang B, by its recursion, which stays stable for any number of agents
    for k in range(1, int(agents) + 1):
        blocked = erlangs * blocked / (k + erlangs * blocked)
    return agents * blocked / (agents - erlangs * (1 - blocked))


def service(agents, erlangs, aht, answer_seconds):
    '''(the share of calls answered within answer_seconds in %, the average speed of answer in
    seconds, the agents' occupancy in %) for `agents` on the phones.'''
    if erlangs <= 0:
        return 100.0, 0.0, 0.0
    if agents <= erlangs:
        return 0.0, math.inf, 100.0
    waits = erlang_c(agents, erlangs)
    level = (1 - waits * math.exp(-(agents - erlangs) * answer_seconds / aht)) * 100
    return level, waits * aht / (agents - erlangs), erlangs / agents * 100


def needed(erlangs, aht, answer_seconds, service_level):
    '''The fewest agents on the phones that answer service_level % of calls within
    answer_seconds.'''
    agents = max(0, math.floor(erlangs))
    while service(agents, erlangs, aht, answer_seconds)[0] < service_level:
        agents += 1
    return agents


def model(table, aht, answer_seconds, service_level, shrinkage):
    '''Each interval of `table` with its traffic, the agents required on the phones and on the
    roster, the agents the roster puts on the phones, and its service level, speed of answer and
    occupancy with them.'''
    rows = intervals(table)
    available = 1 - shrinkage / 100
    erlangs = traffic(rows['calls'], aht)
    phones = [needed(a, aht, answer_seconds, service_level) for a in erlangs]
    rows['erlangs'] = erlangs
    rows['required'] = [math.ceil(n / available - 1e-9) for n in phones]
    rows['on_phones'] = np.floor(rows['rostered'] * available + 1e-9)
    measured = [service(n, a, aht, answer_seconds) for n, a in zip(rows['on_phones'], erlangs)]
    rows['service_level'] = [level for level, _, _ in measured]
    rows['asa_seconds'] = [asa for _, asa, _ in measured]
    rows['occupancy'] = [busy for _, _, busy in measured]
    return rows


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
