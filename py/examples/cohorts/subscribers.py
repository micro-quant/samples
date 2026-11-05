'''Shared code for the cohort bricks: the sample subscribers, how the bricks read a table of
subscribers, retention by month since signup, and customer lifetime value (CLV). This module has
no handle, so the worker doesn't list it as a brick.

The sample is synthetic: the subscribers of a made-up language-learning app who signed up from
January 2024 to December 2025, each with the channel that brought them, their plan, and how many
months they paid before cancelling, as of the end of 2025. Most cancellations come in the first
months; subscribers from social ads cancel more and referred ones less, and Premium keeps its
subscribers longer. Each channel has a made-up cost of acquiring a subscriber. It's generated in
code from a fixed seed, using only random.Random's random(), whose sequence Python keeps the same
across versions, so every run gives the same subscribers and no file ships.

A subscriber's months count the months paid, the first included; one still subscribed at the end
is censored: they paid that many so far. Retention after k months is the share of a group still
subscribed k months after signing up, among those who signed up at least k months before the end.
'''
import functools
import math
import random

import pandas as pd

from examples.utils.df import read_csv

SAMPLE = 'sample'
SEED = 1669
FIRST = pd.Timestamp('2024-01-01', tz='UTC')
COHORTS = 24
END = pd.Timestamp('2025-12-31', tz='UTC')
COLUMNS = ['customer', 'signup', 'channel', 'plan', 'price', 'months', 'active']
ALL = 'All channels'
# channel -> (share of signups, churn multiplier, cost of acquiring a subscriber)
CHANNELS = {'Search': (0.35, 1.0, 38.0), 'Social': (0.30, 1.35, 26.0), 'Referral': (0.15, 0.7, 15.0),
            'Partners': (0.20, 1.1, 45.0)}
# plan -> (share, monthly price, churn multiplier)
PLANS = {'Basic': (0.6, 8.99, 1.1), 'Premium': (0.4, 14.99, 0.85)}
SEASONS = [1.45, 1.15, 1.0, 0.95, 0.9, 0.8, 0.75, 0.8, 1.05, 1.0, 0.95, 0.85]
HORIZON = 60  # months a CLV counts


def generate() -> pd.DataFrame:
    '''The sample subscribers, with the COLUMNS: customer (C00001, ...), signup (the month's first
    day, UTC), channel, plan, price (a month, in euros), months (paid so far, or before
    cancelling) and active (1 when still subscribed at the end of 2025).'''
    rng = random.Random(SEED)
    rows = []
    for cohort in range(COHORTS):
        signup = FIRST + pd.DateOffset(months=cohort)
        age = COHORTS - cohort  # months paid by the end if never cancelled
        for _ in range(_poisson(rng, 520 * 1.025 ** cohort * SEASONS[signup.month - 1])):
            channel = _choose(rng, {name: share for name, (share, _, _) in CHANNELS.items()})
            plan = _choose(rng, {name: share for name, (share, _, _) in PLANS.items()})
            factor = CHANNELS[channel][1] * PLANS[plan][2]
            months = 1
            while months < age and rng.random() >= _churn(months) * factor:
                months += 1
            active = int(months == age)  # paid every month so far
            rows.append((f'C{len(rows) + 1:05d}', signup, channel, plan, PLANS[plan][1], months, active))
    return pd.DataFrame(rows, columns=COLUMNS)


def _churn(month):
    '''The base chance of cancelling at the renewal after `month` months paid.'''
    return [0.22, 0.14, 0.10, 0.08, 0.07][month - 1] if month <= 5 else max(0.045, 0.07 * 0.96 ** (month - 5))


def subscribers(source=SAMPLE) -> pd.DataFrame:
    '''The subscribers the bricks read, one row each, with signup as the UTC first of its month,
    channel and plan as text, price as a float, months and active as ints. `source` is "sample"
    for the sample subscribers, or the name or http(s) URL of a CSV file, as utils.df.read_csv
    reads, with the columns signup, channel, months and active, and optionally plan and price.
    Its column observed is the months from each signup month to the last signup month in the
    table, both counted, the most anyone could have paid. Kept per process, so the bricks of one dagboard read it once; don't change what it returns.'''
    return _subscribers((source or SAMPLE).strip())


@functools.lru_cache(maxsize=4)
def _subscribers(source):
    frame = generate() if source == SAMPLE else read_csv.handle(source)
    missing = [col for col in ['signup', 'channel', 'months', 'active'] if col not in frame.columns]
    if missing:
        raise KeyError(f'cohorts: the subscribers have no column {missing}; they need signup, channel, months and '
                       'active, one row per subscriber, and optionally plan and price.')
    out = pd.DataFrame({
        'signup': pd.to_datetime(frame['signup'], utc=True).dt.tz_localize(None).dt.to_period('M').dt.to_timestamp()
                    .dt.tz_localize('UTC'),
        'channel': frame['channel'].astype(str),
        'plan': frame['plan'].astype(str) if 'plan' in frame.columns else 'All',
        'price': pd.to_numeric(frame['price'], errors='coerce').astype(float) if 'price' in frame.columns else math.nan,
        'months': pd.to_numeric(frame['months'], errors='coerce').fillna(1).astype(int).clip(lower=1),
        'active': pd.to_numeric(frame['active'], errors='coerce').fillna(0).astype(int),
    })
    last = out['signup'].max()
    out['observed'] = ((last.year - out['signup'].dt.year) * 12 + last.month - out['signup'].dt.month + 1).astype(int)
    return out.reset_index(drop=True)


def pick(table, channel):
    '''The rows of `channel`, all of them when it's empty or ALL; KeyError for a channel not in
    the table.'''
    name = (channel or '').strip()
    if not name or name == ALL:
        return table
    if name not in set(table['channel']):
        raise KeyError(f'cohorts: no channel {name!r}; the channels are {sorted(set(table["channel"]))}.')
    return table[table['channel'] == name]


def retention(table, months):
    '''A list of the share still subscribed after 0 to `months` months, in %, among those observed
    that long (k months after signing up: paid more than k months, or paid k and still active),
    NaN where nobody was observed that long.'''
    observed = table['observed']
    out = []
    for k in range(months + 1):
        seen = table[observed > k]
        out.append(float((seen['months'] > k).mean() * 100) if len(seen) else math.nan)
    return out


def survival(table, horizon=HORIZON):
    '''The chance a subscriber pays month k, for k from 0 to horizon - 1, by the Kaplan-Meier
    estimate of each renewal's chance over everyone at risk then; past the last renewal with 30
    at risk, the average churn of the six renewals before it continues.'''
    months, active = table['months'].to_numpy(), table['active'].to_numpy()
    hazards = []
    for k in range(1, horizon):
        at_risk = (months >= k).sum() - ((months == k) & (active == 1)).sum()
        if at_risk < 30:
            break
        hazards.append(((months == k) & (active == 0)).sum() / at_risk)
    if not hazards:
        raise ValueError('cohorts: too few subscribers to estimate their retention; give at least 30.')
    tail = sum(hazards[-6:]) / len(hazards[-6:])
    hazards += [tail] * (horizon - 1 - len(hazards))
    out, share = [1.0], 1.0
    for hazard in hazards:
        share *= 1 - hazard
        out.append(share)
    return out


def value(table, margin, discount):
    '''A dict of a group's arpu (its mean monthly price), lifetime (expected months paid, within
    HORIZON), clv (margin × arpu × the chance of paying each month, discounted at `discount` a
    year) and survival (survival()'s list).'''
    chances = survival(table)
    arpu = float(table['price'].mean()) if table['price'].notna().any() else 0.0
    monthly = (1 + discount) ** (1 / 12) - 1
    clv = sum(margin * arpu * chance / (1 + monthly) ** k for k, chance in enumerate(chances))
    return dict(arpu=arpu, lifetime=sum(chances), clv=clv, survival=chances)


def check(margin, discount, brick):
    '''Raises ValueError for inputs out of range.'''
    if not 0 < margin <= 100:
        raise ValueError(f'{brick}: margin is {margin}; give the gross margin in %, above 0 and up to 100.')
    if not 0 <= discount <= 100:
        raise ValueError(f'{brick}: discount is {discount}; give a yearly rate in %, from 0 to 100.')


def _choose(rng, weights):
    draw = rng.random() * sum(weights.values())
    for name, weight in weights.items():
        draw -= weight
        if draw < 0:
            return name
    return name


def _poisson(rng, rate):
    '''A Poisson draw from random() alone: by Knuth's method up to a rate of 30, and by the normal
    approximation above it.'''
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
