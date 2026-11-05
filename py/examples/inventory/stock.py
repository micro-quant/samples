'''Shared code for the inventory bricks: the sample demand history, how the bricks read a history,
and the arithmetic of a reorder-point policy. This module has no handle, so the worker doesn't list
it as a brick.

The sample is synthetic: a made-up hardware store's 50 products (SKUs) and the units of each it
sold every day of 2025. Each product has a made-up unit cost, a mean daily demand and a supplier's
lead time; its days vary by weekday (Saturdays busier, Sundays quieter), by season (paint in
spring, bulbs in winter, power tools before Christmas) and at random. It's generated in code from
a fixed seed, using only random.Random's random(), whose sequence Python keeps the same across
versions, so every run gives the same history and no file ships.
'''
import functools
import math
import random
from datetime import date, timedelta
from statistics import NormalDist

import numpy as np
import pandas as pd

import examples.utils.df.read_csv as read_csv

SAMPLE = 'sample'
SEED = 1669
YEAR = 2025
COLUMNS = ['date', 'sku', 'product', 'category', 'units', 'unit_cost', 'lead_time_days']
EPOCH = pd.Timestamp('2000-01-01', tz='UTC')

# (product, category, unit cost, mean units a day, lead time in days)
PRODUCTS = [
    ('Wood screws 4x40, box of 200', 'Fasteners', 6.50, 38, 7),
    ('Drywall screws 3.5x35, box of 500', 'Fasteners', 9.80, 22, 7),
    ('Hex bolts M8x60, box of 50', 'Fasteners', 12.40, 3, 10),
    ('Wall plugs 6 mm, box of 100', 'Fasteners', 3.20, 15, 7),
    ('Nails 50 mm, 1 kg', 'Fasteners', 4.10, 9, 7),
    ('Washers M8, box of 100', 'Fasteners', 3.90, 2.5, 10),
    ('Cable ties 200 mm, pack of 100', 'Fasteners', 2.80, 12.5, 14),
    ('Masonry anchors M10, box of 25', 'Fasteners', 14.50, 1.5, 10),
    ('Claw hammer 16 oz', 'Hand tools', 11.00, 2, 21),
    ('Screwdriver set, 6 pieces', 'Hand tools', 14.00, 2.5, 21),
    ('Tape measure 5 m', 'Hand tools', 6.20, 4.5, 21),
    ('Spirit level 600 mm', 'Hand tools', 13.50, 1, 21),
    ('Utility knife', 'Hand tools', 4.80, 4, 21),
    ('Adjustable wrench 250 mm', 'Hand tools', 12.00, 1, 28),
    ('Hacksaw 300 mm', 'Hand tools', 9.50, 0.75, 28),
    ('Pliers set, 3 pieces', 'Hand tools', 16.00, 1.25, 28),
    ('Work gloves, pair', 'Hand tools', 3.50, 10, 14),
    ('Safety glasses', 'Hand tools', 4.20, 3.5, 14),
    ('Cordless drill 18 V', 'Power tools', 68.00, 11, 28),
    ('Impact driver 18 V', 'Power tools', 74.00, 5, 28),
    ('Angle grinder 125 mm', 'Power tools', 39.00, 1.25, 28),
    ('Jigsaw 650 W', 'Power tools', 45.00, 0.6, 28),
    ('Random orbit sander 125 mm', 'Power tools', 42.00, 0.5, 28),
    ('Battery 18 V 4 Ah', 'Power tools', 49.00, 9, 21),
    ('Circular saw 1400 W', 'Power tools', 85.00, 0.4, 35),
    ('LED bulb E27 9 W', 'Electrical', 2.40, 22.5, 10),
    ('Extension lead 4-way 2 m', 'Electrical', 7.50, 4.5, 14),
    ('Cable 2.5 mm², 50 m', 'Electrical', 42.00, 6, 10),
    ('Light switch, white', 'Electrical', 2.90, 7, 10),
    ('Double socket, white', 'Electrical', 4.30, 8, 10),
    ('Junction box', 'Electrical', 3.10, 3, 10),
    ('Electrical tape, pack of 10', 'Electrical', 5.60, 3.5, 10),
    ('Smoke alarm', 'Electrical', 9.90, 2.5, 14),
    ('PTFE tape, pack of 10', 'Plumbing', 3.40, 5, 7),
    ('Copper pipe 15 mm, 3 m', 'Plumbing', 14.80, 14, 7),
    ('Compression elbow 15 mm', 'Plumbing', 1.90, 14, 7),
    ('Basin mixer tap', 'Plumbing', 38.00, 0.75, 21),
    ('Silicone sealant, white', 'Plumbing', 4.60, 9.5, 7),
    ('Isolating valve 15 mm', 'Plumbing', 3.80, 4.5, 7),
    ('Waste trap 40 mm', 'Plumbing', 5.20, 2, 14),
    ('Shower hose 1.5 m', 'Plumbing', 7.90, 1.5, 14),
    ('Emulsion paint white, 10 l', 'Paint', 32.00, 26, 5),
    ('Gloss paint white, 750 ml', 'Paint', 11.50, 4, 5),
    ('Masking tape 25 mm', 'Paint', 2.60, 17.5, 7),
    ('Paint roller kit', 'Paint', 8.90, 4.5, 10),
    ('Brush set, 5 pieces', 'Paint', 7.40, 3.5, 10),
    ('Dust sheet 3.6x2.7 m', 'Paint', 3.30, 4, 10),
    ('Wood filler 250 g', 'Paint', 4.70, 2.5, 7),
    ('Primer, 2.5 l', 'Paint', 18.50, 2, 5),
    ('Sandpaper assorted, pack of 20', 'Paint', 5.90, 5, 10),
]
# category -> (the day of the year demand peaks on, how far it swings around its mean)
SEASONS = {'Fasteners': (150, 0.2), 'Hand tools': (160, 0.15), 'Power tools': (350, 0.45), 'Electrical': (15, 0.25),
           'Plumbing': (30, 0.1), 'Paint': (125, 0.4)}
WEEKDAYS = [1.0, 0.95, 0.95, 1.0, 1.1, 1.35, 0.65]  # Monday first


def generate(year=YEAR) -> pd.DataFrame:
    '''The sample history as a DataFrame with the COLUMNS, one row per product and day: date
    (text, 2025-01-01), sku (SKU-001 to SKU-050), product, category, units sold, unit_cost and
    lead_time_days.'''
    rng = random.Random(SEED)
    first = date(year, 1, 1)
    days = [first + timedelta(days=n) for n in range((date(year + 1, 1, 1) - first).days)]
    rows = []
    for number, (product, category, cost, mean, lead) in enumerate(PRODUCTS, start=1):
        noise = 0.15 + 0.3 * rng.random()  # how much its days vary beyond chance
        peak, swing = SEASONS[category]
        for day in days:
            season = 1 + swing * math.cos((day.timetuple().tm_yday - peak) / 365 * 2 * math.pi)
            rate = mean * WEEKDAYS[day.weekday()] * season * math.exp(noise * _normal(rng) - noise * noise / 2)
            rows.append((day.isoformat(), f'SKU-{number:03d}', product, category, _poisson(rng, rate), cost, lead))
    return pd.DataFrame(rows, columns=COLUMNS)


def history(source=SAMPLE) -> pd.DataFrame:
    '''The demand history the bricks read, one row per SKU and day, sorted by SKU and date, with
    date as UTC midnights, sku and product as text, units and unit_cost as floats and
    lead_time_days as an int. `source` is "sample" for the sample history, or the name or http(s)
    URL of a CSV file, as utils.df.read_csv reads, with the columns date, sku, units, unit_cost and
    lead_time_days, and optionally product and category; the last unit cost and lead time of each
    SKU count. Kept per process, so the bricks of one dagboard read it once; don't change what it
    returns.'''
    return _history((source or SAMPLE).strip())


@functools.lru_cache(maxsize=4)
def _history(source):
    frame = generate() if source == SAMPLE else read_csv.handle(source)
    missing = [col for col in ['date', 'sku', 'units', 'unit_cost', 'lead_time_days'] if col not in frame.columns]
    if missing:
        raise KeyError(f'inventory: the history has no column {missing}; it needs date, sku, units, unit_cost and '
                       'lead_time_days, one row per SKU and day.')
    out = pd.DataFrame({
        'date': pd.to_datetime(frame['date'], utc=True).dt.normalize(),
        'sku': frame['sku'].astype(str),
        'product': frame['product'].astype(str) if 'product' in frame.columns else frame['sku'].astype(str),
        'category': frame['category'].astype(str) if 'category' in frame.columns else '',
        'units': pd.to_numeric(frame['units'], errors='coerce').fillna(0.0).astype(float),
        'unit_cost': pd.to_numeric(frame['unit_cost'], errors='coerce').astype(float),
        'lead_time_days': pd.to_numeric(frame['lead_time_days'], errors='coerce').fillna(0).astype(int),
    })
    return out.sort_values(['sku', 'date'], kind='stable').reset_index(drop=True)


def policies(table, service_level, holding_rate, order_cost) -> pd.DataFrame:
    '''Each SKU's reorder-point policy and ABC class, sorted by annual value, highest first, as
    inventory.policy describes them.'''
    z = z_score(service_level)
    if holding_rate <= 0:
        raise ValueError(f'inventory: holding_rate is {holding_rate}; it must be more than 0, in % of the unit cost '
                         'a year.')
    if order_cost < 0:
        raise ValueError(f'inventory: order_cost is {order_cost}; it must be 0 or more.')
    days = table.groupby('sku')['date'].agg(['min', 'max'])
    span = ((days['max'] - days['min']).dt.days + 1).clip(lower=1)
    grouped = table.groupby('sku', sort=False)
    last = grouped[['product', 'category', 'unit_cost', 'lead_time_days']].last()
    out = pd.DataFrame({
        'product': last['product'],
        'category': last['category'],
        'annual_units': grouped['units'].sum() * 365 / span,
        'unit_cost': last['unit_cost'],
        'daily_mean': grouped['units'].mean(),
        'daily_sd': grouped['units'].std(ddof=1).fillna(0.0),
        'lead_time_days': last['lead_time_days'],
    })
    out['annual_value'] = out['annual_units'] * out['unit_cost']
    out = out.sort_values('annual_value', ascending=False, kind='stable')
    total = out['annual_value'].sum()
    share = out['annual_value'] / total * 100 if total > 0 else out['annual_value'] * 0.0
    before = share.cumsum() - share
    out['value_share'] = share
    out['cumulative_share'] = share.cumsum()
    out['class'] = np.where(before < 80, 'A', np.where(before < 95, 'B', 'C'))
    # Stock is reviewed once a day, so the reorder point covers at least the next day, even with
    # same-day delivery or a blank lead time
    lead = out['lead_time_days'].clip(lower=1)
    out['safety_stock'] = np.ceil(z * out['daily_sd'] * np.sqrt(lead))
    out['reorder_point'] = np.ceil(out['daily_mean'] * lead + out['safety_stock'])
    holding = holding_rate / 100 * out['unit_cost']
    out['order_quantity'] = np.maximum(1.0, np.round(np.sqrt(2 * out['annual_units'] * order_cost / holding)))
    return out.rename_axis('sku').reset_index()


def z_score(service_level):
    '''The standard normal quantile of a service level in %, such as 1.645 for 95.'''
    if not 50 <= service_level < 100:
        raise ValueError(f'inventory: service_level is {service_level}; give a % from 50 up to, not including, 100, '
                         'such as 95.')
    return NormalDist().inv_cdf(service_level / 100)


def pick(table, sku):
    '''The SKU to show: `sku` when given, else the one of highest annual value.'''
    sku = (sku or '').strip()
    known = table['sku'].unique()
    if not sku:
        values = (table['units'] * table['unit_cost']).groupby(table['sku']).sum()
        return str(values.idxmax())
    if sku not in known:
        raise ValueError(f'inventory: the history has no SKU {sku!r}; its SKUs run from {min(known)} to {max(known)}.')
    return sku


def points(values, ids) -> pd.Series:
    '''values as a series for a chart's points: the i-th on day i after EPOCH, with its id.'''
    values = np.asarray(values, dtype=float)
    index = pd.MultiIndex.from_arrays(
        [EPOCH + pd.to_timedelta(np.arange(len(values)), unit='D'), list(ids)], names=['timestamp', 'id'])
    return pd.Series(values, index=index)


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
