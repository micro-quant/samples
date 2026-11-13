'''Shared code for the solar bricks: the sample house's year, hour by hour, and its solar panels
and battery simulated on it. This module has no handle, so the worker doesn't list it as a brick.

The sample house is synthetic: a made-up family home near London (51.5° N) through 2025, hour by
hour, with its electricity use, about 4,000 kWh a year, more in winter, mornings and evenings, and
the sunshine on a south-facing roof at 35°. The sun's height comes from the date and hour, and
each day's cloud cover is random, cloudier in winter, so a kWp of panels makes about 850 kWh a
year. It's generated in code from a fixed seed, using only random.Random's random(), whose sequence
Python keeps the same across versions, so every year is the same and no file ships.

The simulation runs hour by hour: the panels' power goes to the house first, then charges the
battery, then is exported; the house's use beyond the panels' comes from the battery, then the
grid. The battery keeps 90% of what it stores over a round trip, and charges or discharges at
half its capacity an hour at most.
'''
import functools
import math
import random

import numpy as np
import pandas as pd

SEED = 1669
YEAR = 2025
LATITUDE = 51.5
TILT = 35.0
EFFICIENCY = 0.9  # the battery's round trip
LOSSES = 0.86  # the inverter's, the wiring's and the panels' heat
# The house's use in kWh an hour, by hour of the day, before the season
PROFILE = [0.25, 0.22, 0.2, 0.2, 0.2, 0.24, 0.42, 0.62, 0.55, 0.42, 0.38, 0.38, 0.42, 0.38, 0.36, 0.4, 0.52, 0.75,
           0.85, 0.8, 0.7, 0.58, 0.45, 0.32]


@functools.lru_cache(maxsize=1)
def year():
    '''The sample year, one row an hour from 2025-01-01 00:00 UTC: sun (kWh a kWp of panels makes
    in the hour) and use (the house's kWh), as numpy arrays in a dict with the hours.'''
    rng = random.Random(SEED)
    hours = pd.date_range(f'{YEAR}-01-01', f'{YEAR + 1}-01-01', freq='h', inclusive='left', tz='UTC')
    sun, use = np.zeros(len(hours)), np.zeros(len(hours))
    cloud = 0.5
    for day in range(len(hours) // 24):
        date = hours[day * 24]
        season = math.cos(2 * math.pi * (date.dayofyear - 15) / 365)  # 1 in mid-January, -1 in mid-July
        cloud = min(max(0.6 * cloud + 0.4 * (0.5 + 0.15 * season) + 0.25 * (rng.random() - 0.5), 0.05), 0.98)
        heating = 1 + 0.45 * max(season, 0) + 0.1 * season
        for hour in range(24):
            at = day * 24 + hour
            sun[at] = _clear_sky(date.dayofyear, hour + 0.5) * (1 - 0.75 * cloud) * LOSSES
            use[at] = 0.88 * PROFILE[hour] * heating * math.exp(0.25 * _normal(rng))
    return dict(hours=hours, sun=sun, use=use)


def _clear_sky(day_of_year, hour):
    '''The kWh one kWp makes in a clear hour on a south-facing roof at TILT, at LATITUDE, by the
    sun's position: its declination, its hour angle (UTC as solar time), and the beam's angle to
    the panels, with a share of diffuse light.'''
    declination = math.radians(23.45) * math.sin(2 * math.pi * (284 + day_of_year) / 365)
    angle = math.radians(15 * (hour - 12))
    latitude = math.radians(LATITUDE)
    elevation = math.asin(math.sin(latitude) * math.sin(declination)
                          + math.cos(latitude) * math.cos(declination) * math.cos(angle))
    if elevation <= 0:
        return 0.0
    # The beam's angle to a south-facing panel tilted by TILT: as on flat ground at latitude - tilt
    tilted = math.radians(LATITUDE - TILT)
    incidence = (math.sin(tilted) * math.sin(declination) + math.cos(tilted) * math.cos(declination) * math.cos(angle))
    air = 1 / max(math.sin(elevation), 0.05)
    beam = 1.0 * 0.7 ** (air ** 0.678)  # kW a m² through the air
    return max(incidence, 0.0) * beam + 0.1 * beam * (1 + math.cos(math.radians(TILT))) / 2


def simulate(kwp, battery_kwh):
    '''The year with kwp of panels and a battery of battery_kwh: a dict of numpy arrays an hour,
    solar (the panels' kWh), use, to_house (solar used at once), charged, discharged, stored (at
    the hour's end), exported and imported. Kept per process for the same sizes.'''
    return _simulate(round(float(kwp), 3), round(float(battery_kwh), 3))


@functools.lru_cache(maxsize=64)
def _simulate(kwp, battery_kwh):
    data = year()
    solar = data['sun'] * kwp
    use = data['use']
    size = len(use)
    to_house, charged, discharged, stored, exported, imported = (np.zeros(size) for _ in range(6))
    level, rate, keep = 0.0, battery_kwh / 2, math.sqrt(EFFICIENCY)
    for at in range(size):
        direct = min(solar[at], use[at])
        surplus, deficit = solar[at] - direct, use[at] - direct
        into = min(surplus, rate, (battery_kwh - level) / keep) if battery_kwh else 0.0
        level += into * keep
        out = min(deficit, rate, level * keep) if battery_kwh else 0.0
        level -= out / keep if out else 0.0
        to_house[at], charged[at], discharged[at], stored[at] = direct, into, out, level
        exported[at], imported[at] = surplus - into, deficit - out
    return dict(hours=data['hours'], solar=solar, use=use, to_house=to_house, charged=charged, discharged=discharged,
                stored=stored, exported=exported, imported=imported)


def check(kwp, battery_kwh, brick):
    '''Raises ValueError for sizes out of range.'''
    if not 0 <= kwp <= 30:
        raise ValueError(f'{brick}: kwp is {kwp}; give the panels in kWp, from 0 to 30, such as 4.')
    if not 0 <= battery_kwh <= 50:
        raise ValueError(f'{brick}: battery_kwh is {battery_kwh}; give the battery in kWh, from 0 to 50, such as 5.')


def money(run, import_price, export_price):
    '''A dict of the year's bill without panels, the bill with them (imports less exports), and the
    saving, from a simulate() run and prices a kWh.'''
    before = float(run['use'].sum() * import_price)
    after = float(run['imported'].sum() * import_price - run['exported'].sum() * export_price)
    return dict(before=before, after=after, saving=before - after)


def payback(saving, cost):
    '''The years a yearly saving takes to repay a cost; inf when it never does.'''
    return cost / saving if saving > 0 else math.inf


def _normal(rng):
    '''A standard normal draw, by Box-Muller from random() alone.'''
    return math.sqrt(-2 * math.log(1 - rng.random())) * math.cos(2 * math.pi * rng.random())


def costs(kwp, battery_kwh, cost_per_kwp, cost_per_kwh):
    '''What panels and a battery cost to buy and fit.'''
    return kwp * cost_per_kwp + battery_kwh * cost_per_kwh


def check_prices(import_price, export_price, brick):
    '''Raises ValueError for prices out of range.'''
    if not 0 < import_price <= 5:
        raise ValueError(f'{brick}: import_price is {import_price}; give the price of a kWh bought, above 0, such as 0.28.')
    if not 0 <= export_price <= 5:
        raise ValueError(f'{brick}: export_price is {export_price}; give the price of a kWh sold, from 0, such as 0.08.')
