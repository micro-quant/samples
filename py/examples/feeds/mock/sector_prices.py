import datetime
from typing import TypedDict

import numpy as np
import pandas as pd

# Each sector's code, which starts its stocks' ids, and the range of its stocks' sensitivity to the
# market: utilities and gold miners move little with it, technology much
SECTORS = {
    'Banks': ('BNK', (0.9, 1.2)),
    'Energy': ('NRG', (0.7, 1.0)),
    'Technology': ('TEC', (1.1, 1.4)),
    'Health care': ('HLT', (0.6, 0.8)),
    'Utilities': ('UTL', (0.3, 0.5)),
    'Gold miners': ('GLD', (-0.1, 0.1)),
}
# The days the model runs over: an input's range picks from them, so a day's prices don't depend on it
FIRST = pd.Timestamp('2023-01-02', tz='UTC')
LAST = pd.Timestamp('2025-12-31', tz='UTC')
# A stress, when the market moves three times as much, so stocks move together more
STRESS = (pd.Timestamp('2025-03-03', tz='UTC'), pd.Timestamp('2025-06-30', tz='UTC'))
MARKET, SECTOR, OWN = 0.008, 0.009, 0.011


class SectorPrices(TypedDict):
    prices: pd.Series
    sectors: pd.DataFrame


def handle(per_sector: int = 3, start_date: datetime.date = None, end_date: datetime.date = None,
           seed: int = 1618) -> SectorPrices:
    '''
    Daily closing prices of a made-up basket of stocks in six sectors, from a factor model, for
    samples that analyse how stocks move together, such as their correlations and the tree of
    the closest ones.

    Each weekday, a stock's return is its sensitivity to the market times the market's move,
    plus its sector's move, plus a move of its own, each drawn at random from a normal
    distribution. So stocks of a sector move together more than with the others; utilities
    and gold miners move little with the market; and from March to June 2025 the market moves
    three times as much, so every stock moves with the others more, as in a crisis.

    Args:
        per_sector: how many stocks each sector has, from 1 to 10; 3 when left empty, 18 stocks.
        start_date: the first day, from 2 January 2023, the default.
        end_date: the last day, to 31 December 2025, the default.
        seed: the seed of the random draws. The same seed gives the same prices, whatever the
            dates; 1618 when left empty.

    Returns:
        prices: closing prices indexed by (timestamp, id), on weekdays, with ids such as "BNK1"
            and "TEC2": each sector's code and the stock's number in it.
        sectors: each stock's id and its sector's name, such as "Banks", in the order of prices.
    '''
    if not 1 <= per_sector <= 10:
        raise ValueError(f'sector_prices: per_sector is {per_sector}; it must be from 1 to 10.')
    if seed is not None and seed < 0:
        raise ValueError(f'sector_prices: seed is {seed}; give 0 or more.')
    start = FIRST if start_date is None else max(FIRST, _day(start_date))
    end = LAST if end_date is None else min(LAST, _day(end_date))
    if start > end:
        raise ValueError(f'sector_prices: there are no days from {start_date} to {end_date}, '
                         f'which must overlap {FIRST.date()} to {LAST.date()}.')
    days = pd.bdate_range(FIRST, LAST)
    # Every stock of the largest basket is drawn, so a stock's prices don't depend on per_sector
    rng = np.random.default_rng(seed)
    stressed = np.where((days >= STRESS[0]) & (days <= STRESS[1]), 3.0, 1.0)
    market = rng.normal(0.0003, MARKET, len(days)) * stressed
    ids, sectors, returns = [], [], []
    for name, (code, (low, high)) in SECTORS.items():
        sector = rng.normal(0, SECTOR, len(days))
        betas = rng.uniform(low, high, 10)
        own = rng.normal(0.0001, OWN, (10, len(days)))
        for n in range(per_sector):
            ids.append(f'{code}{n + 1}')
            sectors.append(name)
            returns.append(betas[n] * market + sector + own[n])
    # Each stock's first price, by its sector and its number in it
    starts = rng.uniform(20, 200, (len(SECTORS), 10))[:, :per_sector].ravel()
    wide = pd.DataFrame(np.round(starts[:, None] * np.cumprod(1 + np.array(returns), axis=1), 2).T, index=days, columns=ids)
    wide = wide.loc[start:end]
    prices = wide.rename_axis(index='timestamp', columns='id').stack()
    return SectorPrices(prices=prices.astype(float), sectors=pd.DataFrame({'id': ids, 'sector': sectors}))


def _day(value) -> pd.Timestamp:
    day = pd.Timestamp(value)
    return day.tz_localize('UTC') if day.tz is None else day.tz_convert('UTC')


input_fixtures = dict(per_sector=2, start_date=datetime.date(2025, 1, 1), end_date=datetime.date(2025, 1, 31))
