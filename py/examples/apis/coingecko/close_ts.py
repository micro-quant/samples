import pandas as pd
import examples.apis.coingecko.client as coingecko
from datetime import date, timedelta
from typing import List

def handle(coins: List[str], start_date: date, end_date: date, vs_currency: str = 'usd') -> pd.Series:
    '''Returns a timeseries of the daily closing prices of crypto-assets, from CoinGecko.

    Editions: multi-user and single-user. In single-user the browser asks CoinGecko, which
    answers any site.

    Args:
        coins: CoinGecko's ids, such as bitcoin, ethereum or solana; the markets brick lists them.
        start_date, end_date: the first and last day, in UTC, both included. Without a key,
            CoinGecko has the last 365 days only.
        vs_currency: the currency of the prices, such as usd, eur or btc.

    Returns:
        Each day's last price indexed by (timestamp, id), with the coin's id as the id and the
        day at 00:00 UTC as the timestamp; today's is the latest price. Data from CoinGecko's
        public API, which needs no key but allows a few requests a minute; answers are kept for
        an hour.
    '''
    return coingecko.close_ts(coins, start_date, end_date, vs_currency)


brick_kind = 'link'
# Recent days: without a key CoinGecko has the last 365 days only
input_fixtures = dict(coins=['bitcoin', 'ethereum'], start_date=date.today() - timedelta(days=90), end_date=date.today())
