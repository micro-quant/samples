import logging
from datetime import datetime, time, timedelta, timezone
from urllib.parse import quote

import pandas as pd

from examples.apis.series import from_records
from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# CoinGecko's public API: no account or key, and browsers may call it. Without a key it allows a few
# requests a minute and prices from the last HISTORY_DAYS days only.
BASE_URL = 'https://api.coingecko.com/api/v3'
HISTORY_DAYS = 365
DAY_MS = 86400 * 1000

_web = web.Client('CoinGecko', BASE_URL, ttl=3600)


def _seconds(day):
    return int(datetime.combine(day, time(), tzinfo=timezone.utc).timestamp())


def close_ts(coins, start_date, end_date, vs_currency='usd') -> pd.Series:
    ids = list(dict.fromkeys(c.strip().lower() for c in coins or [] if c and c.strip()))
    if not ids:
        raise ValueError("Give at least one coin's CoinGecko id, such as bitcoin or ethereum; the markets brick lists them.")
    if start_date > end_date:
        raise ValueError(f'start_date {start_date} is after end_date {end_date}.')
    currency = (vs_currency or 'usd').strip().lower()
    records = []
    for coin in ids:
        # Up to the end of end_date: a day's close is its last price, which may be the one at the
        # next midnight
        payload = _web.get_json(f'/coins/{quote(coin, safe="")}/market_chart/range', f'the prices of {coin} in {currency}',
                                params={'vs_currency': currency, 'from': _seconds(start_date),
                                        'to': _seconds(end_date + timedelta(days=1))})
        closes = {}
        for ms, price in payload.get('prices') or []:
            day = (int(ms) - 1) // DAY_MS  # a price at midnight closes the day before
            closes[day] = price
        for day, price in sorted(closes.items()):
            timestamp = pd.Timestamp(day * DAY_MS, unit='ms', tz='UTC')
            if start_date <= timestamp.date() <= end_date:
                records.append((timestamp, coin, None if price is None else float(price)))
    return from_records(records, f"CoinGecko has no prices of {', '.join(ids)} in {currency} from {start_date} to "
                                 f'{end_date}. Without a key it has the last {HISTORY_DAYS} days only.')


def markets(vs_currency='usd', count=100) -> pd.DataFrame:
    currency = (vs_currency or 'usd').strip().lower()
    count = max(1, min(int(count), 250))
    items = _web.get_json('/coins/markets', f'the markets in {currency}',
                          params={'vs_currency': currency, 'order': 'market_cap_desc', 'per_page': count, 'page': 1})
    rows = [{'id': c.get('id'), 'symbol': (c.get('symbol') or '').upper(), 'name': c.get('name'),
             'rank': c.get('market_cap_rank'), 'price': c.get('current_price'), 'market_cap': c.get('market_cap'),
             'volume_24h': c.get('total_volume'), 'change_24h_pct': c.get('price_change_percentage_24h'),
             'last_updated': pd.Timestamp(c['last_updated']) if c.get('last_updated') else None} for c in items]
    df = pd.DataFrame(rows, columns=['id', 'symbol', 'name', 'rank', 'price', 'market_cap', 'volume_24h', 'change_24h_pct',
                                     'last_updated'])
    for col in ('price', 'market_cap', 'volume_24h', 'change_24h_pct'):
        df[col] = pd.to_numeric(df[col]).astype(float)
    return encodable(df.set_index('id'))
