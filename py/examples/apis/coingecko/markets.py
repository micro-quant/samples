import pandas as pd
import examples.apis.coingecko.client as coingecko

def handle(vs_currency: str = 'usd', count: int = 100) -> pd.DataFrame:
    '''Lists the largest crypto-assets by market value, with their CoinGecko ids.

    Editions: multi-user and single-user. In single-user the browser asks CoinGecko, which
    answers any site.

    Args:
        vs_currency: the currency of the prices, such as usd, eur or btc.
        count: the most coins to return, up to 250.

    Returns:
        One row per coin, the largest first, indexed by its CoinGecko id, which close_ts takes,
        with its symbol, name, rank, price, market value, volume over 24 hours, change over 24
        hours in percent and the time of its price. Data from CoinGecko's public API, which needs
        no key; answers are kept for an hour.
    '''
    return coingecko.markets(vs_currency, count)


brick_kind = 'link'
input_fixtures = dict(count=20)
