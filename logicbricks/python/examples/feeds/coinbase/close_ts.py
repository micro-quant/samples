import pandas as pd
import examples.feeds.coinbase.client as cbclient
from datetime import date
from typing import List

def handle(ids: List[str], start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with daily close prices of crypto currencies

    ids: Coinbase product ids, such as BTC-USD, ETH-USD or ETH-BTC; the products brick lists them.
    start_date, end_date: the first and last day, both included.

    Returns the last price of each UTC day, in the product's quote currency (USD for BTC-USD),
    indexed by (timestamp, id) with the product id as given as the id. Coinbase trades every
    day, so a product gets NaN only on the days it had no trades, such as before it was listed.
    The price of the current day is the latest one. Data from the Coinbase Exchange's public
    API, which needs no key. Results are kept for the rest of the hour. Raises an error when
    Coinbase doesn't know a product, or has no prices for any of them.
    '''
    return cbclient.instance().get_close_ts(ids, start_date, end_date)


input_fixtures = dict(ids=['BTC-USD', 'ETH-USD'], start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
