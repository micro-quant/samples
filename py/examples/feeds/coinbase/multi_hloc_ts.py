import pandas as pd
import examples.feeds.coinbase.client as cbclient
from datetime import date
from typing import List

def handle(ids: List[str], start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with daily hloc of crypto currencies

    ids: Coinbase product ids, such as BTC-USD, ETH-USD or ETH-BTC; the products brick lists them.
    start_date, end_date: the first and last day, both included.

    Returns one candle per product and UTC day, indexed by (timestamp, id), where the id is
    '<product>.<field>' and the fields are open, high, low, close (in each product's quote
    currency) and Volume (in its base currency). A product has no rows on the days it had no
    trades. Data from the Coinbase Exchange's public API, which needs no key. Results are kept
    for the rest of the hour. Raises an error when Coinbase doesn't know a product, or has no
    prices for any of them.
    '''
    return cbclient.instance().get_hloc_ts(ids, start_date, end_date)


input_fixtures = dict(ids=['BTC-USD', 'ETH-USD', 'SOL-USD'], start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
