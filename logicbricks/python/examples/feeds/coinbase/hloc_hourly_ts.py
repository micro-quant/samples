import pandas as pd
import examples.feeds.coinbase.client as cbclient
from datetime import date

def handle(id: str, start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with hourly hloc of a crypto currency

    id: a Coinbase product id, such as BTC-USD; the products brick lists them.
    start_date, end_date: the first and last day, both included, in UTC. At most 625 days.

    Returns one candle per hour, indexed by (timestamp, id), where the id is '<product>.<field>'
    and the fields are open, high, low, close (in the product's quote currency) and Volume (in
    its base currency), as in hloc_ts. An hour without trades has no rows. Data from the
    Coinbase Exchange's public API, which needs no key. Results are kept for the rest of the
    hour. Raises an error when Coinbase doesn't know the product or has no prices.
    '''
    return cbclient.instance().get_hloc_hourly_ts([id], start_date, end_date)


# The sample is a fixed week, so the brick's metadata is the same on every day it's computed
input_fixtures = dict(id='BTC-USD', start_date=date(2025, 9, 8), end_date=date(2025, 9, 14))

brick_kind = 'link'
