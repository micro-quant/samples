import pandas as pd
import examples.feeds.coinbase.client as cbclient
from datetime import date

def handle(id: str, start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with daily hloc of a crypto currency

    id: a Coinbase product id, such as BTC-USD; the products brick lists them.
    start_date, end_date: the first and last day, both included.

    Returns one candle per UTC day, indexed by (timestamp, id), where the id is '<product>.<field>'
    and the fields are open, high, low, close (in the product's quote currency, USD for BTC-USD)
    and Volume (in the base currency, BTC for BTC-USD). Data from the Coinbase Exchange's
    public API, which needs no key. Results are kept for the rest of the hour. Raises an error
    when Coinbase doesn't know the product or has no prices.
    '''
    return cbclient.instance().get_hloc_ts([id], start_date, end_date)


input_fixtures = dict(id='BTC-USD', start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
