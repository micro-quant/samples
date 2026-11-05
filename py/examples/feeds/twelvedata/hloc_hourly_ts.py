import pandas as pd
import examples.feeds.twelvedata.client as tdclient
from datetime import date

def handle(id: str, start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with hourly hloc, from Twelve Data with your own key

    id: a Twelve Data symbol, such as AAPL.
    start_date, end_date: the first and last day, both included, in UTC. At most 5000 hours
        with trading, almost three years of a US stock.

    Returns hourly prices indexed by (timestamp, id), with UTC timestamps, where the id is
    '<symbol>.<field>' and the fields are open, high, low, close (in the symbol's currency) and
    Volume (shares traded), as in hloc_ts. Results are kept for the rest of the hour.

    Needs the TWELVEDATA_API_KEY workspace variable set to your own Twelve Data key; a free one
    is at twelvedata.com. Raises an error with Twelve Data's message when the key is missing or
    rejected, the symbol is unknown or not in your plan, or there are no prices.
    '''
    return tdclient.instance().get_hloc_hourly_ts([id], start_date, end_date)


# The sample is a fixed week, so the brick's metadata is the same on every day it's computed
input_fixtures = dict(id='AAPL', start_date=date(2025, 9, 8), end_date=date(2025, 9, 14))

brick_kind = 'link'
brick_secrets = ['TWELVEDATA_API_KEY']
