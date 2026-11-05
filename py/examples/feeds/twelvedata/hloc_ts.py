import pandas as pd
import examples.feeds.twelvedata.client as tdclient
from datetime import date

def handle(id: str, start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with daily hloc, from Twelve Data with your own key

    id: a Twelve Data symbol, such as AAPL.
    start_date, end_date: the first and last day, both included.

    Returns daily prices indexed by (timestamp, id), where the id is '<symbol>.<field>' and the
    fields are open, high, low, close (in the symbol's currency, not adjusted for dividends or
    splits) and Volume (shares traded). Results are kept for the rest of the hour.

    Needs the TWELVEDATA_API_KEY workspace variable set to your own Twelve Data key; a free one
    is at twelvedata.com. Raises an error with Twelve Data's message when the key is missing or
    rejected, the symbol is unknown or not in your plan, or there are no prices.
    '''
    return tdclient.instance().get_hloc_ts([id], start_date, end_date)


input_fixtures = dict(id='AAPL', start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
brick_secrets = ['TWELVEDATA_API_KEY']
