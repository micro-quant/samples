import pandas as pd
import examples.feeds.twelvedata.client as tdclient
from datetime import date
from typing import List

def handle(ids: List[str], start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with daily hloc of several symbols, from Twelve Data with your own key

    ids: Twelve Data symbols, such as AAPL, MSFT or SPY.
    start_date, end_date: the first and last day, both included.

    Returns daily prices indexed by (timestamp, id), where the id is '<symbol>.<field>' and the
    fields are open, high, low, close (in each symbol's currency, not adjusted for dividends or
    splits) and Volume (shares traded). A symbol has no rows on the days it has no price.
    Results are kept for the rest of the hour.

    Needs the TWELVEDATA_API_KEY workspace variable set to your own Twelve Data key; a free one
    is at twelvedata.com. Its free plan allows 8 symbols a minute. Raises an error with Twelve
    Data's message when the key is missing or rejected, or a symbol is unknown or not in your
    plan, and when there are no prices for any of the symbols.
    '''
    return tdclient.instance().get_hloc_ts(ids, start_date, end_date)


input_fixtures = dict(ids=['AAPL', 'MSFT', 'SPY'], start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
brick_secrets = ['TWELVEDATA_API_KEY']
