import pandas as pd
import examples.feeds.yfinance.client as yfclient
from datetime import date

def handle(id: str, start_date: date, end_date:date) -> pd.Series:
    '''Returns a timeseries with hloc

    id: a Yahoo Finance ticker, such as AAPL.
    start_date, end_date: the first and last day, both included.

    Returns daily prices indexed by (timestamp, id), each trading day at midnight UTC, where the id is '<ticker>.<field>' and the
    fields are open, high, low, close (in the ticker's currency, not adjusted for dividends or
    splits) and Volume (shares traded). Results are kept for the rest of the hour. Raises an
    error when Yahoo Finance returns no prices.
    '''
    return yfclient.instance().get_hloc_ts([id], start_date, end_date)


input_fixtures = dict(id='AAPL', start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
