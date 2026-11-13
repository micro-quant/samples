import pandas as pd
import examples.feeds.yfinance.client as client
from datetime import date, timedelta

def handle(id: str, start_date: date, end_date:date) -> pd.Series:
    '''Returns a timeseries with hourly hloc

    id: a Yahoo Finance ticker, such as AAPL.
    start_date, end_date: the first and last day, both included. Yahoo Finance keeps hourly
        prices for about the last two years.

    Returns hourly prices indexed by (timestamp, id), with UTC timestamps, where the id is '<ticker>.<field>' and the
    fields are open, high, low, close (in the ticker's currency) and Volume (shares traded), as
    in hloc_ts. Results are kept for the rest of the hour. Raises an error when Yahoo Finance
    returns no prices.
    '''
    ser = client.instance().get_hloc_hourly_ts([id], start_date, end_date)
    return ser


# Hourly prices only go back about two years, so the sample is the last week
input_fixtures = dict(id='AAPL', start_date=date.today() - timedelta(days=7), end_date=date.today())

brick_kind = 'link'
