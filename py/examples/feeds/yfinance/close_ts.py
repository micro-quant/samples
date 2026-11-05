import pandas as pd
import examples.feeds.yfinance.client as yfclient
from datetime import date
from typing import List

def handle(ids:List[str], start_date:date, end_date:date) -> pd.Series:
    '''Returns a timeseries with close prices

    ids: Yahoo Finance tickers, such as AAPL or ^IXIC.
    start_date, end_date: the first and last day, both included.

    Returns daily close prices, not adjusted for dividends or splits, in each ticker's currency,
    indexed by (timestamp, id) with the ticker as the id, each trading day at midnight UTC. A ticker gets NaN on the days it has no
    price. Results are kept for the rest of the hour. Raises an error when Yahoo Finance returns
    no prices for any of the tickers.
    '''
    return yfclient.instance().get_close_ts(ids, start_date, end_date)


input_fixtures = dict(ids=['AAPL', 'MSFT'], start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
