import pandas as pd
import examples.feeds.yfinance.client as yfclient
from typing import List

def handle(ids: List[str]) -> pd.DataFrame:
    '''Returns a dataframe with info for the given tickers

    ids: Yahoo Finance tickers, such as AAPL, SPY or ^IXIC.

    Returns one column per text or number field that Yahoo Finance gives (such as shortName,
    marketCap or trailingPE), indexed by (sector, industry, symbol). ETFs and indices have ''
    as sector and industry. The index holds every sector x industry x symbol combination, as
    the worker needs: combinations that don't exist have NaN numbers and '' text. A field that
    a ticker doesn't have is NaN or ''.
    '''
    return yfclient.instance().get_info(ids)

input_fixtures={
    'ids': ['AAPL', 'MSFT', 'GOOG']
}

brick_kind = 'link'
