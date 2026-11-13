import pandas as pd
import examples.feeds.yfinance.client as client

def handle(sector: str) -> pd.DataFrame:
    '''Returns the industries of a Yahoo Finance sector

    sector: a sector key from get_sectors, such as technology.

    Returns one row per industry, indexed by the industry key (such as semiconductors), with
    Yahoo Finance's columns: name, symbol and market weight (a fraction of the sector).
    Raises an error when Yahoo Finance returns nothing for the sector.
    '''
    return client.instance().get_industries_from_sector(sector)


input_fixtures = dict(sector='technology')

brick_kind = 'link'
