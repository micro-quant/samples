import pandas as pd
import examples.feeds.yfinance.client as client

def handle(sector: str) -> pd.DataFrame:
    '''Returns Yahoo Finance's overview of a sector

    sector: a sector key from get_sectors, such as technology.

    Returns one row indexed by the sector, with Yahoo Finance's overview fields as columns,
    such as companies_count, industries_count, market_cap, market_weight (a fraction of the
    market) and employee_count. Raises an error when Yahoo Finance returns nothing for the sector.
    '''
    return client.instance().get_sector_overview([sector])

input_fixtures = dict(sector='technology')

brick_kind = 'link'
