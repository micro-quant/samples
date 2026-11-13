import pandas as pd
import examples.feeds.yfinance.client as client

def handle(industry: str) -> pd.DataFrame:
    '''Returns Yahoo Finance's overview of an industry

    industry: an industry key, as get_industries_from_sector returns it, such as semiconductors.

    Returns one row indexed by the industry, with Yahoo Finance's overview fields as columns,
    such as companies_count, market_cap, market_weight (a fraction of the sector) and
    employee_count. Raises an error when Yahoo Finance returns nothing for the industry.
    '''
    return client.instance().get_industry_overview([industry])

input_fixtures = dict(industry='semiconductors')

brick_kind = 'link'
