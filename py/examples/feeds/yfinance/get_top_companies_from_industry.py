import pandas as pd
import examples.feeds.yfinance.client as client

def handle(industry: str) -> pd.DataFrame:
    '''Returns the largest companies of a Yahoo Finance industry

    industry: an industry key, as get_industries_from_sector returns it, such as semiconductors.

    Returns one row per company, indexed by its ticker, with Yahoo Finance's columns, such as
    name, rating ('' when it has none) and market weight (a fraction of the industry).
    Raises an error when Yahoo Finance returns nothing for the industry.
    '''
    return client.instance().get_top_companies_from_industry(industry)

input_fixtures = dict(industry='semiconductors')

brick_kind = 'link'
