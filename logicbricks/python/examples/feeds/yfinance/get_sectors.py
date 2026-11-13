from typing import List
import examples.feeds.yfinance.client as client

def handle() -> List[str]:
    '''Returns the list of sectors available in yfinance

    The keys, such as technology or financial-services, that get_sector_overview and
    get_industries_from_sector accept. The list is fixed: yfinance has no call that lists them.
    '''
    return client.instance().get_sectors()

brick_kind = 'link'
