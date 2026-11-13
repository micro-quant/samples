import pandas as pd
import examples.apis.ecb.client as ecb
from datetime import date
from typing import List

def handle(currencies: List[str], start_date: date, end_date: date, frequency: str = 'D') -> pd.Series:
    '''Returns a timeseries of the European Central Bank's euro reference rates.

    Editions: multi-user. The single-user app leaves the ECB bricks out until its host is checked
    for the cross-origin reads a browser needs; feeds.frankfurter.fx_ts gives the same daily rates
    in both editions.

    Args:
        currencies: 3-letter codes, such as USD, GBP or JPY.
        frequency: D for daily rates, or M, Q or A for the monthly, quarterly or yearly averages.
        start_date, end_date: the first and last day, both included.

    Returns:
        Units of each currency per euro, indexed by (timestamp, id) with the currency as the id
        and each period's first day as the timestamp. Daily rates are set at about 16:00 CET on
        business days. Data from the ECB, which needs no key; answers are kept for an hour.
        Source: European Central Bank.
    '''
    return ecb.exchange_rates_ts(currencies, start_date, end_date, frequency)


brick_kind = 'link'
input_fixtures = dict(currencies=['USD', 'GBP', 'JPY'], start_date=date(2024, 1, 1), end_date=date(2024, 12, 31), frequency='M')
