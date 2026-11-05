import pandas as pd
import examples.feeds.frankfurter.client as fxclient
from datetime import date
from typing import List

def handle(pairs: List[str], start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries with daily exchange rates

    pairs: currency pairs, such as EURUSD (US dollars per euro), USDJPY or GBP/CHF; the
        currencies brick lists the codes.
    start_date, end_date: the first and last day, both included.

    Returns the European Central Bank's reference rate of each pair: units of the second
    currency per unit of the first, indexed by (timestamp, id) with the pair as given as the
    id. The ECB sets its rates against the euro at about 16:00 CET on business days, so there
    are no rows on weekends and TARGET holidays, and pairs without the euro are crossed
    through it. A pair gets NaN on the days the ECB has no rate for one of its currencies.
    Data from the ECB through the Frankfurter API, which needs no key. Results are kept for the
    rest of the hour. Raises an error for an unknown currency, or when there are no rates.
    '''
    return fxclient.instance().get_fx_ts(pairs, start_date, end_date)


input_fixtures = dict(pairs=['EURUSD', 'USDJPY', 'GBPUSD'], start_date=date(2024, 1, 2), end_date=date(2024, 3, 28))

brick_kind = 'link'
