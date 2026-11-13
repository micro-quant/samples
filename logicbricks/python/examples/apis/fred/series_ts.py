import pandas as pd
import examples.apis.fred.client as fred
from datetime import date
from typing import List

def handle(series_ids: List[str], start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries of FRED series, the economic data of the Federal Reserve Bank of St.
    Louis.

    Editions: multi-user. The single-user app leaves the FRED bricks out: they need a secret,
    and FRED doesn't answer a browser's cross-origin requests.

    The bricks use your own key, in the FRED_API_KEY secret; a free one is at
    fred.stlouisfed.org/docs/api/api_key.html.

    Args:
        series_ids: FRED's ids, such as GDP, UNRATE (the US unemployment rate) or DGS10 (the
            10-year Treasury yield); the search brick finds them.
        start_date, end_date: the first and last day, both included.

    Returns:
        The observations indexed by (timestamp, id), with the series id as the id and each
        observation's date, the first day of its period, as the timestamp. A series gets NaN where
        it has no observation. Answers are kept for an hour.
    '''
    return fred.series_ts(series_ids, start_date, end_date)


brick_kind = 'link'
brick_secrets = ['FRED_API_KEY']
input_fixtures = dict(series_ids=['UNRATE', 'CPIAUCSL'], start_date=date(2020, 1, 1), end_date=date(2024, 12, 31))
