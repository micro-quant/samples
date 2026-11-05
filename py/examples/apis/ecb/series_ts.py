import pandas as pd
import examples.apis.ecb.client as ecb
from datetime import date
from typing import List

def handle(keys: List[str], start_date: date, end_date: date) -> pd.Series:
    '''Returns a timeseries of series from the European Central Bank's Data Portal.

    Editions: multi-user. The single-user app leaves the ECB bricks out until its host is checked
    for the cross-origin reads a browser needs.

    Args:
        keys: series keys, each its dataflow and its key, as the Data Portal shows them, such as
            EXR.D.USD.EUR.SP00.A (US dollars per euro, daily), ICP.M.U2.N.000000.4.ANR (euro area
            inflation) or FM.D.U2.EUR.4F.KR.DFR.LEV (the deposit facility rate). A key with +,
            such as EXR.M.USD+JPY.EUR.SP00.A, or with an empty dimension as a wildcard, such as
            EXR.M..EUR.SP00.A (every currency's monthly euro rate), gives a series for each.
        start_date, end_date: the first and last day, both included.

    Returns:
        The observations indexed by (timestamp, id), with the key as the id (the ECB's own key
        for each series of a key with + or a wildcard) and each period's
        first day as the timestamp, such as the 1st of the month for a monthly series. A series
        gets NaN where it has no observation. Data from the ECB, which needs no key; answers are
        kept for an hour. Source: European Central Bank.
    '''
    return ecb.series_ts(keys, start_date, end_date)


brick_kind = 'link'
input_fixtures = dict(keys=['ICP.M.U2.N.000000.4.ANR', 'FM.D.U2.EUR.4F.KR.DFR.LEV'], start_date=date(2022, 1, 1),
                      end_date=date(2024, 12, 31))
