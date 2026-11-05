import pandas as pd
import examples.apis.eurostat.client as eurostat
from typing import Dict

def handle(dataset: str, filters: Dict[str, str] = None, start_period: str = '', end_period: str = '') -> pd.Series:
    '''Returns a timeseries of a Eurostat dataset, filtered by its dimensions.

    Editions: multi-user. The single-user app leaves the Eurostat bricks out until its host is
    checked for the cross-origin reads a browser needs.

    Args:
        dataset: the dataset's code, as Eurostat's data browser shows it, such as prc_hicp_manr
            (inflation, the annual rate) or une_rt_m (unemployment, monthly).
        filters: the codes to keep of each dimension, by the dimension's code, with commas
            between several, such as geo: DE,FR,IT and coicop: CP00. A dimension left out keeps
            every code; filter all but one to get one series an id.
        start_period, end_period: the first and last period, as Eurostat writes them, such as
            2020-01, 2020-Q1 or 2020; empty for all of them.

    Returns:
        The values indexed by (timestamp, id). The id joins the codes of the dimensions that
        vary, such as DE or DE.CP00, and the timestamp is each period's first day. A series gets
        NaN where it has no value. Data from Eurostat, which needs no key; answers are kept for
        an hour. Source: Eurostat.
    '''
    return eurostat.dataset_ts(dataset, filters, start_period, end_period)


brick_kind = 'link'
input_fixtures = dict(dataset='prc_hicp_manr', filters={'geo': 'DE,FR,IT', 'coicop': 'CP00'}, start_period='2022-01',
                      end_period='2024-12')
