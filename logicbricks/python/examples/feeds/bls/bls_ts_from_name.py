import pandas as pd
import datetime
from examples.feeds.bls.bls_ts import handle as bls_ts
from examples.feeds.bls.series_ids import get_bls_id_by_name

def handle(name: str, start_date:datetime.date, end_date:datetime.date) -> pd.Series:
    '''
    Download timeseries from bls.gov

    name: a series name as bls.series_ids returns it, such as
        "National Employment, Hours, and Earnings | Seasonally Adjusted | Total nonfarm | ALL EMPLOYEES, THOUSANDS".
    start_date, end_date: only their years count; BLS returns whole years.

    Returns a TimeSeries object (pandas.Series with MultiIndex): float values indexed by
    (timestamp, id), with the name as the id. See bls.bls_ts for the timestamps and missing values.
    Raises an error naming the unknown part when the name doesn't match the BLS lookup files.
    '''
    id = get_bls_id_by_name(name)
    ts = bls_ts([id], start_date, end_date)
    id_mapping = {id: name}
    ts.index = ts.index.set_levels([ts.index.levels[0], ts.index.levels[1].map(id_mapping)])
    return ts


input_fixtures = dict(
    name="National Employment, Hours, and Earnings | Seasonally Adjusted | Total nonfarm | ALL EMPLOYEES, THOUSANDS",
    start_date=datetime.date(2023, 1, 1),
    end_date=datetime.date(2024, 12, 31),
)

brick_kind = 'link'
brick_secrets = ['BLS_API_KEY']
