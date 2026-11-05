import os
import math
import requests
import json
import pandas as pd
import datetime

BLS_URL = 'https://api.bls.gov/publicAPI/v2/timeseries/data/'
TIMEOUT_SECONDS = 30

# BLS periods: M01-M12 are months, Q01-Q04 quarters, S01-S02 half years and A01 years.
# M13, Q05 and S03 are annual averages of the other periods, so they are skipped.
ANNUAL_AVERAGE_PERIODS = {'M13', 'Q05', 'S03'}


def period_month(period: str) -> int:
    '''The first month of a BLS period code: M03 is March, Q02 is April, S02 is July, A01 is January.'''
    kind, number = period[:1], period[1:]
    if number.isdigit():
        number = int(number)
        if kind == 'M' and 1 <= number <= 12:
            return number
        if kind == 'Q' and 1 <= number <= 4:
            return 3 * number - 2
        if kind == 'S' and number in (1, 2):
            return 6 * number - 5
        if kind == 'A' and number == 1:
            return 1
    raise ValueError(f"BLS returned an unknown period code '{period}'")


def _redact(text, secret):
    return text.replace(secret, '***') if secret else text


# Note the function wrapper, needs to be in this format, the function needs to be called 'handle'
# Inputs and outputs need to have type annotation
# I am using a datetime instead of a year integer so I can use a date picker, but an int will do too.
# It is better to return a pandas.Series rather than a DataFrame, since visualizations work with timeseries (which are a subset of pandas.Series)
def handle(ids:[str], start_date:datetime.date, end_date:datetime.date) -> pd.Series:
    '''
    Download timeseries from bls.gov

    ids: BLS series ids, such as CUSR0000SA0 (consumer price index, all items, seasonally adjusted).
    start_date, end_date: only their years count; BLS returns whole years, from the year of
        start_date to the year of end_date.

    Returns a TimeSeries object (pandas.Series with MultiIndex): float values indexed by
    (timestamp, id), in the units of each series. The timestamp is the first day of the period:
    a month, a quarter (Q02 is April 1st), a half year or a year. A series that has no value for
    a period gets NaN there. Annual averages are left out.

    Without the BLS_API_KEY environment variable, BLS allows fewer series, years and requests.
    Raises an error with BLS's status and message when the request fails.
    '''
    # GET API Key
    BLS_API_KEY =os.getenv("BLS_API_KEY")
    # API call
    headers = {'Content-type': 'application/json'}
    data = json.dumps({"seriesid": ids, "startyear": str(start_date.year), "endyear": str(end_date.year), "registrationkey": BLS_API_KEY})
    try:
        response = requests.post(BLS_URL, data=data, headers=headers, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as err:
        raise RuntimeError(f"BLS API request failed: {_redact(str(err), BLS_API_KEY)}") from err
    if response.status_code != 200:
        raise RuntimeError(f"BLS API returned HTTP {response.status_code}: {_redact(response.text[:300], BLS_API_KEY)}")
    try:
        json_data = json.loads(response.text)
    except ValueError as err:
        raise RuntimeError(f"BLS API returned a response that isn't JSON: {_redact(response.text[:300], BLS_API_KEY)}") from err

    # BLS reports errors in the payload, with HTTP 200
    status = json_data.get('status')
    messages = _redact(" ".join(str(m) for m in json_data.get('message') or []), BLS_API_KEY)
    series_list = (json_data.get('Results') or {}).get('series')
    if status != 'REQUEST_SUCCEEDED' or series_list is None:
        raise RuntimeError(f"BLS API request failed ({status}): {messages or 'no series in the response'}")

    # Parse and prepare the data for DataFrame
    ids = set()
    dates = set()
    values = {}
    for series in series_list:
        id = series['seriesID']
        ids.add(id)
        for record in series.get('data') or []:
            period = record['period']
            if period in ANNUAL_AVERAGE_PERIODS:
                continue
            date = pd.Timestamp(year=int(record['year']), month=period_month(period), day=1)
            dates.add(date)
            try:
                values[(date, id)] = float(record['value'])
            except (TypeError, ValueError):
                pass  # BLS writes "-" when a value is missing
    if not dates:
        raise LookupError(f"BLS returned no data for {sorted(ids) or 'the requested ids'} from {start_date.year} to {end_date.year}. {messages}".strip())

    # Create a TimeSeries
    # A timeseries is a pandas.Series with MultiIndex with dimensions: timestamp, id, field    (note that the field will be removed in future versions)
    # See https://pandas.pydata.org/docs/user_guide/advanced.html for MultiIndex, it is a very useful data structure to learn
    ids = sorted(ids)
    dates = sorted(dates)
    index = pd.MultiIndex.from_product((dates, ids), names=["timestamp", "id"])
    series_values = [values.get(row, math.nan) for row in index]
    timeseries = pd.Series(series_values, index=index, dtype=float)
    return timeseries

# input_fixtures are used to populate the input variables so you can run this function for convenient testing, but they are ignored otherwise
input_fixtures = dict(
    ids = ['CUSR0000SA0', 'CUSR0000SAF1', 'CUSR0000SA0E', 'CUSR0000SA0L1E', 'CUSR0000SACL1E', 'CUSR0000SASLE', 'CUSR0000SAH1', 'CUSR0000SA0L12E'],
    start_date  = datetime.date(2022, 1, 1),
    end_date = datetime.date(2024, 12, 31)
)

if __name__ == "__main__":
    ts = handle(**input_fixtures)
    print(ts)

brick_kind = 'link'
brick_secrets = ['BLS_API_KEY']
