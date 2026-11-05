import datetime

import pandas as pd
import examples.apis.carbon_intensity.client as carbon_intensity

def handle(start: datetime.date, end: datetime.date) -> pd.Series:
    '''Returns the carbon intensity of Great Britain's electricity each half hour, forecast and
    actual, in grams of CO2 per kWh.

    Editions: multi-user and single-user. In single-user the browser reads the Carbon Intensity
    API, which answers any site.

    Args:
        start, end: the first and last day, both included, in UTC, from September 26, 2017. The
            API takes a range shorter than 31 days, so the range is split into requests of 30
            days each, from start, and a last one for the days left.

    Returns:
        A timeseries indexed by (timestamp, id): each half hour's start in UTC, and the ids
        Forecast, NESO's forecast a day ahead, and Actual, its estimate from the generation
        metered, NaN for a half hour it has none of. Data from the Carbon Intensity API of NESO
        (carbonintensity.org.uk), CC BY 4.0, which needs no key; answers are kept for an hour.
        Raises an error when the API has no half hour in the range.
    '''
    return carbon_intensity.intensity_ts(start, end)


brick_kind = 'link'
input_fixtures = dict(start=datetime.date(2025, 1, 6), end=datetime.date(2025, 1, 12))
