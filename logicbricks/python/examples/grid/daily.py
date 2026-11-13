import pandas as pd

import examples.grid.half_hours as half_hours
from examples.apis.series import stacked


def handle(intensity: pd.Series) -> pd.Series:
    '''
    Each day's carbon intensity of Great Britain's electricity: its mean, and its cleanest and
    dirtiest half hours, for a line chart whose click on a day sends grid.day its Selected
    Timestamp.

    Args:
        intensity: the half hours' carbon intensity indexed by (timestamp, id), with the ids
            Forecast and Actual, such as apis.carbon_intensity.intensity_ts gives. The actual,
            or the forecast where there's none; only the days with all 48 half hours.

    Returns:
        A timeseries indexed by (timestamp, id): each day at 00:00 UTC, and the ids Mean,
        "Cleanest half hour" and "Dirtiest half hour", in g of CO2 per kWh, to one decimal.
    '''
    df = half_hours.table(intensity, 'grid.daily')
    days = df['used'].groupby(df.index.normalize())
    table = pd.DataFrame({'Mean': days.mean(), 'Cleanest half hour': days.min(), 'Dirtiest half hour': days.max()}).round(1)
    return stacked(table)


input_fixtures = dict(intensity=half_hours.sample())
