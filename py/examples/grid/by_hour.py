import pandas as pd

import examples.grid.half_hours as half_hours


def handle(intensity: pd.Series) -> pd.DataFrame:
    '''
    The carbon intensity of Great Britain's electricity by weekday and hour, for a heatmap: the
    weekdays as rows and the hours as columns, so the evening peak and the clean nights show.

    Args:
        intensity: the half hours' carbon intensity indexed by (timestamp, id), with the ids
            Forecast and Actual, such as apis.carbon_intensity.intensity_ts gives. The actual,
            or the forecast where there's none; only the days with all 48 half hours.

    Returns:
        A DataFrame indexed by weekday, Mon to Sun, with a column per hour in UTC, 00 to 23: the
        mean intensity of the hour's half hours on that weekday, in g of CO2 per kWh, rounded,
        empty for a weekday the half hours have none of.
    '''
    df = half_hours.table(intensity, 'grid.by_hour')
    table = df['used'].groupby([df.index.weekday, df.index.hour]).mean().unstack()
    table = table.reindex(index=range(7), columns=range(24)).round(0)
    table.index = half_hours.WEEKDAYS
    table.index.name = 'weekday'
    table.columns = [f'{hour:02d}' for hour in range(24)]
    return table


input_fixtures = dict(intensity=half_hours.sample())
