import datetime
from typing import TypedDict

import numpy as np
import pandas as pd

import examples.grid.half_hours as half_hours
from examples.apis.series import stacked


class Day(TypedDict):
    half_hours: pd.Series
    summary: pd.DataFrame


def handle(intensity: pd.Series, day: datetime.datetime = None, hours: float = 3.0, power_kw: float = 7.0,
           usual_start: float = 18.0) -> Day:
    '''
    One day's carbon intensity of Great Britain's electricity, half hour by half hour, forecast
    and actual, with the run of a load that can wait at its usual time and at the time the
    forecast picks, as in grid.shift: such as the day a viewer clicked on grid.daily's chart.

    Args:
        intensity: the half hours' carbon intensity indexed by (timestamp, id), with the ids
            Forecast and Actual, such as apis.carbon_intensity.intensity_ts gives; only the days
            with all 48 half hours.
        day: any moment in the day, such as a chart's Selected Timestamp; when left empty, as
            when nothing is selected, or outside the half hours' days, the day shifting saves the
            most on.
        hours, power_kw, usual_start: the load, as grid.shift takes them.

    Returns:
        half_hours: a timeseries indexed by (timestamp, id), each half hour's start in UTC, with
            the ids Forecast and Actual, and "Usual run" and "Planned run", the actual over each
            run's half hours and NaN outside them, in g of CO2 per kWh.
        summary: a table of measures and their values: the day's mean, its cleanest and
            dirtiest half hours, and the run's start and kg of CO2 at the usual time and as
            planned.
    '''
    name = 'grid.day'
    df = half_hours.table(intensity, name)
    runs = half_hours.plan(df, hours, power_kw, usual_start, name)
    picked = None
    if day is not None:
        when = pd.Timestamp(day)
        when = (when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')).normalize()
        if (runs['day'] == when).any():
            picked = when
    if picked is None:
        picked = runs.loc[(runs['usual_kg'] - runs['planned_kg']).idxmax(), 'day']
    run = runs[runs['day'] == picked].iloc[0]
    rows = df[df.index.normalize() == picked]
    slots = int(round(float(hours) * 2))

    def window(start):
        values = np.full(len(rows), np.nan)
        values[int(start):int(start) + slots] = rows['used'].to_numpy()[int(start):int(start) + slots]
        return values

    table = pd.DataFrame({'Forecast': rows['forecast'], 'Actual': rows['actual'], 'Usual run': window(run['usual']),
                          'Planned run': window(run['planned'])}, index=rows.index)
    table.index.name, table.columns.name = 'timestamp', 'id'
    cleanest, dirtiest = rows['used'].idxmin(), rows['used'].idxmax()
    summary = [
        (f'Mean on {picked:%a %-d %b %Y}, g/kWh', round(float(rows['used'].mean()), 1)),
        (f'Cleanest half hour, from {cleanest:%H:%M}, g/kWh', float(rows['used'].min())),
        (f'Dirtiest half hour, from {dirtiest:%H:%M}, g/kWh', float(rows['used'].max())),
        (f"kg of CO2 run at the usual {half_hours.clock(run['usual'])}", round(float(run['usual_kg']), 2)),
        (f"kg of CO2 run from {half_hours.clock(run['planned'])}, as the forecast picks", round(float(run['planned_kg']), 2)),
    ]
    return Day(half_hours=stacked(table),
               summary=pd.DataFrame(summary, columns=['measure', 'value']))


input_fixtures = dict(intensity=half_hours.sample(), day=datetime.datetime(2025, 1, 8, 12))
