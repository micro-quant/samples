import datetime

import numpy as np
import pandas as pd

import examples.solar.house as house


def handle(day: datetime.datetime = None, kwp: float = 4.0, battery_kwh: float = 5.0) -> pd.Series:
    '''
    One day of a home's electricity with solar panels and a battery, hour by hour, for a line
    chart, such as for the day a viewer clicked on the year's chart: what the panels made, what
    the house used, what the battery held, and what it bought and sold. solar.summary describes
    the house and the simulation.

    Args:
        day: any moment in the day, such as a chart's Selected Timestamp; the sunniest day when
            left empty, as when nothing is selected, or outside 2025.
        kwp: the panels' peak power, in kWp, 0 to 30; 4 when left empty.
        battery_kwh: the battery's capacity, in kWh, 0 to 50 (0 for none); 5 when left empty.

    Returns:
        A timeseries indexed by (timestamp, id), each hour of the day, UTC, with the ids Solar,
        Used, Battery (what it holds at the hour's end), Imported and Exported, in kWh.
    '''
    house.check(kwp, battery_kwh, 'solar.day')
    run = house.simulate(kwp, battery_kwh)
    hours = pd.DatetimeIndex(run['hours'])
    days = hours.normalize()
    picked = None
    if day is not None:
        when = pd.Timestamp(day)
        when = (when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')).normalize()
        if (days == when).any():
            picked = when
    if picked is None:
        sunshine = pd.Series(house.year()['sun'], index=days).groupby(level=0).sum()
        picked = sunshine.idxmax()
    mine = np.asarray(days == picked)
    frame = pd.DataFrame({'Solar': run['solar'][mine], 'Used': run['use'][mine], 'Battery': run['stored'][mine],
                          'Imported': run['imported'][mine], 'Exported': run['exported'][mine]},
                         index=pd.DatetimeIndex(hours[mine], name='timestamp')).round(3)
    return frame.rename_axis(columns='id').stack().astype(float)


input_fixtures = dict(day=datetime.datetime(2025, 6, 21, 12), kwp=3.0, battery_kwh=2.5)
