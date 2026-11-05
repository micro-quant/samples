import numpy as np
import pandas as pd
from typing import TypedDict

import examples.health.sample as sample


class SleepVsHeartRate(TypedDict):
    sleep: pd.Series
    resting_hr: pd.Series
    fitted: pd.Series


def handle(daily: pd.DataFrame) -> SleepVsHeartRate:
    '''
    Sleep against the next morning's resting heart rate, with a straight line fitted through
    them, for a Regression Chart (X: sleep, Y: resting_hr, Estimated Y: fitted).

    A day's resting heart rate is the one the tracker logs for that date, measured through the
    night before, so each point pairs a night's sleep with the rate it gave.

    Args:
        daily: one row per day with the columns date, steps, sleep_hours, resting_hr, workout and
            workout_minutes, such as health.with_entry or utils.df.read_csv of health_daily.csv.

    Returns:
        sleep: hours of sleep, indexed by (timestamp, id) with each day at midnight UTC and the
            id sleep_hours.
        resting_hr: beats a minute, indexed by the same days with the id resting_hr.
        fitted: the least-squares line's resting heart rate at each day's sleep, with the id
            fitted. Days missing either value are left out.
    '''
    days = sample.days(daily).dropna(subset=['sleep_hours', 'resting_hr'])
    days = days[(days['sleep_hours'] > 0) & (days['resting_hr'] > 0)]
    if len(days) < 2 or days['sleep_hours'].nunique() < 2:
        raise ValueError('health.sleep_vs_heart_rate: it needs two days or more with different hours of sleep.')
    slope, intercept = np.polyfit(days['sleep_hours'], days['resting_hr'], 1)

    def series(values, name):
        index = pd.MultiIndex.from_arrays([days['date'], [name] * len(days)], names=['timestamp', 'id'])
        return pd.Series(np.asarray(values, dtype=float), index=index)

    return SleepVsHeartRate(
        sleep=series(days['sleep_hours'], 'sleep_hours'),
        resting_hr=series(days['resting_hr'], 'resting_hr'),
        fitted=series((intercept + slope * days['sleep_hours']).round(2), 'fitted'),
    )


input_fixtures = dict(daily=sample.generate().head(28))
