import datetime

import pandas as pd
from typing import TypedDict

import examples.health.sample as sample


class Goals(TypedDict):
    steps: float
    sleep: float


def handle(daily: pd.DataFrame, week: datetime.datetime = None, steps_goal: int = 8000,
           sleep_goal: float = 7.5) -> Goals:
    '''
    How often a week met its daily goals, for gauges: the share of its logged days with at least
    `steps_goal` steps, and with at least `sleep_goal` hours of sleep. A day whose steps or sleep
    is missing doesn't count for that goal.

    Args:
        daily: one row per day with the columns date, steps, sleep_hours, resting_hr, workout and
            workout_minutes, such as health.with_entry or utils.df.read_csv of health_daily.csv.
        week: any moment in the week, such as a weekly chart's Selected Timestamp; the last week
            with a logged day when left empty, as when nothing is selected.
        steps_goal: the steps a day; 8000 when left empty.
        sleep_goal: the hours of sleep a night; 7.5 when left empty.

    Returns:
        steps: the share of the week's days with logged steps that met the steps goal, in % (0
            to 100); 0 when no day of the week has its steps.
        sleep: the share of the days with logged sleep that met the sleep goal, in %; 0 when no
            day of the week has its sleep.
    '''
    days = sample.days(daily)
    monday = sample.week_of(days, week)
    mine = days[(days['date'] >= monday) & (days['date'] < monday + pd.Timedelta(days=7))]

    def share(values, goal):
        values = values.dropna()
        return round(float((values >= goal).mean() * 100), 1) if len(values) else 0.0

    return Goals(steps=share(mine['steps'], steps_goal), sleep=share(mine['sleep_hours'], sleep_goal))


input_fixtures = dict(daily=sample.generate().head(28))
