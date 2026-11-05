import datetime

import pandas as pd

import examples.health.sample as sample


def handle(daily: pd.DataFrame, week: datetime.datetime = None) -> pd.DataFrame:
    '''
    The days of one week of a log of days, such as a fitness tracker's, for a table: the week a
    viewer selected on a chart of weekly trends, or the last week.

    Args:
        daily: one row per day with the columns date, steps, sleep_hours, resting_hr, workout and
            workout_minutes, such as health.with_entry or utils.df.read_csv of health_daily.csv.
        week: any moment in the week, such as a weekly chart's Selected Timestamp, a Monday; the
            last week with a logged day when left empty, as when nothing is selected.

    Returns:
        A DataFrame with one row per logged day of the week, Monday first, with the columns date
        (text, 2025-06-30), day (Mon to Sun), steps, sleep_hours, resting_hr, workout and
        workout_minutes, a value the day is missing left empty (NaN). No rows when the week has
        no logged day.
    '''
    days = sample.days(daily)
    monday = sample.week_of(days, week)
    mine = days[(days['date'] >= monday) & (days['date'] < monday + pd.Timedelta(days=7))]
    return pd.DataFrame({
        'date': mine['date'].dt.strftime('%Y-%m-%d'),
        'day': mine['date'].dt.strftime('%a'),
        'steps': mine['steps'],
        'sleep_hours': mine['sleep_hours'],
        'resting_hr': mine['resting_hr'],
        'workout': mine['workout'],
        'workout_minutes': mine['workout_minutes'],
    }).reset_index(drop=True)


input_fixtures = dict(daily=sample.generate().head(28), week=datetime.datetime(2025, 1, 13, tzinfo=datetime.timezone.utc))
