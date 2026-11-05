import pandas as pd
from typing import List

import examples.health.sample as sample


def handle(daily: pd.DataFrame, metrics: List[str] = None) -> pd.Series:
    '''
    Weekly trends of a log of days, such as a fitness tracker's: each week's average steps, sleep
    and resting heart rate, and its total workout minutes.

    Args:
        daily: one row per day with the columns date, steps, sleep_hours, resting_hr, workout and
            workout_minutes, such as health.with_entry or utils.df.read_csv of health_daily.csv.
        metrics: which of steps, sleep_hours, resting_hr and workout_minutes to give; all four
            when left empty.

    Returns:
        A timeseries indexed by (timestamp, id): each week's Monday at midnight UTC, with the
        metric as the id. steps, sleep_hours and resting_hr are the week's daily averages, over the
        days that have them, and workout_minutes its total. A week with no logged day, or with
        none of a metric, is left out for it.
    '''
    days = sample.days(daily)
    chosen = [m.strip() for m in metrics or [] if m and m.strip()] or list(sample.NUMBERS)
    unknown = [m for m in chosen if m not in sample.NUMBERS]
    if unknown:
        raise ValueError(f'health.weekly: no metric {unknown}; the metrics are {sample.NUMBERS}.')
    week = days['date'] - pd.to_timedelta(days['date'].dt.weekday, unit='D')
    grouped = days.assign(week=week).groupby('week')
    table = pd.DataFrame({m: grouped[m].sum() if m == 'workout_minutes' else grouped[m].mean() for m in chosen})
    table = table.round(2)
    table.index.name = 'timestamp'
    return table.rename_axis(columns='id').stack(future_stack=True).dropna().astype(float)


input_fixtures = dict(daily=sample.generate().head(28), metrics=['steps', 'resting_hr'])
