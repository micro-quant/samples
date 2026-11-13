import pandas as pd

import examples.health.sample as sample


def handle(daily: pd.DataFrame, entry: pd.DataFrame = None) -> pd.DataFrame:
    '''
    A log of days, such as a fitness tracker's, with a day entered in a Form added, or replacing
    the day it names.

    Args:
        daily: one row per day with the columns date, steps, sleep_hours, resting_hr, workout and
            workout_minutes, such as utils.df.read_csv of health_daily.csv, a made-up year of a
            tracker's data (see the README's Sample data).
        entry: a Form's record, one row with a date and any of the other columns; the columns it
            leaves out, or leaves empty, keep the day's values. On a new day, steps,
            sleep_hours and resting_hr it leaves out stay missing (NaN), which the weekly
            averages and goals skip, workout is rest and workout_minutes 0. Nothing is added
            when it's empty or has no date.

    Returns:
        The days, sorted by date, with date as text (2025-06-30), steps, sleep_hours,
        resting_hr and workout_minutes as numbers, and workout (run, ride, strength, yoga or
        rest). Nothing leaves the dagboard: entries stay in its inputs.
    '''
    days = sample.days(daily)
    if isinstance(entry, pd.DataFrame) and not entry.empty and 'date' in entry.columns:
        record = entry.iloc[-1]
        when = pd.to_datetime(record['date'], utc=True, errors='coerce')
        if not pd.isna(when):
            when = when.normalize()
            known = days[days['date'] == when]
            row = known.iloc[0].to_dict() if not known.empty else {
                'date': when, 'steps': float('nan'), 'sleep_hours': float('nan'), 'resting_hr': float('nan'),
                'workout': 'rest', 'workout_minutes': 0.0}
            for col in sample.NUMBERS:
                value = pd.to_numeric(record.get(col), errors='coerce') if col in entry.columns else float('nan')
                if not pd.isna(value):
                    row[col] = float(value)
            if 'workout' in entry.columns and str(record.get('workout') or '').strip():
                row['workout'] = str(record['workout']).strip().lower()
            days = sample.days(pd.concat([days[days['date'] != when], pd.DataFrame([row])], ignore_index=True))
    days['date'] = days['date'].dt.strftime('%Y-%m-%d')
    return days[sample.COLUMNS]


input_fixtures = dict(
    daily=sample.generate().head(7),
    entry=pd.DataFrame({'date': ['2025-01-08'], 'steps': [10250], 'sleep_hours': [7.4], 'resting_hr': [55],
                        'workout': ['run'], 'workout_minutes': [42]}),
)
