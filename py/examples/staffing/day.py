import datetime
import math

import pandas as pd

import examples.staffing.erlang as erlang


def handle(intervals: pd.DataFrame, day: datetime.datetime = None, aht: float = 300.0, answer_seconds: float = 20.0,
           service_level: float = 80.0, shrinkage: float = 30.0) -> pd.DataFrame:
    '''
    One day of a call centre, half hour by half hour, for a table: its calls, the agents Erlang C
    requires and the roster's, and how its calls were answered, such as for the day a viewer
    selected on a chart of the week. staffing.required describes the model and the inputs.

    Args:
        intervals: one row per half hour, with the columns timestamp, calls and rostered, such as
            staffing.sample_week gives.
        day: any moment in the day, such as a chart's Selected Timestamp; the day with the most
            calls when left empty, as when nothing is selected.
        aht: the average handle time of a call, in seconds.
        answer_seconds: the target time to answer, in seconds.
        service_level: the share of calls to answer within answer_seconds, in %.
        shrinkage: the share of the roster's time off the phones, in %.

    Returns:
        A DataFrame with one row per half hour of the day, with the columns time (text, such as
        Mon 09:30), calls, erlangs (the traffic), required (agents to roster), rostered, gap
        (rostered minus required, below 0 when short), service_level (the share answered within
        answer_seconds), average_wait (the average speed of answer, as text such as 12.5 s, or
        "queue grows" when the agents can't keep up with the calls) and occupancy (the share of
        the agents' time on calls). The shares are from 0 to 1, which a table's 0.0% format shows
        as a %. No rows when the day has none.
    '''
    erlang.check(aht, answer_seconds, service_level, shrinkage, 'staffing.day')
    rows = erlang.model(intervals, aht, answer_seconds, service_level, shrinkage)
    dates = rows['timestamp'].dt.normalize()
    if day is None:
        picked = rows.groupby(dates)['calls'].sum().idxmax() if len(rows) else None
    else:
        when = pd.Timestamp(day)
        picked = (when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')).normalize()
    mine = rows[dates == picked]
    return pd.DataFrame({
        'time': mine['timestamp'].dt.strftime('%a %H:%M'),
        'calls': mine['calls'],
        'erlangs': mine['erlangs'].round(2),
        'required': mine['required'].astype(float),
        'rostered': mine['rostered'],
        'gap': mine['rostered'] - mine['required'],
        'service_level': (mine['service_level'] / 100).round(3),
        'average_wait': ['queue grows' if math.isinf(asa) else f'{asa:.1f} s' for asa in mine['asa_seconds']],
        'occupancy': (mine['occupancy'] / 100).round(3),
    }).reset_index(drop=True)


input_fixtures = dict(intervals=erlang.sample_week().head(48),
                      day=datetime.datetime(2025, 6, 3, 12, tzinfo=datetime.timezone.utc))
