import pandas as pd

import examples.staffing.erlang as erlang


def handle(intervals: pd.DataFrame, aht: float = 300.0, answer_seconds: float = 20.0, service_level: float = 80.0,
           shrinkage: float = 30.0) -> pd.DataFrame:
    '''
    A call centre's days side by side, for a table: each day's calls, the agent hours Erlang C
    requires against the roster's, the half hours short of agents, and the service level the day
    got. staffing.required describes the model and the inputs. A roster can have more agent hours
    than required and still miss the target, when its agents are on at the wrong times.

    Args:
        intervals: one row per half hour, with the columns timestamp, calls and rostered, such as
            staffing.sample_week gives.
        aht: the average handle time of a call, in seconds.
        answer_seconds: the target time to answer, in seconds.
        service_level: the share of calls to answer within answer_seconds, in %.
        shrinkage: the share of the roster's time off the phones, in %.

    Returns:
        A DataFrame with one row per day, in order, with the columns date (text, 2025-06-02),
        day (Mon to Sun), calls, required_hours and rostered_hours (agent hours on the roster),
        short_intervals (the half hours with fewer agents than required) and service_level (the
        share of the day's calls answered within answer_seconds, each half hour weighted by its
        calls, from 0 to 1, which a table's 0.0% format shows as a %).
    '''
    erlang.check(aht, answer_seconds, service_level, shrinkage, 'staffing.by_day')
    rows = erlang.model(intervals, aht, answer_seconds, service_level, shrinkage)
    hours = erlang.INTERVAL_SECONDS / 3600
    rows['date'] = rows['timestamp'].dt.normalize()
    rows['answered'] = rows['service_level'] * rows['calls']
    rows['short'] = (rows['rostered'] < rows['required']).astype(float)
    days = rows.groupby('date').agg(calls=('calls', 'sum'), required=('required', 'sum'), rostered=('rostered', 'sum'),
                                    short=('short', 'sum'), answered=('answered', 'sum'))
    return pd.DataFrame({
        'date': days.index.strftime('%Y-%m-%d'),
        'day': days.index.strftime('%a'),
        'calls': days['calls'].to_numpy(),
        'required_hours': (days['required'] * hours).to_numpy(dtype=float),
        'rostered_hours': (days['rostered'] * hours).to_numpy(dtype=float),
        'short_intervals': days['short'].to_numpy(),
        'service_level': (days['answered'] / 100 / days['calls'].where(days['calls'] > 0)).fillna(1.0).round(3).to_numpy(),
    })


input_fixtures = dict(intervals=erlang.sample_week().head(48))
