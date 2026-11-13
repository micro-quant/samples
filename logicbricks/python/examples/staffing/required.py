from typing import TypedDict

import pandas as pd

import examples.staffing.erlang as erlang


class Required(TypedDict):
    agents: pd.Series
    service_level: pd.Series


def handle(intervals: pd.DataFrame, aht: float = 300.0, answer_seconds: float = 20.0, service_level: float = 80.0,
           shrinkage: float = 30.0) -> Required:
    '''
    The agents a call centre needs in each half hour, by Erlang C, against the agents its roster
    has, and the service level the roster gives: the share of calls answered within a target
    time, such as 80% within 20 seconds.

    Erlang C takes the calls of each half hour as arriving at random and waiting for the first
    free agent. The traffic, calls × aht / 1800 seconds, is the agents they would keep busy; the
    agents required on the phones are the fewest that answer service_level % of calls within
    answer_seconds. Shrinkage, the share of rostered time spent off the phones (breaks,
    training, meetings, absence), turns them into agents required on the roster, and the roster's
    agents into the agents it has on the phones.

    Args:
        intervals: one row per half hour, with the columns timestamp, calls and rostered (the
            agents on the roster), such as staffing.sample_week gives.
        aht: the average handle time of a call, talk and wrap-up, in seconds; 300 when left
            empty.
        answer_seconds: the target time to answer, in seconds; 20 when left empty.
        service_level: the share of calls to answer within answer_seconds, in %; 80 when left
            empty.
        shrinkage: the share of the roster's time off the phones, in %; 30 when left empty.

    Returns:
        agents: a timeseries indexed by (timestamp, id), each half hour's start, with the ids
            Required (the agents to roster to meet the target) and Rostered. The half hours
            between the first and the last that have no row, as when the centre is closed
            overnight, have 0 of each, so a chart drops to 0 then.
        service_level: a timeseries indexed by (timestamp, id), with the ids "With the roster"
            (the % of calls answered within answer_seconds with the roster's agents, 0 when they
            can't keep up with the calls) and Target.
    '''
    erlang.check(aht, answer_seconds, service_level, shrinkage, 'staffing.required')
    rows = erlang.model(intervals, aht, answer_seconds, service_level, shrinkage).set_index('timestamp')
    agents = pd.DataFrame({'Required': rows['required'].astype(float), 'Rostered': rows['rostered']})
    if len(agents):
        every = pd.date_range(agents.index.min(), agents.index.max(), freq=f'{erlang.INTERVAL_SECONDS}s',
                              name='timestamp')
        agents = agents.reindex(every, fill_value=0.0)
    levels = pd.DataFrame({'With the roster': rows['service_level'].round(2), 'Target': float(service_level)},
                          index=rows.index)
    return Required(
        agents=agents.rename_axis(columns='id').stack(future_stack=True).astype(float),
        service_level=levels.rename_axis(columns='id').stack(future_stack=True).astype(float),
    )


input_fixtures = dict(intervals=erlang.sample_week().head(48), aht=240.0)
