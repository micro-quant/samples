import pandas as pd

import examples.staffing.erlang as erlang


def handle() -> pd.DataFrame:
    '''
    A made-up call centre's week, for the other staffing bricks: its calls per half hour from
    Monday 2025-06-02 to Sunday 2025-06-08, open from 08:00 to 20:00, and the agents its roster
    puts on each half hour. Mondays are busiest and weekends quiet, with a peak in the late
    morning and another after lunch. The roster has three shifts on weekdays, the same every day,
    and two at weekends. It's generated from a fixed seed, so it's the same on every run.

    Returns:
        One row per half hour the centre is open, in time order, with the columns timestamp (the
        half hour's start, UTC), calls (the calls that arrived in it) and rostered (the agents
        on the roster then).
    '''
    return erlang.sample_week()


input_fixtures = dict()
