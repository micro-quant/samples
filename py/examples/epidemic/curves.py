import datetime
from typing import TypedDict

import pandas as pd

import examples.epidemic.seir as seir


class Curves(TypedDict):
    cases: pd.Series
    population: pd.Series


def handle(cases: pd.DataFrame, model: str = 'SEIR', intervention: datetime.date = None,
           reported: float = 25.0, population: int = seir.POPULATION) -> Curves:
    '''
    The cases reported each day against the epidemic model fitted to them, and the share of the
    population infected through the outbreak, with the intervention and without it, for line
    charts. epidemic.fit describes the model and the inputs.

    Args:
        cases: one row a day with the columns date and cases, such as
            epidemic.sample_outbreak gives; at least 14 days.
        model: SEIR or SIR.
        intervention: the day the intervention started; none when left empty or outside the
            cases' days.
        reported: the share of infections that are reported, in %; 25 when left empty.
        population: the people the outbreak is in, such as a city's, from 1,000; a million when
            left empty, as in the sample. The model runs out of people to infect at this size,
            so a bigger outbreak needs its own population.

    Returns:
        cases: a timeseries indexed by (timestamp, id), each day at midnight UTC, with the ids
            "Reported cases" and "<model> fitted", the model's new cases times the share
            reported.
        population: shares of the population at the end of each day, in %, with the ids
            "Infected so far", "Infected so far, without the intervention", "Infectious" and
            "Infectious, without the intervention".
    '''
    seir.check(model, reported, 'epidemic.curves', population)
    table = seir.daily(cases)
    day = seir.intervention_day(table, intervention)
    params = seir.fit(table, model, day, reported / 100, population)
    new, states = seir.run(model, params['r0'], params['effect'], day, params['seeds'], len(table), population)
    _, without = seir.run(model, params['r0'], 0.0, None, params['seeds'], len(table), population)
    dates = pd.DatetimeIndex(table['date'], name='timestamp')
    fitted = pd.DataFrame({'Reported cases': table['cases'].to_numpy(),
                           f'{model} fitted': [round(n * reported / 100, 1) for n in new]}, index=dates)

    def share(rows, compartment):
        if compartment is None:  # infected so far: everyone no longer susceptible
            return [round(100 - s / population * 100, 3) for s, *_ in rows]
        return [round(row[compartment] / population * 100, 3) for row in rows]

    shares = pd.DataFrame({'Infected so far': share(states, None),
                           'Infected so far, without the intervention': share(without, None),
                           'Infectious': share(states, 2),
                           'Infectious, without the intervention': share(without, 2)}, index=dates)
    return Curves(cases=fitted.rename_axis(columns='id').stack().astype(float),
                  population=shares.rename_axis(columns='id').stack().astype(float))


input_fixtures = dict(cases=seir.sample().head(70), intervention=datetime.date(2025, 3, 23))
