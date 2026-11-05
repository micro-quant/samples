import datetime

import numpy as np
import pandas as pd

import examples.epidemic.seir as seir


def handle(cases: pd.DataFrame, day: datetime.datetime = None, model: str = 'SEIR',
           intervention: datetime.date = None, reported: float = 25.0,
           population: int = seir.POPULATION) -> pd.DataFrame:
    '''
    The population on one day of an outbreak, by compartment, under the epidemic model fitted
    to its cases, with the intervention and without it, such as for the day a viewer selected on
    a chart of the cases. epidemic.fit describes the model and the inputs.

    Args:
        cases: one row a day with the columns date and cases, such as
            epidemic.sample_outbreak gives; at least 14 days.
        day: any moment in the day, such as a chart's Selected Timestamp; the model's peak when
            left empty, as when nothing is selected, or outside the cases' days.
        model: SEIR or SIR.
        intervention: the day the intervention started; none when left empty or outside the
            cases' days.
        reported: the share of infections that are reported, in %; 25 when left empty.
        population: the people the outbreak is in, such as a city's, from 1,000; a million when
            left empty, as in the sample. The model runs out of people to infect at this size,
            so a bigger outbreak needs its own population.

    Returns:
        A DataFrame with one row per compartment, Susceptible, Exposed (SEIR only), Infectious
        and Removed, then the day's new cases and those reported, with the columns date (the
        day, as text such as Sun 23 Mar 2025), measure, with_intervention and without (people),
        and with_share and without_share (the % of the population, as text such as 1.25%;
        empty for the cases).
    '''
    seir.check(model, reported, 'epidemic.on_day', population)
    table = seir.daily(cases)
    at = seir.intervention_day(table, intervention)
    params = seir.fit(table, model, at, reported / 100, population)
    runs = [seir.run(model, params['r0'], effect, start, params['seeds'], len(table), population)
            for effect, start in ((params['effect'], at), (0.0, None))]
    index = int(np.argmax(runs[0][0]))
    if day is not None:
        when = pd.Timestamp(day)
        when = (when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')).normalize()
        picked = (when - table['date'].iloc[0]).days
        if 0 <= picked < len(table):
            index = picked
    measures = [name for name in seir.COMPARTMENTS if model == 'SEIR' or name != 'Exposed']
    columns = {}
    for name, (new, states) in zip(['with_intervention', 'without'], runs):
        state = dict(zip(seir.COMPARTMENTS, states[index]))
        columns[name] = [round(state[m]) for m in measures] + [round(new[index]), round(new[index] * reported / 100)]
    out = pd.DataFrame({'date': table['date'].iloc[index].strftime('%a %d %b %Y'),
                        'measure': measures + ['New cases', 'New cases reported'], **columns})
    for name, share in (('with_intervention', 'with_share'), ('without', 'without_share')):
        out[share] = [f'{people / population * 100:.2f}%' if at < len(measures) else ''
                      for at, people in enumerate(out[name])]
    return out[['date', 'measure', 'with_intervention', 'with_share', 'without', 'without_share']]


input_fixtures = dict(cases=seir.sample().head(70), day=datetime.datetime(2025, 3, 1),
                      intervention=datetime.date(2025, 3, 23))
