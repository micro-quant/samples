import datetime
from typing import TypedDict

import numpy as np
import pandas as pd

import examples.epidemic.seir as seir


class Fit(TypedDict):
    r0: float
    summary: pd.DataFrame


def handle(cases: pd.DataFrame, model: str = 'SEIR', intervention: datetime.date = None,
           reported: float = 25.0, population: int = seir.POPULATION) -> Fit:
    '''
    An epidemic model fitted to the cases reported each day, with an intervention, such as
    distancing, from a date picked: R0, how much the intervention cut transmission, and the peak,
    against what the model says would have happened without it.

    SEIR splits the population into the susceptible, the exposed (infected, not yet infectious,
    for 5 days), the infectious (for 7 days) and the removed; SIR leaves out the exposed. R0 is
    how many people one case infects in a population with no immunity, and the intervention
    multiplies it by 1 - its cut from its day on. The fit picks R0, the cut and the infections on
    the first day that best match the logarithm of the cases, by least squares; the share of
    infections reported is given, since the cases alone can't tell it from the size of the
    outbreak. Try other dates: the fit's error is lowest near the real one.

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
        r0: the R0 fitted.
        summary: a DataFrame with one row per measure and the columns measure,
            with_intervention and without (the same R0 and first day with no intervention), as
            text: R0, the cut in transmission, R after the intervention (R0 times 1 - the cut),
            the peak day, the cases reported at the peak, the share of the population infected
            by the last day, the cases reported in all, and the fit's error (the root mean
            squared error of log(1 + cases)).
    '''
    seir.check(model, reported, 'epidemic.fit', population)
    table = seir.daily(cases)
    day = seir.intervention_day(table, intervention)
    params = seir.fit(table, model, day, reported / 100, population)
    days = len(table)
    rows = []
    for effect, at in ((params['effect'], day), (0.0, None)):
        new, states = seir.run(model, params['r0'], effect, at, params['seeds'], days, population)
        peak = int(np.argmax(new))
        rows.append([
            f"{params['r0']:.2f}",
            f'{effect * 100:.0f}%' if at is not None else 'none',
            f"{params['r0'] * (1 - effect):.2f}",
            table['date'].iloc[peak].strftime('%a %d %b %Y'),
            f'{new[peak] * reported / 100:,.0f}',
            f'{(population - states[-1][0]) / population * 100:.1f}%',
            f'{sum(new) * reported / 100:,.0f}',
        ])
    measures = ['R0', 'Cut in transmission', 'R after the intervention', 'Peak day', 'Cases reported at the peak',
                'Population infected by the last day', 'Cases reported in all']
    summary = pd.DataFrame({'measure': measures, 'with_intervention': rows[0], 'without': rows[1]})
    error = pd.DataFrame({'measure': ["The fit's error (RMSE of log cases)"],
                          'with_intervention': [f"{params['rmse']:.3f}"], 'without': ['']})
    return Fit(r0=round(params['r0'], 2), summary=pd.concat([summary, error], ignore_index=True))


input_fixtures = dict(cases=seir.sample().head(70), intervention=datetime.date(2025, 3, 23))
