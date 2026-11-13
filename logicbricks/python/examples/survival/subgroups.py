import math

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

import examples.survival.trial as trial_


def handle(trial: pd.DataFrame) -> pd.DataFrame:
    '''
    A trial's hazard ratio in each subgroup of its patients, for a table to select a subgroup
    from: all patients, by age (under 65, 65 and over) and by sex, each with its patients,
    events and the hazard ratio of the second arm to the first from a Cox proportional hazards
    model (statsmodels' PHReg), with its 95% confidence interval and p-value. A subgroup's
    interval that crosses 1 can't tell the arms apart on its own.

    Args:
        trial: one row per patient with the columns arm, months, event, age and sex, such as
            survival.sample_trial gives, with two arms.

    Returns:
        A DataFrame with one row per subgroup, with the columns subgroup, patients, events,
        hazard_ratio, ci_from, ci_to and p_value.
    '''
    rows = []
    for name in trial_.SUBGROUPS:
        group = trial_.patients(trial, name)
        arms = sorted(group['arm'].unique())
        if len(arms) != 2:
            raise ValueError(f'survival.subgroups: the subgroup {name} has the arms {arms}; it needs two.')
        second = (group['arm'] == arms[1]).to_numpy(dtype=float).reshape(-1, 1)
        fit = PHReg(group['months'].to_numpy(), second, status=group['event'].to_numpy()).fit()
        low, high = np.exp(fit.conf_int()[0])
        rows.append((name, float(len(group)), float(group['event'].sum()), round(math.exp(fit.params[0]), 3),
                     round(float(low), 3), round(float(high), 3), round(float(fit.pvalues[0]), 6)))
    return pd.DataFrame(rows, columns=['subgroup', 'patients', 'events', 'hazard_ratio', 'ci_from', 'ci_to', 'p_value'])


input_fixtures = dict(trial=trial_.sample())
