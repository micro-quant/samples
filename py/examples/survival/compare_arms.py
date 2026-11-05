import math

import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

import examples.survival.trial as trial_


def handle(trial: pd.DataFrame, subgroup: str = '', months: float = 24.0) -> pd.DataFrame:
    '''
    A trial's two arms compared, for a table: each arm's patients and events, its median time to
    the event with a 95% confidence interval, and the share free of the event at `months`, from
    Kaplan-Meier estimates (statsmodels' SurvfuncRight); then the log-rank test of whether the
    arms differ, and the hazard ratio of the second arm to the first, from a Cox proportional
    hazards model (statsmodels' PHReg), with its 95% confidence interval. A hazard ratio below 1
    means fewer events on the second arm.

    Args:
        trial: one row per patient with the columns arm, months and event (1 for the event, 0 for
            censored), and age and sex for the subgroups, such as survival.sample_trial gives.
            It needs two arms; the second in alphabetical order, such as Treatment, is compared
            to the first, such as Control.
        subgroup: the patients to compare, such as one selected in survival.subgroups' table:
            All patients, Under 65, 65 and over, Women or Men; all patients when left empty.
        months: when to read each arm's share free of the event; 24 when left empty.

    Returns:
        A DataFrame with one row per measure and a column per arm, as text, with the measure in
        the column measure: Patients, Events, Median months (95% CI), such as 14.2 (12.0 to
        16.9), or not reached, and Event-free at <months> months, then, in the second arm's
        column, the log-rank test, its chi-squared and p-value, and the hazard ratio (95% CI).
    '''
    rows = trial_.patients(trial, subgroup)
    arms = sorted(rows['arm'].unique())
    if len(arms) != 2:
        raise ValueError(f'survival.compare_arms: the trial has the arms {arms}; it needs two.')
    if months <= 0:
        raise ValueError(f'survival.compare_arms: months is {months}; it must be more than 0.')
    columns = {}
    for arm in arms:
        group = rows[rows['arm'] == arm]
        curve = SurvfuncRight(group['months'].to_numpy(), group['event'].to_numpy())
        low, high = curve.quantile_ci(0.5)
        median = float(curve.quantile(0.5))
        at = curve.surv_prob[curve.surv_times <= months]
        columns[arm] = [str(len(group)), str(int(group['event'].sum())),
                        f'{median:.1f} ({_months(low)} to {_months(high)})' if math.isfinite(median) else 'not reached',
                        f'{float(at[-1] * 100) if len(at) else 100.0:.1f}%']
    chi2, p = survdiff(rows['months'].to_numpy(), rows['event'].to_numpy(), rows['arm'].to_numpy())
    second = (rows['arm'] == arms[1]).to_numpy(dtype=float).reshape(-1, 1)
    fit = PHReg(rows['months'].to_numpy(), second, status=rows['event'].to_numpy()).fit()
    low, high = np.exp(fit.conf_int()[0])
    tests = [f'chi-squared {float(chi2):.2f}, p {_p(p)}', f'{math.exp(fit.params[0]):.2f} ({low:.2f} to {high:.2f})']
    return pd.DataFrame({
        'measure': ['Patients', 'Events', 'Median months (95% CI)', f'Event-free at {months:g} months', 'Log-rank test',
                    'Hazard ratio (95% CI)'],
        arms[0]: columns[arms[0]] + ['', ''],
        arms[1]: columns[arms[1]] + tests,
    })


def _months(value):
    return f'{float(value):.1f}' if math.isfinite(float(value)) else 'not reached'


def _p(value):
    return f'{float(value):.4f}' if value >= 0.0001 else '< 0.0001'


input_fixtures = dict(trial=trial_.sample().head(80))
