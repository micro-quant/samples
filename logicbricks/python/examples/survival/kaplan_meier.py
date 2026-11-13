from typing import TypedDict

import numpy as np
import pandas as pd
from statsmodels.duration.survfunc import SurvfuncRight

import examples.survival.trial as trial_

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


class Curves(TypedDict):
    x: pd.Series
    y: pd.Series


def handle(trial: pd.DataFrame, subgroup: str = '') -> Curves:
    '''
    The Kaplan-Meier estimate of survival by arm, for a Regression Chart (X: x, Y: y): the share
    of each arm's patients still free of the event, each month a patient had it, from
    statsmodels' SurvfuncRight. Censored patients count until their last visit, then leave the
    count. A steeper curve is a worse arm.

    Args:
        trial: one row per patient with the columns arm, months and event (1 for the event, 0 for
            censored), and age and sex for the subgroups, such as survival.sample_trial gives.
        subgroup: the patients to estimate on, such as one selected in survival.subgroups'
            table: All patients, Under 65, 65 and over, Women or Men; all patients when left
            empty.

    Returns:
        x: the months, 0 then each event's, indexed by (timestamp, id): the points in order from
            2000-01-01, a day apart, which only pairs them with y, and the arm as the id.
        y: the share still free of the event at those months, in %, at the same timestamps, with
            the id "Event-free (%)".
    '''
    rows = trial_.patients(trial, subgroup)
    months, shares, arms = [], [], []
    for arm, group in rows.groupby('arm', sort=True):
        curve = SurvfuncRight(group['months'].to_numpy(), group['event'].to_numpy())
        months += [0.0, *curve.surv_times]
        shares += [100.0, *(curve.surv_prob * 100)]
        arms += [arm] * (len(curve.surv_times) + 1)
    stamps = EPOCH + pd.to_timedelta(np.arange(len(months)), unit='D')

    def series(values, ids):
        index = pd.MultiIndex.from_arrays([stamps, ids], names=['timestamp', 'id'])
        return pd.Series(np.round(np.asarray(values, dtype=float), 2), index=index)

    return Curves(x=series(months, arms), y=series(shares, ['Event-free (%)'] * len(months)))


input_fixtures = dict(trial=trial_.sample().head(60))
