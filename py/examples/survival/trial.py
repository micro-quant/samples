'''Shared code for the survival bricks: the sample trial, how the bricks read a trial's table, and
its subgroups. This module has no handle, so the worker doesn't list it as a brick.

The sample trial is synthetic: 400 made-up patients randomised 1:1 to a control arm or a new
treatment, enrolled over the first 18 months, and followed until month 42 at the latest. Each
patient's time to the event, such as the disease progressing, is drawn from a Weibull
distribution whose hazard the treatment lowers by about a third, more in younger patients; some
patients leave the trial early. A patient who hasn't had the event when last seen is censored:
their time counts, but not as an event. It's generated in code from a fixed seed, using only
random.Random's random(), whose sequence Python keeps the same across versions, so every run gives
the same trial and no file ships. Nobody's real health data is in it.
'''
import math
import random

import pandas as pd

SEED = 1669
PATIENTS = 400
ARMS = ['Control', 'Treatment']
COLUMNS = ['patient', 'arm', 'age', 'sex', 'months', 'event']
ALL = 'All patients'
# subgroup -> (the column it reads, the values it keeps)
SUBGROUPS = {
    ALL: (None, None),
    'Under 65': ('age', lambda ages: ages < 65),
    '65 and over': ('age', lambda ages: ages >= 65),
    'Women': ('sex', lambda sexes: sexes == 'F'),
    'Men': ('sex', lambda sexes: sexes == 'M'),
}


def sample() -> pd.DataFrame:
    '''The sample trial as a DataFrame with the COLUMNS: patient (P001 to P400), arm (Control or
    Treatment), age, sex (F or M), months (from randomisation to the event or the last visit,
    to a tenth) and event (1 for the event, 0 for censored).'''
    rng = random.Random(SEED)
    rows = []
    for number in range(1, PATIENTS + 1):
        arm = ARMS[number % 2]
        age = int(round(min(max(62 + 9 * _normal(rng), 35), 88)))
        sex = 'F' if rng.random() < 0.48 else 'M'
        # Weibull with shape 1.3 and a median of 16 months on control; the treatment's hazard
        # ratio is 0.55 under 65 and 0.8 from 65
        ratio = 1.0 if arm == 'Control' else 0.55 if age < 65 else 0.8
        scale = 16 / math.log(2) ** (1 / 1.3) * (1 + 0.01 * (65 - age))
        event_time = scale * (-math.log(1 - rng.random()) / ratio) ** (1 / 1.3)
        follow_up = 42 - 18 * rng.random()  # enrolled over 18 months, the trial ends at month 42
        dropout = -math.log(1 - rng.random()) * 120  # about 1 in 10 leave in a year
        months = min(event_time, follow_up, dropout)
        rows.append((f'P{number:03d}', arm, age, sex, max(round(months, 1), 0.1),
                     int(event_time <= min(follow_up, dropout))))
    return pd.DataFrame(rows, columns=COLUMNS)


def patients(trial: pd.DataFrame, subgroup: str = '') -> pd.DataFrame:
    '''The trial's table as the bricks use it, its rows in `subgroup`: months as floats, event as
    ints, arm as text. subgroup is one of SUBGROUPS, all patients when empty.'''
    missing = [col for col in ['arm', 'months', 'event'] if col not in trial.columns]
    if missing:
        raise KeyError(f'survival: trial has no column {missing}; it needs arm, months and event, one row per '
                       'patient, as survival.sample_trial gives.')
    out = trial.copy()
    out['arm'] = out['arm'].astype(str)
    out['months'] = pd.to_numeric(out['months'], errors='coerce').astype(float)
    out['event'] = pd.to_numeric(out['event'], errors='coerce').fillna(0).astype(int)
    out = out.dropna(subset=['months'])
    name = (subgroup or '').strip() or ALL
    if name not in SUBGROUPS:
        raise ValueError(f'survival: no subgroup {name!r}; the subgroups are {list(SUBGROUPS)}.')
    column, keeps = SUBGROUPS[name]
    if column is None:
        return out.reset_index(drop=True)
    if column not in out.columns:
        raise KeyError(f'survival: the subgroup {name!r} needs the column {column}.')
    return out[keeps(out[column])].reset_index(drop=True)


def _normal(rng):
    '''A standard normal draw, by Box-Muller from random() alone.'''
    return math.sqrt(-2 * math.log(1 - rng.random())) * math.cos(2 * math.pi * rng.random())
