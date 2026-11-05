'''Shared code for the sports bricks' expected goals (xG): made-up shots for a season of real
matches, and a logistic regression of their chance of scoring. This module has no handle, so the
worker doesn't list it as a brick.

The shots are synthetic. Each team takes a made-up number of shots in each match, more when it
scored more, from made-up places, with its foot or its head, in open play, from a set piece or
from the penalty spot. Each shot's chance of scoring follows a made-up model of its distance and
angle, and exactly as many of the team's shots score as the goals it really scored, picked by
those chances, so each team's goals are the real ones. They're generated in code from a fixed
seed, using only random.Random's random(), whose sequence Python keeps the same across versions,
so every run gives the same shots and no file ships.

The model fitted to them is a logistic regression, by iteratively reweighted least squares, of
whether a shot scored on its distance, its angle, and whether it was a header or from a set
piece; penalties, a fixed situation, get the share of them that scored.
'''
import functools
import math
import random

import numpy as np
import pandas as pd

import examples.sports.football as football

SEED = 1669
GOAL_WIDTH = 7.32  # metres
PENALTY_DISTANCE = 11.0
TERMS = ['intercept', 'distance', 'angle', 'header', 'set_piece']
# The made-up model the shots follow: the log-odds of scoring by TERMS, angle in radians
TRUE = [-1.1, -0.11, 1.3, -0.9, -0.25]
PENALTY_CHANCE = 0.78
COLUMNS = ['date', 'team', 'opponent', 'x', 'y', 'distance', 'angle', 'header', 'set_piece', 'penalty', 'goal']


def table(matches: pd.DataFrame) -> pd.DataFrame:
    '''The made-up shots of the played matches, one row each, in date order: date (UTC midnight),
    team, opponent, x and y (the place: metres from the goal line, and across from the middle of
    the goal), distance (metres to the middle of the goal), angle (radians of the goal mouth the
    shooter sees), header, set_piece and penalty (1 or 0), and goal (1 when it scored). Kept per
    process for the same matches, so the bricks of one dagboard make them once; don't change what
    it returns.'''
    games = football.played(matches)
    key = tuple(zip(games['date'], games['team'], games['opponent'], games['goals_for']))
    return _shots(key)


@functools.lru_cache(maxsize=4)
def _shots(key):
    rng = random.Random(SEED)
    rows = []
    for date, team, opponent, goals in key:
        count = max(goals + 1, _poisson(rng, 8.5 + 2.2 * goals))
        shots = [_shot(rng) for _ in range(count)]
        chances = [chance(*shot[2:7]) for shot in shots]
        scored = _pick(rng, chances, goals)
        for at, shot in enumerate(shots):
            rows.append((date, team, opponent, *shot, int(at in scored)))
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame['date'] = pd.to_datetime(frame['date'], utc=True)
    return frame


def chance(distance, angle, header, set_piece, penalty):
    '''A shot's chance of scoring under the made-up model the shots follow.'''
    if penalty:
        return PENALTY_CHANCE
    logit = sum(b * v for b, v in zip(TRUE, [1.0, distance, angle, header, set_piece]))
    return 1 / (1 + math.exp(-logit))


def place(x, y):
    '''(distance, angle) of a shot from x metres off the goal line and y across from the middle.'''
    distance = math.hypot(x, y)
    half = GOAL_WIDTH / 2
    angle = math.atan2(GOAL_WIDTH * x, x * x + y * y - half * half)
    return distance, angle if angle >= 0 else angle + math.pi


def fit(shots: pd.DataFrame):
    '''The logistic regression of goal on TERMS over the shots that aren't penalties: (coefficients,
    standard errors), each by TERMS, by iteratively reweighted least squares.'''
    open_shots = shots[shots['penalty'] == 0]
    if open_shots['goal'].nunique() < 2:
        raise ValueError('sports: the shots need some goals and some misses to fit a model.')
    design = np.column_stack([np.ones(len(open_shots))] + [open_shots[t].to_numpy(dtype=float) for t in TERMS[1:]])
    goals = open_shots['goal'].to_numpy(dtype=float)
    beta = np.zeros(design.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-design @ beta))
        weights = p * (1 - p)
        hessian = design.T @ (design * weights[:, None])
        step = np.linalg.solve(hessian, design.T @ (goals - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-design @ beta))
    covariance = np.linalg.inv(design.T @ (design * (p * (1 - p))[:, None]))
    return beta, np.sqrt(np.diag(covariance))


def xg(shots: pd.DataFrame) -> pd.Series:
    '''Each shot's expected goals under the model fitted to all of them: penalties get the share of
    penalties that scored.'''
    beta, _ = fit(shots)
    design = np.column_stack([np.ones(len(shots))] + [shots[t].to_numpy(dtype=float) for t in TERMS[1:]])
    values = 1 / (1 + np.exp(-design @ beta))
    penalties = shots['penalty'] == 1
    rate = shots.loc[penalties, 'goal'].mean() if penalties.any() else PENALTY_CHANCE
    return pd.Series(np.where(penalties, rate, values), index=shots.index)


def _shot(rng):
    '''A made-up shot: (x, y, distance, angle, header, set_piece, penalty).'''
    if rng.random() < 0.02:
        return (PENALTY_DISTANCE, 0.0, PENALTY_DISTANCE, place(PENALTY_DISTANCE, 0.0)[1], 0, 0, 1)
    header = int(rng.random() < 0.17)
    set_piece = int(rng.random() < 0.25)
    # Headers come from close in; other shots from anywhere up to 35 m, most inside the box
    depth = 3 + (9 if header else 30) * rng.random() ** (1.0 if header else 1.6)
    across = (rng.random() * 2 - 1) * (9 if header else 20) * (0.4 + 0.6 * rng.random())
    distance, angle = place(depth, across)
    return (round(depth, 1), round(across, 1), round(distance, 2), round(angle, 4), header, set_piece, 0)


def _pick(rng, chances, goals):
    '''`goals` of the shots' positions, picked without replacement in proportion to their chances.'''
    left = dict(enumerate(chances))
    picked = set()
    for _ in range(min(goals, len(left))):
        draw = rng.random() * sum(left.values())
        for at, weight in left.items():
            draw -= weight
            if draw < 0:
                break
        picked.add(at)
        del left[at]
    return picked


def _poisson(rng, rate):
    '''A Poisson draw from random() alone, by Knuth's method.'''
    limit, count, product = math.exp(-rate), 0, rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count
