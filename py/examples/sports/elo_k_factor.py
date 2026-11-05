from typing import TypedDict

import numpy as np
import pandas as pd

import examples.sports.ratings as ratings

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')
K_VALUES = list(range(4, 81, 4))


class KFactor(TypedDict):
    x: pd.Series
    y: pd.Series
    brier: float
    best_k: float


def handle(matches: pd.DataFrame, k: float = 20.0, home_advantage: float = 60.0) -> KFactor:
    '''
    How well Elo ratings with each K-factor predicted a football season, to pick one: the Brier
    score of the predictions for K from 4 to 80, for a Regression Chart (X: x, Y: y), and for the
    K picked. A lower score predicts better: a K too low lets the ratings lag the teams' form, a
    K too high chases each result. sports.elo_table describes the ratings and the score.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.
        k: the K-factor picked; 20 when left empty.
        home_advantage: the Elo points the home team plays as if it had in addition; 60 when
            left empty.

    Returns:
        x: the K-factors 4, 8, ..., 80, indexed by (timestamp, id): the i-th on the i-th day
            from 2000-01-01, which only pairs it with y, and the id "Brier score".
        y: the Brier score of each, at the same timestamps, with the id "Brier score".
        brier: the Brier score with the K picked.
        best_k: the K-factor of 4 to 80 with the lowest Brier score.
    '''
    ratings.check(k, home_advantage, 'sports.elo_k_factor')
    scores = [ratings.brier(ratings.run(matches, value, home_advantage)) for value in K_VALUES]
    index = pd.MultiIndex.from_arrays(
        [EPOCH + pd.to_timedelta(np.arange(len(K_VALUES)), unit='D'), ['Brier score'] * len(K_VALUES)],
        names=['timestamp', 'id'])
    return KFactor(
        x=pd.Series(np.asarray(K_VALUES, dtype=float), index=index),
        y=pd.Series(np.round(scores, 4), index=index),
        brier=round(ratings.brier(ratings.run(matches, k, home_advantage)), 4),
        best_k=float(K_VALUES[int(np.argmin(scores))]),
    )


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
)
