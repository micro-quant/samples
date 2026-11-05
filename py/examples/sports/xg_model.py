import math

import pandas as pd

import examples.sports.shots as shots


def handle(matches: pd.DataFrame) -> pd.DataFrame:
    '''
    An expected goals (xG) model of a football season's shots: a logistic regression of whether
    a shot scored on its distance to goal, the angle of the goal mouth it saw, and whether it was
    a header or came from a set piece, with each term's coefficient and significance. A shot's xG
    is its chance of scoring under the model; a penalty's is the share of penalties that scored.

    The shots are made up for the season's real matches, as many scoring for each team in each
    match as the goals it really scored (see the README's Sample data).

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.

    Returns:
        A DataFrame with one row per term, intercept, distance (per metre), angle (per radian),
        header and set_piece, with the columns term, coefficient (on the log-odds of scoring),
        std_error, z, p_value and odds_ratio (how a unit more multiplies the odds of scoring).
    '''
    beta, errors = shots.fit(shots.table(matches))
    z = beta / errors
    return pd.DataFrame({
        'term': shots.TERMS,
        'coefficient': beta.round(4),
        'std_error': errors.round(4),
        'z': z.round(2),
        'p_value': [round(math.erfc(abs(value) / math.sqrt(2)), 6) for value in z],
        'odds_ratio': [round(math.exp(value), 4) for value in beta],
    })


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
)
