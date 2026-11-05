from typing import TypedDict

import numpy as np
import pandas as pd

import examples.sports.football as football
import examples.sports.shots as shots

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


class ShotMap(TypedDict):
    x: pd.Series
    y: pd.Series


def handle(matches: pd.DataFrame, team: str = '') -> ShotMap:
    '''
    One football team's shots on a map of the pitch, for a Regression Chart (X: x, Y: y), such as
    for the team selected in sports.xg_table's table: where each shot was taken from, goals in
    one colour and misses in another. The shots are made up (see sports.xg_model).

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv.
        team: the team, as matches names it; the leader of the table when left empty, as when
            nothing is selected.

    Returns:
        x: each shot's place across the pitch, in metres from the middle of the goal, indexed by
            (timestamp, id): the i-th shot on the i-th day from 2000-01-01, which only pairs it
            with y, and "Goal" or "Missed" as the id.
        y: its distance from the goal line, in metres, at the same timestamps, with the id
            "Metres from the goal line".
    '''
    picked = football.team_or_leader(football.played(matches), team)
    mine = shots.table(matches)
    mine = mine[mine['team'] == picked].sort_values('goal', kind='stable')
    stamps = EPOCH + pd.to_timedelta(np.arange(len(mine)), unit='D')

    def series(values, ids):
        index = pd.MultiIndex.from_arrays([stamps, ids], names=['timestamp', 'id'])
        return pd.Series(np.asarray(values, dtype=float), index=index)

    return ShotMap(x=series(mine['y'], ['Goal' if goal else 'Missed' for goal in mine['goal']]),
                   y=series(mine['x'], ['Metres from the goal line'] * len(mine)))


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
    team='Arsenal FC',
)
