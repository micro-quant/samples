from typing import TypedDict

import numpy as np
import pandas as pd

import examples.sports.shots as shots

EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


class Calibration(TypedDict):
    x: pd.Series
    y: pd.Series
    diagonal: pd.Series


def handle(matches: pd.DataFrame, bins: int = 10) -> Calibration:
    '''
    How well an expected goals (xG) model is calibrated, for a Regression Chart (X: x, Y: y,
    Estimated Y: diagonal): the shots grouped by their xG into bins of equal size, each bin's
    mean xG against the share of its shots that scored. A calibrated model's points lie on the
    diagonal: shots it gives 20% score 20% of the time. sports.xg_model describes the model.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv.
        bins: how many groups to sort the shots into, by xG; 10 when left empty.

    Returns:
        x: each bin's mean xG, in %, lowest first, indexed by (timestamp, id): the i-th bin on
            the i-th day from 2000-01-01, which only pairs it with y, and the id "Shots".
        y: the share of the bin's shots that scored, in %, at the same timestamps.
        diagonal: the bin's mean xG again, the line a calibrated model's points lie on.
    '''
    if not 2 <= bins <= 50:
        raise ValueError(f'sports.xg_calibration: bins is {bins}; give 2 to 50.')
    table = shots.table(matches)
    xg = shots.xg(table).to_numpy()
    order = np.argsort(xg, kind='stable')
    groups = np.array_split(order, int(bins))
    predicted = np.array([xg[group].mean() * 100 for group in groups])
    observed = np.array([table['goal'].to_numpy()[group].mean() * 100 for group in groups])
    stamps = EPOCH + pd.to_timedelta(np.arange(len(groups)), unit='D')

    def series(values, name):
        index = pd.MultiIndex.from_arrays([stamps, [name] * len(groups)], names=['timestamp', 'id'])
        return pd.Series(np.round(values, 2), index=index)

    return Calibration(x=series(predicted, 'Shots'), y=series(observed, 'Scored (%)'),
                       diagonal=series(predicted, 'Calibrated'))


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
    bins=4,
)
