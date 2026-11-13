import pandas as pd

import examples.sports.shots as shots


def handle(matches: pd.DataFrame) -> pd.DataFrame:
    '''
    Each football team's season by expected goals (xG), for a table to select a team from: its
    shots, goals and xG, and its opponents', and how far its goals beat its xG, which finishing,
    or luck, makes up. sports.xg_model describes the model.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv.

    Returns:
        A DataFrame with one row per team, by xG difference (xg minus xg_against), highest
        first, with the columns team, shots, goals, xg, goals_minus_xg, shots_against,
        goals_against, xg_against and xg_difference, xG to one decimal place.
    '''
    table = shots.table(matches).assign(xg=lambda frame: shots.xg(frame))
    made = table.groupby('team').agg(shots=('goal', 'size'), goals=('goal', 'sum'), xg=('xg', 'sum'))
    faced = table.groupby('opponent').agg(shots_against=('goal', 'size'), goals_against=('goal', 'sum'),
                                          xg_against=('xg', 'sum'))
    out = made.join(faced, how='outer').fillna(0)
    out['goals_minus_xg'] = out['goals'] - out['xg']
    out['xg_difference'] = out['xg'] - out['xg_against']
    out = out.rename_axis('team').reset_index().sort_values(['xg_difference', 'team'], ascending=[False, True],
                                                              kind='stable')
    for column in ['xg', 'goals_minus_xg', 'xg_against', 'xg_difference']:
        out[column] = out[column].round(1)
    columns = ['team', 'shots', 'goals', 'xg', 'goals_minus_xg', 'shots_against', 'goals_against', 'xg_against',
               'xg_difference']
    return out[columns].astype({c: float for c in columns[1:]}).reset_index(drop=True)


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
)
