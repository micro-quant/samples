import pandas as pd

import examples.sports.football as football


def handle(matches: pd.DataFrame, team: str = '') -> pd.Series:
    '''
    One football team's goal difference in each match, its goals minus its opponent's, for a
    bar chart of its season, such as for a team selected in the league table.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.
        team: the team, as matches names it; the leader of the table when left empty, as when
            nothing is selected.

    Returns:
        A timeseries indexed by (timestamp, id): each match's day at midnight UTC, with the team
        as the id and the goal difference as the value, above 0 for a win.
    '''
    games = football.played(matches)
    picked = football.team_or_leader(games, team)
    mine = games[games['team'] == picked]
    index = pd.MultiIndex.from_arrays([mine['date'], [picked] * len(mine)], names=['timestamp', 'id'])
    return pd.Series((mine['goals_for'] - mine['goals_against']).to_numpy(dtype=float), index=index)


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
