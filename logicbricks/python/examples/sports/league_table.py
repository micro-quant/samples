import datetime

import pandas as pd

import examples.sports.football as football


def handle(matches: pd.DataFrame, until: datetime.date = None) -> pd.DataFrame:
    '''
    A football league's table from its results: each team's games, wins, draws, losses, goals,
    points and form, ranked as the Premier League ranks them.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv (the 2023/24
            Premier League, CC0). Matches without a score are left out.
        until: the last day to count; every match when left empty.

    Returns:
        A DataFrame indexed by position (1 for the leader), with the columns team, played, won,
        drawn, lost, goals_for, goals_against, goal_difference, points and form (the last five
        results, oldest first, such as "W W D L W"). Teams rank by points, then goal
        difference, then goals scored. Points are 3 for a win and 1 for a draw, without the
        deductions a league may impose (Everton lost 8 points in 2023/24, and Nottingham Forest
        4). Select a row in a Table to drive bricks that take a team, through
        utils.selection.row_value with the column team.
    '''
    games = football.until(football.played(matches), until)
    table = football.standings(games)
    form = games.groupby('team')['result'].apply(lambda results: ' '.join(results.tail(5)))
    table['form'] = table['team'].map(form).fillna('')
    table.index = pd.RangeIndex(1, len(table) + 1, name='position')
    columns = ['team', 'played', 'won', 'drawn', 'lost', 'goals_for', 'goals_against', 'goal_difference', 'points', 'form']
    return table[columns].astype({col: int for col in columns[1:-1]})


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
)
