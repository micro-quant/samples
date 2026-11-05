import pandas as pd

import examples.sports.football as football


def handle(matches: pd.DataFrame, team: str = '') -> pd.DataFrame:
    '''
    One football team's matches: date, opponent, venue, score, result and its points so far, to
    list the games of a team picked in a dagboard, such as one selected in the league table.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.
        team: the team, as matches names it, such as Arsenal FC; the leader of the table when
            left empty, as when nothing is selected.

    Returns:
        A DataFrame with one row per match of the team, in date order, with the columns date
        (as text, 2023-08-12), matchday (when matches has it), venue (H or A), opponent, score
        (the team's goals first, such as 2-1), result (W, D or L), points and total (its points
        so far).
    '''
    games = football.played(matches)
    picked = football.team_or_leader(games, team)
    mine = games[games['team'] == picked]
    out = pd.DataFrame({
        'date': mine['date'].dt.strftime('%Y-%m-%d'),
        'matchday': mine['matchday'],
        'venue': mine['venue'],
        'opponent': mine['opponent'],
        'score': mine['goals_for'].astype(str) + '-' + mine['goals_against'].astype(str),
        'result': mine['result'],
        'points': mine['points'].astype(int),
        'total': mine['points'].cumsum().astype(int),
    })
    if out['matchday'].isna().all():
        out = out.drop(columns='matchday')
    else:
        out['matchday'] = out['matchday'].astype(int)
    return out.reset_index(drop=True)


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
