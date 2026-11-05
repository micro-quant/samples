import pandas as pd

import examples.sports.football as football
import examples.sports.ratings as ratings


def handle(matches: pd.DataFrame, team: str = '', k: float = 20.0, home_advantage: float = 60.0) -> pd.DataFrame:
    '''
    One football team's matches with the Elo ratings' predictions, for a table, such as for the
    team selected in sports.elo_table's table: the two ratings before each match, the team's
    chance of winning as Elo saw it, the result, and the points its rating gained or lost.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.
        team: the team, as matches names it; the top-rated team at the end when left empty, as
            when nothing is selected.
        k: the K-factor, how many points a rating can move in one match; 20 when left empty.
        home_advantage: the Elo points the home team plays as if it had in addition; 60 when
            left empty.

    Returns:
        A DataFrame with one row per match of the team, in date order, with the columns date
        (text, 2023-08-11), opponent, venue (H or A), score (such as 2-1, the team's goals
        first), rating and opponent_rating (before the match), expected (the team's expected
        score, in %), result (W, D or L) and change (the points its rating moved).
    '''
    ratings.check(k, home_advantage, 'sports.elo_matches')
    games = ratings.run(matches, k, home_advantage)
    picked = (team or '').strip()
    if picked:
        picked = football.team_or_leader(football.played(matches), picked)
    else:
        picked = str(ratings.final(games)['team'].iloc[0])
    teams = ratings.by_team(games)
    mine = teams[teams['team'] == picked]
    return pd.DataFrame({
        'date': mine['date'].dt.strftime('%Y-%m-%d'),
        'opponent': mine['opponent'],
        'venue': mine['venue'],
        'score': [f'{f}-{a}' for f, a in zip(mine['goals_for'], mine['goals_against'])],
        'rating': mine['rating'].round(1),
        'opponent_rating': mine['opponent_rating'].round(1),
        'expected': (mine['expected'] * 100).round(1),
        'result': ['W' if s == 1 else 'D' if s == 0.5 else 'L' for s in mine['score']],
        'change': mine['change'].round(1),
    }).reset_index(drop=True)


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
