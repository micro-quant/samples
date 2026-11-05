import pandas as pd

import examples.sports.football as football


def handle(matches: pd.DataFrame) -> pd.DataFrame:
    '''
    Each football team's attack and defence: the goals it scored and conceded per game, at home
    and away, for a heatmap.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.

    Returns:
        A DataFrame indexed by team, in the order of the league table, with the columns
        scored_home, scored_away, conceded_home and conceded_away: goals per game, to two
        decimals.
    '''
    games = football.played(matches)
    order = list(football.standings(games)['team'])
    per_game = games.groupby(['team', 'venue'])[['goals_for', 'goals_against']].mean().unstack('venue')
    # Every column, also when no match is played yet
    per_game = per_game.reindex(columns=pd.MultiIndex.from_product([['goals_for', 'goals_against'], ['H', 'A']]))
    table = pd.DataFrame({
        'scored_home': per_game[('goals_for', 'H')],
        'scored_away': per_game[('goals_for', 'A')],
        'conceded_home': per_game[('goals_against', 'H')],
        'conceded_away': per_game[('goals_against', 'A')],
    }).reindex(order)
    table.index.name = 'team'
    return table.astype(float).round(2)


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
)
