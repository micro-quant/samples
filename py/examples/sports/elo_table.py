import pandas as pd

import examples.sports.ratings as ratings


def handle(matches: pd.DataFrame, k: float = 20.0, home_advantage: float = 60.0) -> pd.DataFrame:
    '''
    A football league's Elo ratings at the end of its matches, for a table to select a team
    from: each team's rating, its change since the start, its best and worst, and how well the
    ratings predicted its matches.

    Elo rates each team by a number, 1500 to start. Before a match, the home team's expected
    score is E = 1 / (1 + 10 ^ ((away rating - home rating - home advantage) / 400)), its chance
    of winning with a draw as half a win. After it, each team's rating moves by K × (score - E),
    with a score of 1 for a win, 0.5 for a draw and 0 for a loss, so what one team gains the
    other loses. The Brier score, the mean of (score - E)², measures the predictions: 0 is
    perfect, and 0.25 is what always saying 50% scores.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.
        k: the K-factor, how many points a rating can move in one match; 20 when left empty.
        home_advantage: the Elo points the home team plays as if it had in addition; 60 when
            left empty.

    Returns:
        A DataFrame with one row per team, highest rating first, with the columns rank, team,
        rating, change (since 1500), best, worst and brier (the Brier score of the predictions
        of its matches), to one decimal place, the Brier score to three.
    '''
    ratings.check(k, home_advantage, 'sports.elo_table')
    games = ratings.run(matches, k, home_advantage)
    table = ratings.final(games)
    teams = ratings.by_team(games)
    errors = ((teams['score'] - teams['expected']) ** 2).groupby(teams['team']).mean()
    table['brier'] = table['team'].map(errors).round(3)
    for column in ['rating', 'change', 'best', 'worst']:
        table[column] = table[column].round(1)
    table.insert(0, 'rank', range(1, len(table) + 1))
    return table


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
)
