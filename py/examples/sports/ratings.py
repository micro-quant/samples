'''Shared code for the sports bricks' Elo ratings: each team's rating through a season of football
matches, and how well the ratings predicted each match. This module has no handle, so the worker
doesn't list it as a brick.

Elo rates each team by a number, 1500 to start: before a match, the home team's expected score is
E = 1 / (1 + 10 ^ ((away rating - home rating - home advantage) / 400)), its chance of winning
with a draw as half a win; after it, each team's rating moves by K × (score - expected score),
with a score of 1 for a win, 0.5 for a draw and 0 for a loss, so what one gains the other loses.
K, the K-factor, sets how fast ratings move: a high K follows recent form, a low K long-run
strength. The Brier score of the predictions, the mean of (score - expected score)², measures them:
0 for perfect, and 0.25 for always saying 50%.
'''
import pandas as pd

import examples.sports.football as football

START = 1500.0


def check(k, home_advantage, brick):
    '''Raises ValueError for inputs out of range.'''
    if not 0 < k <= 200:
        raise ValueError(f'{brick}: k is {k}; give a K-factor above 0 and up to 200, such as 20.')
    if not -400 <= home_advantage <= 400:
        raise ValueError(f'{brick}: home_advantage is {home_advantage}; give Elo points from -400 to 400, such as 60.')


def run(matches: pd.DataFrame, k: float, home_advantage: float) -> pd.DataFrame:
    '''Every played match in date order with the ratings before it and the prediction: date, home,
    away, home_goals, away_goals, home_rating and away_rating (before the match), expected (the
    home team's expected score), score (the home team's: 1, 0.5 or 0) and change (the points the
    home team gained, which the away team lost).'''
    missing = [col for col in football.COLUMNS if col not in matches.columns]
    if missing:
        raise KeyError(f'sports: matches has no column {missing}; it needs {football.COLUMNS}, as '
                       'football_premier_league_2023_24.csv has.')
    rows = matches.dropna(subset=['home_goals', 'away_goals']).copy()
    rows['date'] = pd.to_datetime(rows['date'], utc=True).dt.normalize()
    rows = rows.sort_values('date', kind='stable')
    ratings = {}
    out = []
    for date, home, away, home_goals, away_goals in zip(rows['date'], rows['home'].astype(str), rows['away'].astype(str),
                                                        rows['home_goals'].astype(int), rows['away_goals'].astype(int)):
        home_rating, away_rating = ratings.get(home, START), ratings.get(away, START)
        expected = 1 / (1 + 10 ** ((away_rating - home_rating - home_advantage) / 400))
        score = 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0
        change = k * (score - expected)
        ratings[home], ratings[away] = home_rating + change, away_rating - change
        out.append((date, home, away, home_goals, away_goals, home_rating, away_rating, expected, score, change))
    return pd.DataFrame(out, columns=['date', 'home', 'away', 'home_goals', 'away_goals', 'home_rating', 'away_rating',
                                      'expected', 'score', 'change'])


def by_team(games: pd.DataFrame) -> pd.DataFrame:
    '''run()'s matches once per team, in date order: date, team, opponent, venue (H or A),
    goals_for, goals_against, rating and opponent_rating (before the match), expected (the team's
    expected score), score, change, and after (its rating after the match).'''
    sides = []
    for team, opponent, venue, sign in (('home', 'away', 'H', 1), ('away', 'home', 'A', -1)):
        expected = games['expected'] if sign == 1 else 1 - games['expected']
        score = games['score'] if sign == 1 else 1 - games['score']
        sides.append(pd.DataFrame({
            'date': games['date'], 'team': games[team], 'opponent': games[opponent], 'venue': venue,
            'goals_for': games[f'{team}_goals'], 'goals_against': games[f'{opponent}_goals'],
            'rating': games[f'{team}_rating'], 'opponent_rating': games[f'{opponent}_rating'],
            'expected': expected, 'score': score, 'change': sign * games['change'],
        }))
    out = pd.concat(sides).sort_index(kind='stable')
    out['after'] = out['rating'] + out['change']
    return out.reset_index(drop=True)


def final(games: pd.DataFrame) -> pd.DataFrame:
    '''Each team's rating after its last match, highest first: team, rating, change (since 1500),
    best and worst.'''
    teams = by_team(games)
    grouped = teams.groupby('team')['after']
    table = pd.DataFrame({'rating': grouped.last(), 'best': grouped.max(), 'worst': grouped.min()})
    table['change'] = table['rating'] - START
    table = table.reset_index().sort_values(['rating', 'team'], ascending=[False, True], kind='stable')
    return table[['team', 'rating', 'change', 'best', 'worst']].reset_index(drop=True)


def brier(games: pd.DataFrame) -> float:
    '''The Brier score of the home teams' expected scores.'''
    return float(((games['score'] - games['expected']) ** 2).mean()) if len(games) else float('nan')
