import pandas as pd

import examples.sports.football as football
import examples.sports.ratings as ratings


def handle(matches: pd.DataFrame, k: float = 20.0, home_advantage: float = 60.0, top: int = 6,
           team: str = '') -> pd.Series:
    '''
    The Elo ratings of a football league's teams through a season, for a line chart: the top
    teams by their final rating, and a team picked in a dagboard. Every team starts at 1500, and
    each match moves the two teams' ratings by K × (score - expected score); sports.elo_table
    says more.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.
        k: the K-factor, how many points a rating can move in one match; 20 when left empty.
        home_advantage: the Elo points the home team plays as if it had in addition; 60 when
            left empty.
        top: how many teams to show from the top of the final ratings; 6 when left empty, 0 for
            none.
        team: a team to show too, such as one selected in sports.elo_table's table; none when
            left empty.

    Returns:
        A timeseries indexed by (timestamp, id): each match day of each team shown, at midnight
        UTC, with the team as the id and its rating after the match as the value. The top teams
        come first, highest first, then `team`.
    '''
    ratings.check(k, home_advantage, 'sports.elo_ratings')
    games = ratings.run(matches, k, home_advantage)
    teams = list(ratings.final(games)['team'].head(max(int(top), 0)))
    if team and team.strip():
        picked = football.team_or_leader(football.played(matches), team)
        if picked not in teams:
            teams.append(picked)
    if not teams:
        raise ValueError('sports.elo_ratings: no team to show; give top above 0, or a team.')
    shown = ratings.by_team(games)
    shown = shown[shown['team'].isin(teams)]
    table = shown.pivot_table(index='date', columns='team', values='after', aggfunc='last')[teams]
    table.index.name = 'timestamp'
    return table.round(1).rename_axis(columns='id').stack(future_stack=True).dropna().astype(float)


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
