import pandas as pd

import examples.sports.football as football


def handle(matches: pd.DataFrame, top: int = 6, team: str = '') -> pd.Series:
    '''
    The points race of a football league: each team's running total of points over the season,
    for the top teams of the table and a team picked in a dagboard.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv. Matches without
            a score are left out.
        top: how many teams to show from the top of the final table; 6 when left empty, 0 for
            none.
        team: a team to show too, such as one selected in the league table; none when left
            empty.

    Returns:
        A timeseries indexed by (timestamp, id): each match day of each team shown, at midnight
        UTC, with the team as the id and its points so far, 3 for a win and 1 for a draw, as
        the value. The top teams come first, in the table's order, then `team`.
    '''
    games = football.played(matches)
    teams = list(football.standings(games)['team'].head(max(int(top), 0)))
    if team and team.strip():
        picked = football.team_or_leader(games, team)
        if picked not in teams:
            teams.append(picked)
    if not teams:
        raise ValueError('sports.points_race: no team to show; give top above 0, or a team.')
    shown = games[games['team'].isin(teams)].copy()
    shown['total'] = shown.groupby('team')['points'].cumsum()
    race = shown.pivot_table(index='date', columns='team', values='total', aggfunc='last')[teams].ffill()
    race.index.name = 'timestamp'
    return race.rename_axis(columns='id').stack(future_stack=True).dropna().astype(float)


input_fixtures = dict(
    matches=pd.DataFrame({
        'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
        'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
        'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
        'home_goals': [0, 2, 1],
        'away_goals': [3, 1, 1],
    }),
    top=2,
)
