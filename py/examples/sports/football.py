'''Shared code for the sports bricks: football matches as each team played them. This module has
no handle, so the worker doesn't list it as a brick.

The bricks take a table of matches, one row per match, with the columns date, home, away,
home_goals and away_goals (and matchday, which they keep when it's there), such as
utils.df.read_csv of football_premier_league_2023_24.csv. Matches without a score yet, such as
fixtures to come, are left out.
'''
import pandas as pd

COLUMNS = ['date', 'home', 'away', 'home_goals', 'away_goals']
POINTS = {'W': 3, 'D': 1, 'L': 0}


def played(matches: pd.DataFrame) -> pd.DataFrame:
    '''Each played match twice, once per team, sorted by date: date (UTC midnight), matchday (when
    given), team, opponent, venue (H or A), goals_for, goals_against, result (W, D or L) and
    points (3 for a win, 1 for a draw).'''
    missing = [col for col in COLUMNS if col not in matches.columns]
    if missing:
        raise KeyError(f'sports: matches has no column {missing}; it needs {COLUMNS}, as '
                       'football_premier_league_2023_24.csv has.')
    rows = matches.dropna(subset=['home_goals', 'away_goals'])
    dates = pd.to_datetime(rows['date'], utc=True).dt.normalize()
    matchday = rows['matchday'] if 'matchday' in rows.columns else pd.Series(pd.NA, index=rows.index)
    sides = []
    for team, opponent, scored, conceded, venue in (('home', 'away', 'home_goals', 'away_goals', 'H'),
                                                    ('away', 'home', 'away_goals', 'home_goals', 'A')):
        sides.append(pd.DataFrame({
            'date': dates, 'matchday': matchday, 'team': rows[team].astype(str), 'opponent': rows[opponent].astype(str),
            'venue': venue, 'goals_for': rows[scored].astype(int), 'goals_against': rows[conceded].astype(int),
        }))
    games = pd.concat(sides, ignore_index=True)
    games['result'] = ['W' if f > a else 'D' if f == a else 'L' for f, a in zip(games['goals_for'], games['goals_against'])]
    games['points'] = games['result'].map(POINTS).astype(int)
    return games.sort_values(['date', 'team'], kind='stable').reset_index(drop=True)


def until(games: pd.DataFrame, day) -> pd.DataFrame:
    '''The games up to and including day, a date or datetime; all of them when day is None.'''
    if day is None:
        return games
    stamp = pd.Timestamp(day)
    stamp = stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')
    return games[games['date'] <= stamp]


def standings(games: pd.DataFrame) -> pd.DataFrame:
    '''The league table of games: one row per team, sorted by points, goal difference and goals
    scored, then name, as the Premier League ranks them, without point deductions.'''
    table = games.groupby('team').agg(
        played=('result', 'size'), won=('result', lambda r: (r == 'W').sum()), drawn=('result', lambda r: (r == 'D').sum()),
        lost=('result', lambda r: (r == 'L').sum()), goals_for=('goals_for', 'sum'), goals_against=('goals_against', 'sum'),
        points=('points', 'sum'))
    table['goal_difference'] = table['goals_for'] - table['goals_against']
    table = table.reset_index().sort_values(['points', 'goal_difference', 'goals_for', 'team'],
                                            ascending=[False, False, False, True], kind='stable')
    return table.reset_index(drop=True)


def team_or_leader(games: pd.DataFrame, team: str) -> str:
    '''team, checked against the teams of games; the leader of their table when team is empty.'''
    team = (team or '').strip()
    if not team:
        if games.empty:
            raise ValueError('sports: there are no played matches.')
        return str(standings(games)['team'].iloc[0])
    teams = sorted(games['team'].unique())
    if team not in teams:
        raise KeyError(f'sports: no team named {team!r} played these matches; the teams are {teams}.')
    return team
