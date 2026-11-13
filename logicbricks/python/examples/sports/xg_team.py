import pandas as pd

import examples.sports.football as football
import examples.sports.shots as shots


def handle(matches: pd.DataFrame, team: str = '') -> pd.Series:
    '''
    One football team's goals against its expected goals (xG) through a season, for a line
    chart, such as for the team selected in sports.xg_table's table: running totals of the goals
    it scored and conceded, and of its xG and its opponents'. sports.xg_model describes the model.

    Args:
        matches: one row per match with the columns date, home, away, home_goals and away_goals,
            such as utils.df.read_csv of football_premier_league_2023_24.csv.
        team: the team, as matches names it; the leader of the table when left empty, as when
            nothing is selected.

    Returns:
        A timeseries indexed by (timestamp, id): each of the team's match days, at midnight UTC,
        with the ids "<team> goals", "<team> xG", "Goals against" and "xG against", each a
        running total.
    '''
    picked = football.team_or_leader(football.played(matches), team)
    table = shots.table(matches).assign(xg=lambda frame: shots.xg(frame))
    made = table[table['team'] == picked].groupby('date')[['goal', 'xg']].sum()
    faced = table[table['opponent'] == picked].groupby('date')[['goal', 'xg']].sum()
    days = made.index.union(faced.index)
    made, faced = made.reindex(days, fill_value=0).cumsum(), faced.reindex(days, fill_value=0).cumsum()
    out = pd.DataFrame({f'{picked} goals': made['goal'], f'{picked} xG': made['xg'].round(2),
                        'Goals against': faced['goal'], 'xG against': faced['xg'].round(2)})
    out.index.name = 'timestamp'
    return out.rename_axis(columns='id').stack(future_stack=True).astype(float)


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
