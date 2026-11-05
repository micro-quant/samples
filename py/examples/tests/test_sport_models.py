"""The bricks of the sport samples: Elo ratings, and an expected goals model on made-up shots,
both on the 2023/24 Premier League's results."""
import inspect
import math
import unittest

import pandas as pd

import examples.sports.ratings as ratings
import examples.sports.shots as shots
from examples.sports import (elo_k_factor, elo_matches, elo_ratings, elo_table, xg_calibration, xg_model, xg_shots,
                             xg_table, xg_team)
from examples.utils.df import read_csv

FEW = pd.DataFrame({
    'date': ['2023-08-11', '2023-08-12', '2023-08-19'],
    'home': ['Burnley FC', 'Arsenal FC', 'Manchester City FC'],
    'away': ['Manchester City FC', 'Burnley FC', 'Arsenal FC'],
    'home_goals': [0, 2, 1],
    'away_goals': [3, 1, 1],
})


BRICKS = [elo_k_factor, elo_matches, elo_ratings, elo_table, xg_calibration, xg_model, xg_shots, xg_table, xg_team]


class TestBricks(unittest.TestCase):

    def test_each_brick_runs_on_its_fixtures(self):
        for module in BRICKS:
            self.assertLessEqual(set(module.input_fixtures), set(inspect.signature(module.handle).parameters),
                                 module.__name__)
            self.assertIsNotNone(module.handle(**module.input_fixtures), module.__name__)


class TestElo(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.matches = read_csv.handle('football_premier_league_2023_24.csv')

    def test_the_updates(self):
        games = ratings.run(FEW, 20.0, 0.0)
        # Even teams, no home advantage: an expected score of 0.5, and the away win moves 10 points
        first = games.iloc[0]
        self.assertEqual((first['expected'], first['score'], first['change']), (0.5, 0.0, -10.0))
        # Burnley start their second match 10 down, City 10 up
        second, third = games.iloc[1], games.iloc[2]
        self.assertEqual(second['away_rating'], 1490.0)
        self.assertEqual(third['home_rating'], 1510.0)
        expected = 1 / (1 + 10 ** ((1490 - 1500) / 400))
        self.assertAlmostEqual(second['expected'], expected)
        self.assertAlmostEqual(second['change'], 20 * (1 - expected))
        # What one team gains the other loses, so the ratings average 1500
        final = ratings.final(games)
        self.assertAlmostEqual(final['rating'].mean(), 1500.0)
        with_edge = ratings.run(FEW, 20.0, 60.0)
        self.assertGreater(with_edge.iloc[0]['expected'], 0.5)

    def test_the_season(self):
        table = elo_table.handle(self.matches)
        self.assertEqual(len(table), 20)
        self.assertEqual(table['rank'].tolist(), list(range(1, 21)))
        self.assertEqual(table['team'].iloc[0], 'Manchester City FC')
        self.assertTrue(table['rating'].is_monotonic_decreasing)
        self.assertAlmostEqual(table['rating'].mean(), 1500.0, places=0)
        self.assertTrue(((table['brier'] > 0) & (table['brier'] < 0.25)).all())

        race = elo_ratings.handle(self.matches, team='Luton Town FC')
        teams = set(race.index.get_level_values('id'))
        self.assertEqual(teams, {*table['team'].head(6), 'Luton Town FC'})
        city = race.xs('Manchester City FC', level='id')
        self.assertEqual(len(city), 38)
        self.assertAlmostEqual(city.iloc[-1], table['rating'].iloc[0], places=0)

    def test_the_selected_teams_matches(self):
        mine = elo_matches.handle(self.matches, 'Arsenal FC')
        self.assertEqual(len(mine), 38)
        self.assertEqual(mine['rating'].iloc[0], 1500.0)
        self.assertEqual(set(mine['result']), {'W', 'D', 'L'})
        self.assertTrue(((mine['expected'] > 0) & (mine['expected'] < 100)).all())
        # Each change follows from its result and expectation
        row = mine.iloc[0]
        score = {'W': 1, 'D': 0.5, 'L': 0}[row['result']]
        self.assertAlmostEqual(row['change'], 20 * (score - row['expected'] / 100), places=0)
        self.assertEqual(elo_matches.handle(self.matches)['opponent'].iloc[0], 'Burnley FC')  # City's first
        with self.assertRaisesRegex(KeyError, 'no team'):
            elo_matches.handle(self.matches, 'Real Madrid')

    def test_the_k_factor(self):
        out = elo_k_factor.handle(self.matches, k=20.0)
        self.assertEqual(out['x'].tolist(), [float(k) for k in elo_k_factor.K_VALUES])
        self.assertAlmostEqual(out['brier'], out['y'].iloc[elo_k_factor.K_VALUES.index(20)], places=4)
        self.assertEqual(out['best_k'], out['x'].iloc[out['y'].to_numpy().argmin()])
        self.assertLess(out['y'].min(), 0.25)
        with self.assertRaisesRegex(ValueError, 'k is'):
            elo_k_factor.handle(self.matches, k=0.0)
        with self.assertRaisesRegex(ValueError, 'home_advantage'):
            elo_table.handle(self.matches, home_advantage=500.0)


class TestExpectedGoals(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.matches = read_csv.handle('football_premier_league_2023_24.csv')
        cls.shots = shots.table(cls.matches)

    def test_the_made_up_shots(self):
        self.assertEqual(list(self.shots.columns), shots.COLUMNS)
        self.assertEqual(self.shots['date'].min(), pd.Timestamp('2023-08-11', tz='UTC'))
        # Each team's goals are its real ones
        goals = self.shots.groupby('team')['goal'].sum()
        real = pd.concat([self.matches.groupby('home')['home_goals'].sum(),
                          self.matches.groupby('away')['away_goals'].sum()]).groupby(level=0).sum()
        self.assertEqual(goals.to_dict(), real.to_dict())
        self.assertTrue(((self.shots['angle'] > 0) & (self.shots['angle'] < math.pi)).all())
        penalty = self.shots[self.shots['penalty'] == 1].iloc[0]
        self.assertEqual((penalty['distance'], penalty['x'], penalty['y']), (11.0, 11.0, 0.0))
        # The same shots every run
        shots._shots.cache_clear()
        pd.testing.assert_frame_equal(shots.table(self.matches), self.shots)

    def test_the_model(self):
        model = xg_model.handle(self.matches).set_index('term')
        self.assertEqual(list(model.index), shots.TERMS)
        # Farther shots score less, wider angles more, headers less, all significantly
        self.assertLess(model.loc['distance', 'coefficient'], 0)
        self.assertGreater(model.loc['angle', 'coefficient'], 0)
        self.assertLess(model.loc['header', 'coefficient'], 0)
        self.assertTrue((model.loc[['distance', 'angle', 'header'], 'p_value'] < 0.001).all())
        self.assertAlmostEqual(model.loc['distance', 'odds_ratio'], math.exp(model.loc['distance', 'coefficient']), places=3)
        # The fit recovers the made-up model's terms within a few standard errors
        for term, truth in zip(shots.TERMS, shots.TRUE):
            self.assertLess(abs(model.loc[term, 'coefficient'] - truth), 4 * model.loc[term, 'std_error'], term)

    def test_calibration(self):
        out = xg_calibration.handle(self.matches, bins=8)
        self.assertEqual(len(out['x']), 8)
        self.assertTrue(out['x'].is_monotonic_increasing)
        self.assertEqual(out['diagonal'].tolist(), out['x'].tolist())
        # A logistic regression's predictions add up to its goals, so the bins' means agree on the whole
        self.assertAlmostEqual(out['x'].mean(), out['y'].mean(), delta=1.0)
        with self.assertRaisesRegex(ValueError, 'bins'):
            xg_calibration.handle(self.matches, bins=1)

    def test_teams_and_the_selected_team(self):
        table = xg_table.handle(self.matches).set_index('team')
        self.assertEqual(len(table), 20)
        self.assertEqual(table.loc['Manchester City FC', 'goals'], 96)
        self.assertAlmostEqual(table['xg'].sum(), table['xg_against'].sum(), places=0)
        self.assertAlmostEqual(table['xg'].sum(), self.shots['goal'].sum(), delta=5)
        self.assertTrue(table['xg_difference'].is_monotonic_decreasing)

        season = xg_team.handle(self.matches, 'Arsenal FC')
        goals = season.xs('Arsenal FC goals', level='id')
        self.assertEqual(len(goals), 38)
        self.assertEqual((str(goals.index[0].date()), str(goals.index[-1].date())), ('2023-08-12', '2024-05-19'))
        self.assertEqual(goals.iloc[-1], 91)
        self.assertAlmostEqual(season.xs('Arsenal FC xG', level='id').iloc[-1], table.loc['Arsenal FC', 'xg'], places=0)
        self.assertEqual(season.xs('Goals against', level='id').iloc[-1], table.loc['Arsenal FC', 'goals_against'])
        self.assertIn('Manchester City FC goals', set(xg_team.handle(self.matches).index.get_level_values('id')))

        shot_map = xg_shots.handle(self.matches, 'Arsenal FC')
        self.assertEqual(len(shot_map['x']), table.loc['Arsenal FC', 'shots'])
        self.assertEqual((shot_map['x'].index.get_level_values('id') == 'Goal').sum(), 91)
        self.assertTrue((shot_map['y'] > 0).all())
