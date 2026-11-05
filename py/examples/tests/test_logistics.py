"""The bricks of the logistics samples: delivery routes for a made-up town's vans, and
warehouse sites for a made-up region's towns by k-medians."""
import inspect
import math
import unittest

import numpy as np
import pandas as pd

import examples.routing.vans as vans
import examples.sites.towns as towns
from examples.routing import plan, progress, route, sample_stops
from examples.sites import by_count, locate, sample_towns, served

BRICKS = [by_count, locate, plan, progress, route, sample_stops, sample_towns, served]


class TestBricks(unittest.TestCase):

    def test_each_brick_runs_on_its_fixtures(self):
        for module in BRICKS:
            self.assertLessEqual(set(module.input_fixtures), set(inspect.signature(module.handle).parameters),
                                 module.__name__)
            self.assertIsNotNone(module.handle(**module.input_fixtures), module.__name__)


class TestRouting(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.stops = sample_stops.handle()

    def test_the_sample_stops(self):
        self.assertEqual(list(self.stops.columns), vans.COLUMNS)
        self.assertEqual(len(self.stops), 41)
        self.assertEqual(self.stops['stop'].iloc[0], vans.DEPOT)
        self.assertTrue(self.stops['parcels'].iloc[1:].between(1, 9).all())
        pd.testing.assert_frame_equal(sample_stops.handle(), self.stops)
        # The depot moves first wherever it is
        moved = vans.stops(pd.concat([self.stops.iloc[3:], self.stops.iloc[:3]]))
        self.assertEqual(moved['stop'].iloc[0], vans.DEPOT)

    def test_every_stop_once_within_capacity(self):
        for method in vans.METHODS:
            out = plan.handle(self.stops, vans=3, capacity=80, method=method)
            self.assertEqual(out['vans']['stops'].sum(), 40, method)
            self.assertEqual(out['vans']['parcels'].sum(), self.stops['parcels'].sum(), method)
            self.assertTrue((out['vans']['parcels'] <= 80).all(), method)
            visited = [stop for name in out['vans']['van'] for stop in route.handle(self.stops, name, method=method)['stop']]
            self.assertEqual(sorted(set(visited) - {vans.DEPOT}), sorted(self.stops['stop'].iloc[1:]), method)
            self.assertAlmostEqual(out['km'], out['vans']['km'].sum(), delta=0.2)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            plan.handle(self.stops, vans=2, capacity=60)
        with self.assertRaisesRegex(ValueError, 'method'):
            plan.handle(self.stops, method='Ant colony')

    def test_the_tours(self):
        best = plan.handle(self.stops, vans=1, capacity=500)['km']
        baseline = plan.handle(self.stops, vans=1, capacity=500, method='Nearest neighbour')
        self.assertLess(best, baseline['km'] * 0.9)  # 2-opt after Christofides beats the baseline
        self.assertEqual(baseline['vans']['saving'].iloc[0], 0.0)
        # 2-opt leaves no crossing: no reversal shortens the tour
        rows = vans.plan(vans.stops(self.stops), 1, 500.0, 'Christofides and 2-opt')[0]['rows']
        places = list(zip(self.stops['x_km'], self.stops['y_km']))
        for i in range(1, len(rows) - 2):
            for j in range(i + 1, len(rows) - 1):
                a, b, c, d = (places[rows[at]] for at in (i - 1, i, j, j + 1))
                self.assertGreaterEqual(vans.km(a, c) + vans.km(b, d), vans.km(a, b) + vans.km(c, d) - 1e-6)

    def test_a_vans_route_and_the_day(self):
        out = plan.handle(self.stops)
        longest = out['vans'].sort_values('km').iloc[-1]
        visits = route.handle(self.stops)
        self.assertEqual(visits['van'].iloc[0], longest['van'])  # nothing selected: the longest
        self.assertEqual((visits['stop'].iloc[0], visits['stop'].iloc[-1]), (vans.DEPOT, vans.DEPOT))
        self.assertEqual((visits['arrive'].iloc[0], visits['arrive'].iloc[-1]), ('08:00', longest['back']))
        self.assertAlmostEqual(visits['km'].iloc[-1], longest['km'], delta=0.1)
        # A leg at 30 km/h, then 4 minutes at the stop and 30 seconds a parcel, to the minute
        first, second = visits.iloc[1], visits.iloc[2]
        arrive = vans.DAY + pd.Timedelta(minutes=first['leg_km'] / vans.SPEED * 60)
        self.assertLessEqual(abs(pd.Timestamp(f"2025-06-03 {first['arrive']}", tz='UTC') - arrive), pd.Timedelta(minutes=1))
        leave = arrive + pd.Timedelta(minutes=vans.STOP_MINUTES + vans.PARCEL_MINUTES * first['parcels'])
        arrive = leave + pd.Timedelta(minutes=second['leg_km'] / vans.SPEED * 60)
        self.assertLessEqual(abs(pd.Timestamp(f"2025-06-03 {second['arrive']}", tz='UTC') - arrive), pd.Timedelta(minutes=1))
        with self.assertRaisesRegex(KeyError, 'no van'):
            route.handle(self.stops, 'Van 9')
        day = progress.handle(self.stops)
        self.assertEqual(sorted(set(day.index.get_level_values('id'))), ['Van 1', 'Van 2', 'Van 3'])
        for name, row in out['vans'].set_index('van').iterrows():
            parcels = day.xs(name, level='id')
            self.assertEqual((parcels.iloc[0], parcels.iloc[-1]), (row['parcels'], 0.0))
            self.assertTrue(parcels.is_monotonic_decreasing)


class TestSites(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.towns = sample_towns.handle()

    def test_the_sample_towns(self):
        self.assertEqual(list(self.towns.columns), towns.COLUMNS)
        self.assertEqual(len(self.towns), 60)
        self.assertEqual(self.towns['town'].nunique(), 60)
        self.assertTrue(self.towns['x_km'].between(0, 200).all() and self.towns['y_km'].between(0, 150).all())
        pd.testing.assert_frame_equal(sample_towns.handle(), self.towns)

    def test_the_weighted_median(self):
        # Three towns on a line: the median is the middle one, however far the others are
        points = np.array([[0.0, 0.0], [1.0, 0.0], [100.0, 0.0]])
        median = towns._median(points, np.ones(3), np.array([50.0, 1.0]))
        self.assertTrue(np.allclose(median, [1.0, 0.0], atol=1e-3))
        # A town with more demand than all the others together holds it
        heavy = towns._median(points, np.array([5.0, 1.0, 1.0]), np.array([50.0, 1.0]))
        self.assertTrue(np.allclose(heavy, [0.0, 0.0], atol=1e-3))

    def test_the_sites(self):
        out = locate.handle(self.towns)
        sites = out['sites']
        self.assertEqual(list(sites['warehouse']), ['W1', 'W2', 'W3'])
        self.assertTrue(sites['x_km'].is_monotonic_increasing)
        self.assertEqual(sites['towns'].sum(), 60)
        self.assertEqual(sites['demand'].sum(), self.towns['demand'].sum())
        ids = out['x'].index.get_level_values('id')
        self.assertEqual((ids == 'Warehouses').sum(), 3)
        weighted = (sites['average_km'] * sites['demand']).sum() / sites['demand'].sum()
        self.assertAlmostEqual(out['average_km'], weighted, delta=0.1)
        # Each town is served from its nearest warehouse
        table = towns.towns(self.towns)
        result = towns.place(table, 3)
        gaps = np.hypot(table['x_km'].to_numpy()[:, None] - result['sites'][:, 0],
                        table['y_km'].to_numpy()[:, None] - result['sites'][:, 1])
        self.assertTrue(np.allclose(gaps.min(axis=1), result['distance']))
        # A site moved anywhere serves its towns no better
        for j, site in enumerate(result['sites']):
            mine = result['nearest'] == j
            cost = lambda at: (np.hypot(*(table.loc[mine, ['x_km', 'y_km']].to_numpy() - at).T)
                               * table.loc[mine, 'demand']).sum()
            for step in ([1, 0], [-1, 0], [0, 1], [0, -1]):
                self.assertLessEqual(cost(site), cost(site + np.array(step)) + 1e-6)

    def test_more_warehouses_and_one_selected(self):
        curve = by_count.handle(self.towns)
        averages = curve['y'].tolist()
        self.assertEqual(curve['x'].tolist(), [float(k) for k in range(1, 9)])
        self.assertTrue(all(a > b for a, b in zip(averages, averages[1:])))
        self.assertAlmostEqual(averages[2], locate.handle(self.towns)['average_km'], delta=0.05)
        towns_of = served.handle(self.towns, 'W2')
        self.assertEqual(set(towns_of['warehouse']), {'W2'})
        self.assertTrue(towns_of['km'].is_monotonic_decreasing)
        self.assertAlmostEqual(towns_of['share'].sum(), 100.0, delta=0.5)
        busiest = locate.handle(self.towns)['sites'].sort_values('demand').iloc[-1]['warehouse']
        self.assertEqual(served.handle(self.towns)['warehouse'].iloc[0], busiest)
        with self.assertRaisesRegex(KeyError, 'no warehouse'):
            served.handle(self.towns, 'W7')
        with self.assertRaisesRegex(ValueError, 'warehouses'):
            locate.handle(self.towns, warehouses=0)
        self.assertTrue(math.isfinite(locate.handle(self.towns.drop(columns='demand'))['average_km']))
