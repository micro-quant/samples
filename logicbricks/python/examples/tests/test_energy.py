"""The bricks of the energy samples: a made-up home's solar panels and battery through a year."""
import datetime
import inspect
import math
import unittest

import numpy as np

import examples.solar.house as house
from examples.solar import daily, day, sizes, summary

BRICKS = [daily, day, sizes, summary]


class TestBricks(unittest.TestCase):

    def test_each_brick_runs_on_its_fixtures(self):
        for module in BRICKS:
            self.assertLessEqual(set(module.input_fixtures), set(inspect.signature(module.handle).parameters),
                                 module.__name__)
            self.assertIsNotNone(module.handle(**module.input_fixtures), module.__name__)


class TestSolar(unittest.TestCase):

    def test_the_sample_year(self):
        year = house.year()
        self.assertEqual(len(year['hours']), 8760)
        self.assertTrue(3800 < year['use'].sum() < 4300)
        self.assertTrue(800 < year['sun'].sum() < 900)  # kWh a kWp near London
        # No sun at night, more in June than in December
        night = year['hours'].hour.isin([0, 1, 2, 22, 23])
        self.assertEqual(year['sun'][night].sum(), 0.0)
        months = year['hours'].month
        self.assertGreater(year['sun'][months == 6].sum(), 3 * year['sun'][months == 12].sum())

    def test_the_energy_balances(self):
        run = house.simulate(4, 5)
        # Every kWh of the panels is used, stored or sold, and every kWh used comes from somewhere
        self.assertTrue(np.allclose(run['solar'], run['to_house'] + run['charged'] + run['exported']))
        self.assertTrue(np.allclose(run['use'], run['to_house'] + run['discharged'] + run['imported']))
        # The battery stays within its size, and loses 10% over a round trip
        self.assertTrue(((run['stored'] >= -1e-9) & (run['stored'] <= 5 + 1e-9)).all())
        kept = run['charged'].sum() * house.EFFICIENCY - run['discharged'].sum()
        self.assertAlmostEqual(kept, run['stored'][-1] * math.sqrt(house.EFFICIENCY), places=6)
        self.assertTrue((run['charged'] <= 2.5 + 1e-9).all())
        # Without a battery, nothing is stored; without panels, everything is bought
        alone = house.simulate(4, 0)
        self.assertEqual(alone['stored'].sum(), 0.0)
        self.assertGreater(alone['exported'].sum(), run['exported'].sum())
        none = house.simulate(0, 0)
        self.assertTrue(np.allclose(none['imported'], none['use']))

    def test_the_summary(self):
        out = summary.handle()
        table = out['table'].set_index('measure')['value']
        run = house.simulate(4, 5)
        bills = house.money(run, 0.28, 0.08)
        self.assertAlmostEqual(out['saving'], bills['saving'], places=2)
        self.assertAlmostEqual(out['payback_years'], (4 * 1400 + 5 * 500) / bills['saving'], places=1)
        self.assertEqual(table['Saving a year'], f"€{bills['saving']:,.0f}")
        self.assertEqual(table['Cost of the panels and battery'], '€8,100')
        free = summary.handle(kwp=0.0, battery_kwh=0.0)
        self.assertTrue(math.isnan(free['payback_years']))
        self.assertEqual(free['table'].set_index('measure').loc['Payback', 'value'], 'never')
        with self.assertRaisesRegex(ValueError, 'kwp'):
            summary.handle(kwp=-1.0)
        with self.assertRaisesRegex(ValueError, 'import_price'):
            summary.handle(import_price=0.0)

    def test_by_day_a_day_and_the_sizes(self):
        days = daily.handle()
        solar = days.xs('Solar', level='id')
        self.assertEqual(len(solar), 365)
        self.assertAlmostEqual(solar.sum(), house.simulate(4, 5)['solar'].sum(), delta=1)
        june = day.handle(datetime.datetime(2025, 6, 21, 15, tzinfo=datetime.timezone.utc))
        self.assertEqual(len(june.xs('Solar', level='id')), 24)
        self.assertAlmostEqual(june.xs('Solar', level='id').sum(), solar[solar.index.month == 6].iloc[20], delta=0.01)
        # Nothing selected: the sunniest day
        sunniest = house.year()['sun'].reshape(365, 24).sum(axis=1).argmax()
        picked = day.handle().index.get_level_values('timestamp')[0]
        self.assertEqual(picked.dayofyear - 1, sunniest)
        table = sizes.handle()
        self.assertEqual(list(table.index), [f'{kwp} kWp' for kwp in sizes.PANELS])
        self.assertEqual(table.shape, (len(sizes.PANELS), len(sizes.BATTERIES)))
        # Dearer batteries pay back later
        dear = sizes.handle(cost_per_kwh=1500.0)
        self.assertTrue((dear['battery_10_kwh'] > table['battery_10_kwh']).all())
        self.assertTrue((dear['no_battery'] == table['no_battery']).all())
