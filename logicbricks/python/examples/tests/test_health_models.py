"""The bricks of the health samples: survival analysis of a made-up trial, and an epidemic
model fitted to a made-up outbreak."""
import datetime
import inspect
import unittest

import numpy as np
import pandas as pd

import examples.epidemic.seir as seir
import examples.survival.trial as trial
from examples.epidemic import curves, fit, on_day, sample_outbreak
from examples.survival import compare_arms, kaplan_meier, sample_trial, subgroups

BRICKS = [compare_arms, curves, fit, kaplan_meier, on_day, sample_outbreak, sample_trial, subgroups]
INTERVENTION = datetime.date(2025, 3, 23)


class TestBricks(unittest.TestCase):

    def test_each_brick_runs_on_its_fixtures(self):
        for module in BRICKS:
            self.assertLessEqual(set(module.input_fixtures), set(inspect.signature(module.handle).parameters),
                                 module.__name__)
            self.assertIsNotNone(module.handle(**module.input_fixtures), module.__name__)


class TestSurvival(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.trial = sample_trial.handle()

    def test_the_sample_trial(self):
        self.assertEqual(list(self.trial.columns), trial.COLUMNS)
        self.assertEqual(len(self.trial), 400)
        self.assertEqual(self.trial['arm'].value_counts().to_dict(), {'Control': 200, 'Treatment': 200})
        self.assertTrue(set(self.trial['event']) <= {0, 1})
        self.assertTrue(((self.trial['months'] > 0) & (self.trial['months'] <= 42)).all())
        pd.testing.assert_frame_equal(sample_trial.handle(), self.trial)
        self.assertEqual(len(trial.patients(self.trial, 'Under 65')) + len(trial.patients(self.trial, '65 and over')), 400)
        with self.assertRaisesRegex(ValueError, 'no subgroup'):
            trial.patients(self.trial, 'Children')
        with self.assertRaisesRegex(KeyError, 'months'):
            trial.patients(self.trial.drop(columns='months'))

    def test_kaplan_meier(self):
        out = kaplan_meier.handle(self.trial)
        self.assertEqual(out['x'].index.get_level_values('timestamp').tolist(),
                         out['y'].index.get_level_values('timestamp').tolist())
        months = out['x'].groupby(level='id').apply(list)
        shares = pd.Series(out['y'].to_numpy(), index=out['x'].index.get_level_values('id')).groupby(level=0).apply(list)
        self.assertEqual(sorted(months.index), ['Control', 'Treatment'])
        for arm in months.index:
            self.assertEqual((months[arm][0], shares[arm][0]), (0.0, 100.0))
            self.assertTrue(np.all(np.diff(months[arm]) > 0), arm)
            self.assertTrue(np.all(np.diff(shares[arm]) <= 0), arm)
        # Every event in an arm with no censoring before it drops the curve by 1 / those at risk
        few = pd.DataFrame({'arm': ['A'] * 4, 'months': [1.0, 2.0, 3.0, 4.0], 'event': [1, 0, 1, 1]})
        y = kaplan_meier.handle(few)['y'].tolist()
        self.assertEqual(y, [100.0, 75.0, 37.5, 0.0])

    def test_the_arms_compared(self):
        table = compare_arms.handle(self.trial).set_index('measure')
        self.assertEqual(table.loc['Patients'].tolist(), ['200', '200'])
        self.assertEqual(int(table.loc['Events', 'Control']) + int(table.loc['Events', 'Treatment']),
                         int(self.trial['event'].sum()))
        ratio = float(table.loc['Hazard ratio (95% CI)', 'Treatment'].split()[0])
        self.assertLess(ratio, 1)  # the treatment lowers the hazard
        self.assertIn('p < 0.0001', table.loc['Log-rank test', 'Treatment'])
        older = compare_arms.handle(self.trial, '65 and over', months=12).set_index('measure')
        self.assertIn('Event-free at 12 months', older.index)
        with self.assertRaisesRegex(ValueError, 'months'):
            compare_arms.handle(self.trial, months=0)
        with self.assertRaisesRegex(ValueError, 'two'):
            compare_arms.handle(self.trial[self.trial['arm'] == 'Control'])

    def test_subgroups(self):
        table = subgroups.handle(self.trial).set_index('subgroup')
        self.assertEqual(list(table.index), list(trial.SUBGROUPS))
        self.assertEqual(table.loc['All patients', 'patients'], 400)
        self.assertEqual(table.loc['Women', 'patients'] + table.loc['Men', 'patients'], 400)
        self.assertTrue((table['ci_from'] < table['hazard_ratio']).all())
        self.assertTrue((table['hazard_ratio'] < table['ci_to']).all())
        # The made-up treatment works better under 65, where the interval leaves out 1
        self.assertLess(table.loc['Under 65', 'hazard_ratio'], table.loc['65 and over', 'hazard_ratio'])
        self.assertLess(table.loc['Under 65', 'ci_to'], 1)
        whole = compare_arms.handle(self.trial).set_index('measure').loc['Hazard ratio (95% CI)', 'Treatment']
        self.assertTrue(whole.startswith(f"{table.loc['All patients', 'hazard_ratio']:.2f}"))


class TestEpidemic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cases = sample_outbreak.handle()

    def test_the_model(self):
        new, states = seir.run('SEIR', 2.5, 0.0, None, 10.0, 200)
        # Nobody is lost: each day's compartments add up to the population
        self.assertTrue(np.allclose([sum(state) for state in states], seir.POPULATION))
        # The new cases are those who left S and E, less those still in E
        infected = seir.POPULATION - states[-1][0]
        self.assertAlmostEqual(sum(new), infected - states[-1][1], delta=1)
        # An intervention flattens the curve
        cut, _ = seir.run('SEIR', 2.5, 0.6, 40, 10.0, 200)
        self.assertLess(max(cut), max(new))
        sir, _ = seir.run('SIR', 2.5, 0.0, None, 10.0, 200)
        self.assertLess(int(np.argmax(sir)), int(np.argmax(new)))  # no incubation: an earlier peak

    def test_the_sample_outbreak(self):
        self.assertEqual(list(self.cases.columns), ['date', 'cases'])
        self.assertEqual(len(self.cases), seir.DAYS)
        self.assertEqual(self.cases['date'].iloc[0], seir.START)
        pd.testing.assert_frame_equal(sample_outbreak.handle(), self.cases)

    def test_the_fit_finds_the_made_up_outbreak(self):
        out = fit.handle(self.cases, intervention=INTERVENTION)
        self.assertAlmostEqual(out['r0'], seir.TRUTH['r0'], delta=0.15)
        summary = out['summary'].set_index('measure')
        cut = float(summary.loc['Cut in transmission', 'with_intervention'].rstrip('%'))
        self.assertAlmostEqual(cut, seir.TRUTH['effect'] * 100, delta=5)
        self.assertEqual(summary.loc['Cut in transmission', 'without'], 'none')
        # Without it, the epidemic peaks later, higher, and infects most of the city
        infected = summary.loc['Population infected by the last day']
        self.assertGreater(float(infected['without'].rstrip('%')), 3 * float(infected['with_intervention'].rstrip('%')))
        # The fit is best near the real date
        errors = {}
        for date in (datetime.date(2025, 3, 9), INTERVENTION, datetime.date(2025, 4, 6)):
            table = fit.handle(self.cases, intervention=date)['summary'].set_index('measure')
            errors[date] = float(table.loc["The fit's error (RMSE of log cases)", 'with_intervention'])
        self.assertEqual(min(errors, key=errors.get), INTERVENTION)

    def test_without_an_intervention_and_bad_inputs(self):
        summary = fit.handle(self.cases, 'SIR')['summary'].set_index('measure')
        self.assertEqual(summary.loc['Cut in transmission', 'with_intervention'], 'none')
        with self.assertRaisesRegex(ValueError, 'SEIR or SIR'):
            fit.handle(self.cases, 'SIS')
        with self.assertRaisesRegex(ValueError, 'reported'):
            fit.handle(self.cases, reported=0.0)
        with self.assertRaisesRegex(ValueError, '14'):
            fit.handle(self.cases.head(10))
        with self.assertRaisesRegex(KeyError, 'cases'):
            fit.handle(self.cases.rename(columns={'cases': 'count'}))

    def test_a_bigger_outbreak_in_its_own_population(self):
        # The sample outbreak in a city ten times bigger: ten times the cases in ten times the people
        bigger = self.cases.assign(cases=self.cases['cases'] * 10)
        out = fit.handle(bigger, intervention=INTERVENTION, population=10 * seir.POPULATION)
        self.assertAlmostEqual(out['r0'], seir.TRUTH['r0'], delta=0.15)
        summary = out['summary'].set_index('measure')
        cut = float(summary.loc['Cut in transmission', 'with_intervention'].rstrip('%'))
        self.assertAlmostEqual(cut, seir.TRUTH['effect'] * 100, delta=5)
        same = fit.handle(self.cases, intervention=INTERVENTION)['summary'].set_index('measure')
        self.assertEqual(summary.loc['Population infected by the last day', 'with_intervention'],
                         same.loc['Population infected by the last day', 'with_intervention'])
        day = on_day.handle(bigger, intervention=INTERVENTION, population=10 * seir.POPULATION).set_index('measure')
        people = day.loc[seir.COMPARTMENTS, 'with_intervention'].sum()
        self.assertAlmostEqual(people, 10 * seir.POPULATION, delta=4)
        shares = curves.handle(bigger, intervention=INTERVENTION, population=10 * seir.POPULATION)['population']
        self.assertLess(shares.xs('Infected so far', level='id').iloc[-1], 100)
        with self.assertRaisesRegex(ValueError, 'population'):
            fit.handle(self.cases, population=10)

    def test_the_curves_and_a_day(self):
        out = curves.handle(self.cases, intervention=INTERVENTION)
        ids = list(dict.fromkeys(out['cases'].index.get_level_values('id')))
        self.assertEqual(ids, ['Reported cases', 'SEIR fitted'])
        reported = out['cases'].xs('Reported cases', level='id')
        self.assertEqual(reported.sum(), self.cases['cases'].sum())
        shares = out['population']
        self.assertEqual(len(set(shares.index.get_level_values('id'))), 4)
        so_far = shares.xs('Infected so far', level='id')
        self.assertTrue(so_far.is_monotonic_increasing)
        self.assertLess(so_far.iloc[-1], shares.xs('Infected so far, without the intervention', level='id').iloc[-1])

        day = on_day.handle(self.cases, datetime.datetime(2025, 5, 1, 15, tzinfo=datetime.timezone.utc),
                            intervention=INTERVENTION)
        self.assertEqual(set(day['date']), {'Thu 01 May 2025'})
        people = day.set_index('measure')
        compartments = people.loc[seir.COMPARTMENTS, ['with_intervention', 'without']].sum()
        self.assertTrue(np.allclose(compartments, seir.POPULATION, atol=4))
        self.assertEqual(people.loc['New cases reported', 'with_share'], '')
        # Nothing selected: the fitted peak, which the fit's summary names
        peak = fit.handle(self.cases, intervention=INTERVENTION)['summary'].set_index('measure')
        self.assertEqual(on_day.handle(self.cases, intervention=INTERVENTION)['date'].iloc[0],
                         peak.loc['Peak day', 'with_intervention'])
        self.assertNotIn('Exposed', set(on_day.handle(self.cases, model='SIR')['measure']))
