"""The bricks of the GB carbon intensity sample: the Carbon Intensity API's half hours, and
a load run at its usual time or when the grid is cleanest, by day, weekday and hour, and on the day
selected."""
import datetime
import json
import unittest

import numpy as np
import pandas as pd

import examples.apis.carbon_intensity.client as carbon_intensity
import examples.grid.half_hours as half_hours
from examples.apis.carbon_intensity.intensity_ts import handle as intensity_ts
from examples.grid import by_hour, daily, day, shift

from .http_fakes import FakeWeb, Response, clear_caches, preflighted


def stamp(*args):
    return pd.Timestamp(*args, tz='UTC')


def answer(start, days, forecast=100, actual=90):
    '''The API's answer for days from start: the half hour that ends at start, then each one.'''
    first = pd.Timestamp(start, tz='UTC') - pd.Timedelta(minutes=30)
    stamps = pd.date_range(first, periods=days * 48 + 1, freq='30min')
    return {'data': [{'from': s.strftime('%Y-%m-%dT%H:%MZ'), 'to': (s + pd.Timedelta(minutes=30)).strftime('%Y-%m-%dT%H:%MZ'),
                      'intensity': {'forecast': forecast, 'actual': None if i == 5 else actual, 'index': 'low'}}
                     for i, s in enumerate(stamps)]}


class TestCarbonIntensity(unittest.TestCase):

    def setUp(self):
        clear_caches(carbon_intensity._web)

    def handler(self, request):
        start = request.path.split('/intensity/')[1].split('/')[0][:10]
        end = request.path.split('/')[-1][:10]
        return Response(answer(start, (pd.Timestamp(end) - pd.Timestamp(start)).days))

    def spans(self, requests):
        """Each request's first day and its days, which the API takes under 31"""
        out = []
        for r in requests:
            start, end = r.path.split('/intensity/')[1].split('/')
            out.append((start[:10], (pd.Timestamp(end[:10]) - pd.Timestamp(start[:10])).days))
        return out

    def test_half_hours_30_days_a_request(self):
        with FakeWeb({carbon_intensity.BASE_URL: self.handler}) as fake:
            s = intensity_ts(datetime.date(2025, 1, 1), datetime.date(2025, 2, 10))
        self.assertEqual([r.path for r in fake.requests],
                         [f'{carbon_intensity.BASE_URL}/intensity/2025-01-01T00:00Z/2025-01-31T00:00Z',
                          f'{carbon_intensity.BASE_URL}/intensity/2025-01-31T00:00Z/2025-02-11T00:00Z'])
        self.assertTrue(all(preflighted(r) == [] for r in fake.requests))
        stamps = s.index.get_level_values('timestamp').unique()
        # From the start's first half hour to the end's last, with no half hour twice
        self.assertEqual((stamps[0], stamps[-1], len(stamps)), (stamp(2025, 1, 1), stamp(2025, 2, 10, 23, 30), 41 * 48))
        self.assertEqual(s[(stamp(2025, 1, 1), 'Forecast')], 100)
        self.assertTrue(np.isnan(s[(stamp(2025, 1, 1, 2), 'Actual')]))

    def test_ranges_of_31_days_and_more(self):
        for start, end, spans in [
            ((2025, 1, 1), (2025, 1, 30), [('2025-01-01', 30)]),
            ((2025, 1, 1), (2025, 1, 31), [('2025-01-01', 30), ('2025-01-31', 1)]),
            ((2025, 1, 1), (2025, 3, 3), [('2025-01-01', 30), ('2025-01-31', 30), ('2025-03-02', 2)]),
        ]:
            with self.subTest(start=start, end=end):
                clear_caches(carbon_intensity._web)
                with FakeWeb({carbon_intensity.BASE_URL: self.handler}) as fake:
                    s = intensity_ts(datetime.date(*start), datetime.date(*end))
                self.assertEqual(self.spans(fake.requests), spans)
                days = (datetime.date(*end) - datetime.date(*start)).days + 1
                self.assertEqual(len(s.index.get_level_values('timestamp').unique()), days * 48)
        clear_caches(carbon_intensity._web)
        with FakeWeb({carbon_intensity.BASE_URL: self.handler}) as fake:
            intensity_ts(datetime.date(2025, 1, 1), datetime.date(2025, 12, 31))
        self.assertEqual(len(fake.requests), 13)
        self.assertTrue(all(days <= 30 for _, days in self.spans(fake.requests)))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, 'starts on 2017-09-26'):
            intensity_ts(datetime.date(2016, 1, 1), datetime.date(2016, 1, 2))
        with self.assertRaisesRegex(ValueError, 'is after end'):
            intensity_ts(datetime.date(2025, 1, 2), datetime.date(2025, 1, 1))
        with FakeWeb({carbon_intensity.BASE_URL: Response({'data': []})}), self.assertRaisesRegex(LookupError, 'no half hours'):
            intensity_ts(datetime.date(2025, 1, 1), datetime.date(2025, 1, 2))


def flat(days=2, peak=17, low=3):
    '''Half hours at 200 g/kWh, 300 from peak for 2 hours, 50 from low for 3, the forecast an hour
    late on the low.'''
    stamps = pd.date_range('2025-01-06', periods=days * 48, freq='30min', tz='UTC')
    hour = stamps.hour + stamps.minute / 60
    actual = np.where((hour >= peak) & (hour < peak + 2), 300, np.where((hour >= low) & (hour < low + 3), 50, 200))
    forecast = np.where((hour >= low + 1) & (hour < low + 4), 50, np.where((hour >= peak) & (hour < peak + 2), 300, 200))
    index = pd.MultiIndex.from_arrays([stamps.repeat(2), ['Forecast', 'Actual'] * len(stamps)], names=['timestamp', 'id'])
    return pd.Series(np.column_stack([forecast, actual]).ravel().astype(float), index=index)


class TestGrid(unittest.TestCase):

    def test_shift_plans_on_the_forecast_and_counts_on_the_actual(self):
        out = shift.handle(flat(), hours=3, power_kw=10, usual_start=17)
        days = out['days']
        self.assertEqual(days['planned'].tolist(), ['04:00', '04:00'])
        self.assertEqual(days['best'].tolist(), ['03:00', '03:00'])
        # 10 kW for 3 hours: at 17:00, 2 hours at 300 and 1 at 200; as planned, 2 at 50 and 1 at 200
        self.assertEqual(days['usual_kg'].tolist(), [8.0, 8.0])
        self.assertEqual(days['planned_kg'].tolist(), [3.0, 3.0])
        self.assertEqual(days['best_kg'].tolist(), [1.5, 1.5])
        self.assertEqual(days['day'].tolist(), ['Mon 6 Jan', 'Tue 7 Jan'])
        summary = dict(out['summary'].values)
        self.assertEqual(summary['% the forecast saves'], 62.5)
        self.assertEqual(summary['Days the forecast picked the cleanest start'], 0)

    def test_checks(self):
        with self.assertRaisesRegex(ValueError, 'goes past midnight'):
            shift.handle(flat(), hours=3, usual_start=22)
        with self.assertRaisesRegex(ValueError, 'from 0.5 to 12'):
            shift.handle(flat(), hours=13)
        with self.assertRaisesRegex(ValueError, 'no day with all 48'):
            shift.handle(flat().iloc[:40])

    def test_daily_and_by_hour(self):
        s = daily.handle(flat())
        self.assertEqual(s[(stamp(2025, 1, 6), 'Cleanest half hour')], 50)
        self.assertEqual(s[(stamp(2025, 1, 7), 'Dirtiest half hour')], 300)
        self.assertAlmostEqual(s[(stamp(2025, 1, 6), 'Mean')], (3 * 50 + 2 * 300 + 19 * 200) / 24, places=1)
        table = by_hour.handle(flat())
        self.assertEqual(table.index.tolist(), half_hours.WEEKDAYS)
        self.assertEqual(table.loc['Mon', '03'], 50)
        self.assertEqual(table.loc['Tue', '18'], 300)
        self.assertTrue(table.loc['Sun'].isna().all())

    def test_the_day_selected(self):
        intensity = half_hours.sample()
        out = day.handle(intensity, datetime.datetime(2025, 1, 9, 13, tzinfo=datetime.timezone.utc))
        s = out['half_hours']
        stamps = s.index.get_level_values('timestamp').unique()
        self.assertEqual((stamps[0], len(stamps)), (stamp(2025, 1, 9), 48))
        self.assertEqual(s.xs('Usual run', level='id').notna().sum(), 6)
        self.assertEqual(s.xs('Usual run', level='id').first_valid_index(), stamp(2025, 1, 9, 18))
        self.assertIn('Thu 9 Jan 2025', out['summary'].loc[0, 'measure'])
        # Nothing selected, or a day it hasn't: the day shifting saves most on
        days = shift.handle(intensity)['days']
        most = days.loc[days['saved_kg'].idxmax(), 'day']
        for picked in (None, datetime.datetime(2030, 1, 1)):
            self.assertIn(most, day.handle(intensity, picked)['summary'].loc[0, 'measure'])
