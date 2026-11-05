"""The bricks of the earthquakes sample: the USGS's catalog, and the Gutenberg-Richter law,
the weeks, the regions and the map of its earthquakes, in the weeks selected."""
import datetime
import math
import unittest

import numpy as np
import pandas as pd

import examples.apis.usgs.client as usgs
import examples.quakes.catalog as catalog
from examples.apis.usgs.earthquakes import handle as earthquakes
from examples.quakes import gutenberg_richter, map as map_, regions, weekly

from .http_fakes import FakeWeb, Response, clear_caches, preflighted

TEXT = '''#EventID|Time|Latitude|Longitude|Depth/km|Author|Catalog|Contributor|ContributorID|MagType|Magnitude|MagAuthor|EventLocationName
us7000a|2025-07-29T23:24:50.312|52.4876|160.2541|35|us|us|us|us7000a|mww|8.8|us|2025 Kamchatka Peninsula, Russia Earthquake
us7000b|2025-07-30T01:02:03.4|52.1|160.1|20|us|us|us|us7000b|mb|5.1|us|140 km E of Petropavlovsk-Kamchatsky, Russia
us7000c|2025-07-31T10:00:00|-58.4|-25.3|10|us|us|us|us7000c|mww|5.6|us|South Sandwich Islands region
'''


def stamp(*args):
    return pd.Timestamp(*args, tz='UTC')


class TestUsgs(unittest.TestCase):

    def setUp(self):
        clear_caches(usgs._web)

    def test_earthquakes_from_the_catalog(self):
        with FakeWeb({usgs.QUERY_URL: Response(text=TEXT)}) as fake:
            df = earthquakes(datetime.date(2025, 7, 1), datetime.date(2025, 7, 31), 5)
        self.assertEqual(df.columns.tolist(), usgs.COLUMNS)
        self.assertEqual(df['region'].tolist(), ['Russia', 'Russia', 'South Sandwich Islands region'])
        self.assertEqual(df.loc[0, 'time'], stamp(2025, 7, 29, 23, 24, 50, 312000))
        self.assertEqual(df.loc[0, 'magnitude'], 8.8)
        self.assertEqual(df.loc[1, 'magnitude_type'], 'mb')
        # The end day is whole, and read once, as a browser reads across sites without asking first
        request = fake.requests[0]
        self.assertEqual(request.params['starttime'], '2025-07-01')
        self.assertEqual(request.params['endtime'], '2025-08-01')
        self.assertEqual(request.params['minmagnitude'], '5')
        self.assertEqual(request.params['format'], 'text')
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(preflighted(request), [])

    def test_none_and_errors(self):
        header = TEXT.splitlines(keepends=True)[0]
        # No match: a 204, a blank 200, or a 200 with the header line alone, as the USGS gives
        for none in (Response(text='', status_code=204), Response(text='\n'), Response(text=header)):
            clear_caches(usgs._web)
            with FakeWeb({usgs.QUERY_URL: none}):
                with self.assertRaisesRegex(LookupError, "The USGS's catalog has no earthquakes of magnitude 7 or more from 2025-01-01 to 2025-01-02"):
                    earthquakes(datetime.date(2025, 1, 1), datetime.date(2025, 1, 2), 7)
        with self.assertRaisesRegex(ValueError, 'is after end'):
            earthquakes(datetime.date(2025, 2, 1), datetime.date(2025, 1, 1))
        with self.assertRaisesRegex(ValueError, 'from -1 to 10'):
            earthquakes(datetime.date(2025, 1, 1), datetime.date(2025, 1, 2), 12)
        refused = Response(text='Error 400: Bad Request\n\n20001 matching events exceeds search limit of 20000.', status_code=400)
        with FakeWeb({usgs.QUERY_URL: refused}), self.assertRaisesRegex(RuntimeError, 'exceeds search limit'):
            earthquakes(datetime.date(2024, 1, 1), datetime.date(2025, 1, 1), 2)

    def test_bands_below_magnitude_0(self):
        events = pd.DataFrame({
            'time': [stamp(2025, 7, 1, 1), stamp(2025, 7, 1, 2), stamp(2025, 7, 1, 3), stamp(2025, 7, 2)],
            'magnitude': [-0.4, 0.3, 1.2, -1.3],
            'latitude': [0.0] * 4,
            'longitude': [0.0] * 4,
        })
        s = weekly.handle(events)
        self.assertEqual(list(s.index.get_level_values('id')),
                         ['M-2 to -1.1', 'M-1 to -0.1', 'M0 to 0.9', 'M1 to 1.9'])
        self.assertEqual(s.tolist(), [1.0] * 4)
        ids = map_.handle(events)['longitude'].index.get_level_values('id')
        self.assertEqual(list(ids), ['M1 to 1.9', 'M0 to 0.9', 'M-1 to -0.1', 'M-2 to -1.1'])

    def test_regions(self):
        self.assertEqual(usgs.region('45 km E of Hachinohe, Japan'), 'Japan')
        self.assertEqual(usgs.region('2025 Mandalay, Burma (Myanmar) Earthquake'), 'Burma (Myanmar)')
        self.assertEqual(usgs.region('2025 Drake Passage Earthquake'), 'Drake Passage')
        self.assertEqual(usgs.region(''), 'Unknown')


class TestGutenbergRichter(unittest.TestCase):

    def test_b_value_of_a_catalog_made_with_b_1(self):
        events = catalog.sample(n=4000, b=1.0, mc=5.0)
        out = gutenberg_richter.handle(events, completeness=5.0)
        summary = dict(out['summary'].values)
        self.assertAlmostEqual(summary['b-value'], 1.0, delta=0.05)
        self.assertLess(summary["b-value's standard error"], 0.03)
        self.assertEqual(summary['Completeness magnitude, Mc'], 5.0)
        # The observed counts fall from all of them, and the fit runs from Mc
        observed = out['observed'].to_numpy()
        self.assertEqual(observed[0], 4000)
        self.assertTrue((np.diff(observed) <= 0).all())
        self.assertEqual(len(out['fitted']), len(out['magnitude']))
        self.assertAlmostEqual(out['fitted'].iloc[0], 4000, delta=400)
        self.assertEqual(out['magnitude'].index.get_level_values('id')[0], 'Magnitude')

    def test_maximum_curvature(self):
        # The most frequent magnitude, plus 0.2
        self.assertEqual(catalog.completeness([4.5, 4.6, 4.6, 4.7, 5.0]), 4.8)
        b, se, a = catalog.b_value([5.0] * 10 + [6.0], 5.0)
        self.assertAlmostEqual(b, math.log10(math.e) / (56 / 11 - 4.95))
        self.assertTrue(all(math.isnan(v) for v in catalog.b_value([5.0], 5.0)))

    def test_the_weeks_selected(self):
        events = catalog.sample()
        weeks = weekly.handle(events)
        picked = weeks.loc[stamp(2025, 3, 3):stamp(2025, 3, 31)]
        out = gutenberg_richter.handle(events, picked)
        summary = out['summary']
        self.assertEqual(summary.loc[0, 'measure'], 'Earthquakes in the 5 weeks from Mar 3, 2025')
        times = events['time']
        expected = ((times >= stamp(2025, 3, 3)) & (times < stamp(2025, 4, 7))).sum()
        self.assertEqual(summary.loc[0, 'value'], expected)
        # Nothing selected, or a selection cleared, is every week
        self.assertEqual(gutenberg_richter.handle(events, pd.Series(dtype=float))['summary'].loc[0, 'value'], len(events))
        with self.assertRaisesRegex(ValueError, 'give a smaller completeness'):
            gutenberg_richter.handle(events, picked, completeness=9)


class TestWeeksRegionsMap(unittest.TestCase):

    def test_weekly(self):
        events = catalog.sample()
        s = weekly.handle(events)
        self.assertEqual(s.index.names, ['timestamp', 'id'])
        self.assertEqual(s.sum(), len(events))
        stamps = s.index.get_level_values('timestamp').unique()
        self.assertTrue((stamps.weekday == 0).all())
        self.assertTrue((np.diff(stamps) == np.timedelta64(7, 'D')).all())
        self.assertEqual(list(s.index.get_level_values('id').unique()), ['M5 to 5.9', 'M6 to 6.9', 'M7 or more'])

    def test_regions(self):
        events = catalog.sample(n=900)
        table = regions.handle(events, top=2)
        self.assertEqual(table['region'].tolist(), ['Japan', 'Indonesia'])
        self.assertAlmostEqual(table['share'].sum() + 100 * (events['region'] == 'Chile').mean(), 100, delta=0.2)
        self.assertFalse(table['b_value'].isna().any())
        # Too few for a b-value in the weeks selected
        week = weekly.handle(events).loc[stamp(2025, 6, 2):stamp(2025, 6, 2)]
        few = regions.handle(events, week)
        self.assertTrue(few['b_value'].isna().all())
        self.assertLess(few['earthquakes'].sum(), 30)

    def test_map(self):
        events = catalog.sample()
        out = map_.handle(events, largest=1000)
        self.assertEqual(len(out['longitude']), len(events))
        largest = map_.handle(events, largest=50)['longitude']
        self.assertEqual(len(largest), 50)
        self.assertEqual(out['longitude'].index.get_level_values('id')[0], 'M7 or more')
        self.assertEqual(set(out['latitude'].index.get_level_values('id')), {'Latitude'})
        pd.testing.assert_index_equal(out['longitude'].index.get_level_values('timestamp'),
                                      out['latitude'].index.get_level_values('timestamp'))
