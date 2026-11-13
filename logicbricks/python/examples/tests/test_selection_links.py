"""The bricks a dagboard's selection links drive: what a table's or a time chart's selection
reads as, and the bricks of the samples' links, on the selections the widgets send: None before
anything is selected, an empty value once it's cleared, a drill-down group row, and a range."""
import datetime
import unittest

import numpy as np
import pandas as pd

import examples.utils.selected as selected
from examples.feeds.mock import pseudorandom_hloc
from examples.pms import get_daily_pnl, get_pnl, risk
from examples.positions import book, filter as positions_filter, from_selection
from examples.stats import correlation_history, seasonal_decomposition
from examples.ta import summary
from examples.utils.df import convert_to_ts, read_csv
from examples.utils.selection import point_id, row_value

UTC = datetime.timezone.utc


def ts(values, stamps, ids):
    index = pd.MultiIndex.from_arrays([pd.to_datetime(stamps, utc=True), ids], names=['timestamp', 'id'])
    return pd.Series(values, index=index, dtype=float)


def between(series, start, end):
    stamps = pd.to_datetime(series.index.get_level_values('timestamp'), utc=True)
    return series[(stamps >= pd.Timestamp(start, tz='UTC')) & (stamps <= pd.Timestamp(end, tz='UTC'))]


class TestSelected(unittest.TestCase):

    def test_nothing_selected(self):
        for nothing in (None, pd.DataFrame(), pd.DataFrame({'team': []})):
            self.assertIsNone(selected.row(nothing))
        for nothing in (None, pd.Series([], dtype=float)):
            self.assertIsNone(selected.span(nothing))
            self.assertEqual(selected.ids(nothing), [])

    def test_row_with_named_index_levels(self):
        df = pd.DataFrame({'points': [np.int64(89)], 'gap': [np.nan]},
                          index=pd.MultiIndex.from_tuples([(2, 'Arsenal FC')], names=['position', 'team']))
        self.assertEqual(selected.row(df), {'position': 2, 'team': 'Arsenal FC', 'points': 89, 'gap': None})
        self.assertIsInstance(selected.row(df)['points'], int)

    def test_span_and_ids(self):
        s = ts([1, 2, 3], ['2025-01-03', '2025-01-01', '2025-01-02'], ['b', 'a', 'b'])
        self.assertEqual(selected.span(s), (pd.Timestamp('2025-01-01', tz='UTC'), pd.Timestamp('2025-01-03', tz='UTC')))
        self.assertEqual(selected.ids(s), ['b', 'a'])

    def test_row_value(self):
        df = pd.DataFrame({'team': ['Arsenal FC'], 'points': [89.0], 'note': ['']})
        self.assertEqual(row_value.handle(df, 'team'), 'Arsenal FC')
        self.assertEqual(row_value.handle(df, 'points'), '89')
        self.assertEqual(row_value.handle(df, 'note', default='none'), 'none')
        self.assertEqual(row_value.handle(None, 'team', default='Liverpool FC'), 'Liverpool FC')
        self.assertEqual(row_value.handle(pd.DataFrame(), 'team'), '')
        with self.assertRaisesRegex(KeyError, "no column 'club'"):
            row_value.handle(df, 'club')

    def test_point_id(self):
        self.assertEqual(point_id.handle(**point_id.input_fixtures), 'USD')
        self.assertEqual(point_id.handle(None, default='AUD'), 'AUD')


class TestPortfolioLinks(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        pnl = get_pnl.handle(as_of=datetime.datetime(2025, 8, 29, 20, tzinfo=UTC))
        cls.book = book.handle(positions_filter.handle(pnl, 'AlphaFund', '', '', ''))

    def test_book_rolls_up(self):
        self.assertEqual(list(self.book.columns), ['manager', 'strategy', 'substrategy', 'symbol', 'market_value', 'weight',
                                                   'pnl', 'unrealized_pnl', 'realized_pnl'])
        self.assertTrue(self.book.index.equals(pd.RangeIndex(48)))
        self.assertAlmostEqual(self.book['weight'].abs().sum(), 1.0)
        np.testing.assert_allclose(self.book['pnl'], self.book['unrealized_pnl'] + self.book['realized_pnl'])
        keys = list(zip(self.book['manager'], self.book['strategy'], self.book['substrategy'], self.book['symbol']))
        self.assertEqual(keys, sorted(keys))

    def test_book_keeps_the_fund_only_when_there_are_several(self):
        pnl = get_pnl.handle(as_of=datetime.datetime(2025, 8, 29, 20, tzinfo=UTC))
        self.assertEqual(book.handle(pnl).columns[0], 'fund')
        with self.assertRaisesRegex(KeyError, 'market_value'):
            book.handle(pd.DataFrame({'manager': ['Smith']}))

    def test_from_selection(self):
        nothing = {'fund': '', 'manager': '', 'strategy': '', 'substrategy': '', 'symbol': '', 'label': 'All positions'}
        self.assertEqual(from_selection.handle(None), nothing)
        self.assertEqual(from_selection.handle(pd.DataFrame()), nothing)
        # A drill-down table's group row: the levels below the group are the table's filler
        group = pd.DataFrame({'manager': ['Smith'], 'strategy': ['Equities'], 'substrategy': [''], 'symbol': ['AAPL'],
                              'pnl': [0.0]})
        self.assertEqual(from_selection.handle(group), {'fund': '', 'manager': 'Smith', 'strategy': 'Equities', 'substrategy': '',
                                                        'symbol': '', 'label': 'Smith › Equities'})
        row = self.book.iloc[[0]]
        picked = from_selection.handle(row)
        self.assertEqual(picked['label'], ' › '.join(row.iloc[0][['manager', 'strategy', 'substrategy', 'symbol']]))

    def test_from_selection_of_a_book_of_several_funds(self):
        both = book.handle(get_pnl.handle(**get_pnl.input_fixtures))
        self.assertEqual(sorted(both['fund'].unique()), ['AlphaFund', 'BetaFund'])

        def group(**levels):
            return pd.DataFrame({level: [levels.get(level, '')]
                                 for level in ['fund', 'manager', 'strategy', 'substrategy', 'symbol']} |
                                {'market_value': [0.0]})

        self.assertEqual(from_selection.handle(group(fund='BetaFund')),
                         {'fund': 'BetaFund', 'manager': '', 'strategy': '', 'substrategy': '', 'symbol': '',
                          'label': 'BetaFund'})
        picked = from_selection.handle(group(fund='BetaFund', manager='Smith'))
        self.assertEqual(picked, {'fund': 'BetaFund', 'manager': 'Smith', 'strategy': '', 'substrategy': '',
                                  'symbol': '', 'label': 'BetaFund › Smith'})
        # The fund's own filler row selects every position, as a row of a one-fund book does
        self.assertEqual(from_selection.handle(group(manager='Smith'))['label'], 'All positions')
        start, end = datetime.datetime(2025, 3, 3, 21, tzinfo=UTC), datetime.datetime(2025, 3, 14, 21, tzinfo=UTC)
        contributions = risk.handle(start, end, fund=picked['fund'], manager=picked['manager'])['contributions']
        self.assertFalse(contributions.empty)
        self.assertEqual(set(contributions['manager']), {'Smith'})
        # risk adds the fund column only when the selection spans more than one fund
        self.assertNotIn('fund', contributions.columns)
        either = risk.handle(start, end, fund='', manager='Smith')['contributions']
        self.assertEqual(set(either['fund']), {'AlphaFund', 'BetaFund'})

    def test_risk_contributions_add_up_to_the_volatility(self):
        start, end = datetime.datetime(2025, 1, 2, 21, tzinfo=UTC), datetime.datetime(2025, 3, 31, 21, tzinfo=UTC)
        out = risk.handle(start, end, fund='AlphaFund', manager='Smith')
        contributions = out['contributions']
        total = get_daily_pnl.handle(start, end, fund='AlphaFund', manager='Smith').sum(axis=1)
        sigma = total.diff().dropna().std(ddof=1)
        self.assertAlmostEqual(contributions['contribution'].sum(), sigma, places=6)
        self.assertAlmostEqual(contributions['share'].sum(), 1.0)
        self.assertEqual(len(contributions), 24)
        self.assertEqual(list(contributions.columns[:4]), ['manager', 'strategy', 'substrategy', 'symbol'])
        self.assertTrue(contributions['contribution'].is_monotonic_decreasing)
        self.assertTrue((contributions['max_drawdown'] <= 0).all())
        drawdown = out['drawdown']
        self.assertEqual(set(drawdown.index.get_level_values('id')), {'drawdown'})
        np.testing.assert_allclose(drawdown.to_numpy(), (total - total.cummax()).to_numpy())

    def test_risk_with_no_position(self):
        out = risk.handle(datetime.datetime(2025, 3, 3, tzinfo=UTC), datetime.datetime(2025, 3, 7, tzinfo=UTC),
                          fund='GammaFund')
        self.assertTrue(out['contributions'].empty)
        self.assertEqual(list(out['contributions'].columns), ['manager', 'strategy', 'substrategy', 'symbol', 'pnl',
                                                              'volatility', 'contribution', 'share', 'max_drawdown'])


class TestStatsLinks(unittest.TestCase):

    def test_correlation_history(self):
        rates = convert_to_ts.handle(read_csv.handle('ecb_euro_rates_monthly.csv'), 'date', ['USD', 'GBP', 'JPY'])
        out = correlation_history.handle(rates, 'GBP', 36)
        self.assertEqual(set(out['history'].index.get_level_values('id')), {'GBP'})
        self.assertEqual(set(out['correlation'].index.get_level_values('id')), {'USD', 'JPY'})
        self.assertTrue(out['correlation'].between(-1, 1).all())
        # The last correlation is Pearson's over the last 36 monthly changes
        changes = rates.unstack('id').pct_change().iloc[-36:]
        self.assertAlmostEqual(out['correlation'].xs('USD', level='id').iloc[-1], changes['GBP'].corr(changes['USD']))
        # Nothing picked: the first id of ts
        first = rates.index.get_level_values('id')[0]
        self.assertEqual(set(correlation_history.handle(rates)['history'].index.get_level_values('id')), {first})
        with self.assertRaisesRegex(KeyError, "no id 'NOK'"):
            correlation_history.handle(rates, 'NOK')

    def test_seasonal_decomposition(self):
        stamps = pd.date_range('2000-01-01', periods=120, freq='MS', tz='UTC')
        cycle = 3 * np.sin(2 * np.pi * np.arange(120) / 12)
        series = ts(400 + 0.1 * np.arange(120) + cycle, stamps, ['average'] * 120)
        out = seasonal_decomposition.handle(series, None, 12, 5)
        seasonal = out['cycle'].xs('seasonal', level='id')
        self.assertEqual(len(seasonal), 60)
        np.testing.assert_allclose(seasonal.to_numpy(), cycle[-60:], atol=0.05)
        self.assertLess(out['cycle'].xs('residual', level='id').abs().max(), 0.1)
        # A selected range bounds the window; one too short says so
        chosen = seasonal_decomposition.handle(series, between(series, '2001-01-01', '2004-12-01'))
        self.assertEqual(len(chosen['trend'].xs('observed', level='id')), 48)
        with self.assertRaisesRegex(ValueError, 'Select a longer range'):
            seasonal_decomposition.handle(series, between(series, '2001-01-01', '2001-12-01'))

    def test_seasonal_decomposition_missing_steps(self):
        stamps = pd.date_range('2015-01-01', periods=120, freq='MS', tz='UTC')
        values = 400 + 0.2 * np.arange(120) + 3 * np.sin(2 * np.pi * np.arange(120) / 12)
        complete = seasonal_decomposition.handle(ts(values, stamps, ['average'] * 120))['cycle'].xs('seasonal', level='id')
        gaps = {'one month': stamps == '2020-01-01', 'three months': (stamps >= '2020-01-01') & (stamps <= '2020-03-01')}
        for name, gap in gaps.items():
            # A missing month as a NaN, as the worker pads it, or as a row that isn't there
            padded = ts(np.where(gap, np.nan, values), stamps, ['average'] * 120)
            for series in (padded, padded.dropna()):
                with self.subTest(name, rows=len(series)):
                    out = seasonal_decomposition.handle(series)
                    seasonal = out['cycle'].xs('seasonal', level='id')
                    pd.testing.assert_series_equal(seasonal, complete[~gap], atol=1e-9)
                    self.assertLess(out['cycle'].xs('residual', level='id').abs().max(), 1e-9)
                    self.assertEqual(len(out['trend'].xs('observed', level='id')), 120 - gap.sum())
        # A daily series with a missing day keeps its weekdays in place
        days = pd.date_range('2025-01-01', periods=70, freq='D', tz='UTC')
        weekly = 10 + np.tile([0, 1, 2, 3, 2, 1, -9], 10).astype(float)
        out = seasonal_decomposition.handle(ts(weekly, days, ['visits'] * 70).drop(days[30], level='timestamp'), period=7)
        np.testing.assert_allclose(out['cycle'].xs('seasonal', level='id').to_numpy(), np.delete(weekly, 30) - 10, atol=1e-9)
        # Yearly values aren't put on a monthly grid
        years = pd.date_range('1990-01-01', periods=30, freq='YS', tz='UTC')
        yearly = seasonal_decomposition.handle(ts(np.tile([1.0, -1.0], 15), years, ['y'] * 30), period=2, years=40)
        np.testing.assert_allclose(yearly['cycle'].xs('seasonal', level='id').to_numpy(), np.tile([1.0, -1.0], 15))
        # Irregular stamps say so, even if a recent stretch is regular
        uneven = pd.DatetimeIndex(np.cumsum(np.tile([1, 2, 4, 3, 7], 24)), dtype='datetime64[ns]')
        uneven = pd.Timestamp('2020-01-01', tz='UTC') + pd.to_timedelta(uneven.asi8, unit='D')
        with self.assertRaisesRegex(ValueError, 'seasonal_decomposition: ts isn.t on a regular grid'):
            seasonal_decomposition.handle(ts(values, uneven, ['average'] * 120), period=5, years=1)

    def test_seasonal_decomposition_any_day_and_time(self):
        cycle = 3 * np.sin(2 * np.pi * np.arange(60) / 12)
        values = 400 + 0.2 * np.arange(60) + cycle
        mid = pd.date_range('2020-01-15', periods=60, freq='MS', tz='UTC') + pd.Timedelta(days=14)
        local = pd.date_range('2020-01-01', periods=60, freq='MS', tz='America/New_York')
        tokyo = pd.date_range('2020-01-31', periods=60, freq='ME', tz='Asia/Tokyo')
        for name, stamps in {'mid-month': mid, 'New York midnight': local, 'Tokyo month ends': tokyo}.items():
            for gap in (None, 30):
                with self.subTest(name, gap=gap):
                    series = ts(values, stamps, ['average'] * 60)
                    if gap is not None:
                        series = series.drop(series.index[gap])
                    out = seasonal_decomposition.handle(series, years=5)
                    seasonal = out['cycle'].xs('seasonal', level='id').to_numpy()
                    np.testing.assert_allclose(seasonal, np.delete(cycle, [] if gap is None else [gap]), atol=0.05)
        # Daily local midnights across a daylight saving change keep their weekdays
        days = pd.date_range('2025-02-15', periods=70, freq='D', tz='Europe/London')
        weekly = 10 + np.tile([0, 1, 2, 3, 2, 1, -9], 10).astype(float)
        series = ts(weekly, days, ['visits'] * 70).drop(days[40], level='timestamp')
        out = seasonal_decomposition.handle(series, period=7)
        np.testing.assert_allclose(out['cycle'].xs('seasonal', level='id').to_numpy(), np.delete(weekly, 40) - 10, atol=1e-9)
        # Values on weekdays only are placed by business day
        workdays = pd.bdate_range('2025-01-06', periods=50, tz='UTC')
        out = seasonal_decomposition.handle(ts(np.tile([5.0, 1, 0, -1, -5], 10), workdays, ['w'] * 50), period=5)
        np.testing.assert_allclose(out['cycle'].xs('seasonal', level='id').to_numpy(), np.tile([5.0, 1, 0, -1, -5], 10))

    def test_ta_summary(self):
        prices = pseudorandom_hloc.handle(id='SIM', start_date=datetime.datetime(2025, 1, 1, tzinfo=UTC),
                                          end_date=datetime.datetime(2025, 6, 30, tzinfo=UTC))
        everything = summary.handle(prices)
        self.assertEqual(list(everything.index), summary.ROWS)
        self.assertEqual(list(everything.columns), ['SIM'])
        window = summary.handle(prices, between(prices, '2025-03-01', '2025-03-31'))
        closes = prices.xs('SIM.close', level='id')
        march = closes[(closes.index >= pd.Timestamp('2025-03-01', tz='UTC')) & (closes.index <= pd.Timestamp('2025-03-31', tz='UTC'))]
        self.assertEqual(window.loc['Days', 'SIM'], len(march))
        self.assertAlmostEqual(window.loc['Change (%)', 'SIM'], (march.iloc[-1] / march.iloc[0] - 1) * 100)
        self.assertLessEqual(window.loc['Max drawdown (%)', 'SIM'], 0)
        self.assertTrue(0 <= window.loc['RSI (14) at the end', 'SIM'] <= 100)
        # A cleared selection, which a chart sends empty, is every bar
        cleared = summary.handle(prices, between(prices, '2026-01-01', '2026-02-01'))
        pd.testing.assert_frame_equal(cleared, everything)
        # Rounded for a table
        pd.testing.assert_frame_equal(summary.handle(prices, decimals=2), everything.round(2))


if __name__ == '__main__':
    unittest.main()
