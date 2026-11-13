"""The bricks of the minimum spanning tree of correlations (Mantegna's method), of the samples that
show computation, checked against a small tree worked out by hand and against the made-up
basket's sectors, which the tree finds."""
import datetime
import math
import unittest

import numpy as np
import pandas as pd

from examples.feeds.mock import sector_prices
from examples.graph import centrality, correlation_distance, minimum_spanning_tree, tree_comparison, weight_matrix_to_arcs
from examples.performance.pct_change import handle as pct_change
from examples.stats import average_correlation, correlation_significance
from examples.tests.test_stats import worker_ts
from examples.utils.timeseries import between

IDS = ['A', 'B', 'C', 'D']
# By hand: the distances sqrt(2 (1 - ρ)) are AB 0.447, BC 0.775, CD 0.894, AC 1, BD 1.265 and AD 1.342,
# so Kruskal's algorithm takes AB, BC and CD, and the tree is the path A - B - C - D
CORRELATION = pd.DataFrame([[1.0, 0.9, 0.5, 0.1], [0.9, 1.0, 0.7, 0.2], [0.5, 0.7, 1.0, 0.6], [0.1, 0.2, 0.6, 1.0]],
                           index=pd.Index(IDS, name='id'), columns=IDS)


def tree_of(correlation):
    return minimum_spanning_tree.handle(weight_matrix_to_arcs.handle(correlation_distance.handle(correlation), keep_zero=True))


def pairs_of(arcs):
    return {tuple(sorted(pair)) for pair in zip(arcs['start'], arcs['end'])}


class TestBetween(unittest.TestCase):

    def test_days_both_included(self):
        result = between.handle(**between.input_fixtures)
        self.assertEqual(result.tolist(), [184.2, 423.4, 186.0, 427.9])
        everything = between.input_fixtures['ts']
        self.assertTrue(between.handle(everything).equals(everything))
        self.assertEqual(len(between.handle(everything, end_date=datetime.date(2025, 1, 2))), 2)

    def test_worker_shaped_timestamps(self):
        days = pd.bdate_range('2025-01-06', periods=4)
        ts = worker_ts({'a': [1.0, 2.0, None, 4.0], 'b': [5.0, 6.0, 7.0, 8.0]}, days)
        result = between.handle(ts, datetime.date(2025, 1, 7), datetime.date(2025, 1, 8))
        self.assertEqual(len(result), 4)
        self.assertEqual(result.index.get_level_values('timestamp')[0], pd.Timestamp('2025-01-07', tz='UTC'))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, 'after end_date'):
            between.handle(between.input_fixtures['ts'], datetime.date(2025, 2, 1), datetime.date(2025, 1, 1))


class TestTree(unittest.TestCase):

    def test_distance_by_hand(self):
        distance = correlation_distance.handle(correlation_distance.input_fixtures['correlation'])
        self.assertEqual(np.diag(distance).tolist(), [0.0] * 3)
        self.assertAlmostEqual(distance.loc['BNK1', 'BNK2'], 1.0)
        self.assertAlmostEqual(distance.loc['BNK1', 'GLD1'], 2.0)
        self.assertAlmostEqual(distance.loc['BNK2', 'GLD1'], math.sqrt(2))

    def test_a_small_tree_by_hand(self):
        tree = tree_of(CORRELATION)
        self.assertEqual(pairs_of(tree), {('A', 'B'), ('B', 'C'), ('C', 'D')})
        self.assertAlmostEqual(tree['weight'].sum(), math.sqrt(0.2) + math.sqrt(0.6) + math.sqrt(0.8))

    def test_the_minimum_tree_of_distances_is_the_maximum_tree_of_correlations(self):
        # A random correlation matrix of 12 ids, from returns that share a factor in random amounts
        rng = np.random.default_rng(1673)
        ids = [f'S{n:02}' for n in range(12)]
        returns = rng.normal(size=(250, 12)) + rng.normal(size=(250, 1)) * rng.uniform(0, 2, 12)
        correlation = pd.DataFrame(returns, columns=ids).corr()
        minimum = tree_of(correlation)
        maximum = minimum_spanning_tree.handle(weight_matrix_to_arcs.handle(correlation), maximum=True)
        self.assertEqual(len(minimum), 11)
        self.assertEqual(pairs_of(minimum), pairs_of(maximum))
        # Each arc's distance is its correlation's, d = sqrt(2 (1 - ρ))
        rho = {tuple(sorted((start, end))): weight for start, end, weight in maximum.itertuples(index=False)}
        for start, end, weight in minimum.itertuples(index=False):
            self.assertAlmostEqual(weight, math.sqrt(2 * (1 - rho[tuple(sorted((start, end)))])))

    def test_a_pair_that_moves_as_one_keeps_its_arc(self):
        # A and B's correlation is 1, so their distance is 0, the closest a pair can be
        correlation = CORRELATION.copy()
        correlation.loc['A', 'B'] = correlation.loc['B', 'A'] = 1.0
        self.assertEqual(pairs_of(tree_of(correlation)), {('A', 'B'), ('B', 'C'), ('C', 'D')})
        # By default a weight of 0 is no arc, and the tree would miss the pair
        arcs = weight_matrix_to_arcs.handle(correlation_distance.handle(correlation))
        self.assertNotIn(('A', 'B'), pairs_of(arcs))
        self.assertEqual(pairs_of(minimum_spanning_tree.handle(arcs)), {('A', 'C'), ('B', 'C'), ('C', 'D')})

    def test_a_pair_with_no_correlation_has_no_arc(self):
        correlation = CORRELATION.copy()
        correlation.loc['A', 'D'] = correlation.loc['D', 'A'] = np.nan
        arcs = weight_matrix_to_arcs.handle(correlation_distance.handle(correlation), keep_zero=True)
        self.assertEqual(len(arcs), 5)
        self.assertNotIn(('A', 'D'), pairs_of(arcs))
        self.assertEqual(pairs_of(tree_of(correlation)), {('A', 'B'), ('B', 'C'), ('C', 'D')})

    def test_centrality_by_hand(self):
        result = centrality.handle(tree_of(CORRELATION), pd.DataFrame({'id': IDS, 'kind': ['x', 'x', 'y', 'z']}))
        table = result['table'].set_index('id')
        # On the path A - B - C - D, B lies on 2 of the 3 paths between the others, A to C and A to D,
        # and so does C
        self.assertEqual(table.loc[['A', 'B', 'C', 'D'], 'degree'].tolist(), [1, 2, 2, 1])
        np.testing.assert_allclose(table.loc[['A', 'B', 'C', 'D'], 'betweenness'], [0, 2 / 3, 2 / 3, 0])
        self.assertEqual(result['table']['id'].tolist()[:2], ['B', 'C'])
        self.assertEqual(table.loc['C', 'kind'], 'y')
        # The arcs' weights are the correlations again
        arcs = {tuple(sorted(pair)): weight for *pair, weight in result['arcs'].itertuples(index=False)}
        self.assertAlmostEqual(arcs[('A', 'B')], 0.9)
        self.assertAlmostEqual(arcs[('C', 'D')], 0.6)
        nodes = result['nodes'].set_index('id')
        self.assertEqual(nodes.loc['A', 'color'], nodes.loc['B', 'color'])
        self.assertNotEqual(nodes.loc['A', 'color'], nodes.loc['C', 'color'])
        self.assertAlmostEqual(nodes.loc['B', 'size'], 2 / 3)
        self.assertNotIn('color', centrality.handle(tree_of(CORRELATION), None)['nodes'].columns)
        self.assertNotIn('color', centrality.handle(tree_of(CORRELATION), pd.DataFrame({'id': IDS, 'kind': IDS}),
                                                    False)['nodes'].columns)

    def test_centrality_needs_a_tree(self):
        cycle = pd.DataFrame({'start': ['A', 'B', 'C'], 'end': ['B', 'C', 'A'], 'weight': [1.0, 1.0, 1.0]})
        with self.assertRaisesRegex(ValueError, 'no cycle'):
            centrality.handle(cycle)

    def test_tree_comparison_by_hand(self):
        result = tree_comparison.handle(**tree_comparison.input_fixtures)
        # The second tree keeps BNK1 - BNK2 and BNK1 - TEC1, the other way round, and not BNK2 - GLD1
        self.assertAlmostEqual(result['kept'], 2 / 3)
        self.assertEqual(result['arcs'].values.tolist(), [
            ['BNK1', 'BNK2', 'yes', 'yes'], ['BNK1', 'TEC1', 'yes', 'yes'], ['BNK2', 'GLD1', 'yes', 'no'],
            ['GLD1', 'TEC1', 'no', 'yes']])
        self.assertTrue(math.isnan(tree_comparison.handle(pd.DataFrame(columns=['start', 'end']),
                                                          tree_comparison.input_fixtures['second'])['kept']))


class TestAverageCorrelation(unittest.TestCase):

    def test_by_hand(self):
        result = average_correlation.handle(**average_correlation.input_fixtures)
        self.assertEqual(set(result.index.get_level_values('id')), {'average correlation'})
        wide = average_correlation.input_fixtures['returns'].unstack()
        # The windows of 4 end on the 4th and the 5th day: each one's 3 pairs' correlations, averaged
        for at, end in enumerate((4, 5)):
            correlation = wide.iloc[end - 4:end].corr().to_numpy()
            self.assertAlmostEqual(result.iloc[at], correlation[np.triu_indices(3, 1)].mean())
        self.assertEqual(result.index.get_level_values('timestamp')[0], wide.index[3])
        self.assertTrue(average_correlation.handle(average_correlation.input_fixtures['returns'], 10).empty)
        with self.assertRaisesRegex(ValueError, '3 or more'):
            average_correlation.handle(average_correlation.input_fixtures['returns'], 2)

    def test_the_stress_raises_it(self):
        average = average_correlation.handle(pct_change(sector_prices.handle(5)['prices'])).droplevel('id')
        self.assertGreater(average['2025-05-01':'2025-06-30'].min(), average['2024-01-01':'2024-12-31'].max())

    def test_an_id_with_gaps(self):
        # BTC-USD every day; AAPL and MSFT on weekdays, and AAPL not on a holiday, as series.merge gives them
        days = pd.date_range('2024-01-01', periods=120, freq='D', tz='UTC')
        wide = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (len(days), 3)), index=days,
                            columns=['BTC-USD', 'AAPL', 'MSFT'])
        wide.loc[days.weekday >= 5, ['AAPL', 'MSFT']] = np.nan
        wide.loc['2024-02-19', 'AAPL'] = np.nan
        returns = wide.stack(future_stack=True).rename_axis(['timestamp', 'id'])
        result = average_correlation.handle(returns, 20).droplevel('id')
        expected = {}
        for at in days:
            pairs = []
            for first, second in (('BTC-USD', 'AAPL'), ('BTC-USD', 'MSFT'), ('AAPL', 'MSFT')):
                both = wide[[first, second]].loc[:at].dropna()
                if both.index[-1:].equals(pd.DatetimeIndex([at])) and len(both) >= 20:
                    pairs.append(both.iloc[-20:].corr().iloc[0, 1])
            if pairs:
                expected[at] = np.mean(pairs)
        self.assertGreater(len(expected), 60)
        pd.testing.assert_index_equal(result.index, pd.DatetimeIndex(list(expected), name='timestamp'))
        np.testing.assert_allclose(result.to_numpy(), list(expected.values()), rtol=1e-10)

    def test_without_gaps_as_every_pair_at_once(self):
        # VOD.L starts late, which is not a gap: the pairs it is in start late too
        days = pd.bdate_range('2024-01-01', periods=80, tz='UTC')
        wide = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (len(days), 3)), index=days,
                            columns=['AAA', 'BBB', 'VOD.L'])
        wide.iloc[0] = np.nan
        wide.iloc[:30, 2] = np.nan
        result = average_correlation.handle(wide.stack(future_stack=True).rename_axis(['timestamp', 'id']), 10)
        rolling = wide.rolling(10, min_periods=10).corr()
        values = rolling.to_numpy().reshape(len(wide), 3, 3)[:, [0, 0, 1], [1, 2, 2]]
        averages = [np.nan if np.isnan(pairs).all() else np.nanmean(pairs) for pairs in values]
        expected = pd.Series(averages, index=wide.index).dropna()
        np.testing.assert_allclose(result.droplevel('id').to_numpy(), expected.to_numpy(), rtol=1e-10)
        self.assertEqual(list(result.index.get_level_values('timestamp')), list(expected.index))


class TestTheBasketsTree(unittest.TestCase):

    def test_the_tree_finds_the_sectors(self):
        basket = sector_prices.handle(5, datetime.date(2023, 1, 2))
        returns = between.handle(pct_change(basket['prices']), datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
        tree = tree_of(correlation_significance.handle(returns)['correlation'])
        self.assertEqual(len(tree), 29)
        # A tree of 6 sectors of 5 stocks has at most 6 * 4 arcs within a sector, and this one has them all
        within = (tree['start'].str[:3] == tree['end'].str[:3]).sum()
        self.assertEqual(within, 24)
        table = centrality.handle(tree, basket['sectors'])['table']
        self.assertEqual(set(table['sector']), {'Banks', 'Energy', 'Technology', 'Health care', 'Utilities', 'Gold miners'})


if __name__ == '__main__':
    unittest.main()
