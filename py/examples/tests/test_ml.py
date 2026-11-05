"""The machine-learning bricks of the samples that show computation, checked against values
worked out by hand on small tables and against the Wine data's known clusters: standardised
k-means with k = 3 finds the three cultivars with an adjusted Rand index of 0.897."""
import math
import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from examples.ml import (agreement, cluster, cluster_centres, elbow, features, pca, scatter_by_cluster, silhouette,
                         standardise, wine)

SQUARE = pd.DataFrame({'x': [0.0, 0.0, 4.0, 4.0], 'y': [0.0, 1.0, 0.0, 1.0]})
PAIRS = pd.DataFrame({'cluster': [1, 1, 2, 2]})


class TestPreparing(unittest.TestCase):

    def test_wine(self):
        data = wine.handle()
        self.assertEqual(data.shape, (178, 14))
        self.assertEqual(list(data.columns[:3]), ['alcohol', 'malic_acid', 'ash'])
        self.assertEqual(data['cultivar'].value_counts().sort_index().tolist(), [59, 71, 48])
        self.assertAlmostEqual(data.loc[0, 'alcohol'], 14.23)
        self.assertAlmostEqual(data.loc[0, 'proline'], 1065.0)

    def test_features(self):
        data = wine.handle()
        picked = features.handle(data, ['proline', 'hue'])
        self.assertEqual(list(picked.columns), ['proline', 'hue'])
        self.assertEqual(len(features.handle(data).columns), 13)
        self.assertEqual(len(features.handle(data, []).columns), 13)
        with self.assertRaisesRegex(ValueError, 'no column'):
            features.handle(data, ['acidity'])
        with self.assertRaisesRegex(ValueError, 'not numbers'):
            features.handle(data, ['hue', 'cultivar'])
        with self.assertRaisesRegex(ValueError, 'missing'):
            features.handle(pd.DataFrame({'a': [1.0, None]}))

    def test_standardise(self):
        # By hand: the mean is 13.16667 and the standard deviation sqrt(1.126667 / 3) = 0.612826
        data = pd.DataFrame({'alcohol': [13.2, 12.4, 13.9], 'same': [2.0, 2.0, 2.0]})
        z = standardise.handle(data)
        np.testing.assert_allclose(z['alcohol'], [0.054393, -1.251035, 1.196642], atol=1e-6)
        np.testing.assert_allclose(z['alcohol'], StandardScaler().fit_transform(data[['alcohol']])[:, 0])
        self.assertEqual(z['same'].tolist(), [0.0, 0.0, 0.0])
        pd.testing.assert_frame_equal(standardise.handle(data, False), data)

    def test_standardise_gives_a_constant_column_0_whatever_its_value(self):
        # 0.7 and 0.1, seven times, have a computed spread of about 1e-16, not 0
        data = pd.DataFrame({'alcohol': [13.2, 12.4, 13.9, 12.0, 13.1, 12.8, 13.5], 'ash': [0.7] * 7, 'hue': [0.1] * 7})
        z = standardise.handle(data)
        self.assertEqual(z['ash'].tolist(), [0.0] * 7)
        self.assertEqual(z['hue'].tolist(), [0.0] * 7)
        np.testing.assert_allclose(z['alcohol'], StandardScaler().fit_transform(data[['alcohol']])[:, 0])


class TestPca(unittest.TestCase):

    def test_points_on_a_line_need_one_component(self):
        line = pd.DataFrame({'x': [1.0, 2.0, 3.0, 4.0], 'y': [2.0, 4.0, 6.0, 8.0]})
        result = pca.handle(line, 1)
        self.assertAlmostEqual(result['explained'], 1.0)
        # Along the line, from its centre (2.5, 5): each step of 1 in x is sqrt(5) along it
        np.testing.assert_allclose(np.abs(result['scores']['PC 1']), np.array([1.5, 0.5, 0.5, 1.5]) * math.sqrt(5))

    def test_matches_the_singular_value_decomposition(self):
        z = standardise.handle(features.handle(wine.handle()))
        result = pca.handle(z)
        self.assertEqual(list(result['scores'].columns), ['PC 1', 'PC 2'])
        centred = z.to_numpy() - z.to_numpy().mean(axis=0)
        u, s, _ = np.linalg.svd(centred, full_matrices=False)
        np.testing.assert_allclose(np.abs(result['scores'].to_numpy()), np.abs(u[:, :2] * s[:2]), atol=1e-9)
        self.assertAlmostEqual(result['explained'], float((s[:2] ** 2).sum() / (s ** 2).sum()))
        # The Wine data's first two components keep 36.2% and 19.2% of the variance
        self.assertAlmostEqual(result['explained'], 0.5541, places=4)
        with self.assertRaisesRegex(ValueError, '2 components'):
            pca.handle(z[['alcohol']])


class TestClusters(unittest.TestCase):

    def test_ward_joins_the_closest_pairs_first(self):
        # By hand, on a line: Ward joins 0 and 1, and 10 and 11, each adding 0.5; then the two pairs,
        # adding 2 * 2 / 4 * 10 ** 2 = 100, before {10, 11} and 30, which would add 2 / 3 * 19.5 ** 2 = 253.5
        line = pd.DataFrame({'x': [0.0, 1.0, 10.0, 11.0, 30.0]})
        self.assertEqual(cluster.handle(line, 3, 'hierarchical (Ward)')['cluster'].tolist(), [1, 1, 2, 2, 3])
        self.assertEqual(cluster.handle(line, 2, 'hierarchical (Ward)')['cluster'].tolist(), [1, 1, 1, 1, 2])
        self.assertEqual(cluster.handle(line, 3)['cluster'].tolist(), [1, 1, 2, 2, 3])

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, 'from 2'):
            cluster.handle(SQUARE, 1)
        with self.assertRaisesRegex(ValueError, 'less than the number of rows'):
            cluster.handle(SQUARE, 4)
        with self.assertRaisesRegex(ValueError, 'one of'):
            cluster.handle(SQUARE, 2, 'dbscan')

    def test_silhouette(self):
        # By hand: each point is 1 from its pair (a) and 4 and sqrt(17) from the others (b = 4.0616),
        # so each silhouette is (b - a) / b = 0.75379
        self.assertAlmostEqual(silhouette.handle(SQUARE, PAIRS), (2 + math.sqrt(17) / 2 - 1) / (2 + math.sqrt(17) / 2))
        with self.assertRaisesRegex(ValueError, 'same rows'):
            silhouette.handle(SQUARE, PAIRS.head(3))

    def test_centres(self):
        table = cluster_centres.handle(SQUARE, PAIRS)
        expected = pd.DataFrame({'cluster': ['Cluster 1', 'Cluster 2'], 'size': [2, 2], 'x': [0.0, 4.0], 'y': [0.5, 0.5]})
        pd.testing.assert_frame_equal(table, expected)

    def test_scatter_by_cluster(self):
        points = scatter_by_cluster.handle(SQUARE.rename(columns={'x': 'PC 1', 'y': 'PC 2'}), PAIRS)
        self.assertEqual(points['x'].index.get_level_values('id').tolist(), ['Cluster 1', 'Cluster 1', 'Cluster 2', 'Cluster 2'])
        self.assertEqual(points['x'].tolist(), [0.0, 0.0, 4.0, 4.0])
        self.assertEqual(points['y'].index.get_level_values('id').tolist(), ['PC 2'] * 4)
        self.assertTrue(points['x'].index.get_level_values('timestamp').equals(points['y'].index.get_level_values('timestamp')))

    def test_agreement(self):
        # By hand: the pairs together in both are 2 of the 10, against 4 * 4 / 10 = 1.6 by chance and
        # (4 + 4) / 2 = 4 at most, so the index is (2 - 1.6) / (4 - 1.6) = 1 / 6
        known = pd.DataFrame({'cultivar': ['A', 'A', 'B', 'B', 'A']})
        result = agreement.handle(pd.DataFrame({'cluster': [1, 1, 2, 2, 2]}), known)
        self.assertAlmostEqual(result['adjusted_rand'], 1 / 6)
        expected = pd.DataFrame({'cultivar': ['A', 'B'], 'Cluster 1': [2, 0], 'Cluster 2': [1, 2]})
        pd.testing.assert_frame_equal(result['crosstab'], expected)
        # The clusters' numbers don't count
        self.assertAlmostEqual(agreement.handle(pd.DataFrame({'cluster': [2, 2, 1, 1, 1]}), known)['adjusted_rand'], 1 / 6)
        with self.assertRaisesRegex(ValueError, 'no column'):
            agreement.handle(PAIRS, SQUARE)


class TestWineClusters(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data = wine.handle()
        cls.z = standardise.handle(features.handle(cls.data))

    def test_standardised_k_means_finds_the_cultivars(self):
        clusters = cluster.handle(self.z, 3)
        result = agreement.handle(clusters, self.data)
        self.assertAlmostEqual(result['adjusted_rand'], 0.8975, places=4)
        self.assertEqual(result['crosstab'].drop(columns='cultivar').to_numpy().tolist(),
                         [[59, 0, 0], [3, 65, 3], [0, 0, 48]])
        self.assertAlmostEqual(silhouette.handle(self.z, clusters), 0.2849, places=4)

    def test_ward_and_unscaled_data_agree_less(self):
        ward = agreement.handle(cluster.handle(self.z, 3, 'hierarchical (Ward)'), self.data)['adjusted_rand']
        self.assertAlmostEqual(ward, 0.7899, places=4)
        # Without standardising, proline, in the hundreds, outweighs the rest
        raw = features.handle(self.data)
        self.assertAlmostEqual(agreement.handle(cluster.handle(raw, 3), self.data)['adjusted_rand'], 0.3711, places=4)

    def test_elbow(self):
        result = elbow.handle(self.z)
        self.assertEqual(result['k'].tolist(), list(range(2, 11)))
        within = result['within'].to_numpy()
        self.assertTrue((np.diff(within) < 0).all())
        # k = 1 would leave 178 * 13 = 2314 (z-scores' variance is 1 in each column)
        self.assertLess(within[0], 178 * 13)
        self.assertAlmostEqual(within[1], 1277.93, places=2)
        # The silhouette is highest at the three cultivars
        self.assertEqual(int(result['k'].to_numpy()[result['silhouette'].to_numpy().argmax()]), 3)
        self.assertEqual(set(result['silhouette'].index.get_level_values('id')), {'mean silhouette'})
        with self.assertRaisesRegex(ValueError, 'k_max'):
            elbow.handle(self.z, k_min=5, k_max=4)

    def test_elbow_needs_k_max_distinct_rows(self):
        for method in ('k-means', 'hierarchical (Ward)'):
            with self.assertRaisesRegex(ValueError, 'every row is the same point'):
                elbow.handle(pd.DataFrame({'x': [1.0] * 6, 'y': [2.0] * 6}), method=method, k_max=3)
            twice = pd.DataFrame({'x': [0.0, 0.0, 5.0, 5.0, 9.0, 9.0], 'y': [0.0, 0.0, 5.0, 5.0, 0.0, 0.0]})
            with self.assertRaisesRegex(ValueError, r'3 distinct points, too few for k_max \(4\)'):
                elbow.handle(twice, method=method, k_max=4)
            self.assertEqual(elbow.handle(twice, method=method, k_max=3)['k'].tolist(), [2, 3])


if __name__ == '__main__':
    unittest.main()
