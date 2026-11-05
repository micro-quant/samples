"""Every brick with a table or timeseries input, run on its fixtures with one of those inputs
emptied, as a filter or a date range upstream that keeps nothing gives it: it gives a
result, or a ValueError or LookupError raised by the brick's own code, not from inside pandas or
numpy."""
import importlib
import os
import pkgutil
import traceback
import unittest
import warnings

import pandas as pd

import examples

ROOT = os.path.dirname(os.path.abspath(examples.__file__))


def bricks():
    '''Each brick module with input_fixtures, by name.'''
    for info in pkgutil.walk_packages(examples.__path__, 'examples.'):
        if '.tests' in info.name:
            continue
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            continue  # left out of the browser, as Pyodide's test run does; its own tests import it
        if callable(getattr(module, 'handle', None)) and isinstance(getattr(module, 'input_fixtures', None), dict):
            yield info.name, module


class TestEmptyInputs(unittest.TestCase):

    def test_each_brick_says_what_an_empty_input_lacks(self):
        count = 0
        for name, module in bricks():
            for key, value in module.input_fixtures.items():
                if not isinstance(value, (pd.DataFrame, pd.Series)):
                    continue
                count += 1
                with self.subTest(brick=name, input=key):
                    args = dict(module.input_fixtures, **{key: value.iloc[:0]})
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            module.handle(**args)
                    except (ValueError, LookupError) as e:
                        where = traceback.extract_tb(e.__traceback__)[-1].filename
                        self.assertTrue(os.path.abspath(where).startswith(ROOT + os.sep),
                                        f'{type(e).__name__} raised in {where}: {e}')
        self.assertGreater(count, 100)

    def test_the_messages(self):
        from examples.forecast import compare
        from examples.graph import weight_matrix_to_arcs
        from examples.stats import correlation_pairs
        fixtures = compare.input_fixtures
        with self.assertRaisesRegex(ValueError, 'compare: the holdout has no months'):
            compare.handle(**dict(fixtures, holdout=fixtures['holdout'].iloc[:0]))
        with self.assertRaisesRegex(ValueError, 'compare: the forecast has no months'):
            compare.handle(**dict(fixtures, forecast=fixtures['forecast'].iloc[:0]))
        weights = weight_matrix_to_arcs.input_fixtures['weights_df']
        with self.assertRaisesRegex(ValueError, 'weights_df has 1 rows and 3 columns; it must be square'):
            weight_matrix_to_arcs.handle(weights.iloc[:1])
        self.assertEqual(len(weight_matrix_to_arcs.handle(weights.iloc[:0, :0])), 0)
        fixtures = correlation_pairs.input_fixtures
        with self.assertRaisesRegex(LookupError, r"p_values has no rows for \['GLD1'\]"):
            correlation_pairs.handle(**dict(fixtures, p_values=fixtures['p_values'].iloc[:2]))
        with self.assertRaisesRegex(LookupError, r"p_values has no columns for \['GLD1'\]"):
            correlation_pairs.handle(**dict(fixtures, p_values=fixtures['p_values'].iloc[:, :2]))

    def test_an_empty_result_of_the_usual_shape(self):
        from examples.performance import monthly_return_matrix
        from examples.sports import attack_defence
        from examples.stats import zscore
        returns = monthly_return_matrix.input_fixtures['returns_ts']
        matrix = monthly_return_matrix.handle(returns.iloc[:0])
        self.assertEqual((len(matrix), list(matrix.index.names)), (0, ['Year', 'id']))
        self.assertEqual(list(matrix.columns), list(monthly_return_matrix.MONTH_MAP.values()))
        table = attack_defence.handle(attack_defence.input_fixtures['matches'].iloc[:0])
        self.assertEqual(len(table), 0)
        self.assertEqual(list(table.columns), ['scored_home', 'scored_away', 'conceded_home', 'conceded_away'])
        with self.assertRaisesRegex(ValueError, 'ts has no bar'):
            zscore.handle(zscore.input_fixtures['ts'].iloc[:0])


if __name__ == '__main__':
    unittest.main()
