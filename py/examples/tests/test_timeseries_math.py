import pandas as pd
import numpy as np
import unittest

from examples.performance.pct_change import handle as pct_change

def generate_timeseries():
    np.random.seed(0)
    symbols = ['COMPANY_1', 'COMPANY_2']

    date_range_1 = pd.date_range('2023-01-01', periods=5)
    date_range_2 = pd.date_range('2023-01-03', periods=3)

    mi_1 = pd.MultiIndex.from_product([date_range_1, [symbols[0]]], names=['timestamp', 'id'])
    mi_2 = pd.MultiIndex.from_product([date_range_2, [symbols[1]]], names=['timestamp', 'id'])

    data_1 = np.random.randn(len(mi_1))
    data_2 = np.random.randn(len(mi_2))

    timeseries_1 = pd.Series(data_1, index=mi_1)
    timeseries_2 = pd.Series(data_2, index=mi_2)

    return pd.concat([timeseries_1, timeseries_2])

class TestTimeSeriesGeneration(unittest.TestCase):
    def test_daily_returns(self):
        timeseries = generate_timeseries()
        R1 = pct_change(timeseries)

        expected_R1 = pd.Series([-0.7731602413715685, 1.445883676816222, 1.2895741614124994, -0.1666010719228066, -1.972178371258889, -1.159308550136726],
                                index=pd.MultiIndex.from_tuples([
                                    (pd.to_datetime('2023-01-02'), 'COMPANY_1'),
                                    (pd.to_datetime('2023-01-03'), 'COMPANY_1'),
                                    (pd.to_datetime('2023-01-04'), 'COMPANY_1'),
                                    (pd.to_datetime('2023-01-05'), 'COMPANY_1'),
                                    (pd.to_datetime('2023-01-04'), 'COMPANY_2'),
                                    (pd.to_datetime('2023-01-05'), 'COMPANY_2')
                                ], names=['timestamp', 'id']))

        pd.testing.assert_series_equal(R1, expected_R1)

if __name__ == '__main__':
    unittest.main()
