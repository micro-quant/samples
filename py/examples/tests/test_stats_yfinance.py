"""The stats bricks on the yfinance feed's data, mocked. They're apart from test_stats.py, which a
browser runs too, since yfinance is left out there (pyproject.toml's browser-exclude)."""
from unittest.mock import patch

import numpy as np

from .unit_test import UnitTest

from examples.stats.ols import handle as handle_beta
from examples.stats.zscore import handle as handle_zscore
from examples.feeds.yfinance.close_ts import handle as close_ts
from examples.feeds.yfinance.multi_hloc_ts import handle as multi_hloc_ts


class TestTA(UnitTest):

    @patch('yfinance.Ticker')
    def test_market_volatility(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts_dependant = close_ts([self.tickers[0]], self.startDate, self.endDate)
        mock_Ticker.return_value.history.return_value = self.df_single2.copy()
        ts_regressor = close_ts([self.tickers[1]], self.startDate, self.endDate)
        stats = handle_beta(ts_dependant, ts_regressor)
        # alpha, beta, alpha's t-stat and p-value, beta's t-stat and p-value, R², as
        # statsmodels or numpy's least squares give them for these 10 daily returns
        expected_values = np.array([[-0.00236], [0.58619], [-0.45587], [0.66060], [1.14401], [0.28569], [0.14059]])
        np.testing.assert_array_almost_equal(
            stats['stats'].values,
            expected_values,
            decimal=5,
            err_msg="The OLS statistics do not match expected values"
        )


    @patch('yfinance.Tickers')
    def test_zscore(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_multiple.copy()
        ts = multi_hloc_ts(self.tickers, self.startDate, self.endDate)
        df = handle_zscore(ts)
        expected_values = np.array([
            [169.710007, -0.2899930000000097, -0.035067333825867124, '[178.6700,171.3700,172.2800,170.8500,169.7100]', '[1.4709,-4.0857,0.5310,-0.8300,-0.6673]'],
            [150.669998, 0.4499969999999962, 0.22390514266043532,'[148.7400,147.6000,150.7700,150.0700,150.6700]','[1.1630,-0.7664,2.1477,-0.4643,0.3998]'],
            [16315.7001953125, -131.1494140625, -1.2909367504669416, '[16369.4102,16401.8398,16428.8203,16384.4707,16315.7002]','[1.2533,0.1981,0.1645,-0.2700,-0.4197]'],
        ])
        np.testing.assert_array_almost_equal(
            # only check 1st 3 indices of each array; the last 2 indicies are strings and don't work for this part of the testing
            [x[:3] for x in df.values],
            np.array([x[:3] for x in expected_values], dtype=float),
            decimal=5,
            err_msg="The calculated Average True Ranges do not match expected values"
        )
