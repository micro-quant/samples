import unittest
import datetime
import pandas as pd
import numpy as np

from unittest.mock import patch

from .unit_test import UnitTest

# TODO work with fixture prices!

from examples.feeds.mock.pseudorandom_ts import handle as pseudorandom_ts
from examples.feeds.yfinance.close_ts import handle as close_ts
from examples.performance.pct_change import handle as pct_change
from examples.performance.aggregate_returns import handle as handle_aggregate_returns
from examples.performance.distribution import handle as handle_distribution
from examples.performance.rolling_beta import handle as handle_rolling_beta
from examples.performance.rolling_volatility import handle as handle_rolling_volatility
from examples.performance.volatility_matched_returns import handle as handle_volatility_matched_returns

from examples.performance.returns_math import *

class TestReturnsMath(unittest.TestCase):
    def setUp(self):
        self.data = pd.Series([0.01, 0.02, -0.01, 0.01, 0.03, -0.02, 0.02, 0.01, -0.01, 0.01])
        self.rolling_period = 5
        self.periods_per_year = 252


    def test_rolling_sharpe(self):
        expected_rolling_sharpe_values = np.array([np.nan, np.nan, np.nan, np.nan, 0.809040, 0.289346, 0.289346, 0.534522, 0.289346, 0.121716])
        calculated_sharpe = rolling_sharpe(self.data, self.rolling_period, self.periods_per_year)
        np.testing.assert_array_almost_equal(
            calculated_sharpe[-len(expected_rolling_sharpe_values):],
            expected_rolling_sharpe_values * np.sqrt(self.periods_per_year),
            decimal=5,
            err_msg="The calculated rolling Sharpe ratios do not match expected values"
        )
        calculated_sharpe = rolling_sharpe(self.data, self.rolling_period, self.periods_per_year, annualize=False)
        np.testing.assert_array_almost_equal(
            calculated_sharpe[-len(expected_rolling_sharpe_values):],
            expected_rolling_sharpe_values,
            decimal=5,
            err_msg="The calculated rolling Sharpe ratios do not match expected values"
        )


    def test_rolling_sortino(self):
        expected_rolling_sortino_values = np.array([np.nan, np.nan, np.nan, np.nan, 42.59577,  9.5247 , 9.5247 , 17.74824,  9.5247 ,  3.1749])
        calculated_sortino = rolling_sortino(self.data, self.rolling_period, self.periods_per_year)
        np.testing.assert_array_almost_equal(
            calculated_sortino[-len(expected_rolling_sortino_values):],
            expected_rolling_sortino_values,
            decimal=5,
            err_msg="The calculated rolling Sortino ratios do not match expected values"
        )


    def test_compsum(self):
        expected_results = np.array([0.01, 0.0302, 0.019898, 0.030097, 0.061, 0.03978, 0.060575, 0.071181, 0.060469, 0.071074])
        calculated_results = compsum(self.data)
        np.testing.assert_array_almost_equal(
            calculated_results.values, expected_results,
            err_msg="The calculated compounded returns do not match expected values"
        )


    def test_to_prices(self):
        data = pd.Series([0.01, 0.02, np.nan, np.inf, -0.01, -np.inf, 0.01, 0.01, -0.01, 0.01])
        base = 1e5
        valid_data = pd.Series([0.01, 0.02, 0, 0, -0.01, 0, 0.01, 0.01, -0.01, 0.01])
        expected_results = base + base * compsum(valid_data)
        expected_results[3] = np.nan
        expected_results[5] = np.nan
        calculated_results = to_prices(data, base)
        np.testing.assert_array_almost_equal(
            calculated_results.values, expected_results.values,
            err_msg="The calculated prices do not match expected values"
        )


    def test_drawdowns(self):
        expected_drawdowns = pd.Series([0.e+00,0.e+00,-1.e-02,-1.e-04,0.e+00,-2.e-02,-4.e-04,0.e+00,-1.e-02, -1.e-04])
        calculated_drawdowns = drawdowns(self.data)
        np.testing.assert_array_almost_equal(
            calculated_drawdowns.values,
            expected_drawdowns,
            err_msg="The calculated drawdowns do not match expected values"
        )


class TestRollingVolatility(unittest.TestCase):
    def setUp(self):
        self.ids = ['AAA', 'BBB']
        ts = pseudorandom_ts(self.ids, datetime.date(2024, 1, 1), datetime.date(2024, 1, 31))
        self.returns = pct_change(ts)
        self.rolling_period = 5
        self.periods_per_year = 252


    def test_rolling_volatility(self):
        res = handle_rolling_volatility(self.returns, self.rolling_period, self.periods_per_year)
        pd.testing.assert_index_equal(res.index, self.returns.index)
        for id in self.ids:
            returns = self.returns.xs(id, level='id').values
            windows = [returns[i - self.rolling_period + 1:i + 1] for i in range(self.rolling_period - 1, len(returns))]
            expected_values = np.array([np.nan] * (self.rolling_period - 1) + [np.std(w, ddof=1) for w in windows]) * np.sqrt(self.periods_per_year)
            np.testing.assert_array_almost_equal(
                res.xs(id, level='id').values,
                expected_values,
                err_msg=f"The calculated rolling volatilities for {id} do not match expected values"
            )


class TestTA(UnitTest):

    @patch('yfinance.Tickers')
    def test_aggregate_returns(self, mock_Tickers):
        # Prepare mock responses
        mock_Tickers.return_value.history.return_value = self.df_multiple.copy()
        ts = close_ts(self.tickers, self.startDate, self.endDate)
        returns = pct_change(ts)
        res = handle_aggregate_returns(returns, freq="3d")
        expected_values = np.array([-0.35213,  1.93501, -1.79808,  0.63724,  4.60405,  0.81562, -1.35276, -0.05416,  1.85295,  0.53102,  2.1477 ,  0.1645 , -1.49175, -0.06633, -0.68855])
        np.testing.assert_array_almost_equal(
            res.values,
            expected_values,
            decimal=5,
            err_msg="The calculated Average True Ranges do not match expected values"
        )


    @patch('yfinance.Tickers')
    def test_distribution(self, mock_Tickers):
        # Prepare mock responses
        mock_Tickers.return_value.history.return_value = self.df_multiple.copy()
        ts = close_ts(self.tickers, self.startDate, self.endDate)
        returns = pct_change(ts)
        res = handle_distribution(returns, id='^IXIC')
        expected_values = [('daily-quantiles', -0.014940097767190505), ('daily-quantiles', -0.003908882826077348), ('daily-quantiles', -0.0005272672761012509), ('daily-quantiles', 0.0034452604679980903), ('daily-quantiles', 0.014476475409111247), ('weekly-quantiles', -0.02765097753717785), ('weekly-quantiles', -0.007084295378421646), ('weekly-quantiles', -0.004197298103708835), ('weekly-quantiles', 0.006626826060749158), ('weekly-quantiles', 0.027193508219505363), ('monthly-quantiles', 0.003077686949729763), ('monthly-quantiles', 0.003077686949729763), ('monthly-quantiles', 0.003077686949729763), ('monthly-quantiles', 0.003077686949729763), ('monthly-quantiles', 0.003077686949729763), ('quarterly-quantiles', 0.003077686949729763), ('quarterly-quantiles', 0.003077686949729763), ('quarterly-quantiles', 0.003077686949729763), ('quarterly-quantiles', 0.003077686949729763), ('quarterly-quantiles', 0.003077686949729763), ('yearly-quantiles', 0.003077686949729763), ('yearly-quantiles', 0.003077686949729763), ('yearly-quantiles', 0.003077686949729763), ('yearly-quantiles', 0.003077686949729763), ('yearly-quantiles', 0.003077686949729763)]
        for r, e in zip(res, expected_values):
            assert r == e


    @patch('yfinance.Tickers')
    def test_rolling_beta(self, mock_Tickers):
        # Prepare mock responses
        mock_Tickers.return_value.history.return_value = self.df_multiple.copy()
        ts = close_ts(self.tickers, self.startDate, self.endDate)
        returns = pct_change(ts)
        res = handle_rolling_beta(returns, main='GOOGL', regressor='^IXIC', rolling_period=3)
        # The first two windows are not full, so the result starts at the third return
        expected_index = returns.xs('GOOGL', level='id', drop_level=False).index[2:]
        pd.testing.assert_index_equal(res.index, expected_index)
        expected_values = np.array([5.59955, 3.19922, 2.68759, 1.80509, 1.83931, 0.37646, 2.18943, 3.66789])
        np.testing.assert_array_almost_equal(
            res.values,
            expected_values,
            decimal=5,
            err_msg="The calculated rolling betas do not match expected values"
        )


    @patch('yfinance.Tickers')
    def test_volatility_matched_returns(self, mock_Tickers):
        # Prepare mock responses
        mock_Tickers.return_value.history.return_value = self.df_multiple.copy()
        ts = close_ts(self.tickers, self.startDate, self.endDate)
        returns = pct_change(ts)
        res = handle_volatility_matched_returns(returns, main='GOOGL', benchmark='^IXIC')
        print('res = \n', res.values)
        expected_values = np.array([ 0.3451,  1.2254,  0.7222,  2.4403,  2.2733,  2.714 ,  2.4223, 3.2373,  3.0597,  3.2124, -0.5402, -0.8429, -1.7981, -0.9971, -0.6077,  0.638 ,  0.8373,  1.0032,  0.7306,  0.3078])
        np.testing.assert_array_almost_equal(
            res.values,
            expected_values,
            decimal=4,
            err_msg="The calculated Average True Ranges do not match expected values"
        )
