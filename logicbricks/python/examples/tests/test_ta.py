import pandas as pd
import numpy as np

from unittest.mock import patch

from .unit_test import UnitTest
from examples.feeds.yfinance.hloc_ts import handle as hloc_ts
from examples.feeds.yfinance.close_ts import handle as close_ts
from examples.performance.pct_change import handle as pct_change
from examples.ta.avg_true_range import handle as handle_average_true_range
from examples.ta.avg_directional_movement import handle as handle_avg_directional_movement
from examples.stats.correlation_matrix import handle as handle_correlation_analysis
from examples.ta.demark_indicator import handle as handle_demark_indicator
from examples.ta.exponential_moving_avg import handle as handle_exponential_moving_avg
from examples.ta.force_index import handle as handle_force_index
from examples.ta.macd import handle as handle_macd
from examples.ta.money_flow_index import handle as handle_money_flow_index
from examples.ta.ohlc_with_bollinger_bands import handle as handle_ohlc_with_bollinger_bands
from examples.ta.on_balance_volume import handle as handle_on_balance_volume
from examples.ta.rate_of_change import handle as handle_rate_of_change
from examples.ta.relative_strength_index import handle as handle_relative_strength_index
from examples.ta.simple_moving_avg import handle as handle_simple_moving_avg
from examples.ta.stochastic_rsi import handle as handle_stochastic_rsi
from examples.ta.true_strength_index import handle as handle_true_strength_index
from examples.ta.ulcer_index import handle as handle_ulcer_index
from examples.ta.volume_price_trend import handle as handle_volume_price_trend


class TestTA(UnitTest):

    @patch('yfinance.Ticker')
    def test_average_true_range(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_average_true_range(ts, window=3)
        expected_values = np.array( [np.nan, np.nan, 2.8899993333333307, 2.8300018888888836, 3.5833385925925896, 3.582226395061729, 3.581484930041146, 4.99765728669409, 4.3284398577960586, 3.8289605718640414, 3.165972381242689] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated Average True Ranges do not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_avg_directional_movement(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_avg_directional_movement(ts, window=3)
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, np.nan, 46.212389714839105, 53.116027805854266, 42.78269346239958, 39.217969517679556, 39.79766658285194, 40.184131292966875] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated Avg Directional Movement does not match expected values"
        )


    @patch('yfinance.Tickers')
    def test_correlation_analysis(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_multiple.copy()
        ts = close_ts(self.tickers, self.startDate, self.endDate)
        pc = pct_change(ts)
        df = handle_correlation_analysis(pc)
        expected_values = np.array( [
            np.array( [1.     , 0.43964, 0.32822]),
            np.array( [0.43964, 1.     , 0.46091]),
            np.array( [0.32822, 0.46091, 1.     ]),
        ] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated correlation does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_demark_indicator(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_demark_indicator(ts)
        # closes vs the close 4 bars earlier: up, up, up, down, down, down, down
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, 1, 2, 3, -1, -2, -3, -4] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated demark indicator does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_exponential_moving_avg(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_exponential_moving_avg(ts, window=3)
        expected_values = np.array( [59825400.0, 52488700.0, 72913500.0, 121664700.0, 75604200.0, 55215200.0, 53423100.0, 106181300.0, 71106600.0, 54288300.0, 57388400.0, 173.229996, 171.130005, 173.0, 172.619995, 173.720001, 176.080002, 178.669998, 171.369995, 172.279999, 170.850006, 169.710007, 174.029999, 173.190002, 174.309998, 172.619995, 177.710007, 176.610001, 178.669998, 177.490005, 173.050003, 171.940002, 171.419998, 171.009995, 170.759995, 172.050003, 170.289993, 173.520004, 173.029999, 175.089996, 170.839996, 170.059998, 169.449997, 169.580002, 173.149994, 172.770004, 172.910004, 171.169998, 175.570007, 174.339996, 175.720001, 177.050003, 171.759995, 170.570007, 170.0, np.nan, np.nan, 172.59000025, 172.604997625, 173.16249931250002, 174.62125065625003, 176.645624328125, 174.0078096640625, 173.14390433203124, 171.99695516601562, 170.8534810830078] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated Exponential Moving Average does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_force_index(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_force_index(ts, window=3)
        expected_values = np.array( [np.nan, np.nan, np.nan, -16586076.454050742, 33289498.585574914, 81798712.90038776, 110082164.10399349, -332520822.2199534, -133906765.89677617, -105769327.43933797, -85596023.02546948] )
        np.testing.assert_array_almost_equal(
            df.values / 1e+08,
            expected_values / 1e+08,
            decimal=5,
            err_msg="The calculated Force Index do not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_macd(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_macd(ts, window_slow=5, window_fast=3, window_sign=3)
        expected_values = np.array( [59825400.0, 52488700.0, 72913500.0, 121664700.0, 75604200.0, 55215200.0, 53423100.0, 106181300.0, 71106600.0, 54288300.0, 57388400.0, 173.229996, 171.130005, 173.0, 172.619995, 173.720001, 176.080002, 178.669998, 171.369995, 172.279999, 170.850006, 169.710007, 174.029999, 173.190002, 174.309998, 172.619995, 177.710007, 176.610001, 178.669998, 177.490005, 173.050003, 171.940002, 171.419998, 171.009995, 170.759995, 172.050003, 170.289993, 173.520004, 173.029999, 175.089996, 170.839996, 170.059998, 169.449997, 169.580002, 173.149994, 172.770004, 172.910004, 171.169998, 175.570007, 174.339996, 175.720001, 177.050003, 171.759995, 170.570007, 170.0, np.nan, np.nan, np.nan, np.nan, 0.14620409027776304, 0.583719841435169, 1.0639377849150833, -0.16997969807744084, -0.40128824272875363, -0.6498418838243936, -0.8143859502188775, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0.7144498753857746, 0.2722350886541669, -0.06452657703729336, -0.35718423043084346, -0.5857850903248605, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0.34948790952930864, -0.44221478673160775, -0.33676166569146027, -0.2926576533935501, -0.22860085989401702] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_money_flow_index(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_money_flow_index(ts, window=5)
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, 46.35390175475436, 54.28507881942681, 68.28233580141317, 45.17725940046566, 51.410170377369944, 32.44968543022415, 16.034616994775476] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_ohlc_with_bollinger_bands(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_ohlc_with_bollinger_bands(ts, window=5)
        expected_values = np.array( [59825400.0, 52488700.0, 72913500.0, 121664700.0, 75604200.0, 55215200.0, 53423100.0, 106181300.0, 71106600.0, 54288300.0, 57388400.0, 173.229996, 171.130005, 173.0, 172.619995, 173.720001, 176.080002, 178.669998, 171.369995, 172.279999, 170.850006, 169.710007, 174.029999, 173.190002, 174.309998, 172.619995, 177.710007, 176.610001, 178.669998, 177.490005, 173.050003, 171.940002, 171.419998, 171.009995, 170.759995, 172.050003, 170.289993, 173.520004, 173.029999, 175.089996, 170.839996, 170.059998, 169.449997, 169.580002, 173.149994, 172.770004, 172.910004, 171.169998, 175.570007, 174.339996, 175.720001, 177.050003, 171.759995, 170.570007, 170.0, np.nan, np.nan, np.nan, np.nan, 174.50058637940546, 176.5553784824726, 179.35870305945, 179.69389923989243, 179.7298556177408, 179.90445829649985, 178.89244604069242, np.nan, np.nan, np.nan, np.nan, 170.9794124205945, 170.06462271752739, 170.27729534054995, 169.29009716010754, 169.1181423822592, 167.79554170350013, 166.25955595930756, np.nan, np.nan, np.nan, np.nan, 172.7399994, 173.3100006, 174.81799919999997, 174.49199819999998, 174.423999, 173.85, 172.576001] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_on_balance_volume(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_on_balance_volume(ts)
        expected_values = np.array( [59825400.0, 7336700.0, 80250200.0, -41414500.0, 34189700.0, 89404900.0, 142828000.0, 36646700.0, 107753300.0, 53465000.0, -3923400.0] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_rate_of_change(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_rate_of_change(ts, window=5)
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, np.nan, 1.64522,4.406  , -0.9422 , -0.19696, -1.65208, -3.61767] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_relative_strength_index(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_relative_strength_index(ts, window=5)
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, 62.481  ,  79.18505,87.07752,  37.27804,  42.41014,  36.53771,  32.10741] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_simple_moving_avg(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_simple_moving_avg(ts, window=5)
        expected_values = np.array( [59825400.0, 52488700.0, 72913500.0, 121664700.0, 75604200.0, 55215200.0, 53423100.0, 106181300.0, 71106600.0, 54288300.0, 57388400.0, 173.229996, 171.130005, 173.0, 172.619995, 173.720001, 176.080002, 178.669998, 171.369995, 172.279999, 170.850006, 169.710007, 174.029999, 173.190002, 174.309998, 172.619995, 177.710007, 176.610001, 178.669998, 177.490005, 173.050003, 171.940002, 171.419998, 171.009995, 170.759995, 172.050003, 170.289993, 173.520004, 173.029999, 175.089996, 170.839996, 170.059998, 169.449997, 169.580002, 173.149994, 172.770004, 172.910004, 171.169998, 175.570007, 174.339996, 175.720001, 177.050003, 171.759995, 170.570007, 170.0, np.nan, np.nan, np.nan, np.nan, 172.7399994, 173.3100006, 174.81799919999997, 174.49199819999998, 174.423999, 173.85, 172.576001] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_stochastic_rsi(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_stochastic_rsi(ts, window=5)
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0.10306, 0.     , 0.      ] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_true_strength_index(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_true_strength_index(ts, window_slow=5, window_fast=3)
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, -8.48027, -16.97514, -27.73033, -38.24705] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_ulcer_index(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_ulcer_index(ts, window=5)
        expected_values = np.array( [np.nan, np.nan, np.nan, np.nan, 0.56766, 0.56766, 0.1683 , 1.83398, 2.42834, 3.11899, 3.84158] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )


    @patch('yfinance.Ticker')
    def test_volume_price_trend(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single.copy()
        ts = hloc_ts(self.ticker[0], self.startDate, self.endDate)
        df = handle_volume_price_trend(ts)
        expected_values = np.array( [np.nan, -636297.40892,   160452.87711,  -106791.02071, 374990.20994,  1125093.40165,  1910904.47467, -2427394.16092, -2049805.94645, -2500420.58211, -2883345.46543] )
        np.testing.assert_array_almost_equal(
            df.values,
            expected_values,
            decimal=5,
            err_msg="The calculated MACD does not match expected values"
        )
