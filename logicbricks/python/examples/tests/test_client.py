import unittest
import pandas as pd

from unittest.mock import patch
from unittest.mock import MagicMock

from .unit_test import UnitTest

class TestMarketDataClient(UnitTest):

    @patch('yfinance.Ticker')
    def test_get_market_data_single_ticker(self, mock_Ticker):
        # Prepare mock responses
        mock_Ticker.return_value.history.return_value = self.df_single

        # Test for single ticker
        df_result = self.client.get_hloc_ts(self.ticker, self.startDate, self.endDate)
        self.assertEqual(len(df_result), 55)


    @patch('yfinance.Tickers')
    def test_get_market_data_multiple_tickers(self, mock_Tickers):
        mock_Tickers.return_value.history.return_value = self.df_multiple

        df_result = self.client.get_hloc_ts(self.tickers, self.startDate, self.endDate)
        # 11 days x 3 tickers x 5 fields: yfinance's Adj Close, Dividends and Stock Splits are left out
        self.assertEqual(len(df_result), 165)
        self.assertEqual(
            set(df_result.index.get_level_values('id')),
            {f'{ticker}.{field}' for ticker in self.tickers for field in ['open', 'high', 'low', 'close', 'Volume']})

    @patch('yfinance.Tickers')
    def test_cache_functionality(self, mock_Tickers):
        mock_Tickers.return_value.history.return_value = self.df_multiple
        df_first_call = self.client.get_hloc_ts(self.tickers, self.startDate, self.endDate)
        mock_Tickers.return_value.history = MagicMock()
        df_second_call = self.client.get_hloc_ts(self.tickers, self.startDate, self.endDate)
        pd.testing.assert_series_equal(df_first_call, df_second_call)
        mock_Tickers.return_value.history.assert_not_called()
        cached_df = self.client.cache.get(self.cache_key)
        num_fields = 5  # open, high, low, close, Volume
        self.assertEqual(len(cached_df)*num_fields, len(df_second_call))


if __name__ == '__main__':
    unittest.main()
