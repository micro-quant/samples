import pandas as pd

def handle(timeseries: pd.Series) -> pd.DataFrame:
   """
   Pearson correlation between every pair of ids in a timeseries.

   Pass returns, such as performance.pct_change output, not prices: prices trend, so their
   correlations mostly measure the trend. An id whose values never change, such as
   "AAPL.Dividends" from feeds.yfinance.multi_hloc_ts, has no correlation (NaN).

   Input:
       timeseries: a timeseries indexed by (timestamp, id), with one or more ids.

   Returns:
       A square DataFrame with one row and one column per id, holding correlations from -1
       to 1. Each pair uses the timestamps where both ids have a value.
   """
   df = timeseries.unstack(level=1)
   return df.corr()

input_fixtures = dict(
    timeseries=pd.Series([1, 3.2, 2.2, 2.3, 2.5, 4],
                         index=pd.MultiIndex.from_tuples(
                            [(pd.Timestamp('2022-01-01'), 'a'),
                             (pd.Timestamp('2022-01-02'), 'a'),
                             (pd.Timestamp('2022-01-03'), 'a'),
                             (pd.Timestamp('2022-01-01'), 'b'),
                             (pd.Timestamp('2022-01-02'), 'b'),
                             (pd.Timestamp('2022-01-03'), 'b')],
                            names=['datetime', 'id']))
)
