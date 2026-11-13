import pandas as pd
import examples.performance.returns_math as retmath

MONTH_MAP = {
    '01': 'Jan', '02': 'Feb', '03': 'Mar', '04': 'Apr', '05': 'May', '06': 'Jun',
    '07': 'Jul', '08': 'Aug', '09': 'Sep', '10': 'Oct', '11': 'Nov', '12': 'Dec'
}

def handle(returns_ts : pd.Series) -> pd.DataFrame:
    '''
    Converts a timeseries of returns to a table of monthly returns, with one row per year and id.

    Args:
        returns_ts: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).

    Returns:
        A DataFrame indexed by (Year, id) with a column per month (Jan to Dec) holding the month's
        compounded return (1 + r1) * (1 + r2) * ... - 1 as a fraction (0.02 = 2%).
        A month in which an id has no returns is NaN.
    '''
    returns = retmath.datetime_timestamps(returns_ts).rename('returns')
    if returns.empty:
        return pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=['Year', 'id']),
                            columns=list(MONTH_MAP.values()), dtype=float)

    # Step 2: Resample to monthly returns (by compounding daily returns)
    monthly_returns = returns.groupby(level='id').resample('ME', level='timestamp').apply(lambda x: (1 + x).prod(min_count=1) - 1)

    # Step 3: Extract year and month from timestamp
    monthly_returns = monthly_returns.reset_index()
    monthly_returns['Year'] = monthly_returns['timestamp'].dt.year
    monthly_returns['Month'] = monthly_returns['timestamp'].dt.strftime('%m')

    # Step 4: Set the new index as Year and Ticker
    monthly_returns.set_index(['Year', 'id', 'Month'], inplace=True)

    # Step 5: Unstack the months to create a DataFrame with months as columns
    monthly_returns_df = monthly_returns['returns'].unstack(level='Month')

    # Every month from Jan to Dec, NaN for those the returns don't cover
    return monthly_returns_df.reindex(columns=list(MONTH_MAP)).rename(MONTH_MAP, axis=1)

input_fixtures = dict(returns_ts=retmath.sample_returns())
