import pandas as pd
import examples.performance.returns_math as retmath

def handle(returns: pd.Series, main:str, benchmark:str) -> pd.Series:
    '''
    Cumulative returns of main rescaled to the benchmark's volatility, next to the benchmark's own.

    Args:
        returns: periodic returns as fractions (0.01 = 1%), indexed by (timestamp, id).
        main: the id to rescale.
        benchmark: the id whose volatility main is matched to.

    Returns:
        A series indexed by (timestamp, id) with the rows of main and of benchmark, as cumulative
        returns in percent (12.5 = up 12.5% since the start). Main's returns are multiplied by
        std(benchmark) / std(main) before compounding, with both standard deviations taken over the
        timestamps where both ids have a return. Missing returns stay NaN.
    '''
    ticker_returns = returns[returns.index.get_level_values('id') == main]
    benchmark_returns = returns[returns.index.get_level_values('id') == benchmark]
    both = pd.concat(
        [retmath.select_id(returns, main), retmath.select_id(returns, benchmark)],
        axis=1, join='inner', keys=['main', 'benchmark'],
    ).dropna()
    ticker_returns = (ticker_returns/both['main'].std()) * both['benchmark'].std()
    return (1+pd.concat([ticker_returns, benchmark_returns])).groupby(level='id').cumprod()*100-100

input_fixtures = dict(returns=retmath.sample_returns(), main='BBB', benchmark='AAA')
