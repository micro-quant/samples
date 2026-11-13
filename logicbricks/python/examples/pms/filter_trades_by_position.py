import pandas as pd

def handle(trades: pd.DataFrame, fund: str = None, mgr: str = None, strat: str = None, substrat: str = None, symbol: str = None) -> pd.DataFrame:
    '''
    Keeps the trades of one position of the sample portfolio system, a synthetic, made-up
    system meant for demos. Each filter that is set applies on its own.

    :param trades: Trades with 'fund', 'manager', 'strategy', 'substrategy' and 'symbol'
        columns, such as pms.get_trades.
    :param fund: Keep only this fund; leave it empty for every fund.
    :param mgr: Keep only this manager; leave it empty for every manager.
    :param strat: Keep only this strategy; leave it empty for every strategy.
    :param substrat: Keep only this substrategy; leave it empty for every substrategy.
    :param symbol: Keep only this symbol; leave it empty for every symbol.
    :return: The matching trades with the same columns and a fresh 0-based index.
        `trades` is not changed.
    '''
    # Start with a mask of all True
    mask = pd.Series(True, index=trades.index)

    if fund is not None and fund != '':
        mask &= trades['fund'] == fund
    if mgr is not None and mgr != '':
        mask &= trades['manager'] == mgr
    if strat is not None and strat != '':
        mask &= trades['strategy'] == strat
    if substrat is not None and substrat != '':
        mask &= trades['substrategy'] == substrat
    if symbol is not None and symbol != '':
        mask &= trades['symbol'] == symbol

    return trades[mask].reset_index(drop=True)

input_fixtures = dict(
    trades=pd.DataFrame({
        'time': pd.to_datetime(['2025-01-02 15:01:00', '2025-01-03 16:30:00', '2025-01-06 14:45:00'], utc=True),
        'fund': ['AlphaFund', 'AlphaFund', 'BetaFund'],
        'manager': ['Smith', 'Smith', 'Johnson'],
        'strategy': ['Equities', 'Equities', 'TechGrowth'],
        'substrategy': ['Momentum', 'Momentum', 'Value'],
        'symbol': ['AAPL', 'AAPL', 'MSFT'],
        'direction': ['BUY', 'SELL', 'BUY'],
        'price': [181.2, 183.5, 321.4],
        'qty': [100, 40, 25],
        'position_after_trade': [350, 310, 125],
    }),
    fund='AlphaFund',
    symbol='AAPL',
)
