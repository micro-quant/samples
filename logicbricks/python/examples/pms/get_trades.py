import pandas as pd
import examples.pms.client as pms


def handle() -> pd.DataFrame:
    '''
    Returns every trade of the sample portfolio system. The system is synthetic and made up,
    meant for demos: two funds with managers, strategies and substrategies holding six
    stocks, and random trades from 2025-01-01 to 2025-08-31.

    :return: One row per trade, oldest first, with the columns time (New York time), fund,
        manager, strategy, substrategy, symbol, direction (BUY or SELL), price, qty (shares
        traded, always positive) and position_after_trade (shares held after the trade).
    '''
    return pms.instance().get_trades()
