import pandas as pd
import examples.pms.client as pms
from datetime import datetime, timezone


def handle(as_of: datetime) -> pd.DataFrame:
    '''
    Returns the PnL of each position of the sample portfolio system as of a date and time.
    The system is synthetic and made up, meant for demos: two funds with managers,
    strategies and substrategies holding six stocks, and random trades from 2025-01-01 to
    2025-08-31.

    :param as_of: The PnL includes every trade up to this time.
    :return: A DataFrame indexed by (fund, manager, strategy, substrategy, symbol) with the
        columns quantity (shares held), market_value (quantity at the symbol's last traded
        price), cost_basis (what the shares held cost, at their average cost), unrealized_pnl (market_value
        minus cost_basis) and realized_pnl (from sales since 2025-01-01). Amounts are in the
        prices' currency.
    '''
    return pms.instance().get_pnl(as_of)

input_fixtures = dict(as_of=datetime(2025, 3, 3, tzinfo=timezone.utc))
