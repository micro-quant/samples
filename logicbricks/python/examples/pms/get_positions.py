import pandas as pd
import examples.pms.client as pms
from datetime import datetime, timezone


def handle(as_of: datetime) -> pd.DataFrame:
    '''
    Returns the positions of the sample portfolio system as of a date and time. The system
    is synthetic and made up, meant for demos: two funds with managers, strategies and
    substrategies holding six stocks, and random trades from 2025-01-01 to 2025-08-31.

    :param as_of: The positions include every trade up to this time; before the first
        trade they are the starting positions.
    :return: A DataFrame indexed by (fund, manager, strategy, substrategy, symbol) with one
        column, quantity: the number of shares held.
    '''
    return pms.instance().get_positions(as_of)

input_fixtures = dict(as_of=datetime(2025, 3, 3, tzinfo=timezone.utc))
