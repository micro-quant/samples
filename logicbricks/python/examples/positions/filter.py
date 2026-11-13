
import pandas as pd

def handle(df: pd.DataFrame, fund: str, manager: str, strategy: str, substrategy: str) -> pd.DataFrame:
    '''
    Keeps the positions of one fund, manager, strategy and/or substrategy.

    :param df: Positions with 'fund', 'manager', 'strategy' and 'substrategy' as columns or
        index levels, such as utils.df.read_csv of positions.csv or pms.get_positions.
    :param fund: Keep only this fund; leave it empty to keep every fund.
    :param manager: Keep only this manager; leave it empty to keep every manager.
    :param strategy: Keep only this strategy; leave it empty to keep every strategy.
    :param substrategy: Keep only this substrategy; leave it empty to keep every substrategy.
        Each filter that is set applies on its own, whether or not the others are set.
    :return: The matching rows, without the columns or index levels that were filtered on
        (they would hold a single value). Other index levels stay in the index; an unnamed
        index is replaced by a fresh 0-based one. `df` is not changed.
    '''
    wanted = {
        name: value
        for name, value in (('fund', fund), ('manager', manager), ('strategy', strategy), ('substrategy', substrategy))
        if value is not None and value != ''
    }
    missing = [name for name in wanted if name not in df.columns and name not in df.index.names]
    if missing:
        raise KeyError(f"positions.filter: no column or index level named {missing}")

    # Filter on columns: move the filtered index levels into columns first
    levels = [name for name in wanted if name not in df.columns]
    out = df.reset_index(levels) if levels else df

    mask = pd.Series(True, index=out.index)
    for name, value in wanted.items():
        mask &= out[name] == value
    out = out[mask].drop(columns=list(wanted))

    if all(name is None for name in out.index.names):
        out = out.reset_index(drop=True)
    return out

input_fixtures = dict(
    df=pd.DataFrame({
        'fund': ['AlphaFund', 'AlphaFund', 'AlphaFund', 'BetaFund'],
        'manager': ['Smith', 'Smith', 'Johnson', 'Smith'],
        'strategy': ['Equities', 'TechGrowth', 'Equities', 'Equities'],
        'substrategy': ['Momentum', 'Value', 'Momentum', 'Value'],
        'symbol': ['AAPL', 'MSFT', 'AAPL', 'AAPL'],
        'quantity': [100, 50, 20, 70],
    }),
    fund='AlphaFund',
    manager='Smith',
    strategy='',
    substrategy='',
)
