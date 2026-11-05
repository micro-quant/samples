import pandas as pd
import examples.utils.df.convert_to_ts as convert_to_ts

def handle(df: pd.DataFrame, val_col: str) -> pd.Series:
    '''
    Turns one column of the sample portfolio system's trades into a timeseries of signed
    values. The system is synthetic and made up, meant for demos.

    :param df: Trades with 'time' and 'direction' columns, such as pms.get_trades.
    :param val_col: The column to use, such as 'qty' or 'price'. Its values are negated for
        SELL trades, so that summing them gives the net amount bought.
    :return: A Series indexed by (timestamp, id), where id is `val_col`; trades at the same
        time are summed. `df` is not changed.
    '''
    if val_col not in df.columns:
        raise LookupError(f'trades_to_ts: val_col is {val_col!r}, which is not a column of df; '
                          f'its columns are {_names(df.columns)}.')
    missing = [col for col in ('time', 'direction') if col not in df.columns]
    if missing:
        raise LookupError(f'trades_to_ts: df has no {_names(missing)} column; it needs the columns '
                          f"'time' and 'direction', as pms.get_trades gives, and has {_names(df.columns)}.")
    signed = df.copy()
    signed.loc[signed["direction"] == "SELL", val_col] *= -1
    return convert_to_ts.handle(signed, 'time', [val_col])


def _names(names):
    return ', '.join(repr(str(name)) for name in names)

input_fixtures = dict(
    df=pd.DataFrame({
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
    val_col='qty',
)
