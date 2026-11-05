import pandas as pd


def _by_field(ts: pd.Series) -> pd.DataFrame:
    '''
    Return a DataFrame indexed by (timestamp, id) with one column per field.

    A (timestamp, id, field) series is used as it is. In a (timestamp, "<id>.<field>") series
    each label is split at its last dot, so "VOD.L.close" becomes ("VOD.L", "close").
    '''
    if not isinstance(ts.index, pd.MultiIndex) or ts.index.nlevels not in (2, 3):
        raise ValueError(
            'ts must be an OHLC timeseries indexed by (timestamp, "<id>.<field>") or '
            '(timestamp, id, field)')
    if ts.index.nlevels == 3:
        index = ts.index
    else:
        tuples = []
        for timestamp, label in ts.index:
            parts = str(label).rsplit('.', 1)
            if len(parts) != 2:
                raise ValueError(
                    f'ts must have ids of the form "<id>.<field>", such as "AAPL.close", '
                    f'but it has {label!r}')
            tuples.append((timestamp, parts[0], parts[1]))
        index = pd.MultiIndex.from_tuples(tuples)
    index = index.set_names(['timestamp', 'id', 'field'])
    values = pd.Series(pd.to_numeric(ts).astype(float).to_numpy(), index=index)
    if values.index.has_duplicates:
        raise ValueError('ts has more than one value for the same timestamp, id and field')
    df = values.unstack('field')
    missing = [field for field in ('open', 'close') if field not in df.columns]
    if missing:
        raise ValueError(
            f'ts needs the open and close fields, but it has no {" or ".join(missing)} '
            f'(fields found: {", ".join(map(str, df.columns))})')
    return df


def handle(ts: pd.Series) -> pd.DataFrame:
    '''
    How unusual each ticker's latest daily change is, as a z-score against its own history.

    For each ticker, Daily Change on a bar is close minus open. The Z-Score is the latest
    Daily Change minus the mean of the ticker's Daily Changes, divided by their standard
    deviation (population, ddof=0), over all the bars in ts. Bars without both an open and a
    close are left out, so a gap in one ticker doesn't affect its z-score or the others'.

    Input:
        ts: an OHLC timeseries, such as feeds.yfinance.multi_hloc_ts returns, indexed by
            (timestamp, "<ticker>.<field>") or (timestamp, ticker, field). It needs the open
            and close fields. Tickers may contain dots, such as VOD.L.

    Returns:
        A DataFrame with one row per ticker, sorted by ticker and indexed by (Date, Ticker),
        where Date is the timestamp of the ticker's latest bar with an open and a close.
        Columns:
            Close: the latest close, in price units.
            Daily Change: the latest close minus open, in price units.
            Z-Score: the latest Daily Change, in standard deviations from the ticker's mean.
            Latest Prices: the last 5 closes, as text such as "[171.3700,172.2800,...]".
            Latest Change: the last 5 close-to-close changes, in percent, as text.
    '''
    if ts.empty:
        raise ValueError('ts has no bar with both an open and a close')
    df = _by_field(ts)
    dct = {'Ticker': [], 'Date': [], 'Close': [], 'Daily Change': [], 'Z-Score': [], 'Latest Prices': [], 'Latest Change': []}
    for id, group in df.groupby(level='id', sort=True):
        group = group.droplevel('id').sort_index()
        group = group[group['open'].notna() & group['close'].notna()]
        if group.empty:
            continue
        daily_change = group['close'] - group['open']
        day_to_day_chg = group['close'].pct_change() * 100
        z_score = (daily_change - daily_change.mean()) / daily_change.std(ddof=0)

        dct['Close'].append(group['close'].iloc[-1])
        dct['Ticker'].append(id)
        dct['Date'].append(group.index[-1])
        dct['Daily Change'].append(daily_change.iloc[-1])
        dct['Z-Score'].append(z_score.iloc[-1])
        dct['Latest Prices'].append("[" + ",".join(f"{x:.4f}" for x in group['close'].tail(5).tolist()) + "]")
        dct['Latest Change'].append("[" + ",".join(f"{x:.4f}" for x in day_to_day_chg.tail(5).tolist()) + "]")
    if not dct['Ticker']:
        raise ValueError('ts has no bar with both an open and a close')
    return pd.DataFrame(dct).set_index(['Date', 'Ticker'])


input_fixtures = dict(
    ts=pd.Series(
        [10.0, 10.4, 10.4, 10.1, 10.1, 10.6, 10.6, 10.5, 10.5, 10.9, 10.9, 11.2,
         200.0, 198.0, 198.0, 201.0, 201.0, 203.5, 203.5, 202.0, 202.0, 199.0, 199.0, 200.5],
        index=pd.MultiIndex.from_tuples(
            [(pd.Timestamp(day), f'{ticker}.{field}')
             for ticker in ('AAA', 'VOD.L')
             for day in pd.bdate_range('2024-01-02', periods=6)
             for field in ('open', 'close')],
            names=['timestamp', 'id']))
)
