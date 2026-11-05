from typing import TypedDict

import numpy as np
import pandas as pd

import examples.forecast.sales as sales_

BASELINES = ['Holt-Winters', 'Seasonal naive']


class Comparison(TypedDict):
    chart: pd.Series
    metrics: pd.DataFrame


def handle(history: pd.DataFrame, holdout: pd.DataFrame, forecast: pd.DataFrame, baseline: str = 'Holt-Winters',
           log: bool = False, column: str = 'sales') -> Comparison:
    '''
    Compares a model's forecast of a monthly series' holdout, such as R's ARIMA from
    rexamples.ts.arima_forecast, with a baseline forecast made here in Python: Holt-Winters'
    exponential smoothing, with an additive trend and seasonal cycle (statsmodels), or the seasonal
    naive one, each month as it was a year before. Each is scored on the holdout by its mean
    absolute error (MAE) and mean absolute percentage error (MAPE).

    Args:
        history: the months the models were fitted on, such as forecast.split gives.
        holdout: the months they forecast, with their actual values.
        forecast: the model's forecast, a row a month, with the columns month and forecast, and
            any others, such as lo_80 and hi_95; rexamples.ts.arima_forecast gives it.
        baseline: Holt-Winters or Seasonal naive; Holt-Winters when left empty.
        log: whether the series is a logarithm, as forecast.monthly_sales gives it with log, so
            that both forecasts are taken back to the series' units first; False when left empty.
        column: the column of values in history and holdout; sales when left empty.

    Returns:
        chart: a timeseries indexed by (timestamp, id): the last three years of history and the
            holdout as Actual, and each forecast, ARIMA (R) and the baseline (Python).
        metrics: a row for each forecast: its model, its language, and its MAE and MAPE (%).
    '''
    if baseline not in BASELINES:
        raise ValueError(f'compare: baseline is {baseline!r}; it should be one of {BASELINES}.')
    past = sales_.frame(history, column, 'compare')
    actual = sales_.frame(holdout, column, 'compare')
    model = sales_.frame(forecast, 'forecast', 'compare')
    for name, months in (('holdout', actual), ('forecast', model)):
        if months.empty:
            raise ValueError(f'compare: the {name} has no months; it needs a row for each month of the holdout.')
    if len(model) != len(actual) or not (model.index == actual.index).all():
        raise ValueError(f'compare: the forecast has {len(model)} months from {model.index[0]:%B %Y}, not the holdout\'s '
                         f'{len(actual)} from {actual.index[0]:%B %Y}; forecast as many months as the holdout has.')
    if len(past) < 24:
        raise ValueError(f'compare: the history has {len(past)} months; the baseline needs 24 or more.')
    values = _baseline(past, len(actual), baseline)
    back = np.exp if log else (lambda x: x)
    actual_units, past_units = back(actual.to_numpy()), back(past.to_numpy())
    forecasts = {'ARIMA (R)': back(model.to_numpy()), f'{baseline} (Python)': back(values)}
    names = {'ARIMA (R)': ('ARIMA', 'R'), f'{baseline} (Python)': (baseline, 'Python')}
    rows = []
    for name, predicted in forecasts.items():
        mae, mape = sales_.metrics(actual_units, predicted)
        rows.append({'model': names[name][0], 'language': names[name][1], 'MAE': mae, 'MAPE': mape})
    shown = past.index[-36:]
    stamps = list(shown) + list(actual.index)
    frame = pd.DataFrame({'Actual': np.r_[past_units[-36:], actual_units]}, index=pd.Index(stamps, name='timestamp'))
    for name, predicted in forecasts.items():
        frame[name] = np.r_[np.full(len(shown), np.nan), predicted]
    chart = frame.rename_axis(columns='id').stack().dropna().astype(float)
    return Comparison(chart=chart, metrics=pd.DataFrame(rows))


def _baseline(past: pd.Series, horizon: int, baseline: str) -> np.ndarray:
    '''The baseline's forecast of the `horizon` months after `past`.'''
    if baseline == 'Seasonal naive':
        last = past.to_numpy()[-12:]
        return np.array([last[at % 12] for at in range(horizon)])
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    fit = ExponentialSmoothing(past.to_numpy(), trend='add', seasonal='add', seasonal_periods=12).fit()
    return np.asarray(fit.forecast(horizon), dtype=float)


def _fixtures():
    table = sales_.clean(sales_.export())
    holdout = table.iloc[-12:].reset_index(drop=True)
    forecast = pd.DataFrame({'month': holdout['month'], 'forecast': holdout['sales'] * 1.02})
    return dict(history=table.iloc[:-12].reset_index(drop=True), holdout=holdout, forecast=forecast, baseline='Seasonal naive')


input_fixtures = _fixtures()
