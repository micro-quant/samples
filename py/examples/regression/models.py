'''Shared code for the regression bricks: how they read a table and a model's coefficients, and lay
values out for the charts. This module has no handle, so the worker doesn't list it as a brick.

It needs only numpy and pandas, so that a brick that doesn't fit a model doesn't load statsmodels or
scikit-learn, which the single-user app loads when a brick imports them.
'''
import numpy as np
import pandas as pd

OLS, RIDGE, LASSO = 'OLS', 'Ridge', 'Lasso'
MODELS = [OLS, RIDGE, LASSO]
TARGET = 'progression'
INTERCEPT = 'intercept'
TERM, COEFFICIENT = 'term', 'coefficient'
# The days the charts' points sit on: a Regression Chart pairs X and Y by time, so each row of a
# table gets a day of its own from this one
EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


def columns(data: pd.DataFrame, target: str, regressors, brick: str) -> tuple[pd.DataFrame, pd.Series]:
    '''The regressors' values, as floats, and the target's, once checked to be columns of numbers
    with no missing value. No regressors, or an empty list, means every column but the target.'''
    if not isinstance(data, pd.DataFrame) or len(data) == 0:
        raise ValueError(f'{brick}: data needs one row or more.')
    target = target or TARGET
    names = [str(c) for c in data.columns]
    chosen = [str(r) for r in regressors] if regressors is not None and len(regressors) > 0 \
        else [c for c in names if c != target]
    unknown = [c for c in chosen + [target] if c not in names]
    if unknown:
        raise ValueError(f'{brick}: data has no column {unknown[0]!r}; its columns are {names}.')
    if target in chosen:
        raise ValueError(f'{brick}: {target!r} is the target, so it can\'t be a regressor too.')
    table = data.copy()
    table.columns = names
    table = table[chosen + [target]]
    text = [c for c in table.columns if not pd.api.types.is_numeric_dtype(table[c])]
    if text:
        raise ValueError(f'{brick}: the columns {text} are not numbers.')
    table = table.astype(float).reset_index(drop=True)
    missing = [c for c in table.columns if not np.isfinite(table[c]).all()]
    if missing:
        raise ValueError(f'{brick}: the columns {missing} have missing or infinite values.')
    return table[chosen], table[target]


def check_model(model: str, brick: str) -> str:
    '''The model's name as MODELS spells it, in any case.'''
    for name in MODELS:
        if str(model).strip().lower() == name.lower():
            return name
    raise ValueError(f'{brick}: model is {model!r}; it must be one of {", ".join(MODELS)}.')


def coefficients_of(coefficients: pd.DataFrame, brick: str) -> tuple[float, pd.Series]:
    '''The intercept and each regressor's coefficient, by name, of a table such as regression.fit's.'''
    if not isinstance(coefficients, pd.DataFrame) or not {TERM, COEFFICIENT} <= set(coefficients.columns):
        raise ValueError(f'{brick}: coefficients needs the columns {TERM!r} and {COEFFICIENT!r}, as regression.fit gives.')
    values = pd.Series(coefficients[COEFFICIENT].astype(float).to_numpy(), index=coefficients[TERM].astype(str))
    if not (values.index != INTERCEPT).any():
        raise ValueError(f'{brick}: coefficients has no regressor; it needs a row for each term, as regression.fit gives.')
    return float(values.get(INTERCEPT, 0.0)), values.drop(INTERCEPT, errors='ignore')


def predict(coefficients: pd.DataFrame, data: pd.DataFrame, target: str, brick: str) -> tuple[np.ndarray, np.ndarray]:
    '''The target's actual values in data, and those a model's coefficients predict.'''
    intercept, slopes = coefficients_of(coefficients, brick)
    x, y = columns(data, target, list(slopes.index), brick)
    return y.to_numpy(), intercept + x.to_numpy() @ slopes.to_numpy()


def points(values, id: str) -> pd.Series:
    '''values as a timeseries with one id, on a day each from EPOCH, for a Regression Chart.'''
    values = np.asarray(values, dtype=float)
    days = pd.date_range(EPOCH, periods=len(values), freq='D')
    return pd.Series(values, index=pd.MultiIndex.from_arrays([days, [id] * len(values)], names=['timestamp', 'id']))


def r_squared(actual: np.ndarray, predicted: np.ndarray) -> float:
    '''The share of the actual values' variance around their mean that the predictions explain.'''
    total = float(((actual - actual.mean()) ** 2).sum())
    return 1 - float(((actual - predicted) ** 2).sum()) / total if total > 0 else float('nan')
