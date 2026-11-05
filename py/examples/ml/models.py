'''Shared code for the machine-learning bricks: how they read a table of numbers, fit clusters and
measure them, and lay values out for the charts. This module has no handle, so the worker doesn't
list it as a brick.

The bricks run on scikit-learn, which the single-user app loads when a brick imports it.
'''
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans

KMEANS = 'k-means'
WARD = 'hierarchical (Ward)'
METHODS = [KMEANS, WARD]
CLUSTER = 'cluster'
# The days the charts' points sit on: a Regression Chart pairs X and Y by time, so each row of a
# table, or each k, gets a day of its own from this one
EPOCH = pd.Timestamp('2000-01-01', tz='UTC')


def numbers(data: pd.DataFrame, brick: str) -> pd.DataFrame:
    '''data as floats, with a fresh 0-based index, once each column is checked to hold numbers
    and no missing value.'''
    if not isinstance(data, pd.DataFrame) or data.shape[1] == 0 or len(data) == 0:
        raise ValueError(f'{brick}: data needs one row or more and a column of numbers or more.')
    text = [str(col) for col in data.columns if not pd.api.types.is_numeric_dtype(data[col])]
    if text:
        raise ValueError(f'{brick}: the columns {text} are not numbers; ml.features keeps the columns of numbers.')
    values = data.astype(float).reset_index(drop=True)
    missing = [str(col) for col in values.columns if not np.isfinite(values[col]).all()]
    if missing:
        raise ValueError(f'{brick}: the columns {missing} have missing or infinite values.')
    return values


def labels(clusters: pd.DataFrame, rows: int, brick: str) -> np.ndarray:
    '''The cluster numbers of ml.cluster's table, once checked to have one for each of the rows.'''
    if not isinstance(clusters, pd.DataFrame) or CLUSTER not in clusters.columns:
        raise ValueError(f'{brick}: clusters needs a column {CLUSTER}, as ml.cluster gives.')
    if len(clusters) != rows:
        raise ValueError(f'{brick}: clusters has {len(clusters)} rows and data {rows}; they must be the same rows.')
    return clusters[CLUSTER].to_numpy()


def check_k(k: int, rows: int, brick: str) -> int:
    '''k as an int, once checked to be 2 or more and less than the number of rows.'''
    if k is None or int(k) != k or k < 2:
        raise ValueError(f'{brick}: k is the number of clusters, a whole number from 2; it was {k}.')
    if k >= rows:
        raise ValueError(f'{brick}: k ({int(k)}) must be less than the number of rows ({rows}).')
    return int(k)


def fit(values: pd.DataFrame, k: int, method: str, brick: str) -> np.ndarray:
    '''Each row's cluster, from 1 to k, numbered in the order the clusters first appear, by k-means
    (the best of 10 starts, from a fixed seed, so the same data gives the same clusters) or by
    Ward's hierarchical clustering.'''
    if method == KMEANS:
        found = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(values.to_numpy())
    elif method == WARD:
        found = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(values.to_numpy())
    else:
        raise ValueError(f'{brick}: the method is one of {METHODS}, not {method!r}.')
    order = {label: number for number, label in enumerate(dict.fromkeys(found), start=1)}
    return np.array([order[label] for label in found])


def within(values: pd.DataFrame, found: np.ndarray) -> float:
    '''The within-cluster sum of squares: each row's squared distance to its cluster's mean, added
    up. It falls as k grows, and the elbow where it stops falling fast suggests a k.'''
    total = 0.0
    for number in np.unique(found):
        rows = values.to_numpy()[found == number]
        total += float(((rows - rows.mean(axis=0)) ** 2).sum())
    return total


def points(values, ids) -> pd.Series:
    '''values as a series for a chart's points: the i-th on day i after EPOCH, with its id.'''
    values = np.asarray(values, dtype=float)
    index = pd.MultiIndex.from_arrays(
        [EPOCH + pd.to_timedelta(np.arange(len(values)), unit='D'), list(ids)], names=['timestamp', 'id'])
    return pd.Series(values, index=index)
