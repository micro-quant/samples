'''Ridge and Lasso regressions for the regression bricks, on scikit-learn. This module has no handle,
so the worker doesn't list it as a brick.

Both shrink the coefficients towards 0, by a penalty that alpha weighs: Ridge by their squares, which
keeps every regressor, and Lasso by their sizes, which drops some. They fit on standardised
regressors, so that the penalty weighs each the same whatever its units.
'''
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV, Ridge, RidgeCV

from examples.regression.models import LASSO, RIDGE

# The alphas cross-validation tries, small grids so that it's quick in a browser
ALPHAS = {RIDGE: np.logspace(-2, 3, 21), LASSO: np.logspace(-2, 1.5, 15)}
# The folds of the cross-validation that finds alpha; each needs a row or more
FOLDS = 5


def standardise(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''x's z-scores, and each column's mean and standard deviation; a constant column's z-scores are 0.'''
    means = x.mean().to_numpy()
    # A constant column's computed spread is often a rounding error, such as 1e-16, rather than 0,
    # so a column counts as constant when its values are all equal, not when its spread is 0
    constant = (x.max() == x.min()).to_numpy()
    scales = np.where(constant, 1.0, x.std(ddof=0).to_numpy())
    z = (x.to_numpy() - means) / scales
    z[:, constant] = 0.0
    return z, means, scales


def fit(x: pd.DataFrame, y: pd.Series, model: str, alpha: float, brick: str,
        hint: str = '') -> tuple[np.ndarray, float]:
    '''The coefficients of a Ridge or Lasso fit on x's z-scores, and its alpha: the one given, or
    with an alpha of 0 the one that 5-fold cross-validation finds best on ALPHAS. Cross-validation
    needs a row for each fold, so with fewer rows it raises a ValueError naming the brick, ending
    with hint.'''
    z, _, _ = standardise(x)
    if not (alpha and alpha > 0) and len(z) < FOLDS:
        raise ValueError(f'{brick}: {model}\'s alpha is found by {FOLDS}-fold cross-validation, which needs '
                         f'{FOLDS} rows or more; there are {len(z)}.{hint}')
    if alpha and alpha > 0:
        regression = (Ridge if model == RIDGE else Lasso)(alpha=alpha)
    elif model == RIDGE:
        regression = RidgeCV(alphas=ALPHAS[RIDGE], cv=FOLDS)
    else:
        regression = LassoCV(alphas=ALPHAS[LASSO], cv=FOLDS)
    regression.fit(z, y.to_numpy())
    return regression.coef_, float(regression.alpha_ if hasattr(regression, 'alpha_') else alpha)


def in_units(x: pd.DataFrame, y: pd.Series, standardised: np.ndarray) -> tuple[float, np.ndarray]:
    '''The intercept and the coefficients in the regressors' own units, of coefficients fit on their
    z-scores.'''
    _, means, scales = standardise(x)
    slopes = standardised / scales
    return float(y.mean() - means @ slopes), slopes
