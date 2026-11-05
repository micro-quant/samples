from typing import TypedDict

import pandas as pd

from examples.regression.models import TARGET, points, predict, r_squared


class Prediction(TypedDict):
    actual: pd.Series
    predicted: pd.Series
    perfect: pd.Series
    r_squared: float


def handle(coefficients: pd.DataFrame, test: pd.DataFrame, target: str = TARGET) -> Prediction:
    '''
    How well a model predicts rows it wasn't fit on: each test row's actual target against the
    model's prediction, for a Regression Chart, and the test R².

    Args:
        coefficients: the model, as regression.fit's coefficients: "intercept" and each
            regressor's "coefficient".
        test: rows with the regressors and the target, such as regression.split's test set.
        target: the column the model predicts; "progression" when left empty.

    Returns:
        actual: the test rows' target, one a day from 1 January 2000 with the id "actual", the
            Regression Chart's X.
        predicted: the model's predictions, with the id "predicted", its Y.
        perfect: the actual values again, with the id "perfect prediction", its Estimated Y: the
            line where the predictions would be right.
        r_squared: the share of the test target's variance the predictions explain, 1 at best;
            under 0 when they do worse than the test target's mean.
    '''
    actual, predicted = predict(coefficients, test, target, 'predict')
    return Prediction(actual=points(actual, 'actual'), predicted=points(predicted, 'predicted'),
                      perfect=points(actual, 'perfect prediction'), r_squared=r_squared(actual, predicted))


input_fixtures = dict(
    coefficients=pd.DataFrame({'term': ['intercept', 'BMI'], 'coefficient': [-120.0, 10.0]}),
    test=pd.DataFrame({'BMI': [22.0, 31.5, 27.1], 'progression': [80.0, 210.0, 150.0]}),
)
