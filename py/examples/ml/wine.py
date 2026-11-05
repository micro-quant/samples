import pandas as pd
from sklearn.datasets import load_wine

CULTIVAR = 'cultivar'


def handle() -> pd.DataFrame:
    '''
    The Wine data: 178 wines grown in the same region of Italy from three cultivars, with 13
    measurements of each one's chemistry. It is scikit-learn's copy of the UCI Machine Learning
    Repository's Wine data set (Aeberhard and Forina, CC BY 4.0), so it needs no network access.

    Returns:
        One row per wine, in the data set's order, with a 0-based index and these columns:
        alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids,
        nonflavanoid_phenols, proanthocyanins, color_intensity, hue,
        od280/od315_of_diluted_wines and proline, as floats in the data set's units, and
        cultivar, the wine's grape: "Cultivar 1" (59 wines), "Cultivar 2" (71) or
        "Cultivar 3" (48).
    '''
    wine = load_wine(as_frame=True)
    data = wine.data.astype(float).reset_index(drop=True)
    data[CULTIVAR] = [f'Cultivar {target + 1}' for target in wine.target]
    return data


input_fixtures = dict()
