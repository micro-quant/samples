import pandas as pd

import examples.climate.anomalies as anomalies_


def handle(anomalies: pd.Series, baseline_start: int = 1951, baseline_end: int = 1980) -> pd.DataFrame:
    '''
    The mean temperature anomaly of each calendar month in each decade, against a baseline, for
    a heatmap: the decades as rows and the months as columns, so the warming shows down the
    rows and any change in the seasons across them.

    Args:
        anomalies: monthly anomalies indexed by (timestamp, id), such as
            apis.global_temp.monthly_ts gives; the first id's when there are several.
        baseline_start, baseline_end: the years whose mean is 0, both included; 1951 to 1980,
            GISTEMP's own, when left empty.

    Returns:
        A DataFrame indexed by decade (1880s, ...), with a column per month, Jan to Dec: the
        mean anomaly in °C, to two decimal places, empty where the decade has no such month yet.
    '''
    name = 'climate.stripes'
    s = anomalies_.rebased(anomalies_.monthly(anomalies, name), baseline_start, baseline_end, name)
    table = s.groupby([s.index.year // 10 * 10, s.index.month]).mean().unstack()
    table = table.reindex(columns=range(1, 13)).round(2)
    table.columns = anomalies_.MONTHS
    table.index = [f'{decade}s' for decade in table.index]
    table.index.name = 'decade'
    return table


input_fixtures = dict(anomalies=anomalies_.sample())
