import pandas as pd

import examples.climate.anomalies as anomalies_


def handle(anomalies: pd.Series, baseline_start: int = 1951, baseline_end: int = 1980) -> pd.Series:
    '''
    Each decade's mean temperature anomaly against a baseline, for a column chart whose click
    picks a decade, such as for climate.decade. The last decade is as far as the months go.

    Args:
        anomalies: monthly anomalies indexed by (timestamp, id), such as
            apis.global_temp.monthly_ts gives; the first id's when there are several.
        baseline_start, baseline_end: the years whose mean is 0, both included; 1951 to 1980,
            GISTEMP's own, when left empty.

    Returns:
        A timeseries indexed by (timestamp, id): each decade's first January 1 at 00:00 UTC,
        such as 2010-01-01 for the 2010s, and the id "Decade's mean", in °C.
    '''
    name = 'climate.decades'
    s = anomalies_.rebased(anomalies_.monthly(anomalies, name), baseline_start, baseline_end, name)
    means = s.groupby(s.index.year // 10 * 10).mean()
    stamps = [anomalies_.year_start(decade) for decade in means.index]
    return anomalies_.series(means.to_numpy(), stamps, ["Decade's mean"] * len(means))


input_fixtures = dict(anomalies=anomalies_.sample())
