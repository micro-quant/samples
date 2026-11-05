import io
import logging

import pandas as pd

from examples.apis.series import from_records, period_start
from examples.utils import web

log = logging.getLogger(__name__)

# The global mean surface temperature's monthly anomalies, from the global-temp dataset of
# Datahub's core datasets on GitHub, which any site may read: NASA's GISTEMP v4, from 1880,
# against its 1951-1980 mean, and NOAA's global component of Climate at a Glance (GCAG), from
# 1850, against the 20th century's mean. No account or key. NASA's and NOAA's data are in the
# public domain, and the dataset is under the ODC Public Domain Dedication and Licence.
MONTHLY_URL = 'https://raw.githubusercontent.com/datasets/global-temp/main/data/monthly.csv'
SOURCES = {'GISTEMP': "NASA's GISTEMP v4, against 1951-1980", 'GCAG': "NOAA's GCAG, against the 20th century"}

_web = web.Client('The global-temp dataset', ttl=3600)


def monthly_ts(sources=None) -> pd.Series:
    names = [s.strip().upper() for s in sources or ['GISTEMP'] if s and s.strip()] or ['GISTEMP']
    unknown = [s for s in names if s not in SOURCES]
    if unknown:
        raise ValueError(f"No source {', '.join(unknown)}: give GISTEMP or GCAG.")
    body = _web.get_bytes(MONTHLY_URL, 'monthly global temperature anomalies', headers={'Accept': 'text/csv'})
    try:
        df = pd.read_csv(io.BytesIO(body), dtype={'Source': str, 'Year': str})
        rows = df[['Source', 'Year', 'Mean']]
    except (ValueError, KeyError) as err:
        raise ValueError(f"The global-temp dataset's monthly.csv isn't the table of Source, Year and Mean it was: {err}") from err
    records = [(period_start(month), source, None if pd.isna(value) else float(value))
               for name in names for source, month, value in rows[rows['Source'] == name].itertuples(index=False)]
    return from_records(records, f"The global-temp dataset has no monthly anomalies of {', '.join(names)}.")
