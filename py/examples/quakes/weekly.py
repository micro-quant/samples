import numpy as np
import pandas as pd

import examples.quakes.catalog as catalog
from examples.apis.series import stacked


def handle(events: pd.DataFrame) -> pd.Series:
    '''
    The earthquakes of a catalog each week, by magnitude, for a stacked column chart whose
    Selected Range picks the weeks that quakes.gutenberg_richter, quakes.regions and quakes.map
    look at.

    Args:
        events: one row per earthquake with its time and magnitude, such as
            apis.usgs.earthquakes gives.

    Returns:
        A timeseries indexed by (timestamp, id): each week's Monday at 00:00 UTC, every week from
        the first earthquake's to the last's, and the magnitude band as the id, such as "M5 to
        5.9", "M-1 to -0.1" below 0 and "M7 or more" for the largest, in order of magnitude, each
        the number of earthquakes that week.
    '''
    df = catalog.table(events, 'quakes.weekly')
    floors = np.minimum(np.floor(catalog.binned(df['magnitude']) + 1e-9), 7).astype(int)
    weeks = catalog.week_start(df['time'])
    counts = pd.crosstab(weeks, floors).reindex(pd.date_range(weeks.min(), weeks.max(), freq='7D'), fill_value=0)
    counts.columns = [catalog.band_name(k) for k in counts.columns]
    return stacked(counts)


input_fixtures = dict(events=catalog.sample())
