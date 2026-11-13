import numpy as np
import pandas as pd

import examples.quakes.catalog as catalog


def handle(events: pd.DataFrame, selected: pd.Series = None, completeness: float = None, top: int = 15) -> pd.DataFrame:
    '''
    The regions with the most earthquakes in the weeks a viewer selected: how many, how often,
    the largest, and each region's own Gutenberg-Richter b-value where it has enough earthquakes
    for one. A region's b-value below the world's means its large earthquakes are less rare than
    elsewhere, as in a subduction zone, and above it, more, as in an aftershock sequence or a
    volcanic swarm.

    Args:
        events: one row per earthquake with its time, magnitude and region, such as
            apis.usgs.earthquakes gives.
        selected: a time chart's Selected Range, such as quakes.weekly's chart's, whose first and
            last weeks bound the earthquakes counted; None or empty for all of them.
        completeness: the magnitude from which the catalog lists every earthquake; when left
            empty, the maximum curvature method's estimate on all the weeks selected.
        top: how many regions to keep, most earthquakes first; 15 when left empty.

    Returns:
        A DataFrame with one row per region and a 0-based index, with the columns region,
        earthquakes, share (of the weeks' earthquakes, in %), per_week, largest, depth_km (the
        median depth) and b_value, NaN for a region with fewer than 50 earthquakes from the
        completeness magnitude.
    '''
    df = catalog.within(catalog.table(events, 'quakes.regions'), selected)
    columns = ['region', 'earthquakes', 'share', 'per_week', 'largest', 'depth_km', 'b_value']
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype=str if c == 'region' else float) for c in columns})
    m = catalog.binned(df['magnitude'])
    mc = catalog.completeness(m) if completeness is None or pd.isna(completeness) else round(float(completeness), 1)
    weeks = max((catalog.week_start([df['time'].max()])[0] - catalog.week_start([df['time'].min()])[0]).days / 7 + 1, 1)
    depth = pd.to_numeric(df['depth_km'], errors='coerce') if 'depth_km' in df.columns else pd.Series(np.nan, index=df.index)
    rows = []
    for region, group in df.groupby('region', sort=False):
        mags = catalog.binned(group['magnitude'])
        b = catalog.b_value(mags, mc)[0] if (mags >= mc - catalog.BIN / 2).sum() >= catalog.MIN_EVENTS else np.nan
        rows.append((str(region), float(len(group)), round(100 * len(group) / len(df), 1), round(len(group) / weeks, 2),
                     round(float(group['magnitude'].max()), 2), round(float(depth[group.index].median()), 1),
                     round(b, 3) if not np.isnan(b) else np.nan))
    table = pd.DataFrame(rows, columns=columns)
    table = table.sort_values(['earthquakes', 'largest'], ascending=False, kind='stable')
    return table.head(max(int(top), 1)).reset_index(drop=True)


input_fixtures = dict(events=catalog.sample(), top=5)
