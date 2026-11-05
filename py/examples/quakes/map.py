from typing import TypedDict

import pandas as pd

import examples.quakes.catalog as catalog


class Map(TypedDict):
    longitude: pd.Series
    latitude: pd.Series


def handle(events: pd.DataFrame, selected: pd.Series = None, largest: int = 300) -> Map:
    '''
    A catalog's largest earthquakes on a map, in the weeks a viewer selected, by magnitude: for
    a Regression Chart with X longitude and Y latitude, each magnitude band in its own color.

    Args:
        events: one row per earthquake with its time, magnitude, latitude and longitude, such as
            apis.usgs.earthquakes gives.
        selected: a time chart's Selected Range, such as quakes.weekly's chart's, whose first and
            last weeks bound the earthquakes shown; None or empty for all of them.
        largest: how many to show, the largest first; 300 when left empty, as a dagboard's
            snapshot keeps every point.

    Returns:
        longitude: each earthquake's longitude in degrees east, indexed by (timestamp, id): the
            timestamps a day apart from 2000-01-01, which only pair it with latitude, and its
            magnitude band as the id, such as "M5 to 5.9", the largest first.
        latitude: each earthquake's latitude in degrees north, at the same timestamps, with the
            id "Latitude".
    '''
    df = catalog.within(catalog.table(events, 'quakes.map'), selected)
    missing = [c for c in ('latitude', 'longitude') if c not in df.columns]
    if missing:
        raise ValueError(f"quakes.map: events has no column {', '.join(missing)}.")
    df = df.sort_values('magnitude', ascending=False, kind='stable').head(max(int(largest), 1))
    bands = list(catalog.bands(df['magnitude']))
    return Map(longitude=catalog.pairs(df['longitude'], bands), latitude=catalog.pairs(df['latitude'], ['Latitude'] * len(df)))


input_fixtures = dict(events=catalog.sample(), largest=100)
