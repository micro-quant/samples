import pandas as pd

import examples.utils.selected as selected_


def handle(selected: pd.Series = None, default: str = '') -> str:
    '''The id of the point a viewer clicked in a time chart, to drive other bricks with a
    selection link.

    Wire a Line, Bar or Stock Chart's Selected Point output (or Selection at Timestamp, whose first
    id is taken) to `selected`. Until the viewer clicks a point, the brick returns `default`, so the
    bricks after it show their default view.

    Args:
        selected: the clicked point, a timeseries indexed by (timestamp, id); None or empty when
            nothing is selected.
        default: what to return when nothing is selected; '' when left empty.

    Returns:
        The id, such as USD or AAPL.close.
    '''
    found = selected_.ids(selected)
    return found[0] if found else default


input_fixtures = dict(
    selected=pd.Series(
        [1.08],
        index=pd.MultiIndex.from_arrays([pd.to_datetime(['2025-01-31'], utc=True), ['USD']], names=['timestamp', 'id']),
    ),
)
