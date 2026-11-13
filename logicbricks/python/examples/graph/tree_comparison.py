from typing import TypedDict

import pandas as pd


class TreeComparison(TypedDict):
    kept: float
    arcs: pd.DataFrame


def handle(first: pd.DataFrame, second: pd.DataFrame) -> TreeComparison:
    '''
    How much a tree changed from one period to another, such as the minimum spanning tree of
    stocks' correlations in calm markets and in a stress: the share of its arcs that the second
    tree keeps. Arcs are undirected, so A to B is B to A.

    Args:
        first: the first tree's arcs, with columns "start" and "end", such as
            graph.minimum_spanning_tree's.
        second: the second tree's arcs, in the same shape.

    Returns:
        kept: the share of the first tree's arcs that the second one has too, from 0 to 1, or
            NaN when the first has none.
        arcs: every arc of either tree: its "start" and "end", and "in the first" and "in the
            second", "yes" or "no"; the arcs both have first, then those only the first has,
            then those only the second has.
    '''
    def pairs(tree, name):
        if not {'start', 'end'} <= set(tree.columns):
            raise ValueError(f"tree_comparison: {name} needs 'start' and 'end' columns; it has {list(tree.columns)}.")
        return list(dict.fromkeys(tuple(sorted((str(a), str(b)))) for a, b in zip(tree['start'], tree['end'])))
    before, after = pairs(first, 'first'), pairs(second, 'second')
    both = [p for p in before if p in set(after)]
    rows = [(*p, 'yes', 'yes') for p in both] + [(*p, 'yes', 'no') for p in before if p not in set(both)] \
        + [(*p, 'no', 'yes') for p in after if p not in set(before)]
    kept = len(both) / len(before) if before else float('nan')
    return TreeComparison(kept=float(kept),
                          arcs=pd.DataFrame(rows, columns=['start', 'end', 'in the first', 'in the second']))


input_fixtures = dict(
    first=pd.DataFrame({'start': ['BNK1', 'BNK1', 'BNK2'], 'end': ['BNK2', 'TEC1', 'GLD1'], 'weight': [0.6, 0.9, 1.3]}),
    second=pd.DataFrame({'start': ['BNK2', 'TEC1', 'TEC1'], 'end': ['BNK1', 'BNK1', 'GLD1'], 'weight': [0.5, 0.7, 1.2]}),
)
