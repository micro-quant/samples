from typing import TypedDict

import networkx as nx
import pandas as pd

# Each group's color, in the order the groups first appear: the Okabe-Ito colors, which people with
# a color vision deficiency can tell apart too
COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#D55E00', '#F0E442', '#000000']


class Centrality(TypedDict):
    nodes: pd.DataFrame
    arcs: pd.DataFrame
    table: pd.DataFrame


def handle(tree: pd.DataFrame, groups: pd.DataFrame = None, colour: bool = True) -> Centrality:
    '''
    How central each node of a tree is, such as a minimum spanning tree of stocks, and the tree
    ready for a Network Graph: each node as large as its betweenness and colored by its group,
    such as its sector, and each arc as wide as its correlation.

    A node's degree is how many arcs it has, and its betweenness the share of the paths between
    two other nodes that go through it, by networkx. In a tree of stocks, the most central ones
    are those the others move with: hubs, such as a sector's leader, or the market itself.

    Args:
        tree: the tree's arcs, with columns "start", "end" and "weight", such as
            graph.minimum_spanning_tree's, whose weights are Mantegna's distances
            (graph.correlation_distance's).
        groups: each node's "id" and its group, in the second column, such as
            feeds.mock.sector_prices' sectors; none when left empty.
        colour: color the nodes by their group, the default, or leave them the chart's color.

    Returns:
        nodes: for the Network Graph's Nodes: each node's "id", its "size", its betweenness, and
            its "color" when colored.
        arcs: for its Arcs: each arc's "start" and "end", and as its "weight" the correlation
            its distance d stands for, 1 - d² / 2, so that the closest pairs are the widest.
        table: a row per node, from the most central: its "id", its group under the groups'
            column's name, such as "sector" (when given), "degree" and "betweenness".
    '''
    if not {'start', 'end', 'weight'} <= set(tree.columns):
        raise ValueError(f"centrality: tree needs 'start', 'end' and 'weight' columns; it has {list(tree.columns)}.")
    graph = nx.Graph()
    for start, end, weight in zip(tree['start'].astype(str), tree['end'].astype(str), tree['weight'].astype(float)):
        graph.add_edge(start, end, weight=weight)
    if graph.number_of_nodes() > 0 and not nx.is_tree(graph):
        raise ValueError('centrality: tree must be a tree: connected, with no cycle.')
    betweenness = nx.betweenness_centrality(graph)
    ids = list(graph.nodes)
    group, name = {}, 'group'
    if groups is not None and len(groups) > 0:
        if 'id' not in groups.columns or groups.shape[1] < 2:
            raise ValueError("centrality: groups needs an 'id' column and a group's column after it.")
        name = [c for c in groups.columns if c != 'id'][0]
        group = dict(zip(groups['id'].astype(str), groups[name].astype(str)))
    table = pd.DataFrame({'id': ids, 'degree': [graph.degree(i) for i in ids],
                          'betweenness': [betweenness[i] for i in ids]})
    if group:
        table.insert(1, str(name), [group.get(i, '') for i in ids])
    table = table.sort_values(['betweenness', 'degree'], ascending=False, kind='stable').reset_index(drop=True)
    nodes = pd.DataFrame({'id': ids, 'size': [betweenness[i] for i in ids]})
    if colour and group:
        palette = {name: COLORS[n % len(COLORS)] for n, name in enumerate(dict.fromkeys(group.values()))}
        nodes['color'] = [palette.get(group.get(i, ''), '#999999') for i in ids]
    arcs = pd.DataFrame({'start': tree['start'].astype(str), 'end': tree['end'].astype(str),
                         'weight': 1 - tree['weight'].astype(float) ** 2 / 2}).reset_index(drop=True)
    return Centrality(nodes=nodes, arcs=arcs, table=table)


input_fixtures = dict(
    tree=pd.DataFrame({'start': ['BNK1', 'BNK1', 'BNK2'], 'end': ['BNK2', 'TEC1', 'GLD1'], 'weight': [0.6, 0.9, 1.3]}),
    groups=pd.DataFrame({'id': ['BNK1', 'BNK2', 'TEC1', 'GLD1'], 'sector': ['Banks', 'Banks', 'Technology', 'Gold miners']}),
)
