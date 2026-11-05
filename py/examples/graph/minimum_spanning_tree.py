import pandas as pd
import networkx as nx

def handle(arcs: pd.DataFrame, maximum: bool = False) -> pd.DataFrame:
    """
    Returns the spanning tree of an undirected graph that has the lowest total weight
    (Kruskal's algorithm), or the highest when `maximum` is set.

    For the tree of the closest correlations, Mantegna's minimum spanning tree, turn the
    correlations into distances with graph.correlation_distance, then into arcs with
    graph.weight_matrix_to_arcs (with keep_zero), and keep the default. Setting `maximum` on the
    correlations themselves gives the same tree, since the distance falls as the correlation
    rises, but its weights are then correlations, which graph.centrality doesn't read.

    :param arcs: One arc per row. It uses the columns named 'start', 'end' and 'weight' when
        they exist, and otherwise the first three columns in that order, such as the output of
        graph.weight_matrix_to_arcs. Other columns are ignored, and arcs are undirected: when
        a pair has more than one arc, the tree uses the lightest, or the heaviest with maximum.
    :param maximum: Set it when weights measure closeness rather than distance, such as
        correlations: the tree then keeps the heaviest arcs, that is the strongest links.
        With the default (False) it keeps the lightest arcs, which suits distances or costs,
        such as graph.correlation_distance's.
    :return: The arcs of the tree, with columns 'start', 'end' and 'weight' (the input weights).
    """
    names = ['start', 'end', 'weight']
    if len(arcs) == 0:
        return pd.DataFrame(columns=names)
    if not set(names).issubset(arcs.columns):
        if arcs.shape[1] < 3:
            raise ValueError(
                f"minimum_spanning_tree: arcs needs 'start', 'end' and 'weight' columns, or at "
                f"least three columns; it has {list(arcs.columns)}")
        names = list(arcs.columns[:3])
    G = nx.Graph()
    for start, end, weight in zip(arcs[names[0]], arcs[names[1]], arcs[names[2]]):
        # A pair given twice, such as A to B and B to A of a matrix that isn't symmetric, keeps
        # the arc the tree would pick: the lightest, or the heaviest with maximum
        if G.has_edge(start, end):
            kept = G[start][end]['weight']
            if (weight <= kept) if maximum else (weight >= kept):
                continue
        G.add_edge(start, end, weight=weight)
    tree = nx.maximum_spanning_tree(G) if maximum else nx.minimum_spanning_tree(G)
    mst_edges = [(u, v, data['weight']) for u, v, data in tree.edges(data=True)]
    mst_df = pd.DataFrame(mst_edges, columns=['start', 'end', 'weight'])
    return mst_df

input_fixtures = {
    'arcs': pd.DataFrame({
        'start': ['A', 'A', 'A', 'B', 'B', 'C'],
        'end': ['B', 'C', 'D', 'C', 'D', 'D'],
        'weight': [0.8, 0.5, 0.2, 0.6, 0.1, 0.3],
    }),
    'maximum': True,
}
