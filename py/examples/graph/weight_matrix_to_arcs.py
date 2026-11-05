import pandas as pd

def handle(weights_df: pd.DataFrame, absolute_weights: bool = False, directed_arcs: bool = False, skip_self_arcs: bool = True,
           keep_zero: bool = False) -> pd.DataFrame:
    """
    Converts a square weight matrix, such as a correlation matrix, into a list of arcs.

    :param weights_df: A square matrix; the column names name the nodes, and row i holds the
        weights of the arcs from node i.
    :param absolute_weights: Use the absolute value of each weight.
    :param directed_arcs: Keep an arc for each ordered pair of nodes. When False (the default)
        arcs are undirected, so only the upper triangle of the matrix is used, with its diagonal
        when skip_self_arcs is False.
    :param skip_self_arcs: Skip the diagonal (arcs from a node to itself); True by default.
    :param keep_zero: Keep the arcs whose weight is 0. Set it when the weights are distances, such
        as graph.correlation_distance's, where 0 is the closest a pair can be: a pair whose
        correlation is 1 then keeps its arc. By default (False) a weight of 0 means no arc.
    :return: One row per arc with columns 'start', 'end', 'weight' and 'directed'. Arcs with no
        weight (NaN) are left out, and so are those with a weight of 0 unless `keep_zero` is set.
    """
    rows, columns = weights_df.shape
    if rows != columns:
        raise ValueError(f'weight_matrix_to_arcs: weights_df has {rows} rows and {columns} columns; '
                         'it must be square, with a row for each column.')
    cols = weights_df.columns
    corr_values = weights_df.values
    arcs = []
    for i in range(len(cols)):
        for j in range(len(cols)):
            if skip_self_arcs and i == j:
                continue
            if not directed_arcs and i > j:
                continue
            weight = corr_values[i, j]
            if absolute_weights:
                weight = abs(weight)
            if pd.isna(weight) or (weight == 0 and not keep_zero):
                continue
            arcs.append({"start": cols[i], "end": cols[j], "weight": weight, "directed":directed_arcs})
    return pd.DataFrame(arcs, columns=["start", "end", "weight", "directed"])

input_fixtures = {
    'weights_df': pd.DataFrame([[1, 0.8, 0.5], [0.8, 1, 0.6], [0.5, 0.6, 1]], columns=['A', 'B', 'C'], index=['A', 'B', 'C'])
}
