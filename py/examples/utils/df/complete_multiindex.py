import pandas as pd

def complete_multiindex(df):
    '''
    This function CANNOT be a handle function because it MUST be used internally in python and not used via a Compute call.

    The reason for this is because the dataframe optimization is done during the compute and hence the complete_multiindex must be called before the compute.

    This can be removed when we implement Sparse DataFrames/Series
    '''
    unique_idxs = []
    for idx in df.index.names:
        unique_idxs.append(df.index.get_level_values(idx).unique())
    idx_prod = pd.MultiIndex.from_product(unique_idxs, names=df.index.names)
    return df.reindex(idx_prod)