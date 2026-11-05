import math

def fill_na_with_defaults(df):
    '''
    This function CANNOT be a handle function because it MUST be used internally in python and not used via a Compute call.

    The reason for this is because the type validation is done during the compute and hence the fill_na_with_defaults must be called before the compute.

    Fills the missing values of each column of `df`, in place, with a default picked from
    the column's first value that isn't None: '' for strings (or when every value is None),
    False for booleans and NaN for numbers. Returns `df`.
    '''

    for col in df.columns:
        if len(df[col]) > 0:
            col_value = df[col].iloc[0]
            # find the first non-null value in the column and use it to fill the NaNs
            if col_value is None:
                for i in range(len(df[col])):
                    col_value = df[col].iloc[i]
                    if col_value is not None:
                        break

            # Assign the filled column back: an in-place fillna on df[col] is a chained
            # assignment, which does nothing under copy-on-write (the default in pandas 3)
            if col_value is None:
                df[col] = df[col].fillna('')
            elif isinstance(col_value, str):
                df[col] = df[col].fillna('')
            elif isinstance(col_value, float):
                df[col] = df[col].fillna(math.nan)
            elif isinstance(col_value, bool):
                df[col] = df[col].fillna(False)
            elif isinstance(col_value, int):
                df[col] = df[col].fillna(math.nan)
    return df
