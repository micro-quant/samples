import pandas
from examples.feeds.mock.pseudorandom import stable_hash

def handle(rows:list[str], columns:list[str]) -> pandas.DataFrame:
    '''
    Returns a dataframe filled with pseudo random numbers
    computed from the hash of columns and rows labels

    rows, columns: the row and column labels; the output sorts both.
    Returns a DataFrame of numbers between 0 and about 922. Each number depends only on its row
    and column label, so the same inputs give the same output in every run and every process.
    '''
    index = pandas.MultiIndex.from_product((rows, columns))
    values = [abs(stable_hash(str(r) + "|" + str(c)))/10e15 for r, c in index]
    series = pandas.Series(values, index=index)
    df = series.unstack()
    return df


input_fixtures = {
    "rows": ["r1", "r2", "r3"],
    "columns": ["c1", "c2", "c3"]
}
