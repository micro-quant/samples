import pandas as pd
import examples.db.duckdb.client as duck
from typing import Dict

def handle(sql: str, params: Dict[str, str] = None, allow_writes: bool = False, database: str = 'samples',
           file: bytes = None) -> pd.DataFrame:
    '''Runs a SQL query on a DuckDB database and returns its rows.

    Editions: multi-user only: Pyodide has no build of DuckDB, so the single-user app leaves the
    DuckDB bricks out, and its SQLite bricks read SQLite files.

    Args:
        sql: one SELECT or WITH query, in DuckDB's SQL, with :name placeholders for values,
            such as SELECT * FROM orders WHERE region = :region. DuckDB reads files by name too,
            such as SELECT * FROM 'data/sales.parquet'.
        params: the placeholders' values, by name, as text.
        allow_writes: whether the query may change the database, and hold several statements.
            Off, any other statement is refused, and the database is opened read-only.
            Writes change a picked file's copy; the samples database is a new one each run.
        database: the DuckDB database when no file is given: a path in the workspace's data folder,
            such as data/sales.duckdb, where the edition gives bricks the workspace's files, or
            samples, an in-memory database with the examples package's sample files as tables,
            positions, position_timeseries, ecb_euro_rates_monthly and co2_mauna_loa_monthly, and
            a view of them, co2_yearly.
        file: a DuckDB database the user picks in a File input. The brick reads a copy of it.

    Returns:
        The query's rows, with its column names and a row index from 0. A statement that returns
        no rows gives one row with rows_changed, the number of rows it changed.
    '''
    return duck.query(sql, params, allow_writes, database, file)


brick_kind = 'link'
input_fixtures = dict(sql='SELECT year(date) AS year, AVG(USD) AS usd_per_euro FROM ecb_euro_rates_monthly '
                          'GROUP BY ALL ORDER BY year')
