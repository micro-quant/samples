import pandas as pd
import examples.db.duckdb.client as duck

def handle(schema: str = '', database: str = 'samples', file: bytes = None) -> pd.DataFrame:
    '''Lists the tables and views of a DuckDB database.

    Editions: multi-user only: Pyodide has no build of DuckDB, so the single-user app leaves the
    DuckDB bricks out, and its SQLite bricks read SQLite files.

    Args:
        schema: the schema's name, such as main; empty for every schema.
        database: the DuckDB database when no file is given: a path in the workspace's data folder,
            such as data/sales.duckdb, where the edition gives bricks the workspace's files, or
            samples, an in-memory database with the examples package's sample files as tables,
            positions, position_timeseries, ecb_euro_rates_monthly and co2_mauna_loa_monthly, and
            a view of them, co2_yearly.
        file: a DuckDB database the user picks in a File input. The brick reads a copy of it.

    Returns:
        One row per table or view, by name, with the columns schema, name and type (table or
        view).
    '''
    return duck.list_tables(schema, database, file)


brick_kind = 'link'
input_fixtures = {}
