import pandas as pd
import examples.db.duckdb.client as duck
from typing import Dict, List

def handle(table: str, schema: str = '', columns: List[str] = None, where: str = '', params: Dict[str, str] = None,
           limit: int = 10000, database: str = 'samples', file: bytes = None) -> pd.DataFrame:
    '''Reads the rows of a table in a DuckDB database.

    Editions: multi-user only: Pyodide has no build of DuckDB, so the single-user app leaves the
    DuckDB bricks out, and its SQLite bricks read SQLite files.

    Args:
        table: the table's name. A name with spaces or capitals that DuckDB must keep is quoted
            for you; one that's already quoted is used as it is.
        schema: the schema's name, such as main; empty for the database's default.
        columns: the columns to return, in this order; empty for all.
        where: a condition the rows must meet, in DuckDB's SQL, such as amount > 100 or
            region = :region with region in params. It may only read.
        params: the values of the :name placeholders in where, by name, as text. Cast them
            where a column isn't text, such as CAST(:x AS INTEGER).
        limit: the most rows to return, 10000 when left empty; 0 for all of them.
        database: the DuckDB database when no file is given: a path in the workspace's data folder,
            such as data/sales.duckdb, where the edition gives bricks the workspace's files, or
            samples, an in-memory database with the examples package's sample files as tables,
            positions, position_timeseries, ecb_euro_rates_monthly and co2_mauna_loa_monthly, and
            a view of them, co2_yearly.
        file: a DuckDB database the user picks in a File input. The brick reads a copy of it.

    Returns:
        The rows, with the table's column names and a row index from 0.
    '''
    return duck.read(schema, table, columns, where, params, limit, database, file)


brick_kind = 'link'
input_fixtures = dict(table='positions', columns=['fund', 'manager', 'symbol', 'log_time', 'net_pnl'], where='fund = :fund',
                      params={'fund': 'DEMO-FUND-EU'}, limit=100)
