import pandas as pd
import examples.db.sqlite.client as sqlite
from typing import Dict, List

def handle(table: str, schema: str = '', columns: List[str] = None, where: str = '', params: Dict[str, str] = None,
           limit: int = 10000, database: str = 'samples', file: bytes = None) -> pd.DataFrame:
    '''Reads the rows of a table in a SQLite database.

    Editions: multi-user and single-user, with Python's own sqlite3. In single-user the database
    stays in the browser.

    Args:
        table: the table's name. A name with spaces or capitals that SQLite must keep is quoted
            for you; one that's already quoted is used as it is.
        schema: main, temp or an attached database's name; empty for main.
        columns: the columns to return, in this order; empty for all.
        where: a condition the rows must meet, in SQLite's SQL, such as amount > 100 or
            region = :region with region in params. It may only read.
        params: the values of the :name placeholders in where, by name, as text. SQLite
            compares them with numbers as numbers.
        limit: the most rows to return, 10000 when left empty; 0 for all of them.
        database: the SQLite database when no file is given: a path in the workspace's data folder,
            such as data/sales.sqlite, where the edition gives bricks the workspace's files
            (single-user), or samples, an in-memory database of the examples package's sample
            files: the tables positions, position_timeseries, ecb_euro_rates_monthly and
            co2_mauna_loa_monthly, and the view co2_yearly.
        file: a SQLite database the user picks in a File input. The brick reads a copy of it.

    Returns:
        The rows, with the table's column names and a row index from 0.
    '''
    return sqlite.read(schema, table, columns, where, params, limit, database, file)


brick_kind = 'link'
input_fixtures = dict(table='positions', columns=['fund', 'manager', 'symbol', 'log_time', 'net_pnl'], where='fund = :fund',
                      params={'fund': 'DEMO-FUND-EU'}, limit=100)
