import pandas as pd
import examples.db.postgres.client as postgres
from typing import Dict

def handle(sql: str, params: Dict[str, str] = None, allow_writes: bool = False) -> pd.DataFrame:
    '''Runs a SQL query on a Postgres database and returns its rows.

    Editions: multi-user only. Postgres speaks over a socket, which a browser has none of, so the
    single-user app leaves the Postgres bricks out.

    The database is the one the POSTGRES_URL secret names, such as
    postgresql://user:password@host:5432/dbname, with ?sslmode=require for TLS. Give the bricks a
    user that may only read, unless they should write.

    Args:
        sql: one SELECT or WITH query, in Postgres' SQL, with :name placeholders for values,
            such as SELECT * FROM orders WHERE region = :region. A function that returns rows
            is a query too: SELECT * FROM monthly_report(:year).
        params: the placeholders' values, by name, as text.
        allow_writes: whether the query may change the database. Off, any other statement is
            refused, and the query runs in a read-only transaction, which is rolled back. On,
            the transaction is committed.

    Returns:
        The query's rows, with its column names and a row index from 0. A statement that returns
        no rows gives one row with rows_changed, the number of rows it changed.
    '''
    return postgres.run(sql, params, allow_writes)


brick_kind = 'link'
brick_secrets = ['POSTGRES_URL']
input_fixtures = dict(sql='SELECT current_database() AS database, version() AS version')
