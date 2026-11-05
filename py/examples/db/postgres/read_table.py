import pandas as pd
import examples.db.postgres.client as postgres
from typing import Dict, List

def handle(table: str, schema: str = '', columns: List[str] = None, where: str = '', params: Dict[str, str] = None,
           limit: int = 10000) -> pd.DataFrame:
    '''Reads the rows of a table in a Postgres database.

    Editions: multi-user only. Postgres speaks over a socket, which a browser has none of, so the
    single-user app leaves the Postgres bricks out.

    The database is the one the POSTGRES_URL secret names, such as
    postgresql://user:password@host:5432/dbname, with ?sslmode=require for TLS. Give the bricks a
    user that may only read, unless they should write.

    Args:
        table: the table's name. A name with spaces or capitals that Postgres must keep is quoted
            for you; one that's already quoted is used as it is.
        schema: the table's schema, such as public; empty for the user's search path.
        columns: the columns to return, in this order; empty for all.
        where: a condition the rows must meet, in Postgres' SQL, such as amount > 100 or
            region = :region with region in params. It may only read.
        params: the values of the :name placeholders in where, by name, as text. Cast them
            where Postgres can't tell the type, such as CAST(:since AS date).
        limit: the most rows to return, 10000 when left empty; 0 for all of them.

    Returns:
        The rows, with the table's column names and a row index from 0. The transaction is
        read-only.
    '''
    return postgres.read(schema, table, columns, where, params, limit)


brick_kind = 'link'
brick_secrets = ['POSTGRES_URL']
input_fixtures = dict(table='orders', columns=['id', 'region', 'amount'], where='region = :region', params={'region': 'EU'},
                      limit=100)
