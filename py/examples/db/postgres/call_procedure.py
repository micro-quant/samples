import pandas as pd
import examples.db.postgres.client as postgres
from typing import Dict

def handle(procedure: str, params: Dict[str, str] = None) -> pd.DataFrame:
    '''Calls a stored procedure in a Postgres database, and commits what it does.

    Editions: multi-user only. Postgres speaks over a socket, which a browser has none of, so the
    single-user app leaves the Postgres bricks out.

    The database is the one the POSTGRES_URL secret names, such as
    postgresql://user:password@host:5432/dbname, with ?sslmode=require for TLS. Give the bricks a
    user that may only read, unless they should write.

    Args:
        procedure: the procedure's name, with its schema where it needs one, such as
            reports.refresh_month. Only that procedure is called.
        params: its arguments, as text, in the order the procedure takes them; the names are
            for you. Postgres casts each to its argument's type.

    Returns:
        The values of the procedure's INOUT and OUT arguments, as one row, or one row with
        rows_changed when it has none. Its changes are committed: a procedure is named
        explicitly, so allow_writes doesn't apply.
    '''
    return postgres.call_procedure(procedure, params)


brick_kind = 'link'
brick_secrets = ['POSTGRES_URL']
# It changes the database, so dagger never answers it from dagmem's cache
brick_cache = 'never'
input_fixtures = dict(procedure='reports.refresh_month', params={'month': '2024-01-01'})
