import pandas as pd
import examples.db.postgres.client as postgres

def handle(schema: str = '') -> pd.DataFrame:
    '''Lists the tables and views of a schema in a Postgres database.

    Editions: multi-user only. Postgres speaks over a socket, which a browser has none of, so the
    single-user app leaves the Postgres bricks out.

    The database is the one the POSTGRES_URL secret names, such as
    postgresql://user:password@host:5432/dbname, with ?sslmode=require for TLS. Give the bricks a
    user that may only read, unless they should write.

    Args:
        schema: the schema, such as public; empty for the user's default schema.

    Returns:
        One row per table or view, by name, with the columns schema, name and type (table or
        view).
    '''
    return postgres.list_tables(schema)


brick_kind = 'link'
brick_secrets = ['POSTGRES_URL']
input_fixtures = dict(schema='public')
