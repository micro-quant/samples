import pandas as pd
import examples.db.snowflake.client as snowflake

def handle(account: str, schema: str = '', warehouse: str = '', database: str = '', role: str = '') -> pd.DataFrame:
    '''Lists the tables and views of a Snowflake database, or of one of its schemas.

    Editions: multi-user. The single-user app leaves the Snowflake bricks out: they need a secret,
    and Snowflake's SQL API doesn't answer a browser's cross-origin requests.

    The bricks sign in with a programmatic access token in the SNOWFLAKE_TOKEN secret, made in
    Snowsight under the user's settings. Give them a role that may only read, unless they
    should write.

    Args:
        account: the account's identifier, such as myorg-myaccount, or its URL.
        warehouse: the warehouse to run on; empty for the user's default.
        database: the database that unqualified names are in; empty for the user's default.
        role: the role to run as; empty for the user's default.
        schema: the schema, such as PUBLIC, or database.schema; empty for every schema of the
            database.

    Returns:
        One row per table or view, by schema and name, with the columns schema, name and type
        (table or view).
    '''
    return snowflake.list_tables(account, schema, warehouse, database, role)


brick_kind = 'link'
brick_secrets = ['SNOWFLAKE_TOKEN']
input_fixtures = dict(account='myorg-myaccount', database='SNOWFLAKE_SAMPLE_DATA', schema='TPCH_SF1')
