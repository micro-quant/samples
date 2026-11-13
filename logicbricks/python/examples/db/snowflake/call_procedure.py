import pandas as pd
import examples.db.snowflake.client as snowflake
from typing import Dict

def handle(procedure: str, account: str, params: Dict[str, str] = None, warehouse: str = '', database: str = '',
           role: str = '') -> pd.DataFrame:
    '''Calls a stored procedure in Snowflake, and keeps what it does.

    Editions: multi-user. The single-user app leaves the Snowflake bricks out: they need a secret,
    and Snowflake's SQL API doesn't answer a browser's cross-origin requests.

    The bricks sign in with a programmatic access token in the SNOWFLAKE_TOKEN secret, made in
    Snowsight under the user's settings. Give them a role that may only read, unless they
    should write.

    Args:
        procedure: the procedure's name, with its schema where it needs one, such as
            REPORTS.REFRESH_MONTH. Only that procedure is called.
        account: the account's identifier, such as myorg-myaccount, or its URL.
        warehouse: the warehouse to run on; empty for the user's default.
        database: the database that unqualified names are in; empty for the user's default.
        role: the role to run as; empty for the user's default.
        params: its arguments, in the order the procedure takes them, bound as TEXT; the names
            are for you.

    Returns:
        What the procedure returns: one row with its value, or its table's rows. A procedure is
        named explicitly, so allow_writes doesn't apply.
    '''
    return snowflake.call_procedure(account, procedure, params, warehouse, database, role)


brick_kind = 'link'
brick_secrets = ['SNOWFLAKE_TOKEN']
# It changes the database, so dagger never answers it from dagmem's cache
brick_cache = 'never'
input_fixtures = dict(procedure='REPORTS.REFRESH_MONTH', account='myorg-myaccount', params={'month': '2024-01-01'})
