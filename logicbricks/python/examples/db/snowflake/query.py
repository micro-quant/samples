import pandas as pd
import examples.db.snowflake.client as snowflake
from typing import Dict

def handle(sql: str, account: str, params: Dict[str, str] = None, allow_writes: bool = False, warehouse: str = '',
           database: str = '', role: str = '') -> pd.DataFrame:
    '''Runs a SQL query in Snowflake and returns its rows.

    Editions: multi-user. The single-user app leaves the Snowflake bricks out: they need a secret,
    and Snowflake's SQL API doesn't answer a browser's cross-origin requests.

    The bricks sign in with a programmatic access token in the SNOWFLAKE_TOKEN secret, made in
    Snowsight under the user's settings. Give them a role that may only read, unless they
    should write.

    Args:
        sql: one SELECT or WITH query, in Snowflake's SQL, with :name placeholders for values
            when params are given, such as SELECT * FROM ORDERS WHERE REGION = :region. Without
            params, a colon is left as it is, as in a VARIANT path such as src:customer.name.
        account: the account's identifier, such as myorg-myaccount, or its URL.
        warehouse: the warehouse to run on; empty for the user's default.
        database: the database that unqualified names are in; empty for the user's default.
        role: the role to run as; empty for the user's default.
        params: the placeholders' values, by name, bound as TEXT.
        allow_writes: whether the query may change data, and hold several statements. Off, any
            other statement is refused.

    Returns:
        The query's rows, with its column names and a row index from 0. Snowflake may run a
        statement for up to 110 seconds.
    '''
    return snowflake.run(account, sql, params, allow_writes, warehouse, database, role)


brick_kind = 'link'
brick_secrets = ['SNOWFLAKE_TOKEN']
input_fixtures = dict(sql='SELECT O_ORDERSTATUS, COUNT(*) AS ORDERS FROM ORDERS GROUP BY 1 ORDER BY 1', account='myorg-myaccount',
                      database='SNOWFLAKE_SAMPLE_DATA')
