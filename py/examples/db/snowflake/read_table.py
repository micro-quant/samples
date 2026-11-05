import pandas as pd
import examples.db.snowflake.client as snowflake
from typing import Dict, List

def handle(table: str, account: str, schema: str = '', columns: List[str] = None, where: str = '',
           params: Dict[str, str] = None, limit: int = 10000, warehouse: str = '', database: str = '',
           role: str = '') -> pd.DataFrame:
    '''Reads the rows of a table in Snowflake.

    Editions: multi-user. The single-user app leaves the Snowflake bricks out: they need a secret,
    and Snowflake's SQL API doesn't answer a browser's cross-origin requests.

    The bricks sign in with a programmatic access token in the SNOWFLAKE_TOKEN secret, made in
    Snowsight under the user's settings. Give them a role that may only read, unless they
    should write.

    Args:
        table: the table's name. Unquoted, Snowflake reads it in capitals, as it does in SQL; a
            name with spaces is quoted for you, and one that's already quoted is used as it is.
        account: the account's identifier, such as myorg-myaccount, or its URL.
        warehouse: the warehouse to run on; empty for the user's default.
        database: the database that unqualified names are in; empty for the user's default.
        role: the role to run as; empty for the user's default.
        schema: the table's schema, such as PUBLIC, or database.schema; empty for the user's
            default.
        columns: the columns to return, in this order; empty for all.
        where: a condition the rows must meet, in Snowflake's SQL, such as AMOUNT > 100 or
            REGION = :region with region in params. It may only read.
        params: the values of the :name placeholders in where, by name, bound as TEXT, which
            Snowflake casts where it compares them with numbers or dates.
        limit: the most rows to return, 10000 when left empty; 0 for all of them.

    Returns:
        The rows, with the table's column names and a row index from 0. Timestamps are UTC.
    '''
    return snowflake.read(account, schema, table, columns, where, params, limit, warehouse, database, role)


brick_kind = 'link'
brick_secrets = ['SNOWFLAKE_TOKEN']
input_fixtures = dict(table='ORDERS', account='myorg-myaccount', database='SNOWFLAKE_SAMPLE_DATA', schema='TPCH_SF1',
                      columns=['O_ORDERKEY', 'O_ORDERDATE', 'O_TOTALPRICE'], where='O_ORDERSTATUS = :status',
                      params={'status': 'F'}, limit=100)
