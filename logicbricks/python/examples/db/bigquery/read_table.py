import pandas as pd
import examples.db.bigquery.client as bigquery
from typing import Dict, List

def handle(table: str, schema: str = '', columns: List[str] = None, where: str = '', params: Dict[str, str] = None,
           limit: int = 10000, project: str = '', location: str = '') -> pd.DataFrame:
    '''Reads the rows of a table in BigQuery.

    Editions: multi-user. The single-user app leaves the BigQuery bricks out until it can hold
    their secret.

    The credentials are the BIGQUERY_CREDENTIALS secret: the JSON of a service account's key file,
    or of a user's application default credentials (gcloud auth application-default login). A
    role that may only read, such as BigQuery Data Viewer with BigQuery Job User, keeps the
    bricks from writing.

    Args:
        table: the table's name.
        schema: its dataset, such as sales, or project.dataset for another project's.
        columns: the columns to return, in this order; empty for all.
        where: a condition the rows must meet, in GoogleSQL, such as amount > 100 or
            region = :region with region in params. It may only read.
        params: the values of the :name placeholders in where, by name, sent as STRING
            parameters: cast them for other types, such as CAST(:year AS INT64).
        limit: the most rows to return, 10000 when left empty; 0 for all of them, up to a
            million.
        project: the Google Cloud project to run in and bill; empty for the credentials' own.
        location: where the data is, such as EU or us-central1; empty to let BigQuery find it.

    Returns:
        The rows, with the table's column names and a row index from 0. Timestamps are UTC, and
        records and arrays are JSON text.
    '''
    return bigquery.read(schema, table, columns, where, params, limit, project, location)


brick_kind = 'link'
brick_secrets = ['BIGQUERY_CREDENTIALS']
input_fixtures = dict(table='shakespeare', schema='bigquery-public-data.samples', columns=['word', 'word_count', 'corpus'],
                      where='corpus = :corpus', params={'corpus': 'hamlet'}, limit=100)
