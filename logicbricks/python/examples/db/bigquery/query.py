import pandas as pd
import examples.db.bigquery.client as bigquery
from typing import Dict

def handle(sql: str, params: Dict[str, str] = None, allow_writes: bool = False, project: str = '',
           location: str = '') -> pd.DataFrame:
    '''Runs a GoogleSQL query in BigQuery and returns its rows.

    Editions: multi-user. The single-user app leaves the BigQuery bricks out until it can hold
    their secret.

    The credentials are the BIGQUERY_CREDENTIALS secret: the JSON of a service account's key file,
    or of a user's application default credentials (gcloud auth application-default login). A
    role that may only read, such as BigQuery Data Viewer with BigQuery Job User, keeps the
    bricks from writing.

    Args:
        sql: one SELECT or WITH query, in GoogleSQL, with :name placeholders for values, such as
            SELECT * FROM sales.orders WHERE region = :region.
        params: the placeholders' values, by name, sent as STRING parameters: cast them for
            other types, such as CAST(:year AS INT64).
        allow_writes: whether the query may change data, or be a script of several statements.
            Off, any other statement is refused.
        project: the Google Cloud project to run in and bill; empty for the credentials' own.
        location: where the data is, such as EU or us-central1; empty to let BigQuery find it.

    Returns:
        The query's rows, up to a million, with its column names and a row index from 0. A
        statement that returns no rows gives one row with rows_changed. The bricks wait up to
        two minutes for the job.
    '''
    return bigquery.run(sql, params, allow_writes, project, location)


brick_kind = 'link'
brick_secrets = ['BIGQUERY_CREDENTIALS']
input_fixtures = dict(sql='SELECT corpus, SUM(word_count) AS words FROM `bigquery-public-data.samples.shakespeare` '
                          'GROUP BY corpus ORDER BY words DESC LIMIT 10')
