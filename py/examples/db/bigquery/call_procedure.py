import pandas as pd
import examples.db.bigquery.client as bigquery
from typing import Dict

def handle(procedure: str, params: Dict[str, str] = None, project: str = '', location: str = '') -> pd.DataFrame:
    '''Calls a stored procedure in BigQuery, and keeps what it does.

    Editions: multi-user. The single-user app leaves the BigQuery bricks out until it can hold
    their secret.

    The credentials are the BIGQUERY_CREDENTIALS secret: the JSON of a service account's key file,
    or of a user's application default credentials (gcloud auth application-default login). A
    role that may only read, such as BigQuery Data Viewer with BigQuery Job User, keeps the
    bricks from writing.

    Args:
        procedure: the procedure's name with its dataset, such as reports.refresh_month. Only
            that procedure is called.
        params: its arguments, in the order the procedure takes them, as STRING parameters; the
            names are for you. Cast them in a procedure whose arguments aren't STRING.
        project: the Google Cloud project to run in and bill; empty for the credentials' own.
        location: where the data is, such as EU or us-central1; empty to let BigQuery find it.

    Returns:
        The rows of the procedure's last SELECT, or one row with rows_changed when it has none.
        A procedure is named explicitly, so allow_writes doesn't apply.
    '''
    return bigquery.call_procedure(procedure, params, project, location)


brick_kind = 'link'
brick_secrets = ['BIGQUERY_CREDENTIALS']
# It changes the database, so dagger never answers it from dagmem's cache
brick_cache = 'never'
input_fixtures = dict(procedure='reports.refresh_month', params={'month': '2024-01-01'})
