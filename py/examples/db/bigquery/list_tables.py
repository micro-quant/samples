import pandas as pd
import examples.db.bigquery.client as bigquery

def handle(schema: str = '', project: str = '') -> pd.DataFrame:
    '''Lists the tables and views of a BigQuery dataset, or the datasets of a project.

    Editions: multi-user. The single-user app leaves the BigQuery bricks out until it can hold
    their secret.

    The credentials are the BIGQUERY_CREDENTIALS secret: the JSON of a service account's key file,
    or of a user's application default credentials (gcloud auth application-default login). A
    role that may only read, such as BigQuery Data Viewer with BigQuery Job User, keeps the
    bricks from writing.

    Args:
        schema: the dataset, such as sales, or project.dataset; empty to list the project's
            datasets.
        project: the Google Cloud project; empty for the credentials' own.

    Returns:
        One row per table or view, by name, with the columns schema, name and type (table or
        view; a dataset's rows have the type dataset).
    '''
    return bigquery.list_tables(schema, project)


brick_kind = 'link'
brick_secrets = ['BIGQUERY_CREDENTIALS']
input_fixtures = dict(schema='bigquery-public-data.samples')
