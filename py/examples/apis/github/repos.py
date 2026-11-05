import pandas as pd
import examples.apis.github.client as github

def handle(owner: str, sort: str = 'updated', count: int = 30) -> pd.DataFrame:
    '''Lists the public repositories of a GitHub user or organization.

    Editions: multi-user and single-user. In single-user the browser asks GitHub, which answers
    any site.

    Args:
        owner: the user's or organization's name, such as pandas-dev, or its GitHub address.
        sort: updated, pushed or created for the latest first, or full_name for by name.
        count: the most repositories to return, up to 500.

    Returns:
        One row per repository, indexed by its name, with its description, main language,
        stars, forks, open issues, licence, whether it's archived or a fork, when it was created
        and last pushed to, and its address. Data from GitHub's REST API without a token, which
        allows 60 requests an hour; answers are kept for an hour.
    '''
    return github.repos(owner, sort, count)


brick_kind = 'link'
input_fixtures = dict(owner='pandas-dev', count=10)
