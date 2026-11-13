import pandas as pd
import examples.apis.github.client as github

def handle(repo: str, count: int = 30, include_prereleases: bool = True) -> pd.DataFrame:
    '''Lists the releases of a public GitHub repository, the latest first.

    Editions: multi-user and single-user. In single-user the browser asks GitHub, which answers
    any site.

    Args:
        repo: the repository as owner/name, such as pandas-dev/pandas, or its GitHub address.
        count: the most releases to return, up to 500.
        include_prereleases: whether to list the pre-releases too.

    Returns:
        One row per release, indexed by its tag, with its name, when it was published, whether
        it's a pre-release, its author, the downloads of its files, and its address. Data from
        GitHub's REST API without a token, which allows 60 requests an hour; answers are kept
        for an hour.
    '''
    return github.releases(repo, count, include_prereleases)


brick_kind = 'link'
input_fixtures = dict(repo='pandas-dev/pandas', count=10)
