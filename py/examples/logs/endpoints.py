import pandas as pd

import examples.logs.access_log as access_log


def handle(log: str = 'sample', service: str = '', selected: pd.Series = None, top: int = 10) -> pd.DataFrame:
    '''
    A web server's slowest endpoints by their 95th percentile response time, over the window a
    viewer selected on a time chart of the log, or the whole log.

    Args:
        log: "sample" for the sample access log, or an http(s) URL of a log in its format (see
            logs.error_rate).
        service: one service, such as api, or "all" or empty for every service.
        selected: a time chart's Selected Range, such as logs.error_rate's chart's, whose first
            and last timestamps bound the window (the last one's whole window included: the
            requests up to the next timestamp of the chart's step); None or empty for the whole
            log.
        top: how many endpoints to keep; 10 when left empty.

    Returns:
        A DataFrame with one row per endpoint, slowest first, with a 0-based index and the
        columns service, method, endpoint (the path with ids and pages replaced, such as
        /api/v1/orders/{id}), requests,
        error_rate (the share with a 5xx status, in %), p50_ms, p95_ms and p99_ms (response
        time percentiles in milliseconds). No rows when the window has no request.
    '''
    rows = access_log.within(access_log.services(access_log.table(log), service), selected)
    groups = rows.groupby(['service', 'method', 'endpoint'])
    table = pd.DataFrame({
        'requests': groups.size().astype(float),
        'error_rate': groups['status'].apply(lambda s: (s >= 500).mean() * 100).round(2),
        'p50_ms': groups['latency_ms'].quantile(0.50).round(1),
        'p95_ms': groups['latency_ms'].quantile(0.95).round(1),
        'p99_ms': groups['latency_ms'].quantile(0.99).round(1),
    })
    if table.empty:
        return pd.DataFrame({**{col: pd.Series(dtype=str) for col in ['service', 'method', 'endpoint']},
                             **{col: pd.Series(dtype=float) for col in table.columns}})
    return table.sort_values('p95_ms', ascending=False, kind='stable').head(max(int(top), 1)).reset_index()


input_fixtures = dict(log='sample', service='api', top=5)
