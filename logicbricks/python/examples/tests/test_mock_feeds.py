import datetime
import inspect
import os
import subprocess
import sys
import unittest

import pandas as pd

import examples.pms.client as pms
from examples.feeds.mock import pseudorandom_df, pseudorandom_hloc, pseudorandom_ts
from examples.feeds.mock.pseudorandom import prhloc, prts

LIBRARY_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Prints the mock feeds' and the PMS mock's numbers; timestamps are left out, so the output
# doesn't depend on whether utils.array.schedule returns naive or UTC timestamps.
SNIPPET = '''
import datetime, json
import examples.pms.client as pms
from examples.feeds.mock.pseudorandom_ts import handle as pseudorandom_ts
from examples.feeds.mock.pseudorandom_hloc import handle as pseudorandom_hloc
from examples.feeds.mock.pseudorandom_df import handle as pseudorandom_df
start, end = datetime.date(2024, 1, 1), datetime.date(2024, 1, 10)
ts = pseudorandom_ts(['AAPL', 'MSFT', 'VOD.L'], start, end)
hloc = pseudorandom_hloc('AAPL', start, end)
df = pseudorandom_df(['r1', 'r2'], ['c1', 'c2', 'c3'])
client = pms.instance()
trades = client.get_trades()
pnl = client.get_pnl(datetime.datetime(2025, 8, 31, tzinfo=datetime.timezone.utc))
print(json.dumps({
    'ts': [list(ts.index.get_level_values('id')), ts.tolist()],
    'hloc': [list(hloc.index.get_level_values('id')), hloc.tolist()],
    'df': df.values.tolist(),
    'trades': trades.drop(columns=['time']).values.tolist(),
    'trade_times': [t.isoformat() for t in trades['time']],
    'pnl': pnl.reset_index().values.tolist(),
}))
'''


def run_snippet(hash_seed):
    env = dict(os.environ, PYTHONHASHSEED=str(hash_seed), PYTHONPATH=LIBRARY_ROOT)
    result = subprocess.run([sys.executable, '-c', SNIPPET], cwd=LIBRARY_ROOT, env=env,
                            capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return result.stdout


class TestMockFeedsAreDeterministic(unittest.TestCase):

    @unittest.skipIf(sys.platform == "emscripten", "Pyodide can't start a process")
    def test_two_processes_give_the_same_numbers(self):
        # Before, the mock feeds used hash(str), which changes with PYTHONHASHSEED, and the PMS
        # mock drew its prices from the unseeded numpy generator
        first, second = run_snippet(1), run_snippet(2)
        self.assertEqual(first, second)

    def test_naive_and_utc_timestamps_give_the_same_numbers(self):
        naive = [pd.Timestamp(2024, 1, d) for d in range(1, 6)]
        utc = [t.tz_localize('UTC') for t in naive]
        self.assertEqual(prts(naive, 'AAPL'), prts(utc, 'AAPL'))
        self.assertEqual(prhloc(naive, 'AAPL'), prhloc(utc, 'AAPL'))

    def test_each_id_gets_its_own_walk(self):
        ts = pseudorandom_ts.handle(['AAPL', 'MSFT', 'VOD.L'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 10))
        walks = {id: tuple(ts.xs(id, level='id')) for id in ['AAPL', 'MSFT', 'VOD.L']}
        self.assertEqual(len(set(walks.values())), 3)
        for values in walks.values():
            self.assertEqual(len(values), 10)
            self.assertTrue(all(v > 0 for v in values))
        hloc = pseudorandom_hloc.handle('AAPL', datetime.date(2024, 1, 1), datetime.date(2024, 1, 10))
        for t in hloc.index.get_level_values('timestamp').unique():
            bar = hloc.xs(t, level='timestamp')
            self.assertGreaterEqual(bar['AAPL.high'], max(bar['AAPL.open'], bar['AAPL.close']))
            self.assertLessEqual(bar['AAPL.low'], min(bar['AAPL.open'], bar['AAPL.close']))

    def test_the_pms_mock_gives_the_same_trades_in_one_process(self):
        first, second = pms._PmsClient().get_trades(), pms._PmsClient().get_trades()
        pd.testing.assert_frame_equal(first, second)

    def test_fixtures_name_the_parameters(self):
        for module in (pseudorandom_ts, pseudorandom_hloc, pseudorandom_df):
            required = {name for name, p in inspect.signature(module.handle).parameters.items()
                        if p.default is inspect.Parameter.empty}
            self.assertLessEqual(required, set(module.input_fixtures), module.__name__)
            self.assertLessEqual(set(module.input_fixtures), set(inspect.signature(module.handle).parameters), module.__name__)


if __name__ == '__main__':
    unittest.main()
