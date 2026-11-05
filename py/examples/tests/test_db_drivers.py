"""The database Link Bricks over a driver, which the single-user app leaves out (pyproject.toml's
browser-exclude), so a browser skips this file: DuckDB on the samples and a picked file, and
Postgres's bricks through SQLAlchemy against SQLite, with the engine patched in."""
import os
import tempfile
import unittest
from unittest.mock import patch

# The bricks first, so that a browser's run skips this file at their import, before the imports
# of ssl and the drivers, which Pyodide doesn't have, fail
import examples.db.alchemy as alchemy
import examples.db.duckdb.query as duckdb_query
import examples.db.postgres.client as postgres
from examples.db import sql
from examples.db.duckdb.list_tables import handle as duckdb_list_tables
from examples.db.duckdb.query import handle as duckdb_sql
from examples.db.duckdb.read_table import handle as duckdb_read_table
from examples.db.duckdb.read_view import handle as duckdb_read_view
from examples.db.postgres.call_procedure import handle as pg_call_procedure
from examples.db.postgres.list_tables import handle as pg_list_tables
from examples.db.postgres.query import handle as pg_query
from examples.db.postgres.read_table import handle as pg_read_table
from examples.db.postgres.read_view import handle as pg_read_view

import ssl

import duckdb
from sqlalchemy import create_engine, event, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.pool import StaticPool

URL = 'postgresql://reader:s3cret-pass@db.example.com:5432/sales?sslmode=require'


class TestDuckdb(unittest.TestCase):

    def test_lists_and_reads_the_samples(self):
        names = duckdb_list_tables()['name'].tolist()
        self.assertEqual(sorted(names), ['co2_mauna_loa_monthly', 'co2_yearly', 'ecb_euro_rates_monthly', 'position_timeseries',
                                         'positions'])
        df = duckdb_read_table('positions', columns=['fund', 'symbol'], where='fund = :fund', params={'fund': 'DEMO-FUND-EU'}, limit=3)
        self.assertEqual(set(df['fund']), {'DEMO-FUND-EU'})
        self.assertEqual(len(df), 3)
        self.assertGreater(len(duckdb_read_view('co2_yearly')), 50)
        self.assertEqual(len(duckdb_read_table('positions', where='1 = 1 -- every row', limit=2)), 2)

    def test_runs_the_fixture_query(self):
        df = duckdb_sql(**duckdb_query.input_fixtures)
        self.assertEqual(list(df.columns), ['year', 'usd_per_euro'])
        self.assertEqual(int(df['year'].iloc[0]), 1999)

    def test_reads_a_picked_database_and_refuses_writes_unless_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'sales.duckdb')
            db = duckdb.connect(path)
            db.execute("CREATE TABLE orders AS SELECT * FROM (VALUES (1, 'EU', 10.5), (2, 'US', 20.0)) t(id, region, total)")
            db.close()
            with open(path, 'rb') as f:
                data = f.read()
        df = duckdb_sql('SELECT region FROM orders WHERE total > CAST(:min AS DOUBLE)', params={'min': '15'}, file=data)
        self.assertEqual(df['region'].tolist(), ['US'])
        with self.assertRaisesRegex(PermissionError, 'starts with DELETE'):
            duckdb_sql('DELETE FROM orders', file=data)
        self.assertEqual(duckdb_sql('DELETE FROM orders WHERE id = 1', allow_writes=True, file=data).to_dict('list'),
                         {'rows_changed': [1]})
        self.assertEqual(duckdb_sql('UPDATE orders SET total = 0', allow_writes=True, file=data).to_dict('list'),
                         {'rows_changed': [2]})
        with self.assertRaisesRegex(LookupError, 'orders'):
            duckdb_sql('SELECT * FROM nope', file=data)


    def test_counts_the_rows_that_several_statements_change(self):
        script = ("CREATE TABLE z AS SELECT 1 AS a; INSERT INTO z VALUES (2); -- a ; in a comment\n"
                  "INSERT INTO z SELECT a + length(';') FROM z; DELETE FROM z WHERE a = 99;")
        self.assertEqual(duckdb_sql(script, allow_writes=True).to_dict('list'), {'rows_changed': [3]})

    def test_writes_to_the_samples(self):
        self.assertEqual(duckdb_sql("INSERT INTO positions (fund) VALUES ('x')", allow_writes=True).to_dict('list'),
                         {'rows_changed': [1]})
        # A new samples database each run
        self.assertEqual(duckdb_sql("SELECT COUNT(*) AS n FROM positions WHERE fund = 'x'")['n'].tolist(), [0])
        self.assertEqual(duckdb_sql('SELECT COUNT(*) AS "Count" FROM positions').columns.tolist(), ['Count'])

    def test_counts_the_rows_of_a_write_that_starts_with_with(self):
        insert = "WITH s AS (SELECT 'a' AS f UNION ALL SELECT 'b') INSERT INTO positions (fund) SELECT f FROM s"
        self.assertEqual(duckdb_sql(insert, allow_writes=True).to_dict('list'), {'rows_changed': [2]})
        update = "WITH s AS (SELECT 'DEMO-FUND-EU' AS f) UPDATE positions SET manager = 'z' WHERE fund IN (SELECT f FROM s)"
        self.assertEqual(duckdb_sql(update, allow_writes=True).to_dict('list'), {'rows_changed': [720]})


def sqlite_engine():
    '''An in-memory SQLite database through SQLAlchemy, as the Postgres bricks would reach Postgres.'''
    eng = create_engine('sqlite://', poolclass=StaticPool, connect_args={'check_same_thread': False})
    with eng.begin() as conn:
        conn.exec_driver_sql('CREATE TABLE orders (id INTEGER, region TEXT, total REAL)')
        conn.exec_driver_sql("INSERT INTO orders VALUES (1, 'EU', 10.5), (2, 'US', 20.0), (3, 'EU', 7.25)")
        conn.exec_driver_sql("CREATE VIEW eu_orders AS SELECT * FROM orders WHERE region = 'EU'")
    return eng


class TestPostgres(unittest.TestCase):

    def setUp(self):
        self.engine = sqlite_engine()
        patcher = patch.object(postgres, 'engine', lambda: self.engine)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lists_reads_and_queries(self):
        self.assertEqual(pg_list_tables().to_dict('records'), [{'schema': 'main', 'name': 'eu_orders', 'type': 'view'},
                                                               {'schema': 'main', 'name': 'orders', 'type': 'table'}])
        df = pg_read_table('orders', columns=['id', 'total'], where='region = :region', params={'region': 'EU'})
        self.assertEqual(df.to_dict('list'), {'id': [1, 3], 'total': [10.5, 7.25]})
        self.assertEqual(pg_read_view('eu_orders', limit=1)['id'].tolist(), [1])
        df = pg_query('SELECT region, SUM(total) AS total FROM orders GROUP BY region ORDER BY region')
        self.assertEqual(df.to_dict('records'), [{'region': 'EU', 'total': 17.75}, {'region': 'US', 'total': 20.0}])

    def test_rolls_back_unless_writes_are_allowed(self):
        with self.assertRaisesRegex(PermissionError, 'starts with UPDATE'):
            pg_query("UPDATE orders SET total = 0")
        self.assertEqual(pg_query('UPDATE orders SET total = 0 WHERE id = :id', params={'id': '1'},
                                  allow_writes=True).to_dict('list'), {'rows_changed': [1]})
        self.assertEqual(pg_query('SELECT total FROM orders WHERE id = 1')['total'].tolist(), [0.0])
        # Read-only, a statement that slips past the check still isn't kept
        alchemy.run(self.engine, "INSERT INTO orders VALUES (4, 'US', 1.0)")
        self.assertEqual(len(pg_query('SELECT * FROM orders')), 3)

    def test_quotes_mixed_case_names_on_postgres(self):
        sent = []
        event.listen(self.engine, 'before_cursor_execute', lambda conn, cursor, statement, *a: sent.append(statement))
        with patch.object(alchemy, '_folds', lambda eng: True):
            with self.assertRaises(LookupError):
                pg_read_table('Orders', schema='Sales', columns=['netPnl', 'id'], limit=5)
            with self.assertRaises(RuntimeError):
                pg_call_procedure('Reports.Refresh')
        self.assertIn('SELECT "netPnl", id FROM "Sales"."Orders" LIMIT 5', sent)
        self.assertIn('CALL "Reports"."Refresh"()', sent)
        # SQLite, like the other databases on SQLAlchemy but Postgres, reads Orders as orders
        self.assertEqual(len(pg_read_table('Orders')), 3)

    def test_sends_colons_that_arent_placeholders_as_written(self):
        df = pg_query("""SELECT '{"a":1}' AS j, 'at :noon' AS s""")
        self.assertEqual(df.to_dict('records'), [{'j': '{"a":1}', 's': 'at :noon'}])
        df = pg_query("SELECT 'at :noon' AS s, :region AS r -- :note", params={'region': 'EU'})
        self.assertEqual(df.to_dict('records'), [{'s': 'at :noon', 'r': 'EU'}])

        def compiled(statement, params=None):
            statement, values = sql.bind(statement, params, 'named')
            return str(text(alchemy.escaped(statement, bool(values))).compile(dialect=postgresql.dialect()))
        self.assertEqual(compiled("SELECT :n::integer + 1, '{\"a\":1}'::jsonb", {'n': '41'}),
                         "SELECT %(n)s::integer + 1, '{\"a\":1}'::jsonb")
        self.assertEqual(compiled("SELECT (ARRAY[1,2,3])[1:2], 'at :noon'"), "SELECT (ARRAY[1,2,3])[1:2], 'at :noon'")

    def test_says_when_a_table_is_missing(self):
        with self.assertRaisesRegex(LookupError, 'no such table: nope. list_tables lists the tables and views'):
            pg_read_table('nope')

    def test_calls_a_procedure_with_its_params_in_order(self):
        sent = []
        event.listen(self.engine, 'before_cursor_execute', lambda conn, cursor, statement, params, *a: sent.append((statement, params)))
        with self.assertRaisesRegex(RuntimeError, 'Postgres: .*CALL'):  # SQLite has no CALL
            pg_call_procedure('reports.refresh_month', {'month': '2024-01-01', 'region': 'EU'})
        self.assertEqual(sent[-1][0], 'CALL reports.refresh_month(?, ?)')
        self.assertEqual(list(sent[-1][1]), ['2024-01-01', 'EU'])

    def test_lists_materialized_views_and_foreign_tables(self):
        class Found:  # what SQLAlchemy's inspector gives on Postgres
            default_schema_name = 'public'

            def get_table_names(self, schema):
                return ['orders']

            def get_foreign_table_names(self, schema):
                return ['remote_orders']

            def get_view_names(self, schema):
                return ['eu_orders']

            def get_materialized_view_names(self, schema):
                return ['monthly']

        with patch.object(alchemy, 'inspect', lambda eng: Found()):
            self.assertEqual(pg_list_tables().to_dict('records'), [
                {'schema': 'public', 'name': 'eu_orders', 'type': 'view'},
                {'schema': 'public', 'name': 'monthly', 'type': 'view'},
                {'schema': 'public', 'name': 'orders', 'type': 'table'},
                {'schema': 'public', 'name': 'remote_orders', 'type': 'table'}])


class TestPostgresEngine(unittest.TestCase):

    def test_needs_the_secret(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ConnectionError, 'needs the POSTGRES_URL secret'):
            pg_query('SELECT 1')

    def test_uses_pg8000_with_tls_and_a_timeout(self):
        with patch.dict(os.environ, {'POSTGRES_URL': URL}), patch.object(alchemy, 'engine') as engine:
            postgres.engine()
        url, args = engine.call_args.args
        self.assertEqual(url, 'postgresql+pg8000://reader:s3cret-pass@db.example.com:5432/sales')
        self.assertEqual(args['timeout'], postgres.TIMEOUT_SECONDS)
        self.assertEqual(args['ssl_context'].verify_mode, ssl.CERT_NONE)
        with patch.dict(os.environ, {'POSTGRES_URL': URL.replace('require', 'verify-full')}), patch.object(alchemy, 'engine') as engine:
            postgres.engine()
        self.assertTrue(engine.call_args.args[1]['ssl_context'].check_hostname)
        with patch.dict(os.environ, {'POSTGRES_URL': 'mysql://x@y/z'}), self.assertRaisesRegex(ValueError, 'postgresql:// URL'):
            postgres.engine()

    def test_maps_or_drops_libpq_options_and_names_the_others(self):
        neon = URL + '&channel_binding=require&connect_timeout=10&target_session_attrs=read-write&application_name=bricks'
        with patch.dict(os.environ, {'POSTGRES_URL': neon}), patch.object(alchemy, 'engine') as engine:
            postgres.engine()
        url, args = engine.call_args.args
        self.assertEqual(url, 'postgresql+pg8000://reader:s3cret-pass@db.example.com:5432/sales?application_name=bricks')
        self.assertEqual(args['timeout'], postgres.TIMEOUT_SECONDS)
        self.assertNotIn('startup_params', args)
        with patch.dict(os.environ, {'POSTGRES_URL': URL + '&options=-csearch_path%3Dsales'}), \
                patch.object(alchemy, 'engine') as engine:
            postgres.engine()
        self.assertEqual(engine.call_args.args[1]['startup_params'], {'options': '-csearch_path=sales'})
        with patch.dict(os.environ, {'POSTGRES_URL': URL + '&sslrootcert=/ca.pem'}), \
                self.assertRaisesRegex(ValueError, 'option sslrootcert, which the Postgres bricks'):
            postgres.engine()

    def test_keeps_the_password_out_of_errors(self):
        with patch.dict(os.environ, {'POSTGRES_URL': URL}):
            self.assertEqual(postgres.redact(f'could not connect to {URL} as reader with s3cret-pass'),
                             'could not connect to *** as reader with ***')

    def test_says_when_the_database_cant_be_reached(self):
        eng = create_engine('postgresql+pg8000://reader:s3cret-pass@127.0.0.1:9/sales', connect_args={'timeout': 2})
        with patch.dict(os.environ, {'POSTGRES_URL': 'postgresql://reader:s3cret-pass@127.0.0.1:9/sales'}), \
                patch.object(postgres, 'engine', lambda: eng):
            with self.assertRaises(ConnectionError) as caught:
                pg_query('SELECT 1')
        self.assertIn('Postgres could not be reached', str(caught.exception))
        self.assertNotIn('s3cret-pass', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
