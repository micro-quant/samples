"""What the database Link Bricks share (examples.db.sql: the read-only check, :name parameters
and quoting), and the SQLite bricks, which run in both editions, on the samples database, a
picked file and a workspace file."""
import os
import sqlite3
import tempfile
import unittest

import pandas as pd

from examples.db import sql
from examples.db.sqlite.client import Connection
from examples.db.sqlite.list_tables import handle as list_tables
import examples.db.sqlite.query as query_brick
from examples.db.sqlite.query import handle as query
from examples.db.sqlite.read_table import handle as read_table
from examples.db.sqlite.read_view import handle as read_view


class TestReadOnly(unittest.TestCase):

    def test_lets_one_select_or_with_through(self):
        for statement in ('SELECT 1', '  select * from t;', 'WITH x AS (SELECT 1) SELECT * FROM x',
                          "SELECT 'DELETE FROM t; DROP TABLE t' AS text", 'SELECT "update" FROM t -- INSERT here',
                          'SELECT 1 /* ; DROP TABLE t */', 'SELECT $$ ; INSERT $$', "SELECT x::text FROM t",
                          'SELECT 1 AS insert1, 2 AS update2024, merge$3 FROM t'):
            with self.subTest(statement=statement):
                sql.check_read_only(statement)

    def test_refuses_what_could_change_the_database_unless_allowed(self):
        cases = {
            'DELETE FROM t': 'starts with DELETE',
            'DROP TABLE t': 'starts with DROP',
            'SELECT 1; DROP TABLE t': 'more than one statement',
            'WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d': 'holds DELETE',
            'SELECT * INTO copy FROM t': 'holds INTO',
            'SELECT * FROM t FOR UPDATE': 'holds UPDATE',
            'WITH x AS (SELECT 1 AS insert1) INSERT INTO t SELECT insert1 FROM x': 'holds INSERT, INTO',
        }
        for statement, message in cases.items():
            with self.subTest(statement=statement):
                with self.assertRaisesRegex(PermissionError, message):
                    sql.check_read_only(statement)
                sql.check_read_only(statement, allow_writes=True)
        for statement in ('  ;  ', '-- only a comment'):
            with self.assertRaisesRegex(ValueError, 'The query is empty'):
                sql.check_read_only(statement, allow_writes=True)
        with self.assertRaisesRegex(ValueError, "' that isn't closed"):
            sql.check_read_only("SELECT 'open")

    def test_reads_backslash_escapes_where_the_database_has_them(self):
        statement = r"SELECT 'it\'s; DELETE' AS x"
        sql.check_read_only(statement, backslash=True)
        with self.assertRaises((PermissionError, ValueError)):
            sql.check_read_only(statement)

    def test_counts_statements_outside_strings_and_comments(self):
        self.assertEqual(sql.statements("SELECT ';'; SELECT 2; -- ;"), 2)


class TestBind(unittest.TestCase):

    def test_writes_placeholders_in_each_databases_style(self):
        statement = "SELECT * FROM t WHERE a = :a AND b = :b AND c::text = ':a' AND d = :a"
        self.assertEqual(sql.bind(statement, {'a': 1, 'b': 2}, 'named'), (statement, {'a': 1, 'b': 2}))
        self.assertEqual(sql.bind(statement, {'a': 1, 'b': 2}, 'dollar')[0],
                         "SELECT * FROM t WHERE a = $a AND b = $b AND c::text = ':a' AND d = $a")
        self.assertEqual(sql.bind(statement, {'a': 1, 'b': 2}, 'at')[0],
                         "SELECT * FROM t WHERE a = @a AND b = @b AND c::text = ':a' AND d = @a")
        self.assertEqual(sql.bind(statement, {'a': 1, 'b': 2}, 'qmark'),
                         ("SELECT * FROM t WHERE a = ? AND b = ? AND c::text = ':a' AND d = ?", [1, 2, 1]))

    def test_leaves_the_query_as_it_is_without_params(self):
        self.assertEqual(sql.bind('SELECT src:customer.name FROM t', None, 'qmark'), ('SELECT src:customer.name FROM t', []))
        self.assertEqual(sql.bind('SELECT 1', {}, 'named'), ('SELECT 1', {}))

    def test_names_a_missing_or_unused_param(self):
        with self.assertRaisesRegex(KeyError, 'params has no value for :b'):
            sql.bind('SELECT :a, :b', {'a': 1}, 'named')
        with self.assertRaisesRegex(KeyError, 'no placeholder for c: write :c where its value goes'):
            sql.bind('SELECT :a', {'a': 1, 'c': 2}, 'named')


class TestNames(unittest.TestCase):

    def test_quotes_names_that_need_it_and_keeps_quoted_ones(self):
        self.assertEqual(sql.quote('orders'), 'orders')
        self.assertEqual(sql.quote('Order Lines'), '"Order Lines"')
        self.assertEqual(sql.quote('say "hi"'), '"say ""hi"""')
        self.assertEqual(sql.quote('"Already"'), '"Already"')
        self.assertEqual(sql.quote('my-table', '`'), '`my-table`')
        self.assertEqual(sql.qualified(['sales', 'orders']), 'sales.orders')
        self.assertEqual(sql.qualified(['my-project.sales', 'orders'], '`'), '`my-project`.sales.orders')
        self.assertEqual(sql.qualified(['', 'orders']), 'orders')
        with self.assertRaisesRegex(ValueError, "isn't doubled"):
            sql.quote('"a"b"')

    def test_quotes_capitals_where_the_database_folds_names(self):
        self.assertEqual(sql.quote('Orders'), 'Orders')
        self.assertEqual(sql.quote('Orders', keep_case=True), '"Orders"')
        self.assertEqual(sql.quote('orders', keep_case=True), 'orders')
        self.assertEqual(sql.quote('"Orders"', keep_case=True), '"Orders"')
        self.assertEqual(sql.select('Sales', 'Orders', ['id', 'netPnl'], limit=0, keep_case=True),
                         'SELECT id, "netPnl" FROM "Sales"."Orders"')
        self.assertEqual(sql.procedure('Reports.refresh', keep_case=True), '"Reports".refresh')

    def test_selects_columns_where_and_a_limit(self):
        self.assertEqual(sql.select('', 'orders', ['id', 'Total Price'], 'region = :r', 10),
                         'SELECT id, "Total Price" FROM orders WHERE region = :r\nLIMIT 10')
        # A line comment at the end of where ends with its line, before the limit
        self.assertEqual(sql.select('', 't', where='a = 1 -- only a', limit=5), 'SELECT * FROM t WHERE a = 1 -- only a\nLIMIT 5')
        self.assertEqual(sql.select('s', 't', limit=0), 'SELECT * FROM s.t')
        with self.assertRaisesRegex(PermissionError, 'no ; in it'):
            sql.select('', 't', where='1 = 1; DROP TABLE t')
        with self.assertRaisesRegex(PermissionError, 'holds DELETE'):
            sql.select('', 't', where='id IN (WITH d AS (DELETE FROM t RETURNING id) SELECT id FROM d)')
        with self.assertRaisesRegex(ValueError, 'limit should be'):
            sql.select('', 't', limit=-1)

    def test_checks_a_procedures_name(self):
        self.assertEqual(sql.procedure('reports.refresh'), 'reports.refresh')
        with self.assertRaisesRegex(ValueError, 'give the name alone'):
            sql.procedure('refresh(1); DROP TABLE t')


class TestSqlite(unittest.TestCase):

    def test_lists_the_samples_tables_and_view(self):
        df = list_tables()
        self.assertEqual(df.to_dict('records')[-1], {'schema': 'main', 'name': 'positions', 'type': 'table'})
        self.assertIn({'schema': 'main', 'name': 'co2_yearly', 'type': 'view'}, df.to_dict('records'))

    def test_reads_a_table_and_a_view_with_params(self):
        df = read_table('positions', columns=['fund', 'symbol'], where='fund = :fund', params={'fund': 'DEMO-FUND-EU'}, limit=5)
        self.assertEqual(len(read_table('positions', where='1 = 1 -- every row', limit=2)), 2)
        self.assertEqual(list(df.columns), ['fund', 'symbol'])
        self.assertEqual(set(df['fund']), {'DEMO-FUND-EU'})
        self.assertLessEqual(len(df), 5)
        view = read_view('co2_yearly', where='year >= :since', params={'since': '2000'})
        self.assertEqual(view['year'].iloc[0], '2000')
        self.assertEqual(view['months'].iloc[0], 12)

    def test_runs_the_fixture_query(self):
        df = query(**query_brick.input_fixtures)
        self.assertEqual(list(df.columns), ['year', 'usd_per_euro'])
        self.assertEqual(df['year'].iloc[0], '1999')

    def test_names_the_tables_when_one_is_missing(self):
        with self.assertRaisesRegex(LookupError, "no such table: orders. The database's tables and views are co2_mauna_loa_monthly"):
            query('SELECT * FROM orders')

    def test_refuses_writes_unless_allowed_and_keeps_none_in_the_samples(self):
        with self.assertRaisesRegex(PermissionError, 'starts with DELETE'):
            query('DELETE FROM positions')
        # Allowed, a write changes this run's copy only
        self.assertEqual(query('DELETE FROM positions', allow_writes=True)['rows_changed'].iloc[0] > 0, True)
        self.assertGreater(len(read_table('positions', limit=0)), 0)
        changed = query('CREATE TABLE t (x); INSERT INTO t VALUES (1), (2);', allow_writes=True)
        self.assertEqual(changed['rows_changed'].iloc[0], 2)

    def test_counts_the_rows_of_a_write_that_starts_with_with(self):
        insert = "WITH s AS (SELECT 'a' AS f UNION ALL SELECT 'b') INSERT INTO positions (fund) SELECT f FROM s"
        self.assertEqual(query(insert, allow_writes=True).to_dict('list'), {'rows_changed': [2]})
        update = "WITH s AS (SELECT 'DEMO-FUND-EU' AS f) UPDATE positions SET manager = 'z' WHERE fund IN (SELECT f FROM s)"
        self.assertEqual(query(update, allow_writes=True).to_dict('list'), {'rows_changed': [720]})
        self.assertEqual(query('CREATE TABLE u (x)', allow_writes=True).to_dict('list'), {'rows_changed': [0]})

    def test_reads_a_picked_database_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'sales.sqlite')
            db = sqlite3.connect(path)
            db.executescript("CREATE TABLE orders (id INTEGER, region TEXT, total REAL); "
                             "INSERT INTO orders VALUES (1, 'EU', 10.5), (2, 'US', 20.0);")
            db.commit()
            db.close()
            with open(path, 'rb') as f:
                data = f.read()
        self.assertEqual(list_tables(file=data)['name'].tolist(), ['orders'])
        df = query('SELECT region, total FROM orders WHERE total > :min ORDER BY id', params={'min': '15'}, file=data)
        self.assertEqual(df.to_dict('records'), [{'region': 'US', 'total': 20.0}])
        # A picked file is the database even when database names another
        self.assertEqual(len(read_table('orders', file=data, database='data/other.sqlite')), 2)
        with Connection(file=data) as db, self.assertRaisesRegex(sqlite3.OperationalError, 'readonly'):
            db.execute('DELETE FROM orders')
        with self.assertRaisesRegex(ValueError, "isn't a SQLite database"):
            query('SELECT 1 FROM x', file=b'not a database at all, but long enough to be read as one.' * 20)

    def test_reads_a_workspace_database(self):
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                os.makedirs('data')
                db = sqlite3.connect('data/sales.sqlite')
                db.executescript('CREATE TABLE "Order Lines" (n INTEGER); INSERT INTO "Order Lines" VALUES (1);')
                db.commit()
                db.close()
                self.assertEqual(read_table('Order Lines', database='data/sales.sqlite')['n'].tolist(), [1])
                with self.assertRaisesRegex(ValueError, "no '..' in it"):
                    query('SELECT 1', database='../sales.sqlite')
            finally:
                os.chdir(here)

    def test_returns_frames_the_encoder_can_send(self):
        df = query("SELECT 1 AS n, 'a' AS s, NULL AS gap, 1.5 AS x UNION ALL SELECT 2, NULL, 'b', NULL")
        self.assertEqual(df['s'].isna().tolist(), [False, True])  # NaN in pandas 3's text columns, None in pandas 2's
        self.assertEqual(df['gap'].isna().tolist(), [True, False])
        self.assertEqual([df['s'].iloc[0], df['gap'].iloc[1]], ['a', 'b'])
        self.assertTrue(pd.isna(df['x'].iloc[1]))


if __name__ == '__main__':
    unittest.main()
