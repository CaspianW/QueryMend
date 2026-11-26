"""Comprehensive unit tests for Phase 2A pure-Python v2 building blocks:
- submission/sql_canon.py
- submission/schema_validator.py
- submission/repairs_v2.py
"""
from __future__ import annotations

import sqlite3
import sys
import unittest

try:
    from submission import repairs_v2, schema_validator, sql_canon
except (ImportError, ModuleNotFoundError):
    import repairs_v2
    import schema_validator
    import sql_canon


def _make_sample_schema():
    """Multi-table schema with declared FKs, INT-vs-VARCHAR declared FK, and junction table."""
    return [
        {
            "name": "Products",
            "columns": [
                {"name": "product_id", "type": "INTEGER", "not_null": True, "pk": 1},
                {"name": "product_name", "type": "VARCHAR(100)", "not_null": False, "pk": 0},
                {"name": "price", "type": "REAL", "not_null": False, "pk": 0},
            ],
            "foreign_keys": [],
        },
        {
            "name": "Customer_Orders",
            "columns": [
                {"name": "order_id", "type": "INTEGER", "not_null": True, "pk": 1},
                {"name": "customer_id", "type": "INTEGER", "not_null": False, "pk": 0},
                {"name": "order_status", "type": "VARCHAR(20)", "not_null": False, "pk": 0},
            ],
            "foreign_keys": [
                {"table": "Customers", "from": "customer_id", "to": "customer_id"},
            ],
        },
        {
            "name": "Order_Items",
            "columns": [
                {"name": "order_item_id", "type": "INTEGER", "not_null": True, "pk": 1},
                {"name": "order_id", "type": "INTEGER", "not_null": False, "pk": 0},
                {"name": "product_id", "type": "INTEGER", "not_null": False, "pk": 0},
            ],
            "foreign_keys": [
                {"table": "Customer_Orders", "from": "order_id", "to": "order_id"},
                {"table": "Products", "from": "product_id", "to": "product_id"},
            ],
        },
        {
            "name": "Customers",
            "columns": [
                {"name": "customer_id", "type": "INTEGER", "not_null": True, "pk": 1},
                {"name": "customer_name", "type": "VARCHAR(100)", "not_null": False, "pk": 0},
                {"name": "address_id", "type": "INTEGER", "not_null": False, "pk": 0},
                {"name": "cmi_details", "type": "VARCHAR(80)", "not_null": False, "pk": 0},
            ],
            "foreign_keys": [
                # Intentionally INT -> VARCHAR declared FK (like real Spider DBs).
                {"table": "Addresses", "from": "address_id", "to": "address_id"},
            ],
        },
        {
            "name": "Addresses",
            "columns": [
                {"name": "address_id", "type": "VARCHAR(100)", "not_null": True, "pk": 1},
                {"name": "city", "type": "VARCHAR(50)", "not_null": False, "pk": 0},
            ],
            "foreign_keys": [],
        },
    ]


def _make_no_fk_schema():
    """Schema with empty foreign_keys (like Spider's student_1)."""
    return [
        {
            "name": "list",
            "columns": [
                {"name": "LastName", "type": "TEXT", "not_null": False, "pk": 0},
                {"name": "FirstName", "type": "TEXT", "not_null": False, "pk": 0},
                {"name": "Grade", "type": "INTEGER", "not_null": False, "pk": 0},
                {"name": "Classroom", "type": "INTEGER", "not_null": False, "pk": 0},
            ],
            "foreign_keys": [],
        },
        {
            "name": "teachers",
            "columns": [
                {"name": "LastName", "type": "TEXT", "not_null": False, "pk": 0},
                {"name": "FirstName", "type": "TEXT", "not_null": False, "pk": 0},
                {"name": "Classroom", "type": "INTEGER", "not_null": False, "pk": 0},
            ],
            "foreign_keys": [],
        },
    ]


class SqlCanonTests(unittest.TestCase):
    def test_validate_sql_accepts_select_with_and_setop(self):
        self.assertIsNotNone(sql_canon.parse_query("SELECT a FROM t"))
        self.assertIsNotNone(sql_canon.parse_query("WITH cte AS (SELECT a FROM t) SELECT a FROM cte"))
        self.assertIsNotNone(sql_canon.parse_query("SELECT a FROM t EXCEPT SELECT a FROM u"))
        self.assertIsNotNone(sql_canon.parse_query("SELECT a FROM t UNION SELECT b FROM u ORDER BY a LIMIT 3"))

    def test_validate_sql_blocks_dml_ddl_into_system_tables_and_size(self):
        bad_queries = [
            "",
            "   ",
            "SELECT 1; SELECT 2",
            "(SELECT a FROM t)",
            "DROP TABLE users",
            "DELETE FROM users",
            "INSERT INTO users VALUES (1)",
            "UPDATE users SET a = 1",
            "CREATE TABLE evil (x INT)",
            "PRAGMA table_info(users)",
            "SELECT a INTO backup FROM t",
            "SELECT * FROM sqlite_master",
            "SELECT name FROM SQLITE_TEMP_MASTER WHERE type = 'table'",
            "SELECT * FROM t WHERE x IN (SELECT name FROM sqlite_schema)",
            "SELECT * FROM temp.secret",
            "SELECT '" + ("a" * 16001) + "'",
        ]
        for q in bad_queries:
            with self.subTest(sql=q[:60]):
                self.assertIsNone(sql_canon.parse_query(q))
                with self.assertRaises(ValueError):
                    sql_canon.validate_sql(q)

    def test_validate_sql_catches_recursion_error(self):
        deep_sql = "SELECT " + ("(" * 1500) + "1" + (")" * 1500)
        self.assertIsNone(sql_canon.parse_query(deep_sql))
        with self.assertRaises(ValueError):
            sql_canon.validate_sql(deep_sql)

    def test_canonical_identity_alias_case_parens_and_join_equivalence(self):
        q1 = "SELECT c.x FROM ch c"
        q2 = "SELECT ch.x FROM ch"
        q3 = "SELECT x FROM ch"
        q4 = "SELECT C.X FROM CH AS C"
        q5 = "SELECT (alias1.x) FROM ch AS alias1"
        id1 = sql_canon.canonical_identity(q1)
        self.assertEqual(id1, sql_canon.canonical_identity(q2))
        self.assertEqual(id1, sql_canon.canonical_identity(q3))
        self.assertEqual(id1, sql_canon.canonical_identity(q4))
        self.assertEqual(id1, sql_canon.canonical_identity(q5))

        j1 = "SELECT T1.Name FROM Student AS T1 JOIN Course AS T2 ON T1.StuID = T2.StuID ORDER BY T1.Name ASC"
        j2 = "SELECT s.name FROM student s INNER JOIN course c ON c.stuid = s.stuid ORDER BY s.name"
        self.assertEqual(sql_canon.canonical_identity(j1), sql_canon.canonical_identity(j2))

        l1 = "SELECT a.x FROM t1 a LEFT OUTER JOIN t2 b ON a.id = b.id"
        l2 = "SELECT x1.x FROM t1 x1 LEFT JOIN t2 x2 ON x2.id = x1.id"
        self.assertEqual(sql_canon.canonical_identity(l1), sql_canon.canonical_identity(l2))

    def test_canonical_identity_preserves_string_case_and_precedence_parens(self):
        s1 = "SELECT x FROM t WHERE name = 'Morning'"
        s2 = "SELECT x FROM t WHERE name = 'morning'"
        self.assertNotEqual(sql_canon.canonical_identity(s1), sql_canon.canonical_identity(s2))

        p1 = "SELECT x FROM t WHERE ((a = 1) AND (b = 2))"
        p2 = "SELECT x FROM t WHERE a = 1 AND b = 2"
        self.assertEqual(sql_canon.canonical_identity(p1), sql_canon.canonical_identity(p2))

        # Precedence-critical parens MUST NOT be stripped.
        or_in_and = "SELECT x FROM t WHERE (a = 1 OR b = 2) AND c = 3"
        flat = "SELECT x FROM t WHERE a = 1 OR b = 2 AND c = 3"
        self.assertNotEqual(sql_canon.canonical_identity(or_in_and), sql_canon.canonical_identity(flat))

    def test_canonical_identity_correlated_subquery_and_cte(self):
        c1 = "SELECT a.id FROM emp a WHERE EXISTS (SELECT 1 FROM dept b WHERE b.mgr_id = a.id)"
        c2 = "SELECT T1.id FROM emp AS T1 WHERE EXISTS (SELECT 1 FROM dept AS T2 WHERE T1.id = T2.mgr_id)"
        self.assertEqual(sql_canon.canonical_identity(c1), sql_canon.canonical_identity(c2))

        w1 = "WITH active AS (SELECT id FROM emp WHERE flag = 1) SELECT a.id FROM active a"
        w2 = "WITH sub AS (SELECT e.id FROM emp e WHERE e.flag = 1) SELECT id FROM sub"
        self.assertEqual(sql_canon.canonical_identity(w1), sql_canon.canonical_identity(w2))

    def test_extract_ast_features(self):
        sql = (
            "WITH cte AS (SELECT id FROM base_t) "
            "SELECT DISTINCT a.name, AVG(b.score) AS avg_sc, COUNT(DISTINCT b.id) "
            "FROM alpha a LEFT JOIN beta b ON a.id = b.alpha_id "
            "JOIN cte c ON a.id = c.id "
            "GROUP BY a.name ORDER BY avg_sc DESC LIMIT 5"
        )
        feats = sql_canon.extract_ast_features(sql)
        self.assertTrue(feats["valid"])
        self.assertTrue(feats["has_order_by"])
        self.assertEqual(feats["order_directions"], ["DESC"])
        self.assertTrue(feats["has_limit"])
        self.assertEqual(feats["limit_value"], 5)
        self.assertTrue(feats["has_distinct"])
        self.assertEqual(feats["projection_count"], 3)
        self.assertTrue(feats["has_left_join"])
        self.assertFalse(feats["is_set_op"])
        self.assertCountEqual(feats["table_list"], ["base_t", "alpha", "beta"])
        self.assertNotIn("cte", feats["table_list"])
        self.assertEqual(feats["cte_names"], ["cte"])
        sigs = feats["projection_signatures"]
        self.assertIsNone(sigs[0]["agg"])
        self.assertEqual(sigs[0]["column"], "name")
        self.assertEqual(sigs[1]["agg"], "avg")
        self.assertEqual(sigs[1]["alias"], "avg_sc")
        self.assertEqual(sigs[2]["agg"], "count")
        self.assertTrue(sigs[2]["is_distinct_agg"])
        self.assertEqual(len(feats["join_edges"]), 2)
        self.assertEqual(feats["join_edges"][0]["join_kind"], "LEFT")

        setop_feats = sql_canon.extract_ast_features("SELECT a FROM t EXCEPT SELECT a FROM u")
        self.assertTrue(setop_feats["is_set_op"])
        self.assertEqual(setop_feats["set_op_kind"], "EXCEPT")
        self.assertEqual(setop_feats["projection_count"], 1)


class SchemaValidatorTests(unittest.TestCase):
    def test_catalog_parses_explicit_and_implicit_fks(self):
        cat = schema_validator.SchemaCatalog(_make_sample_schema())
        self.assertTrue(cat.has_declared_fks)
        self.assertTrue(cat.is_declared_fk("Order_Items", "product_id", "Products", "product_id"))
        path = cat.shortest_fk_path("Products", "Customer_Orders")
        self.assertIsNotNone(path)
        self.assertEqual(len(path), 2)

        no_fk_cat = schema_validator.SchemaCatalog(_make_no_fk_schema())
        self.assertFalse(no_fk_cat.has_declared_fks)
        self.assertTrue(no_fk_cat.is_implicit_fk("list", "Classroom", "teachers", "Classroom"))
        # Generic person names must NOT become implicit join keys.
        self.assertFalse(no_fk_cat.is_implicit_fk("list", "FirstName", "teachers", "FirstName"))

    def test_detects_tautology_type_mismatch_non_fk_unresolved_and_ambiguous(self):
        schema = _make_sample_schema()

        # (a) Tautology join: rt.col = rt.col
        taut = schema_validator.validate_sql_against_schema(
            "SELECT c.customer_name FROM Customers c JOIN Customer_Orders o ON c.customer_id = c.customer_id",
            schema,
        )
        self.assertFalse(taut["valid"])
        self.assertGreaterEqual(taut["counts"]["tautology_join"], 1)

        # (a2) Self-join on sole PK
        self_pk = schema_validator.validate_sql_against_schema(
            "SELECT c1.customer_name FROM Customers c1 JOIN Customers c2 ON c1.customer_id = c2.customer_id",
            schema,
        )
        self.assertFalse(self_pk["valid"])
        self.assertGreaterEqual(self_pk["counts"]["tautology_join"], 1)

        # (b) Type-incompatible non-FK join: INT order_id = VARCHAR cmi_details
        type_bad = schema_validator.validate_sql_against_schema(
            "SELECT c.customer_name FROM Customers c JOIN Customer_Orders o ON o.order_id = c.cmi_details",
            schema,
        )
        self.assertFalse(type_bad["valid"])
        self.assertGreaterEqual(type_bad["counts"]["type_incompatible_join"], 1)

        # (b-safety) Declared FK with INT vs VARCHAR MUST remain valid!
        declared_mixed = schema_validator.validate_sql_against_schema(
            "SELECT c.customer_name, a.city FROM Customers c JOIN Addresses a ON c.address_id = a.address_id",
            schema,
        )
        self.assertTrue(declared_mixed["valid"])
        self.assertEqual(declared_mixed["counts"]["type_incompatible_join"], 0)

        # (c) Suspicious non-FK cross-table join skipping junction table Order_Items
        non_fk = schema_validator.validate_sql_against_schema(
            "SELECT p.product_name FROM Products p JOIN Customer_Orders o ON p.product_id = o.order_id",
            schema,
        )
        self.assertGreaterEqual(non_fk["counts"]["suspicious_non_fk_join"], 1)
        self.assertTrue(non_fk["has_join_defect"])

        # (d) Unresolved table & column
        bad_tbl = schema_validator.validate_sql_against_schema("SELECT x FROM GhostTable", schema)
        self.assertFalse(bad_tbl["valid"])
        self.assertEqual(bad_tbl["counts"]["unresolved_table"], 1)

        bad_col = schema_validator.validate_sql_against_schema("SELECT p.nonexistent FROM Products p", schema)
        self.assertFalse(bad_col["valid"])
        self.assertEqual(bad_col["counts"]["unresolved_column"], 1)

        # (e) Ambiguous unqualified column across joined tables
        amb = schema_validator.validate_sql_against_schema(
            "SELECT order_id FROM Customer_Orders JOIN Order_Items ON Customer_Orders.order_id = Order_Items.order_id",
            schema,
        )
        self.assertFalse(amb["valid"])
        self.assertEqual(amb["counts"]["ambiguous_column"], 1)

        # Valid DQS double-quoted string literal should NOT trigger unresolved_column
        dqs_ok = schema_validator.validate_sql_against_schema(
            'SELECT city FROM Addresses WHERE city = "Boston"', schema
        )
        self.assertTrue(dqs_ok["valid"])
        self.assertEqual(dqs_ok["counts"]["unresolved_column"], 0)

    def test_ambiguous_column_disambiguation_no_tautology(self):
        music_schema = [
            {
                "name": "artist",
                "columns": [
                    {"name": "artist_name", "type": "VARCHAR(50)", "not_null": True, "pk": 1},
                    {"name": "country", "type": "VARCHAR(50)", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "song",
                "columns": [
                    {"name": "song_name", "type": "VARCHAR(50)", "not_null": True, "pk": 1},
                    {"name": "artist_name", "type": "VARCHAR(50)", "not_null": False, "pk": 0},
                    {"name": "languages", "type": "VARCHAR(50)", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [
                    {"table": "artist", "from": "artist_name", "to": "artist_name"},
                ],
            },
        ]
        sql = (
            "SELECT artist_name, COUNT(*) FROM song s JOIN artist a ON s.artist_name = a.artist_name "
            "WHERE s.languages = 'Bangla' GROUP BY artist_name"
        )
        repairs = schema_validator.disambiguate_ambiguous_column(
            sql, "artist_name", music_schema, question="Which artist has songs in Bangla?"
        )
        self.assertTrue(repairs)
        # First repair must prefer PK/entity owner `a` (artist) and pass schema validation cleanly.
        self.assertIn("a.artist_name", repairs[0])
        chk = schema_validator.validate_sql_against_schema(repairs[0], music_schema)
        self.assertTrue(chk["valid"])

        # Ambiguous column inside JOIN ON must NEVER become a tautology (`a.artist_name = a.artist_name`)!
        sql_on = "SELECT a.artist_name FROM song s JOIN artist a ON s.artist_name = artist_name"
        repairs_on = schema_validator.disambiguate_ambiguous_column(sql_on, "artist_name", music_schema)
        self.assertTrue(repairs_on)
        for cand in repairs_on:
            chk_on = schema_validator.validate_sql_against_schema(cand, music_schema)
            self.assertEqual(chk_on["counts"]["tautology_join"], 0)
            self.assertTrue(chk_on["valid"])

    def test_missing_column_forbids_tautology_and_supports_fk_join(self):
        # Tautology trap (like restaurant_1: ResTypeID vs ResID in wrong join)
        rest_schema = [
            {
                "name": "Restaurant",
                "columns": [
                    {"name": "ResID", "type": "INTEGER", "not_null": True, "pk": 1},
                    {"name": "ResName", "type": "VARCHAR(50)", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "Restaurant_Type",
                "columns": [
                    {"name": "ResTypeID", "type": "INTEGER", "not_null": True, "pk": 1},
                    {"name": "ResTypeName", "type": "VARCHAR(50)", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [],
            },
        ]
        bad_sql = "SELECT r.ResName FROM Restaurant r JOIN Restaurant_Type rt ON r.ResTypeID = rt.ResTypeID"
        repairs = schema_validator.repair_missing_column(bad_sql, "r.ResTypeID", rest_schema)
        for cand in repairs:
            chk = schema_validator.validate_sql_against_schema(cand, rest_schema)
            self.assertEqual(chk["counts"]["tautology_join"], 0)

        # FK-guided missing table join (Customers -> Addresses to access `city`)
        schema = _make_sample_schema()
        missing_city_sql = "SELECT customer_name FROM Customers WHERE city = 'London'"
        fk_repairs = schema_validator.repair_missing_column(
            missing_city_sql, "city", schema, allow_fk=True
        )
        self.assertTrue(fk_repairs)
        self.assertTrue(any("Addresses" in c and "address_id" in c for c in fk_repairs))
        chk_fk = schema_validator.validate_sql_against_schema(fk_repairs[0], schema)
        self.assertTrue(chk_fk["valid"])

    def test_missing_table_repair(self):
        schema = _make_sample_schema()
        bad_sql = "SELECT customer_name FROM Customer WHERE customer_id = 1"
        repairs = schema_validator.repair_missing_table(bad_sql, "Customer", schema)
        self.assertTrue(repairs)
        self.assertIn("Customers", repairs[0])
        self.assertTrue(schema_validator.validate_sql_against_schema(repairs[0], schema)["valid"])

        # Unified dispatcher
        via_dispatch = schema_validator.repair_schema_error(
            bad_sql, "no such table: Customer", schema
        )
        self.assertEqual(via_dispatch, repairs)

    def test_v7_forbid_self_join_on(self):
        schema_sw = [
            {
                "name": "train",
                "columns": [
                    {"name": "train_id", "type": "INT", "pk": 1},
                    {"name": "origin", "type": "TEXT", "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "route",
                "columns": [
                    {"name": "train_id", "type": "INT", "pk": 1},
                    {"name": "station_id", "type": "INT", "pk": 1},
                ],
                "foreign_keys": [{"from": "train_id", "table": "train", "to": "train_id"}],
            },
        ]
        bad_sql = "SELECT t.origin FROM train t JOIN route ON t.train_id = route.station_id WHERE t.train_id = route.train_id"
        self.assertTrue(schema_validator._has_self_table_join_on("SELECT train.origin FROM train JOIN route ON route.station_id = route.train_id"))
        self.assertFalse(schema_validator._has_self_table_join_on("SELECT train.origin FROM train JOIN route ON train.train_id = route.train_id"))
        miss_sql = "SELECT t.train_id FROM train t JOIN route ON route.missing_col = 1 WHERE t.origin = 'Chennai'"
        rep_guarded = schema_validator.repair_missing_column(
            miss_sql, "route.missing_col", schema_sw, forbid_self_join_on=True
        )
        self.assertFalse(any(schema_validator._has_self_table_join_on(c) for c in rep_guarded))
        self.assertFalse(schema_validator._has_self_table_join_on(bad_sql))


class RepairsV2Tests(unittest.TestCase):
    def test_feedback_diff_classifier_all_signals(self):
        # Execution error
        d_err = repairs_v2.classify_feedback_diff(
            {"ok": False, "error": {"type": "OperationalError", "message": "ambiguous column name: artist_name"}},
            {"columns": ["artist_name"], "rows": [["A"]], "row_count": 1},
            ordered=False,
        )
        self.assertTrue(d_err["exec_error"])
        self.assertEqual(d_err["error_kind"], "ambiguous_column")
        self.assertEqual(d_err["error_target"], "artist_name")

        # Empty-public FP risk + zero-scalar FP risk
        d_empty = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["a"], "rows": [], "row_count": 0, "matches_example": True},
            {"columns": ["a"], "rows": [], "row_count": 0},
            ordered=False,
        )
        self.assertTrue(d_empty["empty_pub_fp_risk"])
        self.assertTrue(d_empty["passed_on_uninformative"])

        d_zero = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["COUNT(*)"], "rows": [[0]], "row_count": 1, "matches_example": True},
            {"columns": ["COUNT(*)"], "rows": [[0]], "row_count": 1},
            ordered=False,
        )
        self.assertTrue(d_zero["empty_pub_fp_risk"])
        self.assertTrue(d_zero["example_is_zero_scalar"])

        # Width narrow (n < k) and wide (n > k)
        d_narrow = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["a", "b"], "rows": [[1, 2]], "row_count": 1},
            {"columns": ["id", "a", "b"], "rows": [[9, 1, 2]], "row_count": 1},
            ordered=False,
        )
        self.assertTrue(d_narrow["width_too_narrow"])
        self.assertFalse(d_narrow["width_too_wide"])

        d_wide = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["a", "b"], "rows": [[1, 2]], "row_count": 1},
            {"columns": ["a"], "rows": [[1]], "row_count": 1},
            ordered=False,
        )
        self.assertTrue(d_wide["width_too_wide"])

        # Column permutation
        d_perm = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["LName", "Fname"], "rows": [["Smith", "Ada"], ["Doe", "Bob"]], "row_count": 2},
            {"columns": ["Fname", "LName"], "rows": [["Ada", "Smith"], ["Bob", "Doe"]], "row_count": 2},
            ordered=False,
        )
        self.assertTrue(d_perm["col_permutation"])
        self.assertEqual(d_perm["detected_permutation"], (1, 0))

        # Extra duplicates
        d_dup = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["city"], "rows": [["HK"], ["HK"], ["LA"]], "row_count": 3},
            {"columns": ["city"], "rows": [["HK"], ["LA"]], "row_count": 2},
            ordered=False,
        )
        self.assertTrue(d_dup["extra_duplicates"])

        # Order mismatch + reversed
        d_ord = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["x"], "rows": [[1], [2], [3]], "row_count": 3},
            {"columns": ["x"], "rows": [[3], [2], [1]], "row_count": 3},
            ordered=True,
            sql="SELECT x FROM t ORDER BY x ASC",
        )
        self.assertTrue(d_ord["order_mismatch"])
        self.assertTrue(d_ord["order_reversed"])
        self.assertIsNone(d_ord["missing_or_spurious_order_by"])

        # Empty result on non-empty example
        d_emp_ne = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["x"], "rows": [], "row_count": 0},
            {"columns": ["x"], "rows": [["Slovenia"]], "row_count": 1},
            ordered=False,
        )
        self.assertTrue(d_emp_ne["empty_result_on_nonempty_example"])

        # Scalar diff + zero count on nonzero example
        d_sc = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["COUNT(*)"], "rows": [[0]], "row_count": 1},
            {"columns": ["COUNT(*)"], "rows": [[3]], "row_count": 1},
            ordered=False,
        )
        self.assertTrue(d_sc["scalar_diff"])
        self.assertTrue(d_sc["zero_count_on_nonzero_example"])

        # Missing & spurious ORDER BY + ex_has_agg_mismatch
        d_spurious = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["Age"], "rows": [[20]], "row_count": 1},
            {"columns": ["avg(Age)"], "rows": [[25.0]], "row_count": 1},
            ordered=False,
            sql="SELECT Age FROM Member ORDER BY Age",
        )
        self.assertEqual(d_spurious["missing_or_spurious_order_by"], "spurious")
        self.assertTrue(d_spurious["ex_has_agg_mismatch"])

        d_missing_ob = repairs_v2.classify_feedback_diff(
            {"ok": True, "columns": ["Age"], "rows": [[20]], "row_count": 1},
            {"columns": ["Age"], "rows": [[20]], "row_count": 1},
            ordered=True,
            sql="SELECT Age FROM Member",
        )
        self.assertEqual(d_missing_ob["missing_or_spurious_order_by"], "missing")

    def test_projection_repair_n_lt_k_agg_wrap_substitution_and_empty_align(self):
        fines_schema = [
            {
                "name": "Parking_Fines",
                "columns": [
                    {"name": "council_tax_id", "type": "INTEGER", "not_null": True, "pk": 1},
                    {"name": "fine_amount", "type": "REAL", "not_null": False, "pk": 0},
                    {"name": "fine_date", "type": "TEXT", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [],
            }
        ]
        # n < k: insert missing column uniquely owned by referenced table
        repairs = repairs_v2.repair_projection_by_example(
            "SELECT fine_amount, fine_date FROM Parking_Fines",
            {"columns": ["council_tax_id", "fine_amount", "fine_date"]},
            schema=fines_schema,
        )
        self.assertTrue(repairs)
        self.assertEqual(
            sql_canon.canonical_identity(repairs[0]),
            sql_canon.canonical_identity("SELECT council_tax_id, fine_amount, fine_date FROM Parking_Fines"),
        )

        # n < k: insert missing COUNT(*)
        repairs_cnt = repairs_v2.repair_projection_by_example(
            "SELECT pilot_name FROM pilot GROUP BY pilot_name",
            {"columns": ["pilot_name", "COUNT(*)"]},
        )
        self.assertTrue(repairs_cnt)
        self.assertIn("COUNT(*)", repairs_cnt[0])

        # n == k: wrap single column in example['columns'] aggregate (`avg(Age)`)
        repairs_agg = repairs_v2.repair_projection_by_example(
            "SELECT Age FROM Member",
            {"columns": ["avg(Age)"]},
        )
        self.assertTrue(repairs_agg)
        self.assertIn("AVG(Age)", repairs_agg[0])

        # n == k: substitute wrong projected column using schema (`product_id` -> `product_name`)
        repairs_sub = repairs_v2.repair_projection_by_example(
            "SELECT product_id FROM Products",
            {"columns": ["product_name"]},
            schema=_make_sample_schema(),
        )
        self.assertTrue(repairs_sub)
        self.assertIn("product_name", repairs_sub[0])

        # Empty-public column order alignment
        aligned = repairs_v2.align_empty_public_projection(
            "SELECT SCHOOL_CODE, COUNT(*) FROM course GROUP BY SCHOOL_CODE",
            {"columns": ["count(*)", "SCHOOL_CODE"], "rows": [], "row_count": 0},
        )
        self.assertIsNotNone(aligned)
        self.assertTrue(aligned.startswith("SELECT COUNT(*), SCHOOL_CODE"))

        # SetOperation projection subset/reorder
        setop_proj = repairs_v2.repair_projection_by_example(
            "SELECT a, b FROM t1 UNION SELECT a, b FROM t2",
            {"columns": ["b", "a"]},
        )
        self.assertTrue(setop_proj)
        self.assertIn("SELECT b, a FROM t1 UNION SELECT b, a FROM t2", setop_proj[0])

    def test_order_by_alignment(self):
        # Strip spurious ORDER BY when ordered=False & no LIMIT
        stripped = repairs_v2.repair_order_by("SELECT a FROM t ORDER BY a DESC", ordered=False)
        self.assertTrue(stripped)
        self.assertEqual(stripped[0], "SELECT a FROM t")

        # Keep ORDER BY and flip direction when ordered=False WITH LIMIT
        with_lim = repairs_v2.repair_order_by("SELECT a FROM t ORDER BY a ASC LIMIT 1", ordered=False)
        self.assertTrue(with_lim)
        self.assertIn("DESC", with_lim[0])
        self.assertIn("LIMIT 1", with_lim[0])

        # Flip DESC -> ASC cleanly without NULLS LAST when ordered=True
        flipped = repairs_v2.repair_order_by("SELECT a FROM t ORDER BY a DESC", ordered=True)
        self.assertTrue(flipped)
        self.assertIn("ASC", flipped[0])
        self.assertNotIn("NULLS LAST", flipped[0])

    def test_db_value_probes_casefold_and_rewriting(self):
        # Probes built for = and IN predicates
        probes = repairs_v2.build_value_probe_queries(
            "SELECT channel FROM broadcast WHERE time_of_day IN ('morning', 'night')",
        )
        self.assertGreaterEqual(len(probes), 2)
        kinds = {p["probe_kind"] for p in probes}
        self.assertEqual(kinds, {"distinct", "like"})
        for p in probes:
            self.assertIsNotNone(sql_canon.parse_query(p["sql"]))
            self.assertIn("LIMIT 8", p["sql"])

        # Casefold handles =, !=, and IN
        cf_in = repairs_v2.casefold_repairs("SELECT c FROM b WHERE tod IN ('morning', 'night')")
        self.assertTrue(cf_in)
        self.assertIn("LOWER(tod) IN (LOWER('morning'), LOWER('night'))", cf_in[0])

        cf_neq = repairs_v2.casefold_repairs("SELECT c FROM b WHERE status != 'Active'")
        self.assertTrue(cf_neq)
        self.assertIn("LOWER(status) <> LOWER('Active')", cf_neq[0])

        # Priority 1: Exact case & whitespace match (and prevents chinook_1 '%rock%' bug!)
        rw_rock = repairs_v2.rewrite_literals_from_probe(
            "SELECT name FROM genre WHERE name = 'rock'",
            "name",
            [["Rock"], ["Rock And Roll"], ["Jazz"]],
        )
        self.assertTrue(rw_rock)
        self.assertTrue(any("'Rock'" in c for c in rw_rock))
        self.assertFalse(any("LIKE" in c for c in rw_rock))

        # Leading whitespace match (' OTHA')
        rw_ws = repairs_v2.rewrite_literals_from_probe(
            "SELECT FirstName FROM teachers WHERE FirstName = 'OTHA'",
            "FirstName",
            [[" OTHA"], [" ALICE"]],
        )
        self.assertTrue(rw_ws)
        self.assertIn("' OTHA'", rw_ws[0])

        # Priority 2: Formatted prefix match ('4' -> LIKE '4:%' for duration '4:12', '4:05')
        rw_dur = repairs_v2.rewrite_literals_from_probe(
            "SELECT COUNT(*) FROM files WHERE duration = '4'",
            "duration",
            [["4:12"], ["4:05"], ["3:45"]],
        )
        self.assertTrue(rw_dur)
        self.assertIn("LIKE '4:%'", rw_dur[0])

        # Priority 2: Unique abbreviation/token match ('1' -> 'Division 1', 'F' -> 'Female', 'Masters' -> 'MA')
        rw_div = repairs_v2.rewrite_literals_from_probe(
            "SELECT name FROM teams WHERE division = '1'",
            "division",
            ["Division 1", "Division 2", "Premier"],
        )
        self.assertTrue(rw_div)
        self.assertIn("'Division 1'", rw_div[0])

        rw_abbr = repairs_v2.rewrite_literals_from_probe(
            "SELECT name FROM prof WHERE degree = 'Masters'",
            "degree",
            ["BA", "MA", "PhD"],
        )
        self.assertTrue(rw_abbr)
        self.assertIn("'MA'", rw_abbr[0])

        # IN literal rewriting from observed casing
        rw_in = repairs_v2.rewrite_literals_from_probe(
            "SELECT channel FROM broadcast WHERE tod IN ('morning', 'night')",
            "tod",
            [["Morning"], ["Afternoon"], ["Night"]],
        )
        self.assertTrue(rw_in)
        self.assertTrue(any("'Morning'" in c and "'Night'" in c for c in rw_in))

        # Casefold skips pure non-alphabetic literals (mathematical no-ops in SQLite)
        self.assertEqual(repairs_v2.casefold_repairs("SELECT COUNT(*) FROM files WHERE duration = '4'"), [])
        self.assertEqual(repairs_v2.casefold_repairs("SELECT c FROM b WHERE tod IN ('07:00', '19:00')"), [])
        cf_mixed = repairs_v2.casefold_repairs("SELECT c FROM b WHERE tod IN ('07:00', 'morning')")
        self.assertTrue(cf_mixed)

    def test_repair_suspicious_join_1hop_and_2hop_junction(self):
        schema = _make_sample_schema()
        # 1-hop FK key rewrite: Customers JOIN Customer_Orders on wrong non-FK column pair
        bad_1hop = "SELECT c.customer_name FROM Customers c JOIN Customer_Orders o ON c.customer_name = o.order_status"
        fixes_1hop = schema_validator.repair_suspicious_join(bad_1hop, schema, max_hops=2)
        self.assertTrue(fixes_1hop)
        self.assertIn("customer_id", fixes_1hop[0])
        chk1 = schema_validator.validate_sql_against_schema(fixes_1hop[0], schema)
        self.assertTrue(chk1["valid"])
        self.assertEqual(chk1["counts"]["suspicious_non_fk_join"], 0)
        self.assertEqual(chk1["counts"]["type_incompatible_join"], 0)

        # 2-hop junction table insertion: Products JOIN Customer_Orders skips Order_Items
        bad_2hop = "SELECT p.product_name FROM Products p JOIN Customer_Orders o ON p.product_id = o.order_id"
        fixes_2hop = schema_validator.repair_suspicious_join(bad_2hop, schema, max_hops=2)
        self.assertTrue(fixes_2hop)
        self.assertIn("Order_Items", fixes_2hop[0])
        chk2 = schema_validator.validate_sql_against_schema(fixes_2hop[0], schema)
        self.assertTrue(chk2["valid"])
        self.assertEqual(chk2["counts"]["suspicious_non_fk_join"], 0)

        # Executes cleanly on in-memory SQLite and returns exact joined row
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE Products (product_id INT, product_name TEXT)")
        conn.execute("CREATE TABLE Customer_Orders (order_id INT, customer_id INT, order_status TEXT)")
        conn.execute("CREATE TABLE Order_Items (order_item_id INT, order_id INT, product_id INT)")
        conn.execute("INSERT INTO Products VALUES (10, 'Widget')")
        conn.execute("INSERT INTO Customer_Orders VALUES (100, 1, 'paid')")
        conn.execute("INSERT INTO Order_Items VALUES (1, 100, 10)")
        self.assertEqual(conn.execute(fixes_2hop[0]).fetchall(), [("Widget",)])

        # Unqualified column auto-qualification when junction table introduces a same-named column
        bad_unqual = "SELECT product_id, product_name FROM Products JOIN Customer_Orders ON Products.product_id = Customer_Orders.order_id"
        fixes_uq = schema_validator.repair_suspicious_join(bad_unqual, schema, max_hops=2)
        self.assertTrue(fixes_uq)
        chk_uq = schema_validator.validate_sql_against_schema(fixes_uq[0], schema)
        self.assertTrue(chk_uq["valid"])
        self.assertEqual(chk_uq["counts"]["ambiguous_column"], 0)
        self.assertEqual(conn.execute(fixes_uq[0]).fetchall(), [(10, "Widget")])

    def test_projection_repeated_example_column_substitution(self):
        schema = [
            {
                "name": "bookings",
                "columns": [
                    {"name": "booking_start_date", "type": "TEXT", "not_null": False, "pk": 0},
                    {"name": "booking_end_date", "type": "TEXT", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [],
            }
        ]
        sql = "SELECT booking_start_date, booking_end_date FROM bookings"
        cands = repairs_v2.repair_projection_by_example(
            sql,
            {"columns": ["booking_start_date", "booking_start_date"]},
            schema=schema,
        )
        self.assertTrue(cands)
        self.assertEqual(
            cands[0].lower().count("booking_start_date"),
            2,
            f"Expected repeated column substitution, got: {cands[0]}",
        )

    def test_jointrim_general_from_swap_and_count_star(self):
        schema = _make_sample_schema()
        # Unqualified column with schema
        jt_unqual = repairs_v2.repair_jointrim(
            "SELECT product_name FROM Products JOIN Order_Items ON Products.product_id = Order_Items.product_id",
            schema=schema,
        )
        self.assertTrue(jt_unqual)
        self.assertNotIn("Order_Items", jt_unqual[0])

        # Multi-join: drop 1 unused join while keeping used join
        jt_multi = repairs_v2.repair_jointrim(
            "SELECT p.product_name, o.order_status FROM Products p "
            "JOIN Order_Items oi ON p.product_id = oi.product_id "
            "JOIN Customer_Orders o ON oi.order_id = o.order_id "
            "JOIN Customers c ON o.customer_id = c.customer_id",
            schema=schema,
        )
        self.assertTrue(jt_multi)
        self.assertTrue(any("Customers" not in c and "Customer_Orders" in c for c in jt_multi))

        # FROM-swap when FROM table is unused and joined table owns the column
        jt_swap = repairs_v2.repair_jointrim(
            "SELECT p.product_name FROM Order_Items oi JOIN Products p ON oi.product_id = p.product_id",
            schema=schema,
        )
        self.assertTrue(jt_swap)
        self.assertIn("FROM Products", jt_swap[0])
        self.assertNotIn("Order_Items", jt_swap[0])

        # COUNT(dropped.col) -> COUNT(*)
        jt_cnt = repairs_v2.repair_jointrim(
            "SELECT c.customer_name, COUNT(o.order_id) FROM Customers c "
            "JOIN Customer_Orders o ON c.customer_id = o.customer_id GROUP BY c.customer_name",
            schema=schema,
        )
        self.assertTrue(jt_cnt)
        self.assertTrue(any("COUNT(*)" in c and "Customer_Orders" not in c for c in jt_cnt))

        # Regression (#20): unqualified column with schema=None must NOT blindly drop a join!
        jt_unsafe = repairs_v2.repair_jointrim(
            "SELECT city FROM Customers c JOIN Addresses a ON c.address_id = a.address_id",
            schema=None,
        )
        self.assertEqual(jt_unsafe, [])

        # Regression (#20): COUNT(dropped.col)->COUNT(*) must NOT touch nested subqueries reusing alias!
        jt_sub = repairs_v2.repair_jointrim(
            "SELECT c.customer_name, COUNT(o.order_id), "
            "(SELECT COUNT(o.order_id) FROM Customer_Orders o WHERE o.customer_id = c.customer_id) "
            "FROM Customers c JOIN Customer_Orders o ON c.customer_id = o.customer_id "
            "GROUP BY c.customer_name",
            schema=schema,
        )
        self.assertTrue(jt_sub)
        self.assertTrue(any("SELECT COUNT(o.order_id)" in c for c in jt_sub))

    def test_sqlite_keyword_and_special_char_identifier_quoting(self):
        """Regression (#20): Spider schemas with reserved keywords ('order', 'From', 'match') or special chars."""
        kw_schema = [
            {
                "name": "match",
                "columns": [
                    {"name": "id", "type": "INTEGER", "not_null": True, "pk": 1},
                    {"name": "From", "type": "TEXT", "not_null": False, "pk": 0},
                    {"name": "%_Change_2007", "type": "REAL", "not_null": False, "pk": 0},
                    {"name": "order", "type": "INTEGER", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [
                    {"table": "order", "from": "order", "to": "order"},
                ],
            },
            {
                "name": "order",
                "columns": [
                    {"name": "order", "type": "INTEGER", "not_null": True, "pk": 1},
                    {"name": "eg Agree Objectives", "type": "TEXT", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [],
            },
        ]
        conn = sqlite3.connect(":memory:")
        conn.execute('CREATE TABLE "match" (id INTEGER, "From" TEXT, "%_Change_2007" REAL, "order" INTEGER)')
        conn.execute('CREATE TABLE "order" ("order" INTEGER, "eg Agree Objectives" TEXT)')
        conn.execute('INSERT INTO "match" VALUES (1, \'HK\', 2.5, 10)')
        conn.execute('INSERT INTO "order" VALUES (10, \'yes\')')

        # 1. repair_projection_by_example (n < k) inserts keyword + special-char columns properly quoted
        proj = repairs_v2.repair_projection_by_example(
            'SELECT id FROM "match"',
            {"columns": ["id", "From", "%_Change_2007"]},
            schema=kw_schema,
        )
        self.assertTrue(proj)
        self.assertEqual(conn.execute(proj[0]).fetchall(), [(1, "HK", 2.5)])

        # 2. repair_missing_column with FK join to keyword table `"order"` and spaced col `"eg Agree Objectives"`
        fk_fix = schema_validator.repair_missing_column(
            'SELECT id FROM "match" WHERE "eg Agree Objectives" = \'yes\'',
            "eg Agree Objectives",
            kw_schema,
            allow_fk=True,
        )
        self.assertTrue(fk_fix)
        self.assertEqual(conn.execute(fk_fix[0]).fetchall(), [(1,)])

        # 3. disambiguate_ambiguous_column on keyword table `"order"` & column `"order"`
        amb_fix = schema_validator.disambiguate_ambiguous_column(
            'SELECT "order" FROM "match" JOIN "order" ON "match"."order" = "order"."order"',
            "order",
            kw_schema,
        )
        self.assertTrue(amb_fix)
        self.assertEqual(conn.execute(amb_fix[0]).fetchall(), [(10,)])

    def test_left_to_inner_setdiff_frequency_and_numeral_boundary(self):
        # LEFT JOIN -> INNER JOIN
        l2i = repairs_v2.repair_left_to_inner_join(
            "SELECT a.x FROM t1 a LEFT OUTER JOIN t2 b ON a.id = b.id"
        )
        self.assertTrue(l2i)
        self.assertIn("INNER JOIN", l2i[0])
        self.assertNotIn("LEFT", l2i[0])

        # setdiff: base-table LHS of EXCEPT (strips INNER JOIN from LHS!)
        sd = repairs_v2.repair_setdiff(
            "SELECT c.customer_name FROM Customers c JOIN Customer_Orders o ON c.customer_id = o.customer_id "
            "WHERE o.order_status != 'shipped'",
            question="Find customers who do not have shipped orders",
            schema=_make_sample_schema(),
        )
        self.assertTrue(sd)
        self.assertIn("EXCEPT", sd[0])
        lhs_part, rhs_part = sd[0].split("EXCEPT", 1)
        self.assertNotIn("Customer_Orders", lhs_part)
        self.assertIn("Customer_Orders", rhs_part)
        self.assertIn("= 'shipped'", rhs_part)

        # setdiff Mode B: positive query on "never" question
        sd_pos = repairs_v2.repair_setdiff(
            "SELECT c.country FROM club c JOIN match m ON c.id = m.cid WHERE m.type = 'friendly'",
            question="Show countries of clubs that never played a friendly match",
        )
        self.assertTrue(sd_pos)
        self.assertIn("EXCEPT", sd_pos[0])
        self.assertNotIn("JOIN", sd_pos[0].split("EXCEPT", 1)[0])

        # safe frequency: preserves non-conflicting WHERE predicates!
        freq = repairs_v2.repair_frequency(
            "SELECT c.customer_id FROM Customers c JOIN Customer_Orders o ON c.customer_id = o.customer_id "
            "WHERE o.order_status = 'paid'",
            question="Find customers who have at least two paid orders",
        )
        self.assertTrue(freq)
        self.assertIn("o.order_status = 'paid'", freq[0])
        self.assertIn("GROUP BY c.customer_id", freq[0])
        self.assertIn("HAVING COUNT(*) >= 2", freq[0])

        # exact numeral boundary: >= 2 -> = 2 when no "at least" / "more than"
        bnd_exact = repairs_v2.repair_numeral_boundary(
            "SELECT a.name FROM architect a JOIN bridge b ON a.id = b.aid GROUP BY a.name HAVING COUNT(*) >= 2",
            question="Find architects who built two bridges",
        )
        self.assertTrue(bnd_exact)
        self.assertIn("COUNT(*) = 2", bnd_exact[0])

        # Does NOT rewrite >= 2 -> = 2 when "at least" is present!
        bnd_keep = repairs_v2.repair_numeral_boundary(
            "SELECT a.name FROM architect a JOIN bridge b ON a.id = b.aid GROUP BY a.name HAVING COUNT(*) >= 2",
            question="Find architects who built at least two bridges",
        )
        self.assertFalse(any("COUNT(*) = 2" in c for c in bnd_keep))

        # Rewrites = 2 -> >= 2 when "at least" IS present
        bnd_rev = repairs_v2.repair_numeral_boundary(
            "SELECT a.name FROM architect a JOIN bridge b ON a.id = b.aid GROUP BY a.name HAVING COUNT(*) = 2",
            question="Find architects who built at least two bridges",
        )
        self.assertTrue(bnd_rev)
        self.assertIn("COUNT(*) >= 2", bnd_rev[0])

    def test_composed_3_bug_repair_end_to_end_sqlite(self):
        """End-to-end composition: ambiguous col -> casefold -> projection drop executes on SQLite."""
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE artist (artist_name TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE song (song_name TEXT, artist_name TEXT, languages TEXT)")
        conn.executemany("INSERT INTO artist VALUES (?)", [("Tagore",), ("Adele",)])
        conn.executemany(
            "INSERT INTO song VALUES (?, ?, ?)",
            [("s1", "Tagore", "bangla"), ("s2", "Adele", "english")],
        )
        music_schema = [
            {"name": "artist", "columns": [{"name": "artist_name", "type": "TEXT", "not_null": True, "pk": 1}], "foreign_keys": []},
            {
                "name": "song",
                "columns": [
                    {"name": "song_name", "type": "TEXT", "not_null": False, "pk": 0},
                    {"name": "artist_name", "type": "TEXT", "not_null": False, "pk": 0},
                    {"name": "languages", "type": "TEXT", "not_null": False, "pk": 0},
                ],
                "foreign_keys": [{"table": "artist", "from": "artist_name", "to": "artist_name"}],
            },
        ]
        # Broken query with 3 composed bugs: (1) ambiguous artist_name, (2) 'Bangla' vs 'bangla', (3) extra COUNT(*)
        broken = (
            "SELECT artist_name, COUNT(*) FROM song s JOIN artist a ON s.artist_name = a.artist_name "
            "WHERE s.languages = 'Bangla' GROUP BY artist_name"
        )
        step1 = schema_validator.disambiguate_ambiguous_column(
            broken, "artist_name", music_schema, question="Which artists sing in Bangla?"
        )[0]
        step2 = repairs_v2.casefold_repairs(step1)[0]
        step3 = repairs_v2.repair_projection_by_example(
            step2, {"columns": ["artist_name"]}, schema=music_schema, grouped=True
        )[0]
        rows = conn.execute(step3).fetchall()
        self.assertEqual(rows, [("Tagore",)])

    def test_v4_all_any_and_pub_fail_ast_operators(self):
        # 1. ALL/ANY rewrite
        r_all = repairs_v2.repair_all_any_subquery(
            "SELECT name FROM instructor WHERE salary > ALL (SELECT salary FROM instructor WHERE dept = 'Bio')"
        )
        self.assertTrue(r_all)
        self.assertIn("MAX(salary)", r_all[0])

        r_any_neg = repairs_v2.repair_all_any_subquery(
            "SELECT pid FROM p WHERE dt < ANY (SELECT s.dt FROM p s)",
            question="Which problems were reported before the date of any problem reported by staff?",
        )
        self.assertTrue(r_any_neg)
        self.assertIn("MIN(", r_any_neg[0])

        # 2. HAVING COUNT(*) = (SELECT MIN/MAX(...)) -> ORDER BY COUNT(*) ASC/DESC LIMIT 1
        r_hmin = repairs_v2.repair_having_minmax_to_order_limit1(
            "SELECT dest FROM flight GROUP BY dest HAVING COUNT(*) = (SELECT MIN(c) FROM (SELECT COUNT(*) AS c FROM flight GROUP BY dest))",
            ordered=True,
            feedback={"ok": True, "row_count": 2, "rows": [["BOS"], ["HNL"]]},
            example={"columns": ["dest"], "row_count": 1, "rows": [["BOS"]]},
        )
        self.assertTrue(r_hmin)
        self.assertIn("ORDER BY COUNT(*) ASC LIMIT 1", r_hmin[0])
        self.assertNotIn("HAVING", r_hmin[0])

        # 3. Unwrap spurious outer SUM/AVG/MIN/MAX
        r_unwrap = repairs_v2.repair_unwrap_spurious_aggregate(
            "SELECT SUM(Total_Horses) AS total_horses FROM farm",
            feedback={"ok": True, "row_count": 1, "rows": [[18949.5]]},
            example={"columns": ["Total_Horses"], "row_count": 4, "rows": [[2546.9], [5308.2]]},
        )
        self.assertEqual(r_unwrap, ["SELECT Total_Horses FROM farm"])

        # 4. Bogus 2-table suspicious_non_fk_join -> UNION
        union_schema = [
            {
                "name": "Customers",
                "columns": [
                    {"name": "customer_id", "type": "INTEGER", "pk": 1},
                    {"name": "phone_number", "type": "TEXT", "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "Staff",
                "columns": [
                    {"name": "staff_id", "type": "INTEGER", "pk": 1},
                    {"name": "phone_number", "type": "TEXT", "pk": 0},
                ],
                "foreign_keys": [],
            },
        ]
        r_union = repairs_v2.repair_bogus_join_to_union(
            "SELECT Customers.phone_number, Staff.phone_number FROM Customers JOIN Staff ON Customers.customer_id = Staff.staff_id",
            schema=union_schema,
            feedback={"ok": True, "row_count": 6},
            example={"columns": ["phone_number"], "row_count": 12},
        )
        self.assertTrue(r_union)
        self.assertIn("UNION", r_union[0])
        self.assertNotIn("JOIN", r_union[0])

        # 5. both ... and + IN (v1, v2) -> INTERSECT
        r_inter = repairs_v2.repair_both_in_to_intersect(
            "SELECT DISTINCT Location FROM cinema WHERE Openning_year IN (2010, 2011)",
            question="Show locations opened in both 2010 and 2011",
        )
        self.assertTrue(r_inter)
        self.assertIn("INTERSECT", r_inter[0])
        self.assertNotIn("DISTINCT", r_inter[0])

        # 6. Same-named projected column table swap on 0 row overlap
        swap_schema = [
            {"name": "photos", "columns": [{"name": "id", "type": "INT", "pk": 1}, {"name": "camera_lens_id", "type": "INT", "pk": 0}, {"name": "name", "type": "TEXT", "pk": 0}], "foreign_keys": [{"table": "camera_lens", "from": "camera_lens_id", "to": "id"}]},
            {"name": "camera_lens", "columns": [{"name": "id", "type": "INT", "pk": 1}, {"name": "name", "type": "TEXT", "pk": 0}, {"name": "brand", "type": "TEXT", "pk": 0}], "foreign_keys": []},
        ]
        r_swap = repairs_v2.repair_same_col_table_swap(
            "SELECT photos.name FROM photos JOIN camera_lens ON photos.camera_lens_id = camera_lens.id WHERE camera_lens.brand = 'Sigma'",
            schema=swap_schema,
            feedback={"ok": True, "row_count": 2, "rows": [["monkey"], ["grass"]]},
            example={"columns": ["name"], "row_count": 2, "rows": [["Sigma 19mm"]]},
        )
        self.assertTrue(r_swap)
        self.assertIn("camera_lens.name", r_swap[0])

        # 7. Duplicate group key GROUP BY non_pk -> PK
        dup_schema = [
            {"name": "party", "columns": [{"name": "Party_ID", "type": "INT", "pk": 1}, {"name": "Party", "type": "TEXT", "pk": 0}], "foreign_keys": []},
            {"name": "election", "columns": [{"name": "Delegate", "type": "INT", "pk": 1}, {"name": "Party", "type": "INT", "pk": 0}], "foreign_keys": [{"table": "party", "from": "Party", "to": "Party_ID"}]},
        ]
        r_dup = repairs_v2.repair_duplicate_groupby_to_pk(
            "SELECT party.Party, COUNT(*) FROM party JOIN election ON party.Party_ID = election.Party GROUP BY party.Party",
            schema=dup_schema,
            feedback={"ok": True, "row_count": 3},
            example={"columns": ["Party", "COUNT(*)"], "row_count": 4, "rows": [["Democratic", 3], ["Liberal", 2], ["Democratic", 1]]},
        )
        self.assertTrue(r_dup)
        self.assertIn("GROUP BY party.Party_ID", r_dup[0])

        # 8. Binary probe mapping ('logged_in'/'yes'/'no' -> '1'/'0')
        r_bin = repairs_v2.rewrite_literals_from_probe(
            "SELECT COUNT(*) FROM Users WHERE user_login = 'logged_in'",
            "user_login",
            ["1", "0"],
            allow_binary_map=True,
        )
        self.assertEqual(r_bin, ["SELECT COUNT(*) FROM Users WHERE user_login = '1'"])
        self.assertEqual(
            repairs_v2.rewrite_literals_from_probe(
                "SELECT COUNT(*) FROM Users WHERE user_login = 'logged_in'",
                "user_login",
                ["1", "0"],
                allow_binary_map=False,
            ),
            [],
        )

    def test_v5_repair_operators(self):
        # 1. Lexical same-table sibling column substitution (including numeric agg/cast on VARCHAR column)
        ps_schema = [
            {
                "name": "Product_Suppliers",
                "columns": [
                    {"name": "product_id", "type": "INTEGER", "pk": 1},
                    {"name": "supplier_id", "type": "INTEGER", "pk": 2},
                    {"name": "date_supplied_from", "type": "DATETIME", "pk": 0},
                    {"name": "total_amount_purchased", "type": "VARCHAR(80)", "pk": 0},
                    {"name": "total_value_purchased", "type": "DECIMAL(19,4)", "pk": 0},
                ],
                "foreign_keys": [],
            }
        ]
        sql_lex = (
            "SELECT DISTINCT supplier_id FROM Product_Suppliers "
            "GROUP BY supplier_id "
            "HAVING AVG(CAST(total_value_purchased AS REAL)) > 50000 "
            "OR AVG(CAST(total_value_purchased AS REAL)) < 30000"
        )
        r_lex = repairs_v2.repair_lexical_column_substitution(
            sql_lex,
            ps_schema,
            question="Find the id of suppliers whose average amount purchased for each product is above 50000 or below 30000.",
        )
        self.assertTrue(r_lex)
        self.assertIn("total_amount_purchased", r_lex[0])
        self.assertNotIn("total_value_purchased", r_lex[0])
        self.assertNotIn("date_supplied_from", r_lex[0])

        # 2. Alphabetical ORDER BY *_id FK resolution -> referenced text column
        alpha_schema = [
            {
                "name": "Suppliers",
                "columns": [
                    {"name": "supplier_id", "type": "INTEGER", "pk": 1},
                    {"name": "supplier_name", "type": "VARCHAR(80)", "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "Addresses",
                "columns": [
                    {"name": "address_id", "type": "INTEGER", "pk": 1},
                    {"name": "address_details", "type": "VARCHAR(255)", "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "Supplier_Addresses",
                "columns": [
                    {"name": "supplier_id", "type": "INTEGER", "pk": 1},
                    {"name": "address_id", "type": "INTEGER", "pk": 2},
                ],
                "foreign_keys": [
                    {"from": "supplier_id", "table": "Suppliers", "to": "supplier_id"},
                    {"from": "address_id", "table": "Addresses", "to": "address_id"},
                ],
            },
        ]
        sql_alpha = (
            "SELECT Suppliers.supplier_name FROM Suppliers "
            "JOIN Supplier_Addresses ON Suppliers.supplier_id = Supplier_Addresses.supplier_id "
            "ORDER BY Supplier_Addresses.address_id ASC"
        )
        r_alpha = repairs_v2.repair_alpha_order_fk(
            sql_alpha,
            alpha_schema,
            question="List the name of all suppliers in the alphabetical order of their addresses.",
            ordered=True,
        )
        self.assertTrue(r_alpha)
        self.assertIn("JOIN Addresses", r_alpha[0])
        self.assertIn("ORDER BY Addresses.address_details", r_alpha[0])
        # Without alphabetical cue and allow_without_alpha_cue=False, must stay inactive even if ordered=True.
        self.assertEqual(
            repairs_v2.repair_alpha_order_fk(
                sql_alpha, alpha_schema, question="List suppliers by rental.", ordered=True
            ),
            [],
        )

        # 3. Hallucinated filter stripping + jointrim while sparing booleans & short codes
        hall_schema = [
            {
                "name": "Restaurant",
                "columns": [{"name": "ResID", "type": "INT", "pk": 1}, {"name": "ResName", "type": "TEXT", "pk": 0}],
                "foreign_keys": [],
            },
            {
                "name": "Restaurant_Type",
                "columns": [{"name": "ResTypeID", "type": "INT", "pk": 1}, {"name": "ResTypeName", "type": "TEXT", "pk": 0}],
                "foreign_keys": [],
            },
        ]
        sql_hall = (
            "SELECT r.ResName FROM Restaurant AS r "
            "JOIN Restaurant_Type AS rt ON r.ResID = rt.ResTypeID "
            "WHERE r.ResName = 'Subway' AND LOWER(rt.ResTypeName) = LOWER('Type of Restaurant')"
        )
        r_hall = repairs_v2.repair_hallucinated_filter(
            sql_hall, question="What is the rating of Subway?", schema=hall_schema
        )
        self.assertTrue(r_hall)
        self.assertNotIn("Type of Restaurant", r_hall[0])
        self.assertNotIn("Restaurant_Type", r_hall[0])
        self.assertEqual(
            repairs_v2.repair_hallucinated_filter(
                "SELECT r.ResName FROM Restaurant r WHERE r.ResName = 'US' AND r.Open = 'true'",
                question="Show restaurants.",
                schema=hall_schema,
            ),
            [],
        )

    def test_v6_repair_operators(self):
        # 1. hallucinated_filter_v6: unmentioned bool filter, contaminated-alias companion filter, multi-hop jointrim
        hall2_schema = [
            {"name": "Restaurant", "columns": [{"name": "ResID", "type": "INT", "pk": 1}, {"name": "ResName", "type": "TEXT", "pk": 0}], "foreign_keys": []},
            {"name": "Type_Of_Restaurant", "columns": [{"name": "ResID", "type": "INT", "pk": 0}, {"name": "ResTypeID", "type": "INT", "pk": 0}], "foreign_keys": []},
            {"name": "Restaurant_Type", "columns": [{"name": "ResTypeID", "type": "INT", "pk": 1}, {"name": "ResTypeName", "type": "TEXT", "pk": 0}, {"name": "ResTypeDescription", "type": "TEXT", "pk": 0}], "foreign_keys": []},
        ]
        sql_contam = (
            "SELECT r.ResName FROM Restaurant AS r "
            "JOIN Type_Of_Restaurant AS tor ON r.ResID = tor.ResID "
            "JOIN Restaurant_Type AS rt ON tor.ResTypeID = rt.ResTypeID "
            "WHERE rt.ResTypeName = 'Type of Restaurant' AND rt.ResTypeDescription = 'Subway'"
        )
        r_contam = repairs_v2.repair_hallucinated_filter(
            sql_contam,
            question="How many ratings does Subway have?",
            schema=hall2_schema,
            include_unmentioned_bool=True,
            drop_contaminated_alias_preds=True,
            jointrim_hops=3,
        )
        self.assertTrue(r_contam)
        self.assertNotIn("Type_Of_Restaurant", r_contam[0])
        self.assertNotIn("Restaurant_Type", r_contam[0])
        self.assertNotIn("WHERE", r_contam[0].upper())

        r_bool = repairs_v2.repair_hallucinated_filter(
            "SELECT COUNT(*) FROM Debate_People dp WHERE dp.If_Affirmative_Win = FALSE AND dp.Won = TRUE",
            question="How many debates were won?",
            include_unmentioned_bool=True,
        )
        self.assertTrue(r_bool)
        self.assertNotIn("If_Affirmative_Win", r_bool[0])
        self.assertIn("Won = TRUE", r_bool[0])

        # 2. AVG/SUM unused JOIN -> IN (SELECT ...)
        r_avgin = repairs_v2.repair_avg_sum_unused_join_to_in(
            "SELECT AVG(p.age) FROM Person p JOIN Works w ON p.id = w.pid",
        )
        self.assertEqual(
            r_avgin,
            ["SELECT AVG(p.age) FROM Person AS p WHERE p.id IN (SELECT pid FROM Works)"],
        )
        self.assertEqual(
            repairs_v2.repair_avg_sum_unused_join_to_in(
                "SELECT AVG(p.age) FROM Person p JOIN Works w ON p.id = w.pid WHERE w.role = 'eng'"
            ),
            [],
        )

        # 3. NOT EXISTS (... outer_pred) -> EXCEPT
        r_ne = repairs_v2.repair_not_exists_outer_pred(
            "SELECT DISTINCT s.sid FROM Sailors s WHERE NOT EXISTS (SELECT 1 FROM Reserves r WHERE r.sid = s.sid AND s.rating > 5)"
        )
        self.assertTrue(r_ne)
        self.assertIn("EXCEPT", r_ne[0])
        self.assertIn("s.rating > 5", r_ne[0])

        # 4. most_groupby_sum_pub_fail
        r_mgb = repairs_v2.repair_most_groupby_sum(
            "SELECT o.cust FROM orders o ORDER BY o.amount DESC LIMIT 1",
            question="Which customer spent the most total amount?",
            feedback={"ok": True, "row_count": 1, "rows": [["Alice"]]},
            example={"columns": ["cust"], "row_count": 1, "rows": [["Bob"]]},
        )
        self.assertTrue(r_mgb)
        self.assertIn("GROUP BY o.cust", r_mgb[0])
        self.assertIn("SUM(o.amount)", r_mgb[0])

        # 5. drop_unment_leaf_count_join
        leaf_schema = [
            {"name": "Policies", "columns": [{"name": "Policy_ID", "type": "INT", "pk": 1}], "foreign_keys": []},
            {"name": "Settlements", "columns": [{"name": "Settlement_ID", "type": "INT", "pk": 1}, {"name": "Policy_ID", "type": "INT", "pk": 0}], "foreign_keys": []},
            {"name": "Payments", "columns": [{"name": "Payment_ID", "type": "INT", "pk": 1}, {"name": "Settlement_ID", "type": "INT", "pk": 0}], "foreign_keys": []},
        ]
        r_lc = repairs_v2.repair_unmentioned_leaf_count_join(
            "SELECT p.Policy_ID, COUNT(pay.Settlement_ID) FROM Policies p "
            "JOIN Settlements s ON p.Policy_ID = s.Policy_ID "
            "JOIN Payments pay ON s.Settlement_ID = pay.Settlement_ID GROUP BY p.Policy_ID",
            question="How many settlements are under each policy?",
            schema=leaf_schema,
        )
        self.assertTrue(r_lc)
        self.assertNotIn("Payments", r_lc[0])
        self.assertIn("COUNT(*)", r_lc[0])

        # 6. both_exists_to_intersect
        r_be = repairs_v2.repair_both_exists_to_intersect(
            "SELECT DISTINCT c.name FROM Customers c JOIN Orders o ON c.cid = o.cid "
            "WHERE LOWER(o.order_status) = LOWER('On Road') "
            "AND EXISTS (SELECT 1 FROM Order_Items oi WHERE oi.oid = o.oid AND LOWER(oi.item_status) = LOWER('Shipped'))",
            question="Find customers whose order status is both On Road and Shipped.",
        )
        self.assertTrue(r_be)
        self.assertIn("INTERSECT", r_be[0])

        # 7. repair_single_table_from_swap
        phone_schema = [
            {"name": "phone", "columns": [{"name": "Name", "type": "TEXT", "pk": 0}, {"name": "chip_model", "type": "TEXT", "pk": 0}], "foreign_keys": []},
            {"name": "chip_model", "columns": [{"name": "Model_name", "type": "TEXT", "pk": 1}, {"name": "WiFi", "type": "TEXT", "pk": 0}], "foreign_keys": []},
        ]
        r_st = schema_validator.repair_single_table_from_swap(
            "SELECT COUNT(*) FROM phone WHERE WiFi = 'No'",
            "WiFi",
            phone_schema,
            question="How many phones do not have wifi?",
        )
        self.assertEqual(r_st, ["SELECT COUNT(*) FROM chip_model WHERE WiFi = 'No'"])
        self.assertEqual(
            schema_validator.repair_missing_column(
                "SELECT COUNT(*) FROM phone WHERE WiFi = 'No'",
                "WiFi",
                phone_schema,
                question="How many phones do not have wifi?",
                allow_fk=False,
                allow_single_table_swap=False,
            ),
            [],
        )

    def test_v7_pure_cpu_operators(self):
        # 1. repair_or_and_precedence (UNION-first on ungrouped/unordered SELECT, OR fallback)
        sql_or = "SELECT DISTINCT C.CName FROM Course C WHERE C.Credits IN (1, 3) AND C.Hours = '4'"
        or_cands = repairs_v2.repair_or_and_precedence(
            sql_or, question="What courses have either 3 credits, or 1 credit and 4 hours?"
        )
        self.assertTrue(or_cands)
        self.assertIn("UNION", or_cands[0])
        self.assertNotIn("DISTINCT", or_cands[0].upper())
        self.assertIn("C.Credits = 3", or_cands[0].split("UNION")[0])
        self.assertIn("C.Credits = 1 AND C.Hours = '4'", or_cands[0].split("UNION")[1])
        self.assertTrue(any("= 3 OR (C.Credits = 1 AND C.Hours = '4')" in c for c in or_cands))
        or_ord = repairs_v2.repair_or_and_precedence(
            sql_or + " ORDER BY C.CName",
            question="What courses have either 3 credits, or 1 credit and 4 hours?",
        )
        self.assertTrue(or_ord and "= 3 OR (C.Credits = 1 AND C.Hours = '4')" in or_ord[0])
        self.assertEqual(repairs_v2.repair_or_and_precedence(sql_or, question="List courses"), [])

        # 2. repair_in_subquery_fk_col
        ph_schema = [
            {
                "name": "phone",
                "columns": [
                    {"name": "Hardware_Model_name", "type": "TEXT", "pk": 0},
                    {"name": "chip_model", "type": "TEXT", "pk": 1},
                ],
                "foreign_keys": [],
            },
            {
                "name": "screen_mode",
                "columns": [
                    {"name": "Hardware_Model_name", "type": "TEXT", "pk": 1},
                    {"name": "Char_cells", "type": "TEXT", "pk": 0},
                    {"name": "Company_name", "type": "TEXT", "pk": 0},
                ],
                "foreign_keys": [{"from": "Hardware_Model_name", "table": "phone", "to": "Hardware_Model_name"}],
            },
        ]
        sql_in_sub = (
            "SELECT p.Hardware_Model_name FROM phone p "
            "WHERE p.Hardware_Model_name NOT IN (SELECT sm.Char_cells FROM screen_mode sm WHERE sm.Company_name = 'LG')"
        )
        in_sub_cands = repairs_v2.repair_in_subquery_fk_col(sql_in_sub, ph_schema)
        self.assertEqual(
            in_sub_cands,
            [
                "SELECT p.Hardware_Model_name FROM phone AS p "
                "WHERE NOT p.Hardware_Model_name IN (SELECT sm.Hardware_Model_name FROM screen_mode AS sm WHERE sm.Company_name = 'LG')"
            ],
        )

        # 3. repair_groupby_to_in_subquery
        sql_gb = (
            "SELECT m.title, m.year FROM Movie m "
            "WHERE m.director IS NOT NULL GROUP BY m.director HAVING COUNT(DISTINCT m.mID) > 1"
        )
        gb_cands = repairs_v2.repair_groupby_to_in_subquery(
            sql_gb,
            feedback={"ok": True, "row_count": 1},
            example={"row_count": 2, "rows": [["E.T.", 1982], ["Raiders", 1981]]},
        )
        self.assertTrue(gb_cands)
        self.assertIn("FROM Movie AS m", gb_cands[0])
        self.assertIn("m.director IN (SELECT m.director FROM Movie AS m", gb_cands[0])
        self.assertEqual(
            repairs_v2.repair_groupby_to_in_subquery(
                sql_gb, feedback={"ok": True, "row_count": 2}, example={"row_count": 2, "rows": [[1], [2]]}
            ),
            [],
        )

        # 4. build_in_scope_probe_query & rewrite_in_scope_literal_from_probe + jointrim on real SQLite
        sw_schema = [
            {
                "name": "train",
                "columns": [
                    {"name": "train_number", "type": "INT", "pk": 1},
                    {"name": "time", "type": "TEXT", "pk": 0},
                    {"name": "origin", "type": "TEXT", "pk": 0},
                    {"name": "destination", "type": "TEXT", "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "route",
                "columns": [
                    {"name": "train_id", "type": "INT", "pk": 1},
                    {"name": "station_id", "type": "INT", "pk": 1},
                ],
                "foreign_keys": [
                    {"from": "train_id", "table": "train", "to": "train_number"},
                    {"from": "station_id", "table": "station", "to": "station_id"},
                ],
            },
            {
                "name": "station",
                "columns": [
                    {"name": "station_id", "type": "INT", "pk": 1},
                    {"name": "network_name", "type": "TEXT", "pk": 0},
                ],
                "foreign_keys": [],
            },
        ]
        sql_scope = (
            "SELECT train.train_number, train.time FROM train "
            "JOIN route ON train.train_number = route.train_id "
            "JOIN station ON route.station_id = station.station_id "
            "WHERE station.network_name = 'Chennai' AND train.destination = 'Guruvayur'"
        )
        probe = repairs_v2.build_in_scope_probe_query(sql_scope, schema=sw_schema, limit=8)
        self.assertIsNotNone(probe)
        self.assertTrue(probe["is_in_scope_compound"])
        conn = sqlite3.connect(":memory:")
        conn.executescript(
            "CREATE TABLE train (train_number INT, time TEXT, origin TEXT, destination TEXT);"
            "CREATE TABLE route (train_id INT, station_id INT);"
            "CREATE TABLE station (station_id INT, network_name TEXT);"
            "INSERT INTO train VALUES (16127, '07:40', 'Chennai', 'Guruvayur');"
            "INSERT INTO station VALUES (1, 'Southern');"
            "INSERT INTO route VALUES (16127, 1);"
        )
        probe_rows = conn.execute(probe["sql"]).fetchall()
        conn.close()
        self.assertEqual(probe_rows, [("train", "origin", "Chennai")])
        rw = repairs_v2.rewrite_in_scope_literal_from_probe(
            sql_scope,
            probe_rows,
            target_literals=probe["literals"],
            target_table=probe["table"],
            target_column=probe["column"],
            schema=sw_schema,
            jointrim_max_hops=3,
        )
        self.assertTrue(rw)
        self.assertEqual(sql_canon.extract_ast_features(rw[0])["join_count"], 0)
        self.assertIn("origin = 'Chennai'", rw[0])

    def test_zero_heavy_runtime_imports(self):
        forbidden = {"numpy", "scipy", "sklearn", "torch", "pickle"}
        loaded = forbidden & set(sys.modules.keys())
        self.assertEqual(loaded, set(), f"Forbidden heavy modules imported: {loaded}")


if __name__ == "__main__":
    unittest.main()
