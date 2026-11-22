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

    def test_zero_heavy_runtime_imports(self):
        forbidden = {"numpy", "scipy", "sklearn", "torch", "pickle"}
        loaded = forbidden & set(sys.modules.keys())
        self.assertEqual(loaded, set(), f"Forbidden heavy modules imported: {loaded}")


if __name__ == "__main__":
    unittest.main()
