"""Unit tests for submission/reranker.py, submission/reranker_model.json, and scripts/train_reranker.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submission import reranker, schema_validator  # noqa: E402


SAMPLE_SCHEMA = [
    {
        "name": "architect",
        "columns": [
            {"name": "id", "type": "TEXT", "pk": 1},
            {"name": "name", "type": "TEXT", "pk": 0},
        ],
        "foreign_keys": [],
    },
    {
        "name": "bridge",
        "columns": [
            {"name": "id", "type": "INT", "pk": 1},
            {"name": "architect_id", "type": "INT", "pk": 0},
            {"name": "name", "type": "TEXT", "pk": 0},
        ],
        "foreign_keys": [{"from": "architect_id", "table": "architect", "to": "id"}],
    },
    {
        "name": "Customers",
        "columns": [
            {"name": "customer_id", "type": "INTEGER", "pk": 1},
            {"name": "customer_name", "type": "VARCHAR(80)", "pk": 0},
        ],
        "foreign_keys": [],
    },
    {
        "name": "Orders",
        "columns": [
            {"name": "order_id", "type": "INTEGER", "pk": 1},
            {"name": "customer_id", "type": "INTEGER", "pk": 0},
            {"name": "status", "type": "VARCHAR(20)", "pk": 0},
        ],
        "foreign_keys": [{"from": "customer_id", "table": "Customers", "to": "customer_id"}],
    },
    {
        "name": "Products",
        "columns": [
            {"name": "product_id", "type": "INTEGER", "pk": 1},
            {"name": "product_name", "type": "VARCHAR(80)", "pk": 0},
        ],
        "foreign_keys": [],
    },
]


class RerankerTests(unittest.TestCase):
    def test_no_heavy_runtime_imports(self):
        for banned in ("numpy", "scipy", "sklearn", "torch", "transformers", "peft"):
            self.assertNotIn(banned, sys.modules, f"Banned heavy module imported: {banned}")

    def test_shared_api_signature_and_schema_traps(self):
        catalog = schema_validator.SchemaCatalog(SAMPLE_SCHEMA)
        # Valid Spider INT-vs-TEXT declared FK must NOT trigger type_incompat_nonfk!
        fk_sql = "SELECT a.name FROM architect a JOIN bridge b ON a.id = b.architect_id"
        feats_fk = reranker.extract_candidate_features(
            fk_sql,
            feedback={"ok": True, "matches_example": True, "columns": ["name"], "rows": [["Zaha"]], "row_count": 1},
            example={"columns": ["name"], "rows": [["Zaha"]], "row_count": 1},
            question="List architect names with bridges.",
            schema_catalog=catalog,
            canonical_votes=3,
            total_hint_votes=4,
            is_original=False,
            is_hint=True,
            repair_hops=0,
            edit_sim_to_issue=0.8,
            min_passing_joins=1,
        )
        self.assertEqual(feats_fk["schema_type_incompat_nonfk"], 0.0)
        self.assertEqual(feats_fk["schema_suspicious_nonfk"], 0.0)
        self.assertEqual(feats_fk["schema_clean_joins"], 1.0)
        self.assertEqual(feats_fk["matches_informative_example"], 1.0)
        self.assertEqual(feats_fk["extra_joins_over_min"], 0.0)

        # Invalid non-FK INT=VARCHAR join & distinct-entity-ID join MUST be flagged!
        bad_type_sql = "SELECT c.customer_name FROM Customers c JOIN Orders o ON c.customer_id = o.status"
        feats_bad = reranker.extract_candidate_features(
            bad_type_sql,
            feedback={"ok": True, "matches_example": True, "columns": ["customer_name"], "rows": [], "row_count": 0},
            example={"columns": ["customer_name"], "rows": [], "row_count": 0},
            question="Find customers with orders.",
            schema_catalog=SAMPLE_SCHEMA,  # also test passing raw schema list
            canonical_votes=1,
            total_hint_votes=4,
            min_passing_joins=0,
        )
        self.assertEqual(feats_bad["schema_type_incompat_nonfk"], 1.0)
        self.assertEqual(feats_bad["schema_suspicious_nonfk"], 1.0)
        self.assertEqual(feats_bad["matches_empty_example"], 1.0)
        self.assertEqual(feats_bad["extra_joins_over_min"], 1.0)

    def test_excol_order_reversed_and_agg_mismatch(self):
        # Empty public DB with reversed columns: example['columns'] reveals reversal!
        rev_sql = "SELECT c.customer_name, COUNT(*) FROM Customers c GROUP BY c.customer_name"
        f_rev = reranker.extract_candidate_features(
            rev_sql,
            feedback={"ok": True, "matches_example": True, "columns": ["customer_name", "COUNT(*)"], "rows": [], "row_count": 0},
            example={"columns": ["count(*)", "customer_name"], "rows": [], "row_count": 0},
            question="Count customers per name.",
        )
        self.assertEqual(f_rev["excol_order_reversed"], 1.0)
        self.assertEqual(f_rev["excol_agg_match"], 1.0)

        aligned_sql = "SELECT COUNT(*), c.customer_name FROM Customers c GROUP BY c.customer_name"
        f_ok = reranker.extract_candidate_features(
            aligned_sql,
            feedback={"ok": True, "matches_example": True, "columns": ["COUNT(*)", "customer_name"], "rows": [], "row_count": 0},
            example={"columns": ["count(*)", "customer_name"], "rows": [], "row_count": 0},
            question="Count customers per name.",
        )
        self.assertEqual(f_ok["excol_order_reversed"], 0.0)
        self.assertGreater(f_ok["excol_order_aligned"], f_rev["excol_order_aligned"])

        # Missing aggregate hinted by example['columns']
        no_agg_sql = "SELECT customer_id FROM Orders"
        f_no_agg = reranker.extract_candidate_features(
            no_agg_sql,
            feedback={"ok": True, "matches_example": False, "columns": ["customer_id"], "rows": [[1]], "row_count": 1},
            example={"columns": ["count(DISTINCT customer_id)"], "rows": [[1]], "row_count": 1},
            question="How many distinct customers ordered?",
        )
        self.assertEqual(f_no_agg["excol_agg_mismatch"], 1.0)
        self.assertEqual(f_no_agg["excol_distinct_agg_mismatch"], 1.0)

    def test_distinct_split_and_ordered_signal(self):
        # Single-table non-empty spurious DISTINCT vs 1-to-many JOIN DISTINCT vs empty-pub DISTINCT
        q = "List customer names."
        ex_nonempty = {"columns": ["customer_name"], "rows": [["Alice"]], "row_count": 1, "ordered": True}
        fb_pass = {"ok": True, "matches_example": True, "columns": ["customer_name"], "rows": [["Alice"]], "row_count": 1}

        f_single = reranker.extract_candidate_features(
            "SELECT DISTINCT customer_name FROM Customers",
            feedback=fb_pass,
            example=ex_nonempty,
            question=q,
        )
        self.assertEqual(f_single["spurious_distinct_single_table_nonempty"], 1.0)
        self.assertEqual(f_single["spurious_distinct_with_join"], 0.0)
        self.assertEqual(f_single["ordered_true_missing_order_single"], 1.0)
        self.assertEqual(f_single["ordered_true_missing_order_multirow"], 0.0)

        ex_multirow = {
            "columns": ["customer_name"],
            "rows": [["Alice"], ["Bob"]],
            "row_count": 2,
            "ordered": True,
        }
        f_multi = reranker.extract_candidate_features(
            "SELECT customer_name FROM Customers",
            feedback=fb_pass,
            example=ex_multirow,
            question=q,
        )
        self.assertEqual(f_multi["ordered_true_missing_order_multirow"], 1.0)
        self.assertEqual(f_multi["ordered_true_missing_order_single"], 0.0)

        f_join = reranker.extract_candidate_features(
            "SELECT DISTINCT c.customer_name FROM Customers c JOIN Orders o ON c.customer_id = o.customer_id ORDER BY c.customer_name",
            feedback=fb_pass,
            example=ex_nonempty,
            question=q,
        )
        self.assertEqual(f_join["spurious_distinct_single_table_nonempty"], 0.0)
        self.assertEqual(f_join["spurious_distinct_with_join"], 1.0)
        self.assertEqual(f_join["ordered_true_has_order"], 1.0)

        ex_empty = {"columns": ["customer_name"], "rows": [], "row_count": 0}
        f_empty = reranker.extract_candidate_features(
            "SELECT DISTINCT customer_name FROM Customers",
            feedback={"ok": True, "matches_example": True, "columns": ["customer_name"], "rows": [], "row_count": 0},
            example=ex_empty,
            question=q,
            ordered=False,
        )
        self.assertEqual(f_empty["distinct_on_empty_pub"], 1.0)
        self.assertEqual(f_empty["spurious_distinct_single_table_nonempty"], 0.0)

    def test_model_loading_fallback_and_validation(self):
        # Sibling trained model must exist, be pure JSON, and carry zero-leakage metadata.
        model = reranker.load_reranker_model()
        self.assertIn("weights", model)
        self.assertGreater(len(model["weights"]), 20)
        self.assertEqual(model["meta"]["pool_stats"]["validation_id_overlap"], 0)
        self.assertEqual(model["meta"]["pool_stats"]["validation_db_overlap"], 0)
        self.assertEqual(model["meta"]["pool_stats"]["test_id_overlap"], 0)
        self.assertEqual(model["meta"]["pool_stats"]["test_db_overlap"], 0)

        # Missing path cleanly falls back to DEFAULT_WEIGHTS.
        with tempfile.TemporaryDirectory() as tmp:
            fb_model = reranker.load_reranker_model(Path(tmp) / "does_not_exist.json")
            self.assertEqual(fb_model["version"], "fallback-heuristic-v1")
            self.assertEqual(fb_model["weights"]["matches_example"], reranker.DEFAULT_WEIGHTS["matches_example"])

            # Invalid boolean or non-finite bias must be rejected.
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps({"bias": True, "weights": {"exec_ok": 1.0}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                reranker.load_reranker_model(bad_path)

            nan_path = Path(tmp) / "nan_bias.json"
            nan_path.write_text('{"bias": NaN, "weights": {"exec_ok": 1.0}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                reranker.load_reranker_model(nan_path)

    def test_select_best_candidate_and_tie_breaking(self):
        with self.assertRaises(ValueError):
            reranker.select_best_candidate([])

        model = reranker.load_reranker_model()
        ex = {"columns": ["count(*)", "customer_name"], "rows": [], "row_count": 0}
        fb_rev = {"ok": True, "matches_example": True, "columns": ["customer_name", "COUNT(*)"], "rows": [], "row_count": 0}
        fb_ok = {"ok": True, "matches_example": True, "columns": ["COUNT(*)", "customer_name"], "rows": [], "row_count": 0}

        sql_rev = "SELECT customer_name, COUNT(*) FROM Customers GROUP BY customer_name"
        sql_ok = "SELECT COUNT(*), customer_name FROM Customers GROUP BY customer_name"
        cands = [
            {
                "sql": sql_rev,
                "features": reranker.extract_candidate_features(
                    sql_rev, feedback=fb_rev, example=ex, question="Count customers by name."
                ),
            },
            {
                "sql": sql_ok,
                "features": reranker.extract_candidate_features(
                    sql_ok, feedback=fb_ok, example=ex, question="Count customers by name."
                ),
            },
        ]
        chosen = reranker.select_best_candidate(cands, model=model)
        self.assertEqual(chosen["sql"], sql_ok)

        # Mixed tie_key (None vs tuple) must not raise TypeError.
        tied = [
            {"sql": "SELECT 1", "features": {"exec_ok": 1.0}},
            {"sql": "SELECT 2", "features": {"exec_ok": 1.0}, "tie_key": (1, 0)},
        ]
        picked = reranker.select_best_candidate(tied, model={"bias": 0.0, "weights": {"exec_ok": 1.0}})
        self.assertEqual(picked["sql"], "SELECT 2")

    def test_trainer_db_disjoint_folds_and_bradley_terry_solver(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import train_reranker  # noqa: E402

        # DB-disjoint 5-fold CV check
        fake_eps = [{"db_id": f"db_{i % 12}"} for i in range(60)]
        folds = train_reranker.make_db_disjoint_folds(fake_eps, n_folds=5)
        self.assertEqual(len(folds), 60)
        db_folds: dict[str, set[int]] = {}
        for ep, fl in zip(fake_eps, folds):
            db_folds.setdefault(ep["db_id"], set()).add(fl)
        for db, fset in db_folds.items():
            self.assertEqual(len(fset), 1, f"DB {db} appeared in multiple folds: {fset}")

        # Separable synthetic Bradley-Terry test
        fnames = ("good", "bad")
        pairs = [([1.0, -1.0], 1.0), ([1.0, 0.0], 1.0), ([0.0, -1.0], 1.0)]
        w = train_reranker.fit_bradley_terry(pairs, fnames, l2=0.5)
        self.assertGreater(w["good"], 0.3)
        self.assertLess(w["bad"], -0.3)

    def test_v5_lexical_col_and_unmentioned_literal_features(self):
        # q_col_lexical_overlap: excludes PK & JOIN ON cols; evaluates remaining non-key columns.
        ps_schema = [
            {
                "name": "Products",
                "columns": [
                    {"name": "product_id", "type": "INTEGER", "pk": 1},
                    {"name": "product_name", "type": "TEXT", "pk": 0},
                ],
                "foreign_keys": [],
            },
            {
                "name": "Product_Suppliers",
                "columns": [
                    {"name": "product_id", "type": "INTEGER", "pk": 1},
                    {"name": "supplier_id", "type": "INTEGER", "pk": 2},
                    {"name": "total_amount_purchased", "type": "VARCHAR(80)", "pk": 0},
                    {"name": "total_value_purchased", "type": "DECIMAL(19,4)", "pk": 0},
                ],
                "foreign_keys": [
                    {"from": "product_id", "table": "Products", "to": "product_id"},
                ],
            },
        ]
        q_ps = "Find suppliers whose average amount purchased is above 50000."
        f_good_col = reranker.extract_candidate_features(
            "SELECT ps.supplier_id FROM Product_Suppliers ps JOIN Products p ON ps.product_id = p.product_id "
            "GROUP BY ps.supplier_id HAVING AVG(ps.total_amount_purchased) > 50000",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["supplier_id"], "rows": [[1]], "row_count": 1},
            question=q_ps,
            schema_catalog=ps_schema,
        )
        self.assertEqual(f_good_col["q_col_lexical_overlap"], 1.0)

        # has_unmentioned_str_literal: flags >=4-char literals absent from Q (not fooled by 'of'), spares mentioned/camelCase/dates.
        f_hall = reranker.extract_candidate_features(
            "SELECT r.ResName FROM Restaurant r WHERE r.ResTypeName = 'Type of Restaurant'",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["ResName"], "rows": [], "row_count": 0},
            question="What is the score of Subway?",
        )
        self.assertEqual(f_hall["has_unmentioned_str_literal"], 1.0)

        f_camel = reranker.extract_candidate_features(
            "SELECT Title FROM Songs WHERE Type = 'BackVocal' AND Year = '2020-01-01' AND Country = 'USA'",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["Title"], "rows": [], "row_count": 0},
            question="What are the songs with back vocals?",
        )
        self.assertEqual(f_camel["has_unmentioned_str_literal"], 0.0)

        # Backward compatibility: scoring with an older model lacking new keys must work cleanly.
        model = reranker.load_reranker_model()
        score = reranker.score_candidate(f_hall, model=model)
        self.assertIsInstance(score, float)

    def test_v6_features_ast_negation_and_model_load(self):
        # 1. exact_excol_agg_match distinguishes COUNT(*) from COUNT(DISTINCT col) when excol == ['count(*)']
        f_star = reranker.extract_candidate_features(
            "SELECT COUNT(*) FROM Ref_Tbl",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["count(*)"], "rows": [[5]], "row_count": 1},
            question="How many ref rows?",
        )
        f_dist = reranker.extract_candidate_features(
            "SELECT COUNT(DISTINCT id) FROM Fact_Tbl",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["count(*)"], "rows": [[5]], "row_count": 1},
            question="How many ref rows?",
        )
        self.assertEqual(f_star["exact_excol_agg_match"], 1.0)
        self.assertEqual(f_dist["exact_excol_agg_match"], 0.0)

        # 2. has_is_not_null_no_cue flags unprompted IS NOT NULL only when Q lacks nullness cue
        f_inn_nocue = reranker.extract_candidate_features(
            "SELECT COUNT(*) FROM chips WHERE WiFi IS NOT NULL",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["count(*)"], "rows": [[5]], "row_count": 1},
            question="How many chips have wifi?",
        )
        f_inn_cue = reranker.extract_candidate_features(
            "SELECT COUNT(*) FROM chips WHERE WiFi IS NOT NULL",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["count(*)"], "rows": [[5]], "row_count": 1},
            question="How many chips have non-null wifi?",
        )
        self.assertEqual(f_inn_nocue["has_is_not_null_no_cue"], 1.0)
        self.assertEqual(f_inn_cue["has_is_not_null_no_cue"], 0.0)

        # 3. AST negation_setop_aligned handles sqlglot-rendered NOT col IN (...)
        f_not_in = reranker.extract_candidate_features(
            "SELECT name FROM Sailors WHERE NOT sid IN (SELECT sid FROM Reserves)",
            feedback={"ok": True, "matches_example": True},
            example={"columns": ["name"], "rows": [], "row_count": 0},
            question="List sailors who have not reserved any boat.",
        )
        self.assertEqual(f_not_in["negation_setop_aligned"], 1.0)

        # 4. models/reranker_v6.json loads cleanly with expected feature directions
        v6_path = ROOT / "models" / "reranker_v6.json"
        if v6_path.is_file():
            v6_model = reranker.load_reranker_model(v6_path)
            self.assertGreater(v6_model["weights"]["exact_excol_agg_match"], 0.0)
            self.assertLess(v6_model["weights"]["has_is_not_null_no_cue"], 0.0)

    def test_sibling_dir_fallback_for_relative_reranker_path(self):
        import os

        sub_v6 = ROOT / "submission" / "reranker_v6.json"
        self.assertTrue(sub_v6.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                loaded = reranker.load_reranker_model("models/reranker_v6.json")
            finally:
                os.chdir(old_cwd)
        self.assertNotEqual(loaded["version"], "fallback-heuristic-v1")
        self.assertGreater(loaded["weights"]["exact_excol_agg_match"], 0.0)
        self.assertLess(loaded["weights"]["has_is_not_null_no_cue"], 0.0)


if __name__ == "__main__":
    unittest.main()
