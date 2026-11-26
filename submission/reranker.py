"""Pure-Python learned pairwise reranker for QueryMend SQL repair candidates.

Strictly Python stdlib + sqlglot (ZERO numpy/scipy/sklearn/torch runtime imports;
JSON weights only — no pickle). Designed to stay well within the Linux
`ulimit -v 2097152` (2 GiB virtual address space) budget and generalize to
unseen databases.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import itertools
import json
import math
from pathlib import Path
import re
from typing import Any

from sqlglot import exp

try:
    from . import repairs_v2, schema_validator, sql_canon
except ImportError:
    import repairs_v2
    import schema_validator
    import sql_canon


_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_DEFAULT_MODEL_PATH = Path(__file__).resolve().with_name("reranker_model.json")

_WORD_RE = re.compile(r"[a-z0-9]+")
_DISTINCT_CUE_RE = re.compile(r"\b(distinct|unique|different)\b", re.I)
_NEGATION_CUE_RE = re.compile(
    r"\b(never|not|without|no\s+\w+|neither|none|except|excluding)\b", re.I
)
_NULL_CUE_RE = re.compile(
    r"\b(null|missing|empty|unknown|non-null|none|blank|available|recorded)\b", re.I
)
_BOTH_CUE_RE = re.compile(r"\bboth\b.*\band\b", re.I)
_SUPERLATIVE_CUE_RE = re.compile(
    r"\b(most|least|highest|lowest|oldest|youngest|largest|smallest|"
    r"maximum|minimum|max|min|top\s+\d+|first|last|fewest|greatest|newest|earliest|latest)\b",
    re.I,
)
_SUBSTR_CUE_RE = re.compile(
    r"\b(contain|contains|containing|include|includes|including|substring|"
    r"start|starts|starting|begin|begins|end|ends|ending|letter|character|char|word|like|match)\b",
    re.I,
)

# Conservative domain-agnostic fallback weights used if reranker_model.json is missing.
DEFAULT_WEIGHTS: dict[str, float] = {
    "exec_ok": 2.0,
    "matches_example": 3.0,
    "matches_informative_example": 4.0,
    "matches_empty_example": 0.5,
    "matches_zero_scalar": 0.5,
    "nonempty_output": 0.3,
    "width_match": 1.2,
    "row_count_match": 0.6,
    "row_overlap_jaccard": 1.0,
    "row_col_perm_match": 0.5,
    "row_order_only_mismatch": 0.5,
    "excol_agg_match": 1.2,
    "exact_excol_agg_match": 0.0,
    "excol_agg_mismatch": -2.5,
    "excol_distinct_agg_mismatch": -1.5,
    "excol_order_aligned": 1.2,
    "excol_order_reversed": -2.0,
    "excol_name_coverage": 0.8,
    "ordered_true_has_order": 0.8,
    "ordered_true_missing_order_multirow": -1.5,
    "ordered_true_missing_order_single": -0.3,
    "spurious_order_no_limit": -0.4,
    "schema_hard_error": -3.5,
    "schema_tautology_join": -3.0,
    "schema_type_incompat_nonfk": -2.5,
    "schema_suspicious_nonfk": -2.0,
    "schema_clean_joins": 0.3,
    "extra_joins_over_min": -0.9,
    "has_extra_joins_over_min": -0.6,
    "join_count_norm": -0.2,
    "has_left_join": -0.2,
    "has_left_join_on_empty_ex": -0.6,
    "distinct_with_cue": 0.6,
    "spurious_distinct_single_table_nonempty": -0.8,
    "spurious_distinct_with_join": -0.15,
    "distinct_on_empty_pub": -0.1,
    "q_table_lexical_overlap": 0.6,
    "q_col_lexical_overlap": 0.0,
    "negation_setop_aligned": 0.5,
    "both_intersect_aligned": 0.5,
    "superlative_limit1_aligned": 0.3,
    "has_like_without_substr_cue": -0.6,
    "has_casefold_lower": 0.25,
    "has_unmentioned_str_literal": 0.0,
    "has_is_not_null_no_cue": 0.0,
    "vote_fraction": 1.2,
    "has_hint_consensus": 0.6,
    "is_original": 0.1,
    "is_hint": 0.4,
    "is_repaired": 0.1,
    "repair_hops_norm": -0.15,
    "edit_sim_to_issue": 0.2,
}

FEATURE_NAMES: tuple[str, ...] = tuple(DEFAULT_WEIGHTS.keys())


def _singularize(word: str) -> str:
    w = (word or "").lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("ses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _ident_tokens(text: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text or "")
    return {_singularize(t) for t in _WORD_RE.findall(spaced.lower()) if len(t) > 1}


def _norm_cell(cell: Any) -> tuple[str, str]:
    if cell is None:
        return ("null", "")
    if isinstance(cell, bool):
        return ("number", "1" if cell else "0")
    if isinstance(cell, (int, float)):
        if isinstance(cell, float) and not math.isfinite(cell):
            return ("text", str(cell))
        num = str(cell) if isinstance(cell, int) else format(round(cell, 6), ".6f")
        if "." in num:
            num = num.rstrip("0").rstrip(".")
        return ("number", "0" if num == "-0" else num)
    return ("text", str(cell))


def _norm_row(row: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(row, (list, tuple)):
        return (_norm_cell(row),)
    return tuple(_norm_cell(c) for c in row)


def _row_multiset_jaccard(fb_rows: list[Any], ex_rows: list[Any]) -> float:
    if not fb_rows or not ex_rows:
        return 0.0
    c1 = Counter(_norm_row(r) for r in fb_rows)
    c2 = Counter(_norm_row(r) for r in ex_rows)
    inter = sum((c1 & c2).values())
    union = sum((c1 | c2).values())
    return float(inter) / float(union) if union > 0 else 0.0


def _excol_features(
    proj_sigs: list[dict[str, Any]],
    ex_cols: list[str],
    sql_lower: str,
) -> dict[str, float]:
    out = {
        "excol_agg_match": 0.0,
        "exact_excol_agg_match": 0.0,
        "excol_agg_mismatch": 0.0,
        "excol_distinct_agg_mismatch": 0.0,
        "excol_order_aligned": 0.0,
        "excol_order_reversed": 0.0,
        "excol_name_coverage": 0.0,
    }
    if not ex_cols:
        return out

    ex_specs = [repairs_v2.parse_example_column_spec(c) for c in ex_cols]
    ex_aggs = Counter(s["agg"] for s in ex_specs if s["agg"])
    sql_aggs = Counter(s["agg"] for s in proj_sigs if s.get("agg"))
    if ex_aggs:
        if sql_aggs == ex_aggs:
            out["excol_agg_match"] = 1.0
        else:
            out["excol_agg_mismatch"] = 1.0
    if any(s["distinct"] for s in ex_specs):
        has_distinct_agg = any(s.get("is_distinct_agg") for s in proj_sigs)
        if not has_distinct_agg and "distinct" not in sql_lower:
            out["excol_distinct_agg_mismatch"] = 1.0

    if not proj_sigs:
        return out

    if ex_aggs and len(proj_sigs) == len(ex_specs):
        if all(
            sp["agg"] == sg.get("agg")
            and bool(sp["distinct"]) == bool(sg.get("is_distinct_agg"))
            and (not sp["is_star"] or sg.get("column") == "*")
            for sp, sg in zip(ex_specs, proj_sigs)
        ):
            out["exact_excol_agg_match"] = 1.0

    # Position-by-position alignment score normalized to [0, 1]
    def _pair_aligned(ps: dict[str, Any], cs: dict[str, Any]) -> float:
        p_agg = ps.get("agg")
        c_agg = cs.get("agg")
        if c_agg:
            if p_agg == c_agg:
                if cs.get("is_star") or not cs.get("inner_norm"):
                    return 1.0
                p_col = re.sub(r"[^a-z0-9]", "", (ps.get("column") or "").lower())
                if p_col == cs["inner_norm"]:
                    return 1.0
                return 0.75
            return 0.0
        if p_agg is not None:
            return 0.0
        p_col = re.sub(r"[^a-z0-9]", "", (ps.get("column") or "").lower())
        p_alias = re.sub(r"[^a-z0-9]", "", (ps.get("alias") or "").lower())
        c_norm = cs.get("norm") or ""
        c_inner = cs.get("inner_norm") or ""
        if c_inner and p_col == c_inner:
            return 1.0
        if c_norm and p_col == c_norm:
            return 1.0
        if c_inner and p_alias == c_inner:
            return 0.85
        if c_norm and p_alias == c_norm:
            return 0.85
        # Token overlap fallback
        p_toks = _ident_tokens(ps.get("column") or ps.get("alias") or "")
        c_toks = _ident_tokens(cs.get("inner_col") or cs.get("raw") or "")
        if p_toks and c_toks:
            inter = len(p_toks & c_toks)
            if inter:
                return 0.5 * inter / max(len(p_toks), len(c_toks))
        return 0.0

    k = len(ex_specs)
    n = len(proj_sigs)
    min_len = min(n, k)
    id_scores = [_pair_aligned(proj_sigs[i], ex_specs[i]) for i in range(min_len)]
    out["excol_order_aligned"] = sum(id_scores) / float(k)

    # Check if a permutation strictly improves alignment when n == k in [2..5]
    if n == k and 2 <= k <= 5:
        id_sum = sum(id_scores)
        best_sum = id_sum
        best_perm: tuple[int, ...] | None = None
        for perm in itertools.permutations(range(k)):
            if perm == tuple(range(k)):
                continue
            sc = sum(_pair_aligned(proj_sigs[perm[j]], ex_specs[j]) for j in range(k))
            if sc > best_sum + 1e-6:
                best_sum = sc
                best_perm = perm
        if best_perm is not None:
            out["excol_order_reversed"] = 1.0

    # Underlying non-aggregate column-name coverage (catches `Id AS Campus` vs `Campus`)
    plain_specs = [cs for cs in ex_specs if not cs.get("agg") and cs.get("inner_norm")]
    if plain_specs:
        sql_plain_cols = {
            re.sub(r"[^a-z0-9]", "", (ps.get("column") or "").lower())
            for ps in proj_sigs
            if not ps.get("agg") and ps.get("column")
        }
        matched = sum(1 for cs in plain_specs if cs["inner_norm"] in sql_plain_cols)
        out["excol_name_coverage"] = float(matched) / float(len(plain_specs))
    elif ex_aggs and out["excol_agg_match"] > 0.5:
        out["excol_name_coverage"] = 1.0

    return out


def _as_catalog(schema_catalog: Any) -> schema_validator.SchemaCatalog | None:
    if schema_catalog is None:
        return None
    if isinstance(schema_catalog, schema_validator.SchemaCatalog):
        return schema_catalog
    if isinstance(schema_catalog, list):
        return schema_validator.SchemaCatalog(schema_catalog)
    return None


def compute_edit_similarity(sql_a: str, sql_b: str) -> float:
    """Helper for computing normalized canonical edit similarity in [0, 1]."""
    ca = sql_canon.canonical_identity(sql_a or "")
    cb = sql_canon.canonical_identity(sql_b or "")
    if not ca and not cb:
        return 1.0
    if not ca or not cb:
        return 0.0
    return float(SequenceMatcher(None, ca, cb).ratio())


def extract_candidate_features(
    sql: str,
    *,
    feedback: dict[str, Any] | None,
    example: dict[str, Any] | None,
    question: str,
    schema_catalog: Any = None,
    canonical_votes: int = 1,
    total_hint_votes: int = 4,
    is_original: bool = False,
    is_hint: bool = False,
    repair_hops: int = 0,
    edit_sim_to_issue: float = 1.0,
    min_passing_joins: int | None = None,
    ordered: bool | None = None,
) -> dict[str, float]:
    """Extract pure-Python numeric features for a single SQL candidate."""
    fb = feedback or {}
    ex = example or {}
    q = question or ""

    # Allow callers to supply `ordered` either as kwarg or embedded inside `example`.
    eff_ordered: bool | None = ordered
    if eff_ordered is None and "ordered" in ex and ex["ordered"] is not None:
        eff_ordered = bool(ex["ordered"])

    tree = sql_canon.parse_query(sql)
    ast_feat = sql_canon.extract_ast_features(tree if tree is not None else sql)
    sql_lower = (sql or "").lower()

    ok = bool(fb.get("ok"))
    matches_example = bool(fb.get("matches_example")) if ok else False

    ex_cols = list(ex.get("columns") or [])
    ex_rows = list(ex.get("rows") or [])
    ex_rc = ex.get("row_count", len(ex_rows))
    example_is_empty = ex_rc == 0
    example_is_zero_scalar = (
        ex_rc == 1
        and len(ex_rows) == 1
        and len(ex_rows[0]) == 1
        and ex_rows[0][0] in (0, 0.0, None, "")
    )
    informative_ex = not (example_is_empty or example_is_zero_scalar)

    fb_cols = list(fb.get("columns") or [])
    fb_rows = list(fb.get("rows") or [])
    fb_rc = fb.get("row_count", len(fb_rows)) if ok else 0

    diff = repairs_v2.classify_feedback_diff(
        fb, ex, ordered=bool(eff_ordered) if eff_ordered is not None else False, sql=sql
    )

    # 1. Execution & public-example fidelity
    feats: dict[str, float] = {k: 0.0 for k in FEATURE_NAMES}
    feats["exec_ok"] = 1.0 if ok else 0.0
    feats["matches_example"] = 1.0 if matches_example else 0.0
    feats["matches_informative_example"] = 1.0 if (matches_example and informative_ex) else 0.0
    feats["matches_empty_example"] = 1.0 if (matches_example and example_is_empty) else 0.0
    feats["matches_zero_scalar"] = 1.0 if (matches_example and example_is_zero_scalar) else 0.0
    feats["nonempty_output"] = 1.0 if (ok and fb_rc > 0) else 0.0
    feats["width_match"] = 1.0 if (ok and ex_cols and len(fb_cols) == len(ex_cols)) else 0.0
    feats["row_count_match"] = 1.0 if (ok and fb_rc == ex_rc) else 0.0
    feats["row_overlap_jaccard"] = (
        1.0
        if matches_example
        else (_row_multiset_jaccard(fb_rows, ex_rows) if ok and fb_rows and ex_rows else 0.0)
    )
    feats["row_col_perm_match"] = 1.0 if diff.get("col_permutation") else 0.0
    feats["row_order_only_mismatch"] = 1.0 if diff.get("order_mismatch") else 0.0

    # 2. example['columns'] structural alignment
    excol_f = _excol_features(ast_feat.get("projection_signatures") or [], ex_cols, sql_lower)
    feats.update(excol_f)

    # 3. ordered flag alignment (separate multi-row/empty ordered=True tasks, where missing
    #    ORDER BY is a true bug, from 1-row ordered=True tasks where MAX/MIN subqueries match).
    has_order = bool(ast_feat.get("has_order_by"))
    has_limit = bool(ast_feat.get("has_limit"))
    if eff_ordered is True:
        if has_order:
            feats["ordered_true_has_order"] = 1.0
        elif ex_rc == 1:
            feats["ordered_true_missing_order_single"] = 1.0
        else:
            feats["ordered_true_missing_order_multirow"] = 1.0
    elif eff_ordered is False:
        if has_order and not has_limit:
            feats["spurious_order_no_limit"] = 1.0

    # 4. Schema & join sanity (respecting #11: non-FK type mismatch only!)
    join_count = int(ast_feat.get("join_count") or 0)
    catalog = _as_catalog(schema_catalog)
    if catalog is not None and tree is not None:
        sval = schema_validator.validate_sql_against_schema(sql, catalog)
        counts = sval.get("counts") or {}
        feats["schema_hard_error"] = 1.0 if sval.get("has_hard_error") else 0.0
        feats["schema_tautology_join"] = 1.0 if counts.get("tautology_join", 0) > 0 else 0.0
        feats["schema_type_incompat_nonfk"] = (
            1.0 if counts.get("type_incompatible_join", 0) > 0 else 0.0
        )
        feats["schema_suspicious_nonfk"] = (
            1.0 if counts.get("suspicious_non_fk_join", 0) > 0 else 0.0
        )
        if join_count > 0 and not sval.get("has_join_defect") and not sval.get("has_hard_error"):
            feats["schema_clean_joins"] = 1.0

    # 5. Join parsimony & complexity
    if min_passing_joins is not None:
        extra = max(0, join_count - int(min_passing_joins))
        feats["extra_joins_over_min"] = float(min(extra, 3))
        feats["has_extra_joins_over_min"] = 1.0 if extra > 0 else 0.0
    feats["join_count_norm"] = float(min(join_count, 5)) / 5.0
    has_left = bool(ast_feat.get("has_left_join"))
    feats["has_left_join"] = 1.0 if has_left else 0.0
    feats["has_left_join_on_empty_ex"] = 1.0 if (has_left and example_is_empty) else 0.0

    # 6. Question-to-SQL semantic alignment (domain-agnostic)
    has_distinct = bool(ast_feat.get("has_distinct"))
    has_distinct_cue = bool(_DISTINCT_CUE_RE.search(q))
    if has_distinct and has_distinct_cue:
        feats["distinct_with_cue"] = 1.0
    elif has_distinct and not has_distinct_cue:
        if example_is_empty:
            feats["distinct_on_empty_pub"] = 1.0
        elif join_count == 0:
            feats["spurious_distinct_single_table_nonempty"] = 1.0
        else:
            feats["spurious_distinct_with_join"] = 1.0

    q_tokens = _ident_tokens(q)
    tables = list(ast_feat.get("table_list") or [])
    if tables and q_tokens:
        covered = 0
        for tname in tables:
            ttoks = _ident_tokens(tname)
            if ttoks & q_tokens:
                covered += 1
        feats["q_table_lexical_overlap"] = float(covered) / float(len(tables))

    if tree is not None and q_tokens:
        unique_cols: dict[tuple[str, str], str] = {}
        for sel in tree.find_all(exp.Select):
            scope_tables = repairs_v2._scope_tables(sel)
            select_aliases = {
                e.alias.casefold()
                for e in sel.expressions
                if isinstance(e, exp.Alias) and e.alias
            }
            for col in repairs_v2._direct_columns_outside_joins(sel):
                if isinstance(col.this, exp.Star):
                    continue
                if not col.table and col.name.casefold() in select_aliases:
                    cur = col.parent
                    in_post = False
                    while cur is not None and cur is not sel:
                        if isinstance(cur, (exp.Order, exp.Group, exp.Having)):
                            in_post = True
                            break
                        cur = cur.parent
                    if in_post:
                        continue
                if schema_validator._looks_like_key_col(col.name):
                    continue
                owner_tbl = ""
                if catalog is not None and scope_tables:
                    resolved = repairs_v2._resolve_select_column_table(col, scope_tables, catalog)
                    if resolved:
                        owner_tbl = resolved.casefold()
                        cinfo = catalog.get_column(resolved, col.name)
                        if cinfo is not None and cinfo["is_pk"]:
                            continue
                key = (owner_tbl or (col.table or "").casefold(), col.name.casefold())
                unique_cols.setdefault(key, col.name)
        if unique_cols:
            col_covered = sum(1 for cname in unique_cols.values() if _ident_tokens(cname) & q_tokens)
            feats["q_col_lexical_overlap"] = float(col_covered) / float(len(unique_cols))

    if _NEGATION_CUE_RE.search(q):
        is_except = ast_feat.get("set_op_kind") == "EXCEPT"
        has_not_in_or_exists = (
            any(isinstance(n.this, (exp.In, exp.Exists)) for n in tree.find_all(exp.Not))
            if tree is not None
            else bool(re.search(r"\bnot\s+(in|exists)\b", sql_lower))
        )
        if is_except or has_not_in_or_exists:
            feats["negation_setop_aligned"] = 1.0

    if _BOTH_CUE_RE.search(q):
        is_intersect = ast_feat.get("set_op_kind") == "INTERSECT"
        has_having_2 = bool(re.search(r"having\s+count\s*\([^)]*\)\s*(?:=|>=)\s*2\b", sql_lower))
        if is_intersect or has_having_2:
            feats["both_intersect_aligned"] = 1.0

    if _SUPERLATIVE_CUE_RE.search(q):
        has_lim1 = has_order and ast_feat.get("limit_value") == 1
        has_minmax = bool(re.search(r"\b(min|max)\s*\(", sql_lower))
        if has_lim1 or has_minmax:
            feats["superlative_limit1_aligned"] = 1.0

    if tree is not None:
        has_substr_like = False
        for lk in tree.find_all(exp.Like):
            lit = lk.expression
            if isinstance(lit, exp.Literal) and lit.is_string:
                val = str(lit.this or "")
                if val.startswith("%") and val.endswith("%"):
                    has_substr_like = True
                    break
        if has_substr_like and not _SUBSTR_CUE_RE.search(q):
            feats["has_like_without_substr_cue"] = 1.0

        has_lower = any(True for _ in tree.find_all(exp.Lower))
        feats["has_casefold_lower"] = 1.0 if has_lower else 0.0

        if q:
            q_low = q.lower()
            for lit in tree.find_all(exp.Literal):
                if not lit.is_string:
                    continue
                val = str(lit.this or "").strip()
                if len(val) < 4 or re.fullmatch(r"[\d:/.\-TZ,\s%]+", val):
                    continue
                spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", val)
                alpha_toks = [
                    w
                    for w in re.findall(r"[a-z]{3,}", spaced.lower())
                    if w not in {"true", "false", "yes", "no", "null", "none"}
                ]
                if not alpha_toks:
                    continue
                if all(
                    tok not in q_low
                    and _singularize(tok) not in q_tokens
                    and not (_ident_tokens(tok) & q_tokens)
                    for tok in alpha_toks
                ):
                    feats["has_unmentioned_str_literal"] = 1.0
                    break

        if not _NULL_CUE_RE.search(q):
            if any(isinstance(n.this, exp.Is) for n in tree.find_all(exp.Not)):
                feats["has_is_not_null_no_cue"] = 1.0

    # 7. Provenance & consensus
    denom = max(1, int(total_hint_votes))
    votes = max(0, int(canonical_votes))
    feats["vote_fraction"] = min(1.0, float(votes) / float(denom))
    feats["has_hint_consensus"] = 1.0 if votes >= 2 else 0.0
    feats["is_original"] = 1.0 if is_original else 0.0
    feats["is_hint"] = 1.0 if is_hint else 0.0
    feats["is_repaired"] = 1.0 if int(repair_hops) > 0 else 0.0
    feats["repair_hops_norm"] = float(min(max(0, int(repair_hops)), 3)) / 3.0
    feats["edit_sim_to_issue"] = max(0.0, min(1.0, float(edit_sim_to_issue)))

    return feats


def load_reranker_model(path: str | Path | None = None) -> dict[str, Any]:
    """Load JSON reranker weights (no pickle). Defaults to sibling reranker_model.json."""
    target = Path(path) if path is not None else _DEFAULT_MODEL_PATH
    if path is not None and not target.is_file() and not target.is_absolute() and target.name:
        sibling = _DEFAULT_MODEL_PATH.parent / target.name
        if sibling.is_file():
            target = sibling
    key = str(target.resolve())
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    if not target.is_file():
        fallback = {
            "version": "fallback-heuristic-v1",
            "bias": 0.0,
            "weights": dict(DEFAULT_WEIGHTS),
        }
        return fallback
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("weights"), dict):
        raise ValueError(f"Invalid reranker model JSON: {target}")
    weights = {
        str(k): float(v)
        for k, v in data["weights"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    }
    bias_val = data.get("bias", 0.0)
    if (
        isinstance(bias_val, bool)
        or not isinstance(bias_val, (int, float))
        or not math.isfinite(float(bias_val))
    ):
        raise ValueError(f"Invalid reranker model bias in {target}")
    model = {
        "version": str(data.get("version", "unknown")),
        "bias": float(bias_val),
        "weights": weights,
        "meta": data.get("meta", {}),
    }
    _MODEL_CACHE[key] = model
    return model


def score_candidate(features: dict[str, float], model: dict[str, Any] | None = None) -> float:
    """Compute scalar linear score for a candidate feature dict."""
    if model is None:
        model = load_reranker_model()
    weights = model.get("weights") if isinstance(model, dict) else None
    if not isinstance(weights, dict):
        weights = DEFAULT_WEIGHTS
    bias = float(model.get("bias", 0.0)) if isinstance(model, dict) else 0.0
    score = bias
    for name, value in (features or {}).items():
        w = weights.get(name)
        if w is not None:
            score += float(w) * float(value)
    return float(score)


def select_best_candidate(
    candidates: list[dict[str, Any]],
    model: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select the highest-scoring candidate from a non-empty list.

    Each candidate dict must have `'sql'` and `'features'`, with optional `'tie_key'`.
    Tie-breaking preserves stable deterministic preference:
    (rounded score, optional tie_key, matches_example, vote_fraction, is_original, -index).
    """
    if not candidates:
        raise ValueError("select_best_candidate requires a non-empty candidate list")
    active_model = load_reranker_model() if model is None else model

    best_item: dict[str, Any] | None = None
    best_key: tuple[Any, ...] | None = None
    for idx, cand in enumerate(candidates):
        feats = cand.get("features") or {}
        sc = score_candidate(feats, active_model)
        # Round to 1e-9 so floating-point noise doesn't invert exact ties.
        rounded = round(sc, 9)
        custom_tie = cand.get("tie_key")
        default_tie = (
            float(feats.get("matches_example", 0.0)),
            float(feats.get("vote_fraction", 0.0)),
            float(feats.get("is_original", 0.0)),
            -idx,
        )
        tie_part = (1, custom_tie) if custom_tie is not None else (0, default_tie)
        rank_key = (rounded, tie_part, -idx)
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_item = cand

    assert best_item is not None
    return best_item
