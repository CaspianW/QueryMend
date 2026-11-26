"""Feedback-diff defect classifier and composable pure-Python AST repair operators (v2).

Pure Python stdlib + sqlglot only. Every repair operator is a pure function that
returns validated, deduplicated SQLite candidate strings (<= 16,000 bytes).
"""
from __future__ import annotations

from collections import Counter
import itertools
import re
from typing import Any

from sqlglot import exp

try:
    from . import schema_validator, sql_canon
except ImportError:
    import schema_validator
    import sql_canon


_WORD_NUMERALS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_AGG_CLASSES = {
    "count": exp.Count,
    "avg": exp.Avg,
    "sum": exp.Sum,
    "min": exp.Min,
    "max": exp.Max,
}

_EX_AGG_RE = re.compile(
    r"^\s*(count|avg|sum|min|max|total)\s*\(\s*(distinct\s+)?(.*?)\s*\)\s*$",
    re.I,
)


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _norm_cell(cell: Any) -> tuple[str, str]:
    """Mirror mp3_sql.common.result_fingerprint cell normalization."""
    if cell is None:
        return ("null", "")
    if isinstance(cell, bool):
        return ("number", "1" if cell else "0")
    if isinstance(cell, (int, float)):
        number = str(cell) if isinstance(cell, int) else format(round(cell, 6), ".6f")
        if "." in number:
            number = number.rstrip("0").rstrip(".")
        return ("number", "0" if number == "-0" else number)
    return ("text", str(cell))


def _norm_row(row: list[Any] | tuple[Any, ...]) -> tuple[tuple[str, str], ...]:
    return tuple(_norm_cell(cell) for cell in row)


def _dedup_valid(source_sql: str, candidates: list[str], limit: int | None = None) -> list[str]:
    seen = {sql_canon.canonical_identity(source_sql)}
    out: list[str] = []
    for cand in candidates:
        if not cand or sql_canon.parse_query(cand) is None:
            continue
        cid = sql_canon.canonical_identity(cand)
        if cid in seen:
            continue
        seen.add(cid)
        out.append(cand)
        if limit is not None and len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------------------
# 1. Feedback-diff classifier & example column parser
# ---------------------------------------------------------------------------

def parse_sqlite_error(error: dict[str, Any] | str | None) -> tuple[str | None, str | None]:
    """Classify a SQLite error payload into (error_kind, target_symbol)."""
    if not error:
        return (None, None)
    msg = error.get("message", "") if isinstance(error, dict) else str(error)
    msg = (msg or "").strip()
    if not msg:
        return ("other", None)
    m = re.search(r"ambiguous column(?: name)?:\s*([^\s;]+)", msg, re.I)
    if m:
        return ("ambiguous_column", m.group(1).strip('"`[]'))
    m = re.search(r"no such column:\s*([^\s;]+)", msg, re.I)
    if m:
        return ("no_such_column", m.group(1).strip('"`[]'))
    m = re.search(r"no such table:\s*([^\s;]+)", msg, re.I)
    if m:
        return ("no_such_table", m.group(1).strip('"`[]'))
    m = re.search(r"misuse of aggregate(?:\s+function)?\s*([^\s;]*)", msg, re.I)
    if m:
        return ("misuse_aggregate", m.group(1) or None)
    if "syntax error" in msg.lower():
        m = re.search(r'near\s+"([^"]*)"', msg, re.I)
        return ("syntax_error", m.group(1) if m else None)
    return ("other", msg[:120])


def parse_example_column_spec(col_header: str) -> dict[str, Any]:
    """Parse an `example['columns']` header (SQLite cursor.description) into structured tokens."""
    raw = (col_header or "").strip()
    m = _EX_AGG_RE.match(raw)
    if m:
        agg = m.group(1).lower()
        if agg == "total":
            agg = "sum"
        is_distinct = bool(m.group(2))
        inner = m.group(3).strip().strip('"`[]')
        is_star = inner in ("*", "1")
        inner_col = None if is_star else inner.split(".")[-1].strip('"`[]')
        return {
            "raw": raw,
            "agg": agg,
            "distinct": is_distinct,
            "is_star": is_star,
            "inner_col": inner_col,
            "norm": _norm_alnum(raw),
            "inner_norm": _norm_alnum(inner_col or ""),
        }
    clean = raw.strip('"`[]')
    inner_col = clean.split(".")[-1].strip('"`[]') if "." in clean else clean
    return {
        "raw": raw,
        "agg": None,
        "distinct": False,
        "is_star": False,
        "inner_col": inner_col,
        "norm": _norm_alnum(raw),
        "inner_norm": _norm_alnum(inner_col),
    }


def _header_match_score(proj_sig: dict[str, Any], col_spec: dict[str, Any]) -> float:
    score = 0.0
    p_agg = proj_sig.get("agg")
    c_agg = col_spec.get("agg")
    if c_agg:
        if p_agg == c_agg:
            score += 3.0
            if bool(proj_sig.get("is_distinct_agg")) == bool(col_spec.get("distinct")):
                score += 0.5
        elif p_agg is None:
            score -= 1.0
    elif p_agg is not None:
        score -= 0.5

    p_alias = _norm_alnum(proj_sig.get("alias") or "")
    p_col = _norm_alnum(proj_sig.get("column") or "")
    p_sql = _norm_alnum(proj_sig.get("sql") or "")
    c_norm = col_spec["norm"]
    c_inner = col_spec["inner_norm"]

    if c_norm and c_norm in {p_sql, p_alias, p_col}:
        score += 4.0
    elif c_inner and c_inner in {p_col, p_alias}:
        score += 3.0
    elif col_spec["is_star"] and proj_sig.get("column") == "*":
        score += 2.0
    else:
        p_toks = set(proj_sig.get("tokens") or [])
        c_toks = set(re.findall(r"[a-z0-9]+", (col_spec["raw"] or "").lower()))
        overlap = len(p_toks & c_toks)
        if overlap:
            score += 0.5 * overlap
    return score


def _find_row_col_permutation(
    fb_rows: list[list[Any]],
    ex_rows: list[list[Any]],
    ordered: bool,
    width: int,
) -> tuple[int, ...] | None:
    if width < 2 or width > 5 or not fb_rows or len(fb_rows) != len(ex_rows):
        return None
    norm_fb = [_norm_row(r) for r in fb_rows]
    norm_ex = [_norm_row(r) for r in ex_rows]
    identity = tuple(range(width))
    if ordered:
        if norm_fb == norm_ex:
            return None
        for perm in itertools.permutations(range(width)):
            if perm == identity:
                continue
            permuted = [tuple(row[i] for i in perm) for row in norm_fb]
            if permuted == norm_ex:
                return perm
    else:
        ex_counter = Counter(norm_ex)
        if Counter(norm_fb) == ex_counter:
            return None
        for perm in itertools.permutations(range(width)):
            if perm == identity:
                continue
            permuted = [tuple(row[i] for i in perm) for row in norm_fb]
            if Counter(permuted) == ex_counter:
                return perm
    return None


def _find_header_permutation(fb_cols: list[str], ex_cols: list[str]) -> tuple[int, ...] | None:
    k = len(ex_cols)
    if k < 2 or k > 5 or len(fb_cols) != k:
        return None
    fb_specs = [parse_example_column_spec(c) for c in fb_cols]
    ex_specs = [parse_example_column_spec(c) for c in ex_cols]

    def _pair_score(fi: int, ei: int) -> float:
        fs, es = fb_specs[fi], ex_specs[ei]
        if fs["norm"] and fs["norm"] == es["norm"]:
            return 4.0
        if fs["agg"] and fs["agg"] == es["agg"]:
            if fs["inner_norm"] == es["inner_norm"]:
                return 3.5
            return 2.0
        if not fs["agg"] and not es["agg"] and fs["inner_norm"] and fs["inner_norm"] == es["inner_norm"]:
            return 3.0
        return 0.0

    identity = tuple(range(k))
    id_score = sum(_pair_score(i, i) for i in range(k))
    best_perm: tuple[int, ...] | None = None
    best_score = id_score
    ties = 0
    for perm in itertools.permutations(range(k)):
        if perm == identity:
            continue
        sc = sum(_pair_score(perm[j], j) for j in range(k))
        if sc > best_score:
            best_score = sc
            best_perm = perm
            ties = 1
        elif sc == best_score and best_perm is not None:
            ties += 1
    if best_perm is not None and best_score > id_score and ties == 1:
        return best_perm
    return None


def classify_feedback_diff(
    feedback: dict[str, Any] | None,
    example: dict[str, Any] | None,
    ordered: bool | None = None,
    sql: str | None = None,
) -> dict[str, Any]:
    """Compare execution feedback vs public example into structured defect signals."""
    fb = feedback or {}
    ex = example or {}
    is_ordered = bool(ex.get("ordered", False)) if ordered is None else bool(ordered)

    ok = bool(fb.get("ok"))
    error_kind, error_target = parse_sqlite_error(fb.get("error")) if not ok else (None, None)
    exec_error = not ok

    ex_cols = list(ex.get("columns") or [])
    ex_rows = list(ex.get("rows") or [])
    ex_rc = ex.get("row_count", len(ex_rows))
    ex_truncated = bool(ex.get("truncated", False))

    example_is_empty = ex_rc == 0
    example_is_zero_scalar = (
        ex_rc == 1
        and len(ex_rows) == 1
        and len(ex_rows[0]) == 1
        and ex_rows[0][0] in (0, 0.0, None, "")
    )
    empty_pub_fp_risk = bool(example_is_empty or example_is_zero_scalar)
    passed_on_uninformative = bool(fb.get("matches_example")) and empty_pub_fp_risk

    fb_cols = list(fb.get("columns") or [])
    fb_rows = list(fb.get("rows") or [])
    fb_rc = fb.get("row_count", len(fb_rows)) if ok else None
    fb_truncated = bool(fb.get("truncated", False))

    n = len(fb_cols)
    k = len(ex_cols)

    width_too_narrow = bool(ok and k > 0 and n < k)
    width_too_wide = bool(ok and k > 0 and n > k)
    col_count_diff = (n - k) if (ok and k > 0) else None
    row_count_diff = (fb_rc - ex_rc) if (ok and fb_rc is not None) else None

    detected_permutation: tuple[int, ...] | None = None
    header_permutation: tuple[int, ...] | None = None
    col_permutation = False
    extra_duplicates = False
    order_mismatch = False
    order_reversed = False
    empty_result_on_nonempty_example = False
    zero_count_on_nonzero_example = False
    scalar_diff = False

    if ok:
        if n == k and k >= 2:
            if fb_rc == ex_rc and ex_rc > 0 and not fb_truncated and not ex_truncated:
                detected_permutation = _find_row_col_permutation(fb_rows, ex_rows, is_ordered, k)
            header_permutation = _find_header_permutation(fb_cols, ex_cols)
            if detected_permutation is not None:
                col_permutation = True
            elif header_permutation is not None and (
                example_is_empty or (fb_rc == ex_rc and not fb.get("matches_example"))
            ):
                col_permutation = True

        if n == k and fb_rc is not None and fb_rc > ex_rc > 0:
            norm_fb = [_norm_row(r) for r in fb_rows]
            norm_ex = [_norm_row(r) for r in ex_rows]
            if not fb_truncated and not ex_truncated:
                uniq_fb = set(norm_fb)
                uniq_ex = set(norm_ex)
                if uniq_fb == uniq_ex and len(uniq_fb) == ex_rc:
                    extra_duplicates = True
            else:
                if (
                    len(set(norm_fb)) < len(norm_fb)
                    and len(set(norm_ex)) == len(norm_ex)
                    and bool(set(norm_fb) & set(norm_ex))
                ):
                    extra_duplicates = True

        if (
            is_ordered
            and n == k
            and fb_rc == ex_rc
            and ex_rc > 1
            and len(fb_rows) == len(ex_rows)
            and not fb_truncated
            and not ex_truncated
        ):
            norm_fb = [_norm_row(r) for r in fb_rows]
            norm_ex = [_norm_row(r) for r in ex_rows]
            if norm_fb != norm_ex and Counter(norm_fb) == Counter(norm_ex):
                order_mismatch = True
                order_reversed = list(reversed(norm_fb)) == norm_ex

        if fb_rc == 0 and ex_rc > 0:
            empty_result_on_nonempty_example = True

        if n == k == 1 and fb_rc == 1 and ex_rc == 1 and len(fb_rows) == 1 and len(ex_rows) == 1:
            fb_val = fb_rows[0][0]
            ex_val = ex_rows[0][0]
            if _norm_cell(fb_val) != _norm_cell(ex_val):
                scalar_diff = True
                if fb_val in (0, 0.0, None) and isinstance(ex_val, (int, float)) and ex_val > 0:
                    zero_count_on_nonzero_example = True

    missing_or_spurious_order_by: str | None = None
    ex_has_agg_mismatch = False
    if sql:
        feats = sql_canon.extract_ast_features(sql)
        if feats["valid"]:
            if is_ordered and not feats["has_order_by"]:
                missing_or_spurious_order_by = "missing"
            elif (not is_ordered) and feats["has_order_by"] and not feats["has_limit"]:
                missing_or_spurious_order_by = "spurious"
            if ex_cols:
                ex_aggs = {parse_example_column_spec(c)["agg"] for c in ex_cols} - {None}
                sql_aggs = {sig["agg"] for sig in feats["projection_signatures"]} - {None}
                if ex_aggs and not ex_aggs.issubset(sql_aggs):
                    ex_has_agg_mismatch = True

    signals: list[str] = []
    for name, active in [
        ("exec_error", exec_error),
        ("empty_pub_fp_risk", empty_pub_fp_risk),
        ("width_too_narrow", width_too_narrow),
        ("width_too_wide", width_too_wide),
        ("col_permutation", col_permutation),
        ("extra_duplicates", extra_duplicates),
        ("order_mismatch", order_mismatch),
        ("empty_result_on_nonempty_example", empty_result_on_nonempty_example),
        ("zero_count_on_nonzero_example", zero_count_on_nonzero_example),
        ("scalar_diff", scalar_diff),
        ("missing_or_spurious_order_by", missing_or_spurious_order_by is not None),
        ("ex_has_agg_mismatch", ex_has_agg_mismatch),
    ]:
        if active:
            signals.append(name)

    return {
        "signals": signals,
        "exec_error": exec_error,
        "error_kind": error_kind,
        "error_target": error_target,
        "empty_pub_fp_risk": empty_pub_fp_risk,
        "example_is_empty": example_is_empty,
        "example_is_zero_scalar": example_is_zero_scalar,
        "passed_on_uninformative": passed_on_uninformative,
        "width_too_narrow": width_too_narrow,
        "width_too_wide": width_too_wide,
        "col_permutation": col_permutation,
        "detected_permutation": detected_permutation,
        "header_permutation": header_permutation,
        "extra_duplicates": extra_duplicates,
        "order_mismatch": order_mismatch,
        "order_reversed": order_reversed,
        "empty_result_on_nonempty_example": empty_result_on_nonempty_example,
        "zero_count_on_nonzero_example": zero_count_on_nonzero_example,
        "scalar_diff": scalar_diff,
        "missing_or_spurious_order_by": missing_or_spurious_order_by,
        "ex_has_agg_mismatch": ex_has_agg_mismatch,
        "row_count_diff": row_count_diff,
        "col_count_diff": col_count_diff,
    }


# ---------------------------------------------------------------------------
# 2. `example['columns']`-guided projection & aggregate repairs
# ---------------------------------------------------------------------------

def _has_ordinal_group_or_order(select: exp.Select) -> bool:
    for clause in (select.args.get("group"), select.args.get("order")):
        if clause and any(isinstance(e, exp.Literal) and not e.is_string for e in clause.walk()):
            return True
    return False


def _scope_tables(select: exp.Select) -> list[tuple[str, str, bool]]:
    out: list[tuple[str, str, bool]] = []
    frm = select.args.get("from") or select.args.get("from_")
    if isinstance(frm, exp.From) and isinstance(frm.this, exp.Table):
        out.append((frm.this.name, frm.this.alias_or_name, True))
    for j in select.args.get("joins") or []:
        if isinstance(j.this, exp.Table):
            out.append((j.this.name, j.this.alias_or_name, False))
    return out


def _resolve_missing_expr_for_spec(
    select: exp.Select,
    spec: dict[str, Any],
    catalog: schema_validator.SchemaCatalog | None,
) -> exp.Expression | None:
    """Build an AST expression for a missing `example['columns']` entry from referenced tables/GROUP BY."""
    agg = spec["agg"]
    if agg == "count" and spec["is_star"]:
        return exp.Count(this=exp.Star())

    col_name = spec["inner_col"]
    if not col_name:
        return None
    col_low = col_name.casefold()
    col_norm = _norm_alnum(col_name)

    resolved_col: exp.Column | None = None
    tables = _scope_tables(select)

    # 1. Check GROUP BY columns directly (works even without schema).
    group = select.args.get("group")
    if group is not None:
        for gexpr in group.expressions:
            if isinstance(gexpr, exp.Column) and not isinstance(gexpr.this, exp.Star):
                if gexpr.name.casefold() == col_low or (col_norm and _norm_alnum(gexpr.name) == col_norm):
                    resolved_col = gexpr.copy()
                    break

    # 2. Check referenced tables in schema (require unique ownership or clean FROM preference).
    if resolved_col is None and catalog is not None and tables:
        exact_owners: list[tuple[str, str, str, bool]] = []
        norm_owners: list[tuple[str, str, str, bool]] = []
        for tname, alias, is_from in tables:
            tbl = catalog.get_table(tname)
            if tbl is None:
                continue
            if col_low in tbl["columns"]:
                exact_owners.append((tname, alias, tbl["columns"][col_low]["name"], is_from))
            elif col_norm:
                for cname in tbl["column_order"]:
                    if _norm_alnum(cname) == col_norm:
                        norm_owners.append((tname, alias, cname, is_from))
                        break
        owners = exact_owners or norm_owners
        if len(owners) == 1:
            _tname, alias, real_col, _is_from = owners[0]
            resolved_col = (
                sql_canon.make_column(real_col, table=alias)
                if len(tables) > 1
                else sql_canon.make_column(real_col)
            )
        elif len(owners) > 1:
            # Prefer PK owner or FROM table when unambiguous.
            pk_owners = [o for o in owners if (catalog.get_column(o[0], o[2]) or {}).get("is_pk")]
            chosen = pk_owners[0] if len(pk_owners) == 1 else next((o for o in owners if o[3]), owners[0])
            resolved_col = sql_canon.make_column(chosen[2], table=chosen[1])

    if resolved_col is None:
        return None

    if agg and agg in _AGG_CLASSES:
        inner: exp.Expression = (
            exp.Distinct(expressions=[resolved_col]) if spec["distinct"] else resolved_col
        )
        return _AGG_CLASSES[agg](this=inner)
    return resolved_col


def align_empty_public_projection(sql: str, example: dict[str, Any]) -> str | None:
    """For n == k >= 2 on empty public examples, return uniquely best column-reordered SQL if different."""
    tree = sql_canon.parse_query(sql)
    ex_cols = list((example or {}).get("columns") or [])
    if not isinstance(tree, exp.Select) or len(ex_cols) < 2 or len(ex_cols) > 5:
        return None
    exprs = list(tree.expressions)
    k = len(ex_cols)
    if len(exprs) != k or _has_ordinal_group_or_order(tree):
        return None
    if any(e.find(exp.Star) and not isinstance(e.unalias(), exp.Count) for e in exprs):
        return None

    sigs = sql_canon.projection_signatures(tree)
    specs = [parse_example_column_spec(c) for c in ex_cols]
    identity = tuple(range(k))
    id_score = sum(_header_match_score(sigs[i], specs[i]) for i in range(k))

    best_perm: tuple[int, ...] | None = None
    best_score = id_score
    ties = 0
    for perm in itertools.permutations(range(k)):
        if perm == identity:
            continue
        sc = sum(_header_match_score(sigs[perm[j]], specs[j]) for j in range(k))
        if sc > best_score:
            best_score = sc
            best_perm = perm
            ties = 1
        elif sc == best_score and best_perm is not None:
            ties += 1

    if best_perm is None or best_score <= id_score or ties != 1:
        return None
    changed = tree.copy()
    changed.set("expressions", [exprs[i].copy() for i in best_perm])
    cand = changed.sql(dialect="sqlite")
    return cand if sql_canon.parse_query(cand) is not None else None


def repair_projection_by_example(
    sql: str,
    example: dict[str, Any],
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
    grouped: bool = True,
    feedback: dict[str, Any] | None = None,
    ordered: bool | None = None,
) -> list[str]:
    """`example['columns']`-guided projection repair covering n >= k, n < k, agg wrap/swap, and col substitution."""
    tree = sql_canon.parse_query(sql)
    ex_cols = list((example or {}).get("columns") or [])
    if tree is None or not ex_cols:
        return []

    catalog = schema_validator.SchemaCatalog(schema) if schema is not None else None
    specs = [parse_example_column_spec(c) for c in ex_cols]
    k = len(specs)
    candidates: list[str] = []

    # Support SetOperation when both branches are Selects of equal width n >= k.
    if isinstance(tree, exp.SetOperation):
        if isinstance(tree.this, exp.Select) and isinstance(tree.expression, exp.Select):
            left_exprs = list(tree.this.expressions)
            right_exprs = list(tree.expression.expressions)
            n = len(left_exprs)
            if (
                n == len(right_exprs)
                and 1 <= k <= n <= 4
                and not _has_ordinal_group_or_order(tree.this)
                and not _has_ordinal_group_or_order(tree.expression)
                and not any(e.find(exp.Star) and not isinstance(e.unalias(), exp.Count) for e in left_exprs)
            ):
                sigs = sql_canon.projection_signatures(tree.this)
                orders = list(itertools.permutations(range(n), k))
                orders.sort(
                    key=lambda idx: -sum(_header_match_score(sigs[idx[j]], specs[j]) for j in range(k))
                )
                for idx in orders:
                    if idx == tuple(range(n)):
                        continue
                    changed = tree.copy()
                    changed.this.set("expressions", [left_exprs[i].copy() for i in idx])
                    changed.expression.set("expressions", [right_exprs[i].copy() for i in idx])
                    candidates.append(changed.sql(dialect="sqlite"))
        return _dedup_valid(sql, candidates, limit=12)

    if not isinstance(tree, exp.Select):
        return []

    exprs = list(tree.expressions)
    n = len(exprs)
    if any(e.find(exp.Star) and not (grouped and isinstance(e.unalias(), exp.Count)) for e in exprs):
        return []
    if _has_ordinal_group_or_order(tree):
        return []

    sigs = sql_canon.projection_signatures(tree)

    # Case 1: n == k — check exact permutation first if aggregates are already present;
    # only wrap missing aggregates or substitute missing column names.
    if n == k:
        sql_aggs = {sig["agg"] for sig in sigs} - {None}
        ex_aggs = {spec["agg"] for spec in specs} - {None}

        # 1a. Aggregate wrap/swap ONLY when `example['columns']` requires an aggregate
        # not already present in SELECT (or COUNT vs COUNT(DISTINCT) mismatch).
        wrapped_exprs: list[exp.Expression] = []
        any_agg_change = False
        for i in range(k):
            spec = specs[i]
            sig = sigs[i]
            orig_e = exprs[i].unalias()
            if (
                spec["agg"]
                and spec["agg"] in _AGG_CLASSES
                and sig["agg"] != spec["agg"]
                and spec["agg"] not in sql_aggs
            ):
                agg_cls = _AGG_CLASSES[spec["agg"]]
                if spec["agg"] == "count" and spec["is_star"]:
                    wrapped_exprs.append(exp.Count(this=exp.Star()))
                    any_agg_change = True
                else:
                    inner_target = orig_e.this if isinstance(orig_e, exp.AggFunc) else orig_e
                    if isinstance(inner_target, exp.Distinct) and inner_target.expressions:
                        inner_target = inner_target.expressions[0]
                    if inner_target is not None:
                        inner_node: exp.Expression = (
                            exp.Distinct(expressions=[inner_target.copy()])
                            if spec["distinct"]
                            else inner_target.copy()
                        )
                        wrapped_exprs.append(agg_cls(this=inner_node))
                        any_agg_change = True
                    else:
                        wrapped_exprs.append(exprs[i].copy())
            elif (
                spec["agg"] == "count"
                and sig["agg"] == "count"
                and bool(spec["distinct"]) != bool(sig["is_distinct_agg"])
                and isinstance(orig_e, exp.Count)
            ):
                inner_arg = orig_e.this
                if spec["distinct"] and isinstance(inner_arg, exp.Column):
                    wrapped_exprs.append(exp.Count(this=exp.Distinct(expressions=[inner_arg.copy()])))
                    any_agg_change = True
                elif (not spec["distinct"]) and isinstance(inner_arg, exp.Distinct) and inner_arg.expressions:
                    wrapped_exprs.append(exp.Count(this=inner_arg.expressions[0].copy()))
                    any_agg_change = True
                else:
                    wrapped_exprs.append(exprs[i].copy())
            else:
                wrapped_exprs.append(exprs[i].copy())
        if any_agg_change:
            changed = tree.copy()
            changed.set("expressions", wrapped_exprs)
            candidates.append(changed.sql(dialect="sqlite"))

        # 1b. Exact column substitution from `example['columns']` when projected column differs
        # and is NOT merely permuted elsewhere in the SELECT list (uses frequency counts so
        # repeated example columns like ['start', 'start'] vs ['start', 'end'] also substitute!).
        if catalog is not None and not (ex_aggs and ex_aggs == sql_aggs and n >= 2):
            proj_counts = Counter(_norm_alnum(s.get("column") or "") for s in sigs if s.get("column"))
            ex_counts = Counter(sp["inner_norm"] for sp in specs if sp["agg"] is None and sp["inner_norm"])
            sub_exprs = [e.copy() for e in exprs]
            any_sub = False
            for i in range(k):
                spec = specs[i]
                sig = sigs[i]
                if spec["agg"] is not None or sig["agg"] is not None or not spec["inner_col"]:
                    continue
                target_norm = spec["inner_norm"]
                cur_norm = _norm_alnum(sig.get("column") or "")
                if (
                    target_norm
                    and cur_norm != target_norm
                    and ex_counts[target_norm] > proj_counts[target_norm]
                ):
                    replacement = _resolve_missing_expr_for_spec(tree, spec, catalog)
                    if replacement is not None:
                        sub_exprs[i] = replacement
                        proj_counts[target_norm] += 1
                        any_sub = True
            if any_sub:
                changed = tree.copy()
                changed.set("expressions", sub_exprs)
                candidates.append(changed.sql(dialect="sqlite"))

    # Case 2: n >= k (subset and/or reorder).
    if 1 <= k <= n <= 5:
        detected_perm: tuple[int, ...] | None = None
        if feedback is not None and n == k >= 2:
            diff = classify_feedback_diff(feedback, example, ordered=ordered, sql=sql)
            detected_perm = diff["detected_permutation"]

        # When n > k and schema is available, if example['columns'] names exact schema
        # column(s) missing from SELECT (e.g. `first_name, last_name, phone, hire_date`
        # vs `['title', 'phone', 'hire_date']`), build the exact example-aligned projection!
        if n > k and catalog is not None:
            proj_by_norm: dict[str, exp.Expression] = {}
            for sig, expr in zip(sigs, exprs):
                cn = _norm_alnum(sig.get("column") or "")
                if cn and sig["agg"] is None and cn not in proj_by_norm:
                    proj_by_norm[cn] = expr
            built_exact: list[exp.Expression] = []
            substituted_any = False
            all_built = True
            for spec in specs:
                if spec["agg"] is None and spec["inner_norm"] in proj_by_norm:
                    built_exact.append(proj_by_norm[spec["inner_norm"]].copy())
                else:
                    res_e = _resolve_missing_expr_for_spec(tree, spec, catalog)
                    if res_e is None:
                        all_built = False
                        break
                    built_exact.append(res_e)
                    substituted_any = True
            if all_built and substituted_any and len(built_exact) == k:
                changed = tree.copy()
                changed.set("expressions", built_exact)
                candidates.append(changed.sql(dialect="sqlite"))

        orders = list(itertools.permutations(range(n), k))
        orders.sort(
            key=lambda idx: (
                0 if (detected_perm is not None and idx == detected_perm) else 1,
                -sum(_header_match_score(sigs[idx[j]], specs[j]) for j in range(k)),
            )
        )
        for idx in orders:
            if idx == tuple(range(n)):
                continue
            selected = [exprs[i].copy() for i in idx]
            if (
                any(e.find(exp.AggFunc) for e in exprs)
                and not any(e.find(exp.AggFunc) for e in selected)
                and not (grouped and tree.args.get("group"))
            ):
                continue
            changed = tree.copy()
            if grouped and changed.args.get("order"):
                removed = {
                    e.alias.casefold(): e.unalias()
                    for i, e in enumerate(exprs)
                    if i not in idx and isinstance(e, exp.Alias) and e.alias
                }
                for col in list(changed.args["order"].find_all(exp.Column)):
                    if not col.table and col.name.casefold() in removed:
                        col.replace(removed[col.name.casefold()].copy())
            changed.set("expressions", selected)
            candidates.append(changed.sql(dialect="sqlite"))

    # Case 3: n < k (insert up to 2 missing columns/aggregates named in `example['columns']`).
    elif 1 <= n < k <= 5 and (k - n) <= 2:
        # Match each existing expression to its best slot in `specs` greedily.
        used_slots: set[int] = set()
        expr_to_slot: dict[int, int] = {}
        pair_scores: list[tuple[float, int, int]] = []
        for ei in range(n):
            for sj in range(k):
                pair_scores.append((_header_match_score(sigs[ei], specs[sj]), ei, sj))
        pair_scores.sort(key=lambda x: -x[0])
        for sc, ei, sj in pair_scores:
            if ei in expr_to_slot or sj in used_slots:
                continue
            if sc > 0.0:
                expr_to_slot[ei] = sj
                used_slots.add(sj)
        # Assign any remaining unmatched existing expressions to remaining slots left-to-right.
        for ei in range(n):
            if ei not in expr_to_slot:
                for sj in range(k):
                    if sj not in used_slots:
                        expr_to_slot[ei] = sj
                        used_slots.add(sj)
                        break

        missing_slots = [sj for sj in range(k) if sj not in used_slots]
        slot_to_expr: dict[int, exp.Expression] = {
            sj: exprs[ei].copy() for ei, sj in expr_to_slot.items()
        }
        resolved_all = True
        for sj in missing_slots:
            new_expr = _resolve_missing_expr_for_spec(tree, specs[sj], catalog)
            if new_expr is None:
                resolved_all = False
                break
            slot_to_expr[sj] = new_expr

        if resolved_all and len(slot_to_expr) == k:
            changed = tree.copy()
            changed.set("expressions", [slot_to_expr[j] for j in range(k)])
            candidates.append(changed.sql(dialect="sqlite"))

        # Fallback: when n == k - 1, also try inserting the resolved missing expr at each position.
        if k - n == 1 and len(missing_slots) == 1:
            new_expr = _resolve_missing_expr_for_spec(tree, specs[missing_slots[0]], catalog)
            if new_expr is not None:
                for pos in range(n + 1):
                    changed = tree.copy()
                    fields = [e.copy() for e in exprs]
                    fields.insert(pos, new_expr.copy())
                    changed.set("expressions", fields)
                    candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates, limit=12)


# ---------------------------------------------------------------------------
# 3. `ordered`-guided ORDER BY repair
# ---------------------------------------------------------------------------

def _flip_ordered_item(item: exp.Ordered, desc: bool | None = None) -> None:
    new_desc = (not bool(item.args.get("desc"))) if desc is None else bool(desc)
    item.set("desc", new_desc)
    item.set("nulls_first", not new_desc)


def repair_order_by(
    sql: str,
    ordered: bool,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
    question: str = "",
) -> list[str]:
    """Align top-level ORDER BY with the exact `ordered` flag, LIMIT presence, and question cues."""
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []

    candidates: list[str] = []
    order_clause = tree.args.get("order")
    has_order = order_clause is not None and bool(order_clause.expressions)
    has_limit = tree.args.get("limit") is not None

    # 1. Strip spurious top-level ORDER BY when ordered=False and no LIMIT.
    if (not ordered) and has_order and (not has_limit):
        changed = tree.copy()
        changed.set("order", None)
        candidates.append(changed.sql(dialect="sqlite"))

    # 2. Flip ASC <-> DESC when ordered=True OR LIMIT is present.
    if has_order and (ordered or has_limit):
        # Question-cue directional alignment first if explicit.
        q_desc = bool(re.search(r"\b(descending|desc|reverse alphabetical|highest|largest|most|oldest|latest|most recent)\b", question, re.I))
        q_asc = bool(re.search(r"\b(ascending|asc|alphabetical|alphabetically|lexicographical|lowest|smallest|least|fewest|youngest|earliest)\b", question, re.I))
        if q_desc != q_asc:
            changed_q = tree.copy()
            for item in changed_q.args["order"].expressions:
                _flip_ordered_item(item, desc=q_desc)
            candidates.append(changed_q.sql(dialect="sqlite"))

        # Flip all ORDER BY items.
        changed_all = tree.copy()
        for item in changed_all.args["order"].expressions:
            _flip_ordered_item(item)
        candidates.append(changed_all.sql(dialect="sqlite"))

        # If multiple ORDER BY items, also try flipping only the primary key.
        if len(order_clause.expressions) > 1:
            changed_first = tree.copy()
            _flip_ordered_item(changed_first.args["order"].expressions[0])
            candidates.append(changed_first.sql(dialect="sqlite"))

    # 3. Missing ORDER BY when ordered=True and question has an explicit sort cue.
    if ordered and not has_order and isinstance(tree, exp.Select) and tree.expressions:
        q_desc = bool(re.search(r"\b(descending|in reverse|highest to lowest|largest to smallest)\b", question, re.I))
        q_asc = bool(re.search(r"\b(ascending|alphabetical|alphabetically|lexicographical|lowest to highest|smallest to largest)\b", question, re.I))
        if q_desc or q_asc:
            primary = tree.expressions[0].unalias()
            if isinstance(primary, (exp.Column, exp.AggFunc)):
                changed = tree.copy()
                item = exp.Ordered(this=primary.copy(), desc=q_desc, nulls_first=not q_desc)
                changed.set("order", exp.Order(expressions=[item]))
                candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


# ---------------------------------------------------------------------------
# 4. DB-value-grounded literal probing & rewriting + LOWER() casefold
# ---------------------------------------------------------------------------

def _unwrap_string_col(expr: exp.Expression) -> exp.Column | None:
    cur = expr
    while isinstance(cur, (exp.Lower, exp.Upper, exp.Trim, exp.Paren)):
        cur = cur.this
    if isinstance(cur, exp.Column) and not isinstance(cur.this, exp.Star):
        return cur
    return None


def _extract_string_literal(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Literal) and node.is_string:
        return node.this
    if isinstance(node, (exp.Lower, exp.Upper)) and isinstance(node.this, exp.Literal) and node.this.is_string:
        return node.this.this
    # SQLite DQS double-quoted literal: unqualified quoted Identifier in RHS value position.
    if (
        isinstance(node, exp.Column)
        and not node.table
        and isinstance(node.this, exp.Identifier)
        and node.this.quoted
    ):
        return node.name
    return None


def _resolve_table_for_column(
    select: exp.Select,
    col: exp.Column,
    catalog: schema_validator.SchemaCatalog | None,
) -> tuple[str | None, str]:
    tables = _scope_tables(select)
    alias_map = {alias.casefold(): tname for tname, alias, _ in tables}
    if col.table:
        tname = alias_map.get(col.table.casefold())
        if tname:
            cinfo = catalog.get_column(tname, col.name) if catalog else None
            return (tname, cinfo["name"] if cinfo else col.name)
        return (None, col.name)
    if len(tables) == 1:
        tname = tables[0][0]
        cinfo = catalog.get_column(tname, col.name) if catalog else None
        return (tname, cinfo["name"] if cinfo else col.name)
    if catalog is not None:
        owners = [(tname, catalog.get_column(tname, col.name)) for tname, _, _ in tables]
        owners = [(t, c) for t, c in owners if c is not None]
        if len(owners) == 1:
            return (owners[0][0], owners[0][1]["name"])
    return (None, col.name)


def extract_string_filter_targets(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
) -> list[dict[str, Any]]:
    """Extract string equality / NEQ / IN / LIKE filter predicates with resolved table & column names."""
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []
    catalog = schema_validator.SchemaCatalog(schema) if schema is not None else None
    targets: list[dict[str, Any]] = []
    seen_keys: set[tuple[str | None, str, str, tuple[str, ...]]] = set()

    for select in tree.find_all(exp.Select):
        for clause in (select.args.get("where"), select.args.get("having")):
            if clause is None:
                continue
            for node in clause.walk():
                if isinstance(node, (exp.EQ, exp.NEQ, exp.Like)):
                    col = _unwrap_string_col(node.this)
                    lit = _extract_string_literal(node.expression)
                    if col is None or lit is None:
                        continue
                    tname, cname = _resolve_table_for_column(select, col, catalog)
                    op = "eq" if isinstance(node, exp.EQ) else ("neq" if isinstance(node, exp.NEQ) else "like")
                    key = (tname.casefold() if tname else None, cname.casefold(), op, (lit,))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        targets.append(
                            {
                                "table": tname,
                                "column": cname,
                                "alias": col.table or None,
                                "literals": [lit],
                                "op": op,
                            }
                        )
                elif isinstance(node, exp.In):
                    col = _unwrap_string_col(node.this)
                    if col is None or not node.expressions:
                        continue
                    lits = [_extract_string_literal(e) for e in node.expressions]
                    if not lits or any(v is None for v in lits):
                        continue
                    str_lits = [v for v in lits if v is not None]
                    tname, cname = _resolve_table_for_column(select, col, catalog)
                    key = (tname.casefold() if tname else None, cname.casefold(), "in", tuple(str_lits))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        targets.append(
                            {
                                "table": tname,
                                "column": cname,
                                "alias": col.table or None,
                                "literals": str_lits,
                                "op": "in",
                            }
                        )
    return targets


def build_value_probe_queries(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
    max_probes: int = 4,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Build safe read-only `execute` probe SQLs for string-equality/IN filters.

    Generates both targeted case-insensitive `LIKE` probes (so tables with > 8
    distinct values still return matching values within `execute`'s 8-row window)
    and general `SELECT DISTINCT col FROM tbl WHERE col IS NOT NULL LIMIT N` probes
    (for abbreviations/codes like 'MA' vs 'Masters' or 'F' vs 'Female').
    """
    targets = extract_string_filter_targets(sql, schema=schema)
    probes: list[dict[str, Any]] = []
    seen_sqls: set[str] = set()
    limit_val = max(1, min(int(limit), 50))

    for tgt in targets:
        tname = tgt["table"]
        cname = tgt["column"]
        if not tname or not cname or tgt["op"] == "like":
            continue
        col_ident = exp.column(cname, quoted=True)
        tbl_ident = exp.Table(this=exp.to_identifier(tname, quoted=True))

        # 1. General DISTINCT sample probe (best for low-cardinality / abbreviation lookup).
        distinct_q = (
            exp.select(col_ident.copy())
            .distinct()
            .from_(tbl_ident.copy())
            .where(exp.Not(this=exp.Is(this=col_ident.copy(), expression=exp.Null())))
            .limit(limit_val)
        )
        distinct_sql = distinct_q.sql(dialect="sqlite")
        if distinct_sql not in seen_sqls and sql_canon.parse_query(distinct_sql) is not None:
            seen_sqls.add(distinct_sql)
            probes.append(
                {
                    "sql": distinct_sql,
                    "table": tname,
                    "column": cname,
                    "literals": list(tgt["literals"]),
                    "op": tgt["op"],
                    "probe_kind": "distinct",
                }
            )

        # 2. Targeted LIKE probe (case-insensitive in SQLite; beats 8-row truncation on large tables).
        like_conds: list[exp.Expression] = []
        for lit in tgt["literals"]:
            clean_lit = lit.strip().strip("%_")
            if clean_lit:
                like_conds.append(
                    exp.Like(
                        this=col_ident.copy(),
                        expression=exp.Literal.string(f"%{clean_lit}%"),
                    )
                )
        if like_conds:
            cond = like_conds[0]
            for extra in like_conds[1:]:
                cond = exp.Or(this=cond, expression=extra)
            like_q = exp.select(col_ident.copy()).distinct().from_(tbl_ident.copy()).where(cond).limit(limit_val)
            like_sql = like_q.sql(dialect="sqlite")
            if like_sql not in seen_sqls and sql_canon.parse_query(like_sql) is not None:
                seen_sqls.add(like_sql)
                probes.append(
                    {
                        "sql": like_sql,
                        "table": tname,
                        "column": cname,
                        "literals": list(tgt["literals"]),
                        "op": tgt["op"],
                        "probe_kind": "like",
                    }
                )

        if len(probes) >= max_probes:
            break

    return probes[:max_probes]


def _has_alpha(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def _apply_casefold_to_node(node: exp.Expression, require_alpha: bool = True) -> bool:
    if isinstance(node, (exp.EQ, exp.NEQ)):
        if isinstance(node.this, exp.Lower):
            return False
        col = _unwrap_string_col(node.this)
        lit = _extract_string_literal(node.expression)
        if col is None or lit is None:
            return False
        if require_alpha and not _has_alpha(lit):
            return False
        node.set("this", exp.Lower(this=col.copy()))
        node.set("expression", exp.Lower(this=exp.Literal.string(lit)))
        return True
    if isinstance(node, exp.In):
        if isinstance(node.this, exp.Lower):
            return False
        col = _unwrap_string_col(node.this)
        if col is None or not node.expressions:
            return False
        lits = [_extract_string_literal(e) for e in node.expressions]
        if not lits or any(v is None for v in lits):
            return False
        if require_alpha and not any(_has_alpha(v) for v in lits if v is not None):
            return False
        node.set("this", exp.Lower(this=col.copy()))
        node.set("expressions", [exp.Lower(this=exp.Literal.string(v)) for v in lits if v is not None])
        return True
    return False


def casefold_repairs(sql: str, require_alpha: bool = True) -> list[str]:
    """Generate `LOWER()` casefold rewrites for `=`, `!=`, and `IN (...)` string comparisons."""
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []

    def _find_eligible(root: exp.Expression) -> list[exp.Expression]:
        out: list[exp.Expression] = []
        for node in root.walk():
            if isinstance(node, (exp.EQ, exp.NEQ)):
                lit = _extract_string_literal(node.expression)
                if (
                    not isinstance(node.this, exp.Lower)
                    and _unwrap_string_col(node.this) is not None
                    and lit is not None
                    and (not require_alpha or _has_alpha(lit))
                ):
                    out.append(node)
            elif isinstance(node, exp.In):
                lits = [_extract_string_literal(e) for e in node.expressions] if node.expressions else []
                if (
                    not isinstance(node.this, exp.Lower)
                    and _unwrap_string_col(node.this) is not None
                    and lits
                    and all(v is not None for v in lits)
                    and (not require_alpha or any(_has_alpha(v) for v in lits if v is not None))
                ):
                    out.append(node)
        return out

    eligible = _find_eligible(tree)
    if not eligible:
        return []

    candidates: list[str] = []
    # If >= 2 string predicates exist, try folding ALL at once first (e.g. two filters on one query).
    if len(eligible) >= 2:
        changed_all = tree.copy()
        for node in _find_eligible(changed_all):
            _apply_casefold_to_node(node, require_alpha=require_alpha)
        candidates.append(changed_all.sql(dialect="sqlite"))

    for idx in range(len(eligible)):
        changed = tree.copy()
        nodes = _find_eligible(changed)
        if idx < len(nodes) and _apply_casefold_to_node(nodes[idx], require_alpha=require_alpha):
            candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def _flatten_observed_values(observed_values: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in observed_values or []:
        val = item[0] if isinstance(item, (list, tuple)) and item else item
        if val is None or isinstance(val, (list, tuple, dict)):
            continue
        s = str(val)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


_BINARY_TRUE_LITERALS = frozenset({"logged_in", "loggedin", "yes", "y", "true", "t"})
_BINARY_FALSE_LITERALS = frozenset({"logged_out", "loggedout", "no", "n", "false", "f"})


def _match_literal_against_observed(
    lit: str,
    observed: list[str],
    allow_binary_map: bool = False,
) -> list[tuple[str, str]]:
    """Return prioritized [(rewrite_kind, value_or_pattern), ...] for a single string literal.

    Priority order (prevents LIKE '%rock%' -> 'Rock And Roll' false positives):
      1. Exact case-insensitive or whitespace-trimmed match -> ("exact", obs) and ("lower", obs)
      2. Formatted delimiter prefix (e.g. '4' vs '4:12', '4:05') -> ("like", '4:%')
         OR unique observed prefix/token/abbreviation match -> ("exact", unique_obs)
      3. Optional binary boolean map ('logged_in'/'yes'/'no' -> '1'/'0') when observed values are binary
      4. Last resort only: substring match -> ("like", f"%{lit}%")
    """
    if not lit or not observed:
        return []
    lit_cf = lit.casefold()
    lit_strip_cf = lit.strip().casefold()

    # If the exact literal already exists verbatim in observed values, no rewrite needed.
    if lit in observed:
        return []

    matches: list[tuple[str, str]] = []

    # Priority 1: Exact case-insensitive / stripped-whitespace match.
    ci_exact = [obs for obs in observed if obs.strip().casefold() == lit_strip_cf]
    if ci_exact:
        obs0 = ci_exact[0]
        matches.append(("exact", obs0))
        if obs0 == obs0.strip() and obs0.casefold() == lit_cf:
            matches.append(("lower", obs0))
        return matches

    # Priority 2a: Formatted delimiter prefix (e.g., duration '4:12', '4:05' for literal '4').
    delim_hits: dict[str, list[str]] = {}
    for obs in observed:
        obs_s = obs.strip()
        if obs_s.casefold().startswith(lit_strip_cf) and len(obs_s) > len(lit_strip_cf):
            nxt = obs_s[len(lit_strip_cf)]
            if nxt in (":", "-", "/", ".", " "):
                delim_hits.setdefault(nxt, []).append(obs)
    if delim_hits:
        # Prefer ':' (duration/time format) or the most frequent observed delimiter.
        best_delim = max(delim_hits.keys(), key=lambda d: (len(delim_hits[d]), d == ":"))
        if len(delim_hits[best_delim]) >= 1:
            # If only 1 observed value matches and delimiter is space (e.g. 'New York' -> 'new york city'),
            # prefer exact match first and LIKE prefix second; for ':' (time '4:12'), prefer LIKE '4:%' first!
            if best_delim == ":" or len(delim_hits[best_delim]) >= 2:
                matches.append(("like", f"{lit.strip()}{best_delim}%"))
            else:
                matches.append(("exact", delim_hits[best_delim][0]))
                matches.append(("like", f"{lit.strip()}{best_delim}%"))
            return matches

    # Priority 2b: Unique prefix match (e.g. 'F' -> 'Female', 'New York' -> 'new york city').
    prefix_hits = [obs for obs in observed if obs.strip().casefold().startswith(lit_strip_cf)]
    if len(prefix_hits) == 1:
        matches.append(("exact", prefix_hits[0]))
        return matches

    # Priority 2c: Unique standalone word/token match (e.g. '1' -> 'Division 1', 'Nomination' -> 'Nominated').
    word_pat = re.compile(r"(?:^|[^a-z0-9])" + re.escape(lit_strip_cf) + r"(?:$|[^a-z0-9])", re.I)
    word_hits = [obs for obs in observed if word_pat.search(obs)]
    if len(word_hits) == 1:
        matches.append(("exact", word_hits[0]))
        return matches

    # Priority 2d: Unique reverse-prefix / abbreviation match (e.g. 'Female' -> 'F', 'Masters' -> 'MA').
    if len(lit_strip_cf) >= 2:
        rev_prefix = [
            obs
            for obs in observed
            if 1 <= len(obs.strip()) < len(lit_strip_cf)
            and lit_strip_cf.startswith(obs.strip().casefold())
        ]
        if len(rev_prefix) == 1:
            matches.append(("exact", rev_prefix[0]))
            return matches

    # Priority 2e: Stem prefix overlap (e.g. 'Nomination' -> 'Nominated', shared >= 5 char prefix).
    if len(lit_strip_cf) >= 5:
        stem = lit_strip_cf[: max(5, len(lit_strip_cf) - 3)]
        stem_hits = [obs for obs in observed if obs.strip().casefold().startswith(stem)]
        if len(stem_hits) == 1:
            matches.append(("exact", stem_hits[0]))
            return matches

    # Priority 2f: Binary flag mapping ('logged_in'/'yes'/'no' -> '1'/'0') when observed values are binary.
    if allow_binary_map:
        obs_set = {obs.strip() for obs in observed if obs.strip() != ""}
        if obs_set and obs_set.issubset({"0", "1"}):
            if lit_strip_cf in _BINARY_TRUE_LITERALS and ("1" in obs_set or obs_set == {"0", "1"}):
                matches.append(("exact", "1"))
                return matches
            if lit_strip_cf in _BINARY_FALSE_LITERALS and ("0" in obs_set or obs_set == {"0", "1"}):
                matches.append(("exact", "0"))
                return matches

    # Priority 3 (last resort only): Substring LIKE '%val%' when observed values actually contain `lit`.
    if any(lit_strip_cf in obs.casefold() for obs in observed):
        matches.append(("like", f"%{lit.strip()}%"))

    return matches


def rewrite_literals_from_probe(
    sql: str,
    target_col: str,
    observed_values: list[Any],
    target_table: str | None = None,
    target_literals: list[str] | None = None,
    allow_binary_map: bool = False,
) -> list[str]:
    """Rewrite string equality/NEQ/IN predicates on `target_col` grounded in observed DB probe values."""
    tree = sql_canon.parse_query(sql)
    observed = _flatten_observed_values(observed_values)
    if tree is None or not target_col or not observed:
        return []

    target_col_low = target_col.strip().strip('"`[]').casefold()
    target_tbl_low = target_table.strip().strip('"`[]').casefold() if target_table else None
    allowed_lits = {v.casefold() for v in target_literals} if target_literals else None

    def _matches_col(select: exp.Select, col: exp.Column) -> bool:
        if col.name.casefold() != target_col_low:
            return False
        if target_tbl_low and col.table:
            alias_map = {a.casefold(): t.casefold() for t, a, _ in _scope_tables(select)}
            resolved = alias_map.get(col.table.casefold(), col.table.casefold())
            if resolved != target_tbl_low:
                return False
        return True

    candidates: list[str] = []

    # Collect matching predicates across all Selects by path index.
    def _find_matching_nodes(root: exp.Expression) -> list[tuple[exp.Select, exp.Expression]]:
        found: list[tuple[exp.Select, exp.Expression]] = []
        for sel in root.find_all(exp.Select):
            for clause in (sel.args.get("where"), sel.args.get("having")):
                if clause is None:
                    continue
                for node in clause.walk():
                    if isinstance(node, (exp.EQ, exp.NEQ)):
                        col = _unwrap_string_col(node.this)
                        lit = _extract_string_literal(node.expression)
                        if col is not None and lit is not None and _matches_col(sel, col):
                            if allowed_lits is None or lit.casefold() in allowed_lits:
                                found.append((sel, node))
                    elif isinstance(node, exp.In):
                        col = _unwrap_string_col(node.this)
                        if col is not None and node.expressions and _matches_col(sel, col):
                            lits = [_extract_string_literal(e) for e in node.expressions]
                            if lits and all(v is not None for v in lits):
                                found.append((sel, node))
        return found

    matches = _find_matching_nodes(tree)
    if not matches:
        return []

    for idx, (_sel, orig_node) in enumerate(matches):
        if isinstance(orig_node, (exp.EQ, exp.NEQ)):
            lit = _extract_string_literal(orig_node.expression)
            if lit is None:
                continue
            rewrites = _match_literal_against_observed(
                lit, observed, allow_binary_map=allow_binary_map
            )
            for kind, val in rewrites:
                changed = tree.copy()
                node = _find_matching_nodes(changed)[idx][1]
                col = _unwrap_string_col(node.this)
                if col is None:
                    continue
                if kind == "exact":
                    node.set("this", col.copy())
                    node.set("expression", exp.Literal.string(val))
                elif kind == "lower":
                    node.set("this", exp.Lower(this=col.copy()))
                    node.set("expression", exp.Lower(this=exp.Literal.string(val)))
                elif kind == "like":
                    like_expr = exp.Like(this=col.copy(), expression=exp.Literal.string(val))
                    if isinstance(node, exp.NEQ):
                        node.replace(exp.Not(this=like_expr))
                    else:
                        node.replace(like_expr)
                candidates.append(changed.sql(dialect="sqlite"))

        elif isinstance(orig_node, exp.In):
            orig_lits = [_extract_string_literal(e) or "" for e in orig_node.expressions]
            exact_new: list[str] = []
            use_lower = False
            changed_any = False
            for lit in orig_lits:
                if lit in observed:
                    exact_new.append(lit)
                    continue
                rw = _match_literal_against_observed(
                    lit, observed, allow_binary_map=allow_binary_map
                )
                exact_choice = next((v for k, v in rw if k == "exact"), None)
                if exact_choice is not None:
                    exact_new.append(exact_choice)
                    changed_any = True
                    if any(k == "lower" for k, _ in rw):
                        use_lower = True
                else:
                    exact_new.append(lit)
            if changed_any:
                changed = tree.copy()
                node = _find_matching_nodes(changed)[idx][1]
                col = _unwrap_string_col(node.this)
                if col is not None:
                    node.set("this", col.copy())
                    node.set("expressions", [exp.Literal.string(v) for v in exact_new])
                    candidates.append(changed.sql(dialect="sqlite"))
                if use_lower:
                    changed_l = tree.copy()
                    node_l = _find_matching_nodes(changed_l)[idx][1]
                    col_l = _unwrap_string_col(node_l.this)
                    if col_l is not None:
                        node_l.set("this", exp.Lower(this=col_l.copy()))
                        node_l.set("expressions", [exp.Lower(this=exp.Literal.string(v)) for v in exact_new])
                        candidates.append(changed_l.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


# ---------------------------------------------------------------------------
# 5. Generalized AST repair operators: jointrim, LEFT->INNER, setdiff, frequency, boundary
# ---------------------------------------------------------------------------

def _direct_columns_outside_joins(select: exp.Select) -> list[exp.Column]:
    """Return all exp.Column nodes in `select` excluding `JOIN ... ON` clauses and nested subqueries."""
    cols: list[exp.Column] = []

    def _walk(cur: exp.Expression) -> None:
        for arg_key, val in cur.args.items():
            if cur is select and arg_key in ("joins", "with_", "with", "from", "from_"):
                continue
            items = val if isinstance(val, list) else [val]
            for item in items:
                if not isinstance(item, exp.Expression):
                    continue
                if isinstance(item, (exp.Select, exp.SetOperation)):
                    continue
                if isinstance(item, exp.Column):
                    cols.append(item)
                    continue
                _walk(item)

    _walk(select)
    return cols


def _is_inside_count_only(col: exp.Column) -> bool:
    """Return True if `col` is directly inside a `COUNT(...)` or `COUNT(DISTINCT ...)` argument."""
    parent = col.parent
    if isinstance(parent, exp.Count):
        return True
    if isinstance(parent, exp.Distinct) and isinstance(parent.parent, exp.Count):
        return True
    return False


def repair_jointrim(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
) -> list[str]:
    """Generalized redundant-JOIN trimmer.

    Supports:
      - 1 or >= 2 JOINs (drop any single unused join, or drop all unused joins at once)
      - Unqualified columns (resolved via schema when available, or safe on single-table result)
      - FROM-swap when the unused table is in FROM and the sole used table is in JOIN
      - Rewriting COUNT(dropped.col) / COUNT(DISTINCT dropped.col) -> COUNT(*) when a joined
        table is ONLY referenced inside COUNT(...)
    """
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    joins = list(tree.args.get("joins") or [])
    from_clause = tree.args.get("from") or tree.args.get("from_")
    if not joins or not isinstance(from_clause, exp.From) or not isinstance(from_clause.this, exp.Table):
        return []
    if not all(isinstance(j.this, exp.Table) for j in joins):
        return []

    catalog = schema_validator.SchemaCatalog(schema) if schema is not None else None
    from_tbl = from_clause.this
    all_sources = [(from_tbl.name, from_tbl.alias_or_name)] + [
        (j.this.name, j.this.alias_or_name) for j in joins
    ]
    alias_to_idx = {alias.casefold(): i for i, (_t, alias) in enumerate(all_sources)}

    # Determine which table indices are referenced outside JOIN ON (and distinguish COUNT-only refs).
    non_count_used: set[int] = set()
    count_only_used: set[int] = set()
    ambiguous_unqual = False

    select_aliases = {
        e.alias.casefold() for e in tree.expressions if isinstance(e, exp.Alias) and e.alias
    }

    for col in _direct_columns_outside_joins(tree):
        if isinstance(col.this, exp.Star):
            if col.table and col.table.casefold() in alias_to_idx:
                non_count_used.add(alias_to_idx[col.table.casefold()])
            else:
                # Unqualified SELECT * depends on all tables.
                return []
            continue
        if col.table:
            idx = alias_to_idx.get(col.table.casefold())
            if idx is not None:
                if _is_inside_count_only(col):
                    count_only_used.add(idx)
                else:
                    non_count_used.add(idx)
        else:
            clow = col.name.casefold()
            # Ignore explicit SELECT aliases in GROUP/HAVING/ORDER.
            cur = col.parent
            in_post = False
            while cur is not None and cur is not tree:
                if isinstance(cur, (exp.Order, exp.Group, exp.Having)):
                    in_post = True
                    break
                cur = cur.parent
            if in_post and clow in select_aliases:
                continue
            if catalog is not None:
                owners = [i for i, (tname, _a) in enumerate(all_sources) if catalog.has_column(tname, clow)]
                if len(owners) == 1:
                    if _is_inside_count_only(col):
                        count_only_used.add(owners[0])
                    else:
                        non_count_used.add(owners[0])
                elif len(owners) > 1:
                    # Could belong to multiple tables; don't mark every table as unused blindly.
                    ambiguous_unqual = True
                else:
                    # Unknown column (possibly DQS literal).
                    pass
            else:
                # Without schema, unqualified columns are ambiguous across joins unless single-table kept;
                # we can still trim if remaining table is unique and known via qualified cols or FROM.
                ambiguous_unqual = True

    def _remaining_joins_valid(kept_indices: set[int]) -> bool:
        """Ensure every kept join's ON clause only references aliases that are still kept."""
        kept_aliases = {all_sources[i][1].casefold() for i in kept_indices}
        for j_pos, j in enumerate(joins):
            src_idx = j_pos + 1
            if src_idx not in kept_indices:
                continue
            on_clause = j.args.get("on")
            if on_clause is None:
                continue
            for col in on_clause.find_all(exp.Column):
                if col.table and col.table.casefold() not in kept_aliases:
                    return False
        return True

    def _build_trimmed(drop_indices: set[int], rewrite_count: bool = False) -> str | None:
        kept = [i for i in range(len(all_sources)) if i not in drop_indices]
        if not kept:
            return None
        kept_set = set(kept)
        # If keeping >= 2 tables, verify remaining JOIN ON clauses remain connected/valid.
        if len(kept) >= 2 and (0 in drop_indices or not _remaining_joins_valid(kept_set)):
            return None

        changed = tree.copy()
        dropped_aliases = {all_sources[i][1].casefold() for i in drop_indices}

        if rewrite_count:
            def _direct_counts(cur: exp.Expression) -> list[exp.Count]:
                out_c: list[exp.Count] = []
                for arg_key, val in cur.args.items():
                    if cur is changed and arg_key in ("joins", "with_", "with", "from", "from_"):
                        continue
                    items = val if isinstance(val, list) else [val]
                    for item in items:
                        if not isinstance(item, exp.Expression):
                            continue
                        if isinstance(item, (exp.Select, exp.SetOperation)):
                            continue
                        if isinstance(item, exp.Count):
                            out_c.append(item)
                        else:
                            out_c.extend(_direct_counts(item))
                return out_c

            for cnt in _direct_counts(changed):
                arg = cnt.this
                inner_col = None
                if isinstance(arg, exp.Column):
                    inner_col = arg
                elif isinstance(arg, exp.Distinct) and len(arg.expressions) == 1 and isinstance(arg.expressions[0], exp.Column):
                    inner_col = arg.expressions[0]
                if inner_col is not None:
                    if inner_col.table and inner_col.table.casefold() in dropped_aliases:
                        cnt.set("this", exp.Star())
                    elif not inner_col.table and catalog is not None:
                        owners = [i for i, (tname, _a) in enumerate(all_sources) if catalog.has_column(tname, inner_col.name)]
                        if owners and all(o in drop_indices for o in owners):
                            cnt.set("this", exp.Star())

        if 0 in drop_indices:
            # FROM-swap: promote the single remaining joined table into FROM.
            if len(kept) != 1:
                return None
            promoted_join_idx = kept[0] - 1
            promoted_tbl = changed.args["joins"][promoted_join_idx].this.copy()
            changed.set("from", exp.From(this=promoted_tbl))
            changed.set("joins", [])
        else:
            new_joins = [
                j.copy()
                for j_pos, j in enumerate(changed.args.get("joins") or [])
                if (j_pos + 1) not in drop_indices
            ]
            changed.set("joins", new_joins)

        cand = changed.sql(dialect="sqlite")
        if catalog is not None:
            chk = schema_validator.validate_sql_against_schema(cand, catalog)
            if not chk["parse_ok"] or chk["has_hard_error"]:
                return None
        return cand

    candidates: list[str] = []

    # 1. Truly unused joined tables (not referenced anywhere outside JOIN ON).
    strictly_unused_joins = [
        i for i in range(1, len(all_sources)) if i not in non_count_used and i not in count_only_used
    ]
    if not ambiguous_unqual:
        if len(strictly_unused_joins) >= 2:
            c_all = _build_trimmed(set(strictly_unused_joins))
            if c_all:
                candidates.append(c_all)
        for idx in strictly_unused_joins:
            c_one = _build_trimmed({idx})
            if c_one:
                candidates.append(c_one)

    # 2. Joined tables referenced ONLY inside COUNT(dropped.col) -> rewrite to COUNT(*).
    count_only_joins = [
        i for i in range(1, len(all_sources)) if i not in non_count_used and i in count_only_used
    ]
    for idx in count_only_joins:
        c_cnt = _build_trimmed({idx}, rewrite_count=True)
        if c_cnt:
            candidates.append(c_cnt)

    # 3. FROM-swap: FROM table (index 0) is unused, and exactly ONE joined table is used.
    if not ambiguous_unqual and 0 not in non_count_used and 0 not in count_only_used:
        used_joins = sorted(non_count_used | count_only_used)
        if len(used_joins) == 1 and used_joins[0] >= 1:
            drop_set = {i for i in range(len(all_sources)) if i != used_joins[0]}
            c_swap = _build_trimmed(drop_set)
            if c_swap:
                candidates.append(c_swap)

    return _dedup_valid(sql, candidates)


def repair_left_to_inner_join(sql: str) -> list[str]:
    """Convert `LEFT [OUTER] JOIN` into `INNER JOIN` (supports single/multi-SELECT and SetOperation)."""
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []

    left_indices = [
        i for i, j in enumerate(tree.find_all(exp.Join)) if (j.side or "").upper() == "LEFT"
    ]
    if not left_indices:
        return []

    candidates: list[str] = []
    # Convert all LEFT JOINs to INNER JOIN first.
    changed_all = tree.copy()
    for j in changed_all.find_all(exp.Join):
        if (j.side or "").upper() == "LEFT":
            j.set("side", None)
            j.set("kind", "INNER")
    candidates.append(changed_all.sql(dialect="sqlite"))

    # If multiple LEFT JOINs exist, also try converting each individually.
    if len(left_indices) >= 2:
        for target_i in left_indices:
            changed = tree.copy()
            joins = list(changed.find_all(exp.Join))
            joins[target_i].set("side", None)
            joins[target_i].set("kind", "INNER")
            candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def _strip_unused_joins_for_lhs(
    select: exp.Select,
    catalog: schema_validator.SchemaCatalog | None = None,
) -> exp.Select:
    """Return a copy of `select` with WHERE cleared and joins unused by SELECT projections dropped."""
    lhs = select.copy()
    lhs.set("where", None)
    joins = list(lhs.args.get("joins") or [])
    from_clause = lhs.args.get("from") or lhs.args.get("from_")
    if not joins or not isinstance(from_clause, exp.From) or not isinstance(from_clause.this, exp.Table):
        return lhs

    from_tbl = from_clause.this
    from_alias_low = from_tbl.alias_or_name.casefold()
    # Collect aliases referenced in SELECT expressions.
    proj_aliases: set[str] = set()
    has_unqual_proj = False
    for expr in lhs.expressions:
        for col in expr.find_all(exp.Column):
            if col.table:
                proj_aliases.add(col.table.casefold())
            elif not isinstance(col.this, exp.Star):
                has_unqual_proj = True

    # Keep only joins needed by SELECT projections.
    if proj_aliases and proj_aliases == {from_alias_low} and not has_unqual_proj:
        lhs.set("joins", [])
        return lhs

    if has_unqual_proj and not proj_aliases:
        if catalog is None:
            # Without schema, check if base FROM table can serve as clean base-table LHS.
            lhs.set("joins", [])
            return lhs
        unqual_cols = [
            col.name
            for expr in lhs.expressions
            for col in expr.find_all(exp.Column)
            if not col.table and not isinstance(col.this, exp.Star)
        ]
        if unqual_cols and all(catalog.has_column(from_tbl.name, c) for c in unqual_cols):
            lhs.set("joins", [])
            return lhs

    # If a single joined table owns all projected columns (not FROM), swap it into FROM.
    if len(proj_aliases) == 1 and from_alias_low not in proj_aliases and not has_unqual_proj:
        target_alias = next(iter(proj_aliases))
        for j in joins:
            if isinstance(j.this, exp.Table) and j.this.alias_or_name.casefold() == target_alias:
                lhs.set("from", exp.From(this=j.this.copy()))
                lhs.set("joins", [])
                return lhs

    return lhs


def repair_setdiff(
    sql: str,
    question: str = "",
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
) -> list[str]:
    """Repair negation queries using `EXCEPT` with a base-table LHS (avoiding dropped unmatched entities).

    Mode A: Converts `WHERE col != val` or `WHERE NOT (...)` to `base_table_LHS EXCEPT positive_RHS`.
    Mode B: When `question` has an explicit negation cue ("never", "without", "did not", etc.) and
            the query is positive (forgot the negation), builds `base_table_LHS EXCEPT positive_RHS`.
    """
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    if tree.args.get("group") or tree.args.get("limit") or tree.args.get("order"):
        return []
    where = tree.args.get("where")
    if where is None or where.this is None:
        return []

    catalog = schema_validator.SchemaCatalog(schema) if schema is not None else None
    pred = where.this
    has_neg_cue = bool(
        re.search(
            r"\b(never|not|no|without|except|haven't|hasn't|didn't|don't|doesn't)\b",
            question,
            re.I,
        )
    )
    has_strong_neg_cue = bool(
        re.search(
            r"\b(never|without|have not|has not|did not|do not|does not|haven't|hasn't|didn't|don't|doesn't)\b",
            question,
            re.I,
        )
    )

    candidates: list[str] = []

    # Mode A: Negated WHERE predicate (`!=`, `NOT (...)`).
    positive: exp.Expression | None = None
    if isinstance(pred, exp.Not) and pred.this is not None:
        positive = pred.this.copy()
    elif isinstance(pred, exp.NEQ):
        positive = exp.EQ(this=pred.this.copy(), expression=pred.expression.copy())

    if positive is not None and (has_neg_cue or not question):
        rhs = tree.copy()
        rhs.set("where", exp.Where(this=positive))
        base_lhs = _strip_unused_joins_for_lhs(tree, catalog)
        candidates.append(exp.Except(this=base_lhs, expression=rhs.copy(), distinct=True).sql(dialect="sqlite"))

        full_lhs = tree.copy()
        full_lhs.set("where", None)
        if sql_canon.canonical_identity(base_lhs.sql(dialect="sqlite")) != sql_canon.canonical_identity(
            full_lhs.sql(dialect="sqlite")
        ):
            candidates.append(exp.Except(this=full_lhs, expression=rhs.copy(), distinct=True).sql(dialect="sqlite"))

    # Mode B: Positive query where question strongly indicates negation ("never", "have not", etc.).
    elif has_strong_neg_cue:
        has_any_neg_in_sql = any(
            isinstance(n, (exp.Not, exp.NEQ, exp.Except)) for n in tree.walk()
        )
        if not has_any_neg_in_sql:
            rhs = tree.copy()
            base_lhs = _strip_unused_joins_for_lhs(tree, catalog)
            candidates.append(exp.Except(this=base_lhs, expression=rhs.copy(), distinct=True).sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def _split_and_predicates(expr: exp.Expression) -> list[exp.Expression]:
    if isinstance(expr, exp.And):
        return _split_and_predicates(expr.this) + _split_and_predicates(expr.expression)
    return [expr]


def _combine_and_predicates(preds: list[exp.Expression]) -> exp.Expression | None:
    if not preds:
        return None
    cur = preds[0].copy()
    for p in preds[1:]:
        cur = exp.And(this=cur, expression=p.copy())
    return cur


def _is_conflicting_threshold_pred(pred: exp.Expression, threshold: int) -> bool:
    """Return True if a WHERE predicate looks like a bogus raw-column threshold on `threshold`."""
    if isinstance(pred, (exp.GTE, exp.GT, exp.EQ)):
        rhs = pred.expression
        if isinstance(rhs, exp.Literal) and not rhs.is_string:
            try:
                if int(rhs.this) == threshold and isinstance(pred.this, exp.Column):
                    col_low = pred.this.name.lower()
                    if any(k in col_low for k in ("count", "num", "total", "freq", "times")):
                        return True
            except ValueError:
                pass
    return False


def repair_frequency(sql: str, question: str = "") -> list[str]:
    """Safe frequency repair (`GROUP BY ... HAVING COUNT(*) >=/>/= N`) preserving non-conflicting WHERE predicates."""
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select) or not question:
        return []
    # Skip if query already groups with HAVING COUNT(...).
    if tree.args.get("group") and tree.args.get("having"):
        return []
    if any(e.find(exp.AggFunc) for e in tree.expressions):
        return []

    num_pat = r"(one|two|three|four|five|six|seven|eight|nine|ten|[1-9]\d?)"
    op_cls: type[exp.Expression] | None = None
    threshold: int | None = None

    m = re.search(rf"\bat least\s+{num_pat}\b", question, re.I)
    if m:
        op_cls = exp.GTE
    else:
        m = re.search(rf"\b(?:more than|over|greater than)\s+{num_pat}\b", question, re.I)
        if m:
            op_cls = exp.GT
        else:
            m = re.search(rf"\bexactly\s+{num_pat}\b", question, re.I)
            if m:
                op_cls = exp.EQ
    if m is None or op_cls is None:
        return []

    tok = m.group(1).lower()
    threshold = _WORD_NUMERALS.get(tok) if tok in _WORD_NUMERALS else int(tok)
    if threshold is None or threshold < 1:
        return []
    if op_cls is exp.GTE and threshold < 2:
        return []

    proj_cols = [e.unalias() for e in tree.expressions]
    if not proj_cols or not all(isinstance(c, exp.Column) and not isinstance(c.this, exp.Star) for c in proj_cols):
        return []

    candidates: list[str] = []
    changed = tree.copy()
    # Preserve non-conflicting WHERE predicates first!
    where = changed.args.get("where")
    has_subquery_where = bool(where is not None and where.find(exp.Select) is not None)
    if where is not None and where.this is not None:
        kept_preds = [
            p for p in _split_and_predicates(where.this) if not _is_conflicting_threshold_pred(p, threshold)
        ]
        new_where_expr = _combine_and_predicates(kept_preds)
        changed.set("where", exp.Where(this=new_where_expr) if new_where_expr is not None else None)

    changed.set("distinct", None)
    changed.set("group", exp.Group(expressions=[c.copy() for c in proj_cols]))
    having_pred = op_cls(this=exp.Count(this=exp.Star()), expression=exp.Literal.number(threshold))
    changed.set("having", exp.Having(this=having_pred))
    candidates.append(changed.sql(dialect="sqlite"))

    # If WHERE contained a subquery (e.g. misguided `WHERE id IN (SELECT ... HAVING COUNT >= N)`),
    # also emit the clean base-table frequency query without the subquery WHERE.
    if has_subquery_where:
        clean_base = changed.copy()
        clean_base.set("where", None)
        candidates.append(clean_base.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def _question_has_range_cue(question: str) -> bool:
    return bool(
        re.search(
            r"\b(at least|more than|above|over|minimum|or more|no fewer|no less|at most|less than|below|under|maximum|or fewer|or less|greater than|fewer than)\b|>=|<=",
            question,
            re.I,
        )
    )


def _question_mentions_number(question: str, n: int) -> bool:
    if re.search(rf"\b{n}\b", question):
        return True
    for word, val in _WORD_NUMERALS.items():
        if val == n and re.search(rf"\b{word}\b", question, re.I):
            return True
    return False


def repair_numeral_boundary(sql: str, question: str = "") -> list[str]:
    """Repair exact numeral boundaries (`>= N` <-> `= N`) and strict/inclusive inequality boundaries."""
    tree = sql_canon.parse_query(sql)
    if tree is None or not question:
        return []

    candidates: list[str] = []
    has_range_cue = _question_has_range_cue(question)

    # 1. Exact numeral boundary: `>= N` -> `= N` when question mentions N without range words.
    if not has_range_cue:
        def _exact_targets(root: exp.Expression) -> list[exp.GTE]:
            hits: list[exp.GTE] = []
            for pred in root.find_all(exp.GTE):
                if isinstance(pred.expression, exp.Literal) and not pred.expression.is_string:
                    try:
                        val = int(pred.expression.this)
                    except ValueError:
                        continue
                    # Focus on COUNT/aggregate predicates in HAVING or small-count comparisons matching question.
                    in_having = pred.find_ancestor(exp.Having) is not None or pred.find(exp.Count) is not None
                    if (in_having or 1 <= val <= 10) and _question_mentions_number(question, val):
                        hits.append(pred)
            return hits

        targets = _exact_targets(tree)
        if len(targets) >= 2:
            changed_all = tree.copy()
            for pred in _exact_targets(changed_all):
                pred.replace(exp.EQ(this=pred.this.copy(), expression=pred.expression.copy()))
            candidates.append(changed_all.sql(dialect="sqlite"))
        for idx in range(len(targets)):
            changed = tree.copy()
            cur_targets = _exact_targets(changed)
            if idx < len(cur_targets):
                pred = cur_targets[idx]
                pred.replace(exp.EQ(this=pred.this.copy(), expression=pred.expression.copy()))
                candidates.append(changed.sql(dialect="sqlite"))

    # 2. Reverse exact -> range: `= N` -> `>= N` when question explicitly says "at least" / "or more".
    if re.search(r"\b(at least|or more|no fewer|no less)\b", question, re.I):
        for idx, pred in enumerate(tree.find_all(exp.EQ)):
            if (
                isinstance(pred.expression, exp.Literal)
                and not pred.expression.is_string
                and (pred.find_ancestor(exp.Having) is not None or pred.find(exp.Count) is not None)
            ):
                changed = tree.copy()
                target = list(changed.find_all(exp.EQ))[idx]
                target.replace(exp.GTE(this=target.this.copy(), expression=target.expression.copy()))
                candidates.append(changed.sql(dialect="sqlite"))

    # 3. Standard inclusive <-> strict boundary repairs.
    boundary_pairs = [
        (r"\b(at least|or more|no fewer|no less)\b", exp.GT, exp.GTE),
        (r"\b(at most|or fewer|or less|no more)\b", exp.LT, exp.LTE),
        (r"\b(more than|above|over|greater than)\b", exp.GTE, exp.GT),
        (r"\b(less than|below|under|fewer than)\b", exp.LTE, exp.LT),
    ]
    for pattern, old_cls, new_cls in boundary_pairs:
        if re.search(pattern, question, re.I):
            for idx, pred in enumerate(tree.find_all(old_cls)):
                if isinstance(pred.expression, exp.Literal) and not pred.expression.is_string:
                    changed = tree.copy()
                    target = list(changed.find_all(old_cls))[idx]
                    target.replace(new_cls(this=target.this.copy(), expression=target.expression.copy()))
                    candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def repair_distinct_toggle(sql: str) -> list[str]:
    """Toggle top-level SELECT DISTINCT when safe (no GROUP BY or aggregates)."""
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    if tree.args.get("group") or any(tree.find_all(exp.AggFunc)):
        return []
    changed = tree.copy()
    changed.set("distinct", None if tree.args.get("distinct") else exp.Distinct())
    return _dedup_valid(sql, [changed.sql(dialect="sqlite")])


def repair_count_distinct(sql: str, question: str = "") -> list[str]:
    """Toggle COUNT(col) <-> COUNT(DISTINCT col) aligned with question cues."""
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    counts = list(tree.find_all(exp.Count))
    if len(counts) != 1:
        return []
    wants_distinct = bool(re.search(r"\b(distinct|unique|different)\b", question, re.I))
    changed = tree.copy()
    cnt = list(changed.find_all(exp.Count))[0]
    arg = cnt.this
    if wants_distinct and isinstance(arg, exp.Column):
        cnt.set("this", exp.Distinct(expressions=[arg.copy()]))
    elif (not wants_distinct) and isinstance(arg, exp.Distinct) and len(arg.expressions) == 1:
        cnt.set("this", arg.expressions[0].copy())
    else:
        return []
    return _dedup_valid(sql, [changed.sql(dialect="sqlite")])


# ---------------------------------------------------------------------------
# 6. v4 AST repair operators (ALL/ANY rewrite + strictly pub_FAIL AST rules)
# ---------------------------------------------------------------------------

_ANY_NEG_POLARITY_RE = re.compile(
    r"\b(before|earlier|less|lower|smaller|younger|cheaper|fewer|shorter)\b.*\bany\b",
    re.I,
)


def repair_all_any_subquery(sql: str, question: str = "") -> list[str]:
    """Rewrite SQLite-unsupported `> ALL / < ALL / > ANY / < ANY (SELECT ...)` into scalar MIN/MAX subqueries."""
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []

    def _find_targets(root: exp.Expression) -> list[tuple[exp.Expression, str, list[str]]]:
        hits: list[tuple[exp.Expression, str, list[str]]] = []
        for node in root.walk():
            if not isinstance(node, (exp.GT, exp.GTE, exp.LT, exp.LTE)):
                continue
            quant = node.expression
            if not isinstance(quant, (exp.All, exp.Any)):
                continue
            inner = quant.this
            if isinstance(inner, exp.Subquery):
                inner = inner.this
            if not isinstance(inner, exp.Select) or len(inner.expressions) != 1:
                continue
            inner_expr = inner.expressions[0].unalias()
            if isinstance(inner_expr, exp.Star) or (
                isinstance(inner_expr, exp.Column) and isinstance(inner_expr.this, exp.Star)
            ):
                continue
            is_all = isinstance(quant, exp.All)
            is_gt = isinstance(node, (exp.GT, exp.GTE))
            if is_all:
                aggs = ["max"] if is_gt else ["min"]
            elif is_gt:
                aggs = ["min"]
            elif question and _ANY_NEG_POLARITY_RE.search(question):
                aggs = ["min", "max"]
            else:
                aggs = ["max", "min"]
            hits.append((node, "all" if is_all else "any", aggs))
        return hits

    targets = _find_targets(tree)
    if not targets:
        return []

    def _rewrite_node(comp_node: exp.Expression, agg_name: str) -> None:
        quant = comp_node.expression
        inner = quant.this
        if isinstance(inner, exp.Subquery):
            inner = inner.this
        assert isinstance(inner, exp.Select)
        inner_copy = inner.copy()
        inner_expr = inner_copy.expressions[0].unalias()
        if isinstance(inner_expr, exp.AggFunc) or inner_copy.args.get("having") is not None:
            desc_flag = agg_name == "max"
            inner_copy.set(
                "order",
                exp.Order(
                    expressions=[
                        exp.Ordered(this=inner_expr.copy(), desc=desc_flag, nulls_first=(not desc_flag))
                    ]
                ),
            )
            inner_copy.set("limit", exp.Limit(expression=exp.Literal.number(1)))
        else:
            inner_copy.set("distinct", None)
            inner_copy.set("group", None)
            inner_copy.set("order", None)
            agg_cls = exp.Max if agg_name == "max" else exp.Min
            inner_copy.set("expressions", [agg_cls(this=inner_expr.copy())])
        comp_node.set("expression", exp.Subquery(this=inner_copy))

    candidates: list[str] = []
    # Primary rewrite replacing all ALL/ANY comparisons with top-ranked aggregate.
    changed_primary = tree.copy()
    for node, _kind, aggs in _find_targets(changed_primary):
        _rewrite_node(node, aggs[0])
    candidates.append(changed_primary.sql(dialect="sqlite"))

    # Optional secondary candidate when `< ANY` has alternative MIN vs MAX interpretation.
    if any(len(aggs) > 1 for _, _, aggs in targets):
        changed_alt = tree.copy()
        for node, _kind, aggs in _find_targets(changed_alt):
            _rewrite_node(node, aggs[-1])
        candidates.append(changed_alt.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def repair_having_minmax_to_order_limit1(
    sql: str,
    ordered: bool = False,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Rewrite `HAVING COUNT(*) = (SELECT MIN/MAX(...))` -> `ORDER BY COUNT(*) ASC/DESC LIMIT 1` on tied 1-row ordered tasks."""
    if not ordered:
        return []
    if example is not None:
        ex_rc = example.get("row_count", len(example.get("rows") or []))
        if ex_rc != 1:
            return []
    if feedback is not None:
        fb_rc = feedback.get("row_count", len(feedback.get("rows") or []))
        if not feedback.get("ok") or fb_rc <= 1:
            return []

    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    if tree.args.get("group") is None:
        return []
    having = tree.args.get("having")
    if not isinstance(having, exp.Having) or not isinstance(having.this, exp.EQ):
        return []

    eq = having.this
    cnt_node: exp.Count | None = None
    sub_node: exp.Select | None = None
    for side_a, side_b in ((eq.this, eq.expression), (eq.expression, eq.this)):
        if isinstance(side_a, exp.Count):
            inner_sel = side_b.this if isinstance(side_b, exp.Subquery) else side_b
            if isinstance(inner_sel, exp.Select) and len(inner_sel.expressions) == 1:
                cnt_node = side_a
                sub_node = inner_sel
                break
    if cnt_node is None or sub_node is None:
        return []

    sub_expr = sub_node.expressions[0].unalias()
    if isinstance(sub_expr, exp.Min):
        desc = False
    elif isinstance(sub_expr, exp.Max):
        desc = True
    else:
        return []

    changed = tree.copy()
    changed.set("having", None)
    changed.set(
        "order",
        exp.Order(expressions=[exp.Ordered(this=cnt_node.copy(), desc=desc, nulls_first=(not desc))]),
    )
    changed.set("limit", exp.Limit(expression=exp.Literal.number(1)))
    return _dedup_valid(sql, [changed.sql(dialect="sqlite")])


def repair_unwrap_spurious_aggregate(
    sql: str,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Unwrap spurious outer SUM/AVG/MIN/MAX(col) when example['rows'] > 1 and example['columns'] has no aggregate."""
    if example is not None:
        ex_cols = list(example.get("columns") or [])
        ex_rc = example.get("row_count", len(example.get("rows") or []))
        if ex_rc <= 1:
            return []
        if ex_cols and any(parse_example_column_spec(c)["agg"] is not None for c in ex_cols):
            return []
    if feedback is not None:
        fb_rc = feedback.get("row_count", len(feedback.get("rows") or []))
        if not feedback.get("ok") or fb_rc != 1:
            return []

    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    if tree.args.get("group") is not None or tree.args.get("having") is not None:
        return []
    if len(tree.expressions) != 1:
        return []

    proj = tree.expressions[0]
    unaliased = proj.unalias()
    if not isinstance(unaliased, (exp.Sum, exp.Avg, exp.Min, exp.Max)):
        return []
    inner = unaliased.this
    while isinstance(inner, exp.Paren):
        inner = inner.this
    if not isinstance(inner, exp.Column) or isinstance(inner.this, exp.Star):
        return []

    changed = tree.copy()
    changed.set("expressions", [inner.copy()])
    order = changed.args.get("order")
    if isinstance(order, exp.Order):
        for item in order.expressions:
            if isinstance(item, exp.Ordered) and isinstance(
                item.this, (exp.Sum, exp.Avg, exp.Min, exp.Max)
            ):
                item.set("this", inner.copy())
    return _dedup_valid(sql, [changed.sql(dialect="sqlite")])


def repair_bogus_join_to_union(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Convert bogus 2-table suspicious_non_fk_join projecting a shared column into `UNION`."""
    catalog = schema_validator.SchemaCatalog(schema)
    if example is not None:
        ex_cols = list(example.get("columns") or [])
        ex_rc = example.get("row_count", len(example.get("rows") or []))
        if len(ex_cols) != 1:
            return []
        if feedback is not None:
            fb_rc = feedback.get("row_count", len(feedback.get("rows") or []))
            if not feedback.get("ok") or ex_rc <= fb_rc:
                return []
    else:
        ex_cols = []

    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    if (
        tree.args.get("group") is not None
        or tree.args.get("having") is not None
        or tree.args.get("order") is not None
        or tree.args.get("limit") is not None
    ):
        return []

    frm = tree.args.get("from") or tree.args.get("from_")
    joins = list(tree.args.get("joins") or [])
    if (
        len(joins) != 1
        or not isinstance(frm, exp.From)
        or not isinstance(frm.this, exp.Table)
        or not isinstance(joins[0].this, exp.Table)
    ):
        return []

    t1, a1 = frm.this.name, frm.this.alias_or_name
    t2, a2 = joins[0].this.name, joins[0].this.alias_or_name
    if not t1 or not t2 or t1.casefold() == t2.casefold():
        return []

    sval = schema_validator.validate_sql_against_schema(sql, catalog)
    c = sval["counts"]
    if c["suspicious_non_fk_join"] == 0 and c["type_incompatible_join"] == 0:
        return []

    proj_unaliased = [e.unalias() for e in tree.expressions]
    if not proj_unaliased or not all(
        isinstance(p, exp.Column) and not isinstance(p.this, exp.Star) for p in proj_unaliased
    ):
        return []

    target_col: str | None = None
    if len(proj_unaliased) == 2:
        c1, c2 = proj_unaliased
        if c1.name.casefold() != c2.name.casefold():
            return []
        if not (
            c1.table
            and c2.table
            and {c1.table.casefold(), c2.table.casefold()} == {a1.casefold(), a2.casefold()}
        ):
            return []
        if catalog.has_column(t1, c1.name) and catalog.has_column(t2, c1.name):
            target_col = c1.name
    elif len(proj_unaliased) == 1:
        c1 = proj_unaliased[0]
        if catalog.has_column(t1, c1.name) and catalog.has_column(t2, c1.name):
            target_col = c1.name

    if not target_col:
        return []
    if ex_cols:
        spec = parse_example_column_spec(ex_cols[0])
        if spec["agg"] is not None:
            return []
        if spec["inner_norm"] and _norm_alnum(target_col) != spec["inner_norm"]:
            return []

    t1_preds: list[exp.Expression] = []
    t2_preds: list[exp.Expression] = []
    where = tree.args.get("where")
    if where is not None and where.this is not None:
        for pred in _split_and_predicates(where.this):
            cols = [col for col in pred.find_all(exp.Column) if not isinstance(col.this, exp.Star)]
            if not cols:
                return []
            owners: set[str] = set()
            for col in cols:
                if col.table:
                    if col.table.casefold() == a1.casefold():
                        owners.add("t1")
                    elif col.table.casefold() == a2.casefold():
                        owners.add("t2")
                    else:
                        return []
                else:
                    in_t1 = catalog.has_column(t1, col.name)
                    in_t2 = catalog.has_column(t2, col.name)
                    if in_t1 and not in_t2:
                        owners.add("t1")
                    elif in_t2 and not in_t1:
                        owners.add("t2")
                    else:
                        return []
            if owners == {"t1"}:
                t1_preds.append(pred)
            elif owners == {"t2"}:
                t2_preds.append(pred)
            else:
                return []

    b1 = exp.select(sql_canon.make_column(target_col, table=a1)).from_(frm.this.copy())
    b2 = exp.select(sql_canon.make_column(target_col, table=a2)).from_(joins[0].this.copy())
    if t1_preds:
        w1 = _combine_and_predicates(t1_preds)
        if w1 is not None:
            b1.set("where", exp.Where(this=w1))
    if t2_preds:
        w2 = _combine_and_predicates(t2_preds)
        if w2 is not None:
            b2.set("where", exp.Where(this=w2))

    union_sql = exp.Union(this=b1, expression=b2, distinct=True).sql(dialect="sqlite")
    return _dedup_valid(sql, [union_sql])


def repair_both_in_to_intersect(sql: str, question: str = "") -> list[str]:
    """Rewrite `WHERE col IN (v1, v2)` -> `INTERSECT` when question has `both ... and`."""
    if not question or not re.search(r"\bboth\b.*\band\b", question, re.I):
        return []
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    if (
        tree.args.get("group") is not None
        or tree.args.get("having") is not None
        or tree.args.get("order") is not None
        or tree.args.get("limit") is not None
    ):
        return []
    where = tree.args.get("where")
    if where is None or where.this is None:
        return []

    preds = _split_and_predicates(where.this)
    candidates: list[str] = []
    for idx, pred in enumerate(preds):
        if not isinstance(pred, exp.In) or pred.args.get("query") is not None:
            continue
        vals = list(pred.expressions or [])
        if len(vals) != 2:
            continue
        lhs = pred.this
        if lhs is None:
            continue

        b1 = tree.copy()
        b2 = tree.copy()
        b1.set("distinct", None)
        b2.set("distinct", None)

        p1 = [p.copy() for p in preds]
        p2 = [p.copy() for p in preds]
        p1[idx] = exp.EQ(this=lhs.copy(), expression=vals[0].copy())
        p2[idx] = exp.EQ(this=lhs.copy(), expression=vals[1].copy())
        w1 = _combine_and_predicates(p1)
        w2 = _combine_and_predicates(p2)
        if w1 is None or w2 is None:
            continue
        b1.set("where", exp.Where(this=w1))
        b2.set("where", exp.Where(this=w2))
        candidates.append(exp.Intersect(this=b1, expression=b2, distinct=True).sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def repair_same_col_table_swap(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Swap a projected `T1.col` to `T2.col` for another joined table sharing `col` when 0 rows overlap."""
    catalog = schema_validator.SchemaCatalog(schema)
    if feedback is not None and example is not None:
        fb_rows = list(feedback.get("rows") or [])
        ex_rows = list(example.get("rows") or [])
        fb_rc = feedback.get("row_count", len(fb_rows))
        ex_rc = example.get("row_count", len(ex_rows))
        if not feedback.get("ok") or fb_rc <= 0 or ex_rc <= 0:
            return []
        if {_norm_row(r) for r in fb_rows} & {_norm_row(r) for r in ex_rows}:
            return []

    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    tables = _scope_tables(tree)
    if len(tables) < 2:
        return []

    alias_to_table = {alias.casefold(): (tname, alias) for tname, alias, _ in tables}
    candidates: list[str] = []
    for idx, expr in enumerate(tree.expressions):
        unaliased = expr.unalias()
        if (
            not isinstance(unaliased, exp.Column)
            or not unaliased.table
            or isinstance(unaliased.this, exp.Star)
        ):
            continue
        cur_entry = alias_to_table.get(unaliased.table.casefold())
        if cur_entry is None:
            continue
        _cur_tname, cur_alias = cur_entry
        for other_tname, other_alias, _ in tables:
            if other_alias.casefold() == cur_alias.casefold():
                continue
            if catalog.has_column(other_tname, unaliased.name):
                changed = tree.copy()
                new_col = sql_canon.make_column(unaliased.name, table=other_alias)
                new_exprs = list(changed.expressions)
                if isinstance(new_exprs[idx], exp.Alias) and new_exprs[idx].alias:
                    new_exprs[idx].set("this", new_col)
                else:
                    new_exprs[idx] = new_col
                changed.set("expressions", new_exprs)
                candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def repair_duplicate_groupby_to_pk(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Switch `GROUP BY non_pk` -> `GROUP BY PK` when `example['rows']` exhibits duplicate grouped keys."""
    if example is None:
        return []
    ex_rows = list(example.get("rows") or [])
    ex_cols = list(example.get("columns") or [])
    ex_rc = example.get("row_count", len(ex_rows))
    if ex_rc < 2 or len(ex_rows) < 2 or not ex_cols:
        return []
    if feedback is not None:
        fb_rc = feedback.get("row_count", len(feedback.get("rows") or []))
        if not feedback.get("ok") or fb_rc >= ex_rc:
            return []

    specs = [parse_example_column_spec(c) for c in ex_cols]
    non_agg_indices = [i for i, sp in enumerate(specs) if sp["agg"] is None]
    if not non_agg_indices or len(non_agg_indices) >= len(specs):
        return []
    key_tuples = [
        tuple(_norm_cell(r[i]) for i in non_agg_indices if i < len(r)) for r in ex_rows
    ]
    if len(set(key_tuples)) >= len(key_tuples):
        return []

    catalog = schema_validator.SchemaCatalog(schema)
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    group = tree.args.get("group")
    if not isinstance(group, exp.Group) or not group.expressions:
        return []

    tables = _scope_tables(tree)
    candidates: list[str] = []
    for idx, g_expr in enumerate(group.expressions):
        if not isinstance(g_expr, exp.Column) or isinstance(g_expr.this, exp.Star):
            continue
        tname, cname = _resolve_table_for_column(tree, g_expr, catalog)
        if not tname:
            continue
        tbl = catalog.get_table(tname)
        if tbl is None or len(tbl["primary_keys"]) != 1:
            continue
        pk = tbl["primary_keys"][0]
        if cname.casefold() == pk.casefold():
            continue
        alias_to_use = g_expr.table or None
        if alias_to_use is None and len(tables) >= 2:
            alias_to_use = next(
                (al for tn, al, _ in tables if tn.casefold() == tname.casefold()),
                None,
            )
        changed = tree.copy()
        grp_copy = changed.args["group"]
        grp_copy.expressions[idx] = sql_canon.make_column(pk, table=alias_to_use)
        candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates)


def repair_missing_groupby_on_agg_col(
    sql: str,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Add GROUP BY over bare non-agg columns when agg+column SELECT collapses fb_rc==1 vs ex_rc>1."""
    if feedback is None or example is None or not feedback.get("ok"):
        return []
    fb_rc = feedback.get("row_count", len(feedback.get("rows") or []))
    ex_rc = example.get("row_count", len(example.get("rows") or []))
    if fb_rc != 1 or ex_rc <= 1:
        return []

    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select) or tree.args.get("group") is not None:
        return []

    has_agg = any(e.find(exp.AggFunc) is not None for e in tree.expressions)
    if not has_agg:
        return []

    bare_cols: list[exp.Column] = []
    seen_col_keys: set[str] = set()
    for expr in tree.expressions:
        inner = expr.unalias() if hasattr(expr, "unalias") else expr
        if isinstance(inner, exp.Column) and not isinstance(inner.this, exp.Star):
            col_key = inner.sql(dialect="sqlite").casefold()
            if col_key not in seen_col_keys:
                seen_col_keys.add(col_key)
                bare_cols.append(inner.copy())

    if not bare_cols:
        return []

    changed = tree.copy().group_by(*bare_cols)
    return _dedup_valid(sql, [changed.sql(dialect="sqlite")])


# ---------------------------------------------------------------------------
# 5. v5 repair operators (strictly generalizable lexical/FK/hallucination fixes)
# ---------------------------------------------------------------------------

_BOOL_STOP_WORDS = frozenset({"true", "false", "yes", "no", "null", "none"})
_ALPHA_COL_BONUSES = frozenset(
    {"name", "title", "details", "detail", "label", "description", "address", "text", "city", "country"}
)


def _lex_token_set(text: str) -> set[str]:
    """Tokenize identifier or question text with camelCase splitting and plural normalization."""
    out: set[str] = set()
    for tok in schema_validator._ident_tokens(text or ""):
        if len(tok) <= 1:
            continue
        out.add(tok)
        if len(tok) > 5 and tok.endswith(("sses", "ches", "shes")):
            out.add(tok[:-2])
        elif len(tok) > 4 and tok.endswith("xes"):
            out.add(tok[:-2])
        else:
            out.add(schema_validator._singularize(tok))
    return out


def _resolve_select_column_table(
    col: exp.Column,
    tables: list[tuple[str, str, bool]],
    catalog: schema_validator.SchemaCatalog,
) -> str | None:
    """Resolve `col` to a unique table name in `tables`, or None if ambiguous/unresolved."""
    if col.table:
        tlow = col.table.casefold()
        for tname, alias, _is_from in tables:
            if alias.casefold() == tlow:
                return tname
        return None
    owners = [tname for tname, _alias, _is_from in tables if catalog.has_column(tname, col.name)]
    return owners[0] if len(owners) == 1 else None


def _is_numeric_column_context(col: exp.Column, stop_at: exp.Select) -> bool:
    """Return True when `col` sits inside a numeric cast, numeric aggregate, or inequality."""
    cur = col.parent
    depth = 0
    while cur is not None and cur is not stop_at and depth < 4:
        if isinstance(cur, (exp.Avg, exp.Sum)):
            return True
        if isinstance(cur, exp.Cast):
            to_type = str(cur.args.get("to") or "").upper()
            if any(k in to_type for k in ("INT", "REAL", "FLOA", "DOUB", "NUM", "DEC")):
                return True
        if isinstance(cur, (exp.GT, exp.GTE, exp.LT, exp.LTE)):
            other = cur.expression if cur.this is col else cur.this
            if isinstance(other, exp.Literal) and not other.is_string:
                return True
        cur = cur.parent
        depth += 1
    return False


def _column_clause_allowed(col: exp.Column, select: exp.Select) -> bool:
    """Return True when `col` sits inside SELECT, WHERE, HAVING, ORDER BY, or an AggFunc."""
    if col.find_ancestor(exp.AggFunc) is not None:
        return True
    cur = col.parent
    while cur is not None and cur is not select:
        if isinstance(cur, (exp.Where, exp.Having, exp.Order)):
            return True
        if isinstance(cur, exp.Group):
            return False
        cur = cur.parent
    # Top-level column directly under Select (projection) vs elsewhere.
    parent = col.parent
    while isinstance(parent, exp.Alias):
        parent = parent.parent
    return parent is select or any(
        col is expr or col in expr.find_all(exp.Column) for expr in select.expressions
    )


def repair_lexical_column_substitution(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog,
    question: str = "",
    limit: int = 2,
) -> list[str]:
    """Swap a non-PK column in SELECT/WHERE/HAVING/AggFunc with a same-table sibling having
    strictly higher question lexical token overlap and compatible numeric/text affinity.
    """
    if not question:
        return []
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []
    q_tokens = _lex_token_set(question)
    if not q_tokens:
        return []
    catalog = schema_validator._as_catalog(schema)

    ranked_swaps: list[tuple[tuple[int, int, float, int, int], int, str, str, str]] = []
    for sel_idx, sel in enumerate(tree.find_all(exp.Select)):
        tables = _scope_tables(sel)
        if not tables:
            continue
        select_aliases = {
            e.alias.casefold() for e in sel.expressions if isinstance(e, exp.Alias) and e.alias
        }
        direct_cols = _direct_columns_outside_joins(sel)
        referenced_cols: set[tuple[str, str]] = set()
        grouped_cols: dict[tuple[str, str], dict[str, Any]] = {}

        for col in direct_cols:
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
            tname = _resolve_select_column_table(col, tables, catalog)
            if not tname:
                continue
            referenced_cols.add((tname.casefold(), col.name.casefold()))
            if not _column_clause_allowed(col, sel):
                continue
            cinfo = catalog.get_column(tname, col.name)
            if cinfo is None or cinfo["is_pk"] or schema_validator._looks_like_key_col(col.name):
                continue
            key = (tname.casefold(), col.name.casefold())
            entry = grouped_cols.setdefault(
                key,
                {"tname": tname, "cname": col.name, "cinfo": cinfo, "in_num": False},
            )
            if _is_numeric_column_context(col, sel):
                entry["in_num"] = True

        for (tlow, clow), entry in grouped_cols.items():
            tname = entry["tname"]
            cinfo = entry["cinfo"]
            tbl = catalog.get_table(tname)
            if tbl is None:
                continue
            fam_a = cinfo["type_family"]
            if fam_a == "BLOB":
                continue
            cur_toks = _lex_token_set(entry["cname"])
            cur_ov = len(cur_toks & q_tokens)

            for pos, sib_name in enumerate(tbl["column_order"]):
                sib_low = sib_name.casefold()
                if sib_low == clow or (tlow, sib_low) in referenced_cols:
                    continue
                sib_info = catalog.get_column(tname, sib_name)
                if sib_info is None or sib_info["is_pk"] or schema_validator._looks_like_key_col(sib_name):
                    continue
                fam_b = sib_info["type_family"]
                if fam_b == "BLOB":
                    continue
                if "DATETIME" in (fam_a, fam_b) and fam_a != fam_b and "UNKNOWN" not in (fam_a, fam_b):
                    continue
                if not schema_validator.are_types_compatible(fam_a, fam_b):
                    if not (
                        entry["in_num"]
                        and {fam_a, fam_b} <= {"INTEGER", "REAL", "TEXT", "UNKNOWN", "OTHER"}
                    ):
                        continue
                sib_toks = _lex_token_set(sib_name)
                sib_ov = len(sib_toks & q_tokens)
                if sib_ov <= cur_ov:
                    continue
                gain = sib_ov - cur_ov
                shared_col = len(sib_toks & cur_toks)
                ratio = float(sib_ov) / float(max(1, len(sib_toks)))
                score = (gain, shared_col, ratio, int(fam_a == fam_b), -pos)
                ranked_swaps.append((score, sel_idx, tlow, clow, sib_name))

    ranked_swaps.sort(key=lambda item: item[0], reverse=True)
    candidates: list[str] = []
    for _score, sel_idx, tlow, clow, sib_name in ranked_swaps:
        changed = tree.copy()
        sel_c = list(changed.find_all(exp.Select))[sel_idx]
        tables_c = _scope_tables(sel_c)
        modified = False
        for col in _direct_columns_outside_joins(sel_c):
            if isinstance(col.this, exp.Star) or col.name.casefold() != clow:
                continue
            owner = _resolve_select_column_table(col, tables_c, catalog)
            if owner and owner.casefold() == tlow:
                col.set("this", sql_canon.make_identifier(sib_name))
                modified = True
        if not modified:
            continue
        cand_sql = changed.sql(dialect="sqlite")
        chk = schema_validator.validate_sql_against_schema(cand_sql, catalog)
        if chk["parse_ok"] and not chk["has_hard_error"]:
            candidates.append(cand_sql)
        if len(candidates) >= limit * 2:
            break

    return _dedup_valid(sql, candidates, limit=limit)


def repair_alpha_order_fk(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog,
    question: str = "",
    ordered: bool = False,
    allow_without_alpha_cue: bool = False,
    limit: int = 2,
) -> list[str]:
    """When alphabetically ordering by an *_id / PK / FK column, follow the FK to the
    referenced table and sort by its descriptive text/name/details column instead.
    """
    has_alpha = bool(re.search(r"\b(alphabetical|lexicographical|alphabetically)\b", question or "", re.I))
    if not (has_alpha or (allow_without_alpha_cue and ordered)):
        return []
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    order = tree.args.get("order")
    if order is None or not order.expressions:
        return []

    catalog = schema_validator._as_catalog(schema)
    tables = _scope_tables(tree)
    if not tables:
        return []
    q_tokens = _lex_token_set(question)
    table_to_aliases: dict[str, list[str]] = {}
    for tname, alias, _is_from in tables:
        table_to_aliases.setdefault(tname.casefold(), []).append(alias)

    candidates: list[str] = []
    for item_idx, item in enumerate(order.expressions):
        inner = item.this
        if not isinstance(inner, exp.Column) or isinstance(inner.this, exp.Star):
            continue
        low = inner.name.casefold()
        if not (low == "id" or low.endswith("_id") or schema_validator._looks_like_key_col(inner.name)):
            continue
        src_tname = _resolve_select_column_table(inner, tables, catalog)
        if not src_tname:
            continue
        src_cinfo = catalog.get_column(src_tname, inner.name)
        if src_cinfo is None:
            continue
        if src_cinfo["type_family"] not in ("INTEGER", "REAL", "UNKNOWN", "OTHER") and not (
            low == "id" or low.endswith("_id")
        ):
            continue
        src_alias = (
            inner.table
            if inner.table
            else next(al for tn, al, _ in tables if tn.casefold() == src_tname.casefold())
        )

        # Follow FK edge(s) where src.col points to dst's PK.
        fk_edges = [
            (dst_tname, fc, tc, is_decl)
            for dst_tname, fc, tc, is_decl in catalog.neighbors(src_tname, allow_implicit=True)
            if fc.casefold() == low
            and dst_tname.casefold() != src_tname.casefold()
            and (catalog.get_column(dst_tname, tc) or {}).get("is_pk")
        ]
        if not fk_edges:
            continue
        fk_edges.sort(
            key=lambda e: (
                int(e[3]),
                len(_lex_token_set(e[0]) & q_tokens),
                int(e[0].casefold() in table_to_aliases),
            ),
            reverse=True,
        )

        for dst_tname, fc, tc, _is_decl in fk_edges[:2]:
            dst_tbl = catalog.get_table(dst_tname)
            if dst_tbl is None:
                continue
            text_cols: list[tuple[tuple[int, int, int], str]] = []
            for pos, cname in enumerate(dst_tbl["column_order"]):
                cinfo = dst_tbl["columns"][cname.casefold()]
                if cinfo["is_pk"] or schema_validator._looks_like_key_col(cname):
                    continue
                if cinfo["type_family"] not in ("TEXT", "UNKNOWN"):
                    continue
                ctoks = _lex_token_set(cname)
                sc = (
                    len(ctoks & q_tokens),
                    len(ctoks & _ALPHA_COL_BONUSES),
                    -pos,
                )
                text_cols.append((sc, cname))
            text_cols.sort(key=lambda x: x[0], reverse=True)
            if not text_cols:
                continue

            for _sc, text_col in text_cols[:2]:
                changed = tree.copy()
                prior_aliases = table_to_aliases.get(dst_tname.casefold())
                if prior_aliases:
                    dst_alias = prior_aliases[0]
                else:
                    schema_validator._auto_qualify_existing_unqualified(changed, dst_tname, catalog)
                    existing_aliases = {al.casefold() for _tn, al, _f in _scope_tables(changed)}
                    dst_alias = dst_tname
                    if dst_alias.casefold() in existing_aliases:
                        k = 1
                        while f"_j{k}" in existing_aliases:
                            k += 1
                        dst_alias = f"_j{k}"
                    tbl_node = exp.Table(this=sql_canon.make_identifier(dst_tname))
                    if dst_alias != dst_tname:
                        tbl_node.set("alias", exp.TableAlias(this=sql_canon.make_identifier(dst_alias)))
                    on_eq = sql_canon.make_column(fc, table=src_alias).eq(
                        sql_canon.make_column(tc, table=dst_alias)
                    )
                    joins_c = list(changed.args.get("joins") or [])
                    joins_c.append(exp.Join(this=tbl_node, on=on_eq))
                    changed.set("joins", joins_c)

                ord_item = changed.args["order"].expressions[item_idx]
                ord_item.set("this", sql_canon.make_column(text_col, table=dst_alias))
                cand_sql = changed.sql(dialect="sqlite")
                chk = schema_validator.validate_sql_against_schema(cand_sql, catalog)
                if chk["parse_ok"] and not chk["has_hard_error"] and not chk["has_join_defect"]:
                    candidates.append(cand_sql)

    return _dedup_valid(sql, candidates, limit=limit)


def _is_unmentioned_eq_literal(pred: exp.Expression, question: str) -> bool:
    """Return True if `pred` is `col = 'Literal'` (incl. LOWER()) whose >=3-char alpha words
    (ignoring booleans/dates) do not appear anywhere in `question`.
    """
    node = pred
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.Not) or not isinstance(node, exp.EQ):
        return False

    lit_val: str | None = None
    for lhs, rhs in ((node.this, node.expression), (node.expression, node.this)):
        col = lhs.this if isinstance(lhs, exp.Lower) else lhs
        lit = rhs.this if isinstance(rhs, exp.Lower) else rhs
        if isinstance(col, exp.Column) and isinstance(lit, exp.Literal) and lit.is_string:
            lit_val = str(lit.this or "")
            break
    if lit_val is None:
        return False

    stripped = lit_val.strip()
    if not stripped or re.fullmatch(r"[\d:/.\-TZ,\s%]+", stripped):
        return False
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stripped)
    alpha_toks = [w for w in re.findall(r"[a-z]{3,}", spaced.lower()) if w not in _BOOL_STOP_WORDS]
    if not alpha_toks:
        return False

    q_low = (question or "").lower()
    q_tokens = _lex_token_set(question)
    for tok in alpha_toks:
        if tok in q_low or schema_validator._singularize(tok) in q_tokens or (_lex_token_set(tok) & q_tokens):
            return False
    return True


_UNMENTIONED_BOOL_COL_STOP = frozenset({"if", "the", "and", "for", "is", "are", "has", "was", "not"})


def _is_unmentioned_eq_bool(pred: exp.Expression, question: str) -> bool:
    """Return True if `pred` is `col = TRUE/FALSE` where a >=3-char col token is absent from `question`."""
    node = pred
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.Not) or not isinstance(node, exp.EQ):
        return False
    col_node: exp.Column | None = None
    for lhs, rhs in ((node.this, node.expression), (node.expression, node.this)):
        if isinstance(lhs, exp.Column) and isinstance(rhs, exp.Boolean):
            col_node = lhs
            break
    if col_node is None:
        return False
    q_low = (question or "").lower()
    ctoks = [
        w
        for w in re.findall(r"[a-z]{3,}", (col_node.name or "").lower())
        if w not in _UNMENTIONED_BOOL_COL_STOP
    ]
    return bool(ctoks and any(tok not in q_low for tok in ctoks))


def _pred_eq_string_col_and_lit(pred: exp.Expression) -> tuple[exp.Column, str] | None:
    """Return `(col, lit_str)` when `pred` is `col = 'Lit'` (incl. LOWER()), else None."""
    node = pred
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.Not) or not isinstance(node, exp.EQ):
        return None
    for lhs, rhs in ((node.this, node.expression), (node.expression, node.this)):
        col = lhs.this if isinstance(lhs, exp.Lower) else lhs
        lit = rhs.this if isinstance(rhs, exp.Lower) else rhs
        if isinstance(col, exp.Column) and isinstance(lit, exp.Literal) and lit.is_string:
            return (col, str(lit.this or ""))
    return None


def repair_hallucinated_filter(
    sql: str,
    question: str = "",
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
    limit: int = 2,
    include_unmentioned_bool: bool = False,
    drop_contaminated_alias_preds: bool = False,
    jointrim_hops: int = 1,
) -> list[str]:
    """Strip conjunctive `WHERE col = 'Literal'` (and optionally unmentioned `col = TRUE/FALSE`)
    predicates absent from `question`, trimming resulting unused JOINs via iterative `repair_jointrim`.
    """
    if not question:
        return []
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []
    catalog = schema_validator._as_catalog(schema) if schema is not None else None
    hops = max(1, int(jointrim_hops))

    candidates: list[str] = []
    for sel_idx, sel in enumerate(tree.find_all(exp.Select)):
        where = sel.args.get("where")
        if where is None or where.this is None:
            continue
        preds = _split_and_predicates(where.this)
        bad_indices: list[int] = []
        contaminated_aliases: set[str] = set()
        for i, p in enumerate(preds):
            is_bad = _is_unmentioned_eq_literal(p, question) or (
                include_unmentioned_bool and _is_unmentioned_eq_bool(p, question)
            )
            if is_bad:
                bad_indices.append(i)
                for col in p.find_all(exp.Column):
                    if col.table:
                        contaminated_aliases.add(col.table.casefold())
        if not bad_indices:
            continue

        drop_groups: list[set[int]] = []
        if drop_contaminated_alias_preds and contaminated_aliases:
            # Also drop companion string-literal EQ filters on an already-contaminated alias.
            extra_bad = set(bad_indices)
            for i, p in enumerate(preds):
                if i in extra_bad:
                    continue
                pair = _pred_eq_string_col_and_lit(p)
                if pair is not None and pair[0].table and pair[0].table.casefold() in contaminated_aliases:
                    extra_bad.add(i)
            if len(extra_bad) > len(bad_indices):
                drop_groups.append(extra_bad)
        if len(bad_indices) >= 2:
            drop_groups.append(set(bad_indices))
        for idx in bad_indices:
            drop_groups.append({idx})

        for drop_set in drop_groups:
            kept = [p.copy() for i, p in enumerate(preds) if i not in drop_set]
            changed = tree.copy()
            sel_c = list(changed.find_all(exp.Select))[sel_idx]
            combined = _combine_and_predicates(kept) if kept else None
            sel_c.set("where", exp.Where(this=combined) if combined is not None else None)
            stripped_sql = changed.sql(dialect="sqlite")
            trimmed: list[str] = []
            cur_frontier = [stripped_sql]
            for _ in range(hops):
                nxt_frontier: list[str] = []
                for cur_s in cur_frontier:
                    nxt_frontier.extend(repair_jointrim(cur_s, schema=catalog))
                if not nxt_frontier:
                    break
                trimmed = nxt_frontier
                cur_frontier = nxt_frontier
            for cand in [*trimmed, stripped_sql]:
                if catalog is not None:
                    chk = schema_validator.validate_sql_against_schema(cand, catalog)
                    if not chk["parse_ok"] or chk["has_hard_error"]:
                        continue
                candidates.append(cand)

    return _dedup_valid(sql, candidates, limit=limit)


_GROUPBY_DISPLAY_NAME_RE = re.compile(r"^(?:name|title|.*_name|.*_title)$", re.I)


def repair_groupby_name_to_pk(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog,
) -> list[str]:
    """Refine `GROUP BY joined_entity.name/title` -> `GROUP BY joined_entity.PK` when PK participates in a JOIN ON."""
    if schema is None:
        return []
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    joins = list(tree.args.get("joins") or [])
    grp = tree.args.get("group")
    if not joins or grp is None or len(grp.expressions) != 1:
        return []
    gcol = grp.expressions[0]
    if not isinstance(gcol, exp.Column) or isinstance(gcol.this, exp.Star):
        return []
    if not _GROUPBY_DISPLAY_NAME_RE.match(gcol.name or ""):
        return []

    catalog = schema_validator._as_catalog(schema)
    scope_tbls = schema_validator._scope_tables(tree)
    owner: tuple[str, str] | None = None
    if gcol.table:
        g_tref = gcol.table.casefold()
        for tn, al, _ in scope_tbls:
            if al.casefold() == g_tref and catalog.has_column(tn, gcol.name):
                owner = (tn, al)
                break
    else:
        owners = [(tn, al) for tn, al, _ in scope_tbls if catalog.has_column(tn, gcol.name)]
        if len(owners) == 1:
            owner = owners[0]
    if owner is None:
        return []

    tname, alias = owner
    tinfo = catalog.get_table(tname)
    if tinfo is None:
        return []
    pks = [c["name"] for c in tinfo["columns"].values() if c.get("pk")]
    if len(pks) != 1:
        return []
    pk = pks[0]
    if pk.casefold() == gcol.name.casefold():
        return []

    on_cols: list[tuple[str, str]] = []
    for j in joins:
        on_expr = j.args.get("on")
        if on_expr is not None:
            for col in on_expr.find_all(exp.Column):
                on_cols.append((col.table.casefold() if col.table else "", col.name.casefold()))
    alias_low = alias.casefold()
    pk_low = pk.casefold()
    if not any(cname == pk_low and (tref == alias_low or tref == "") for tref, cname in on_cols):
        return []

    changed = tree.copy()
    changed.args["group"].expressions[0].replace(sql_canon.make_column(pk, table=alias))
    cand = changed.sql(dialect="sqlite")
    chk = schema_validator.validate_sql_against_schema(cand, catalog)
    if not chk["parse_ok"] or chk["has_hard_error"]:
        return []
    return _dedup_valid(sql, [cand], limit=1)


# ---------------------------------------------------------------------------
# 6. v6 high-precision generalizable AST operators
# ---------------------------------------------------------------------------

def repair_avg_sum_unused_join_to_in(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
) -> list[str]:
    """Rewrite `SELECT AVG/SUM(T1.col) FROM T1 JOIN T2 ON T1.k1 = T2.k2` (no GROUP BY,
    T2 completely unused outside ON) to `WHERE T1.k1 IN (SELECT k2 FROM T2)` to avoid
    1-to-many join duplication of aggregates.
    """
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select) or tree.args.get("group") is not None:
        return []
    joins = list(tree.args.get("joins") or [])
    if len(joins) != 1:
        return []
    if not any(isinstance(e.unalias(), (exp.Avg, exp.Sum)) for e in tree.expressions):
        return []
    frm = tree.args.get("from") or tree.args.get("from_")
    if not isinstance(frm, exp.From) or not isinstance(frm.this, exp.Table) or not isinstance(joins[0].this, exp.Table):
        return []

    catalog = schema_validator._as_catalog(schema) if schema is not None else None
    t1_name, t1_al = frm.this.name, frm.this.alias_or_name.casefold()
    t2_name, t2_al = joins[0].this.name, joins[0].this.alias_or_name.casefold()
    on_eq = joins[0].args.get("on")
    if not isinstance(on_eq, exp.EQ) or not (isinstance(on_eq.this, exp.Column) and isinstance(on_eq.expression, exp.Column)):
        return []

    on_ids = {id(c) for j in joins if j.args.get("on") is not None for c in j.args["on"].find_all(exp.Column)}
    non_on_cols = [c for c in tree.find_all(exp.Column) if id(c) not in on_ids]
    for col in non_on_cols:
        if isinstance(col.this, exp.Star):
            if col.table and col.table.casefold() == t2_al:
                return []
            continue
        if col.table:
            if col.table.casefold() == t2_al:
                return []
        elif catalog is not None and not catalog.has_column(t1_name, col.name) and catalog.has_column(t2_name, col.name):
            return []

    c1, c2 = on_eq.this, on_eq.expression
    c1_t, c2_t = (c1.table or "").casefold(), (c2.table or "").casefold()
    if c1_t == t1_al and c2_t == t2_al:
        k1, k2 = c1, c2
    elif c2_t == t1_al and c1_t == t2_al:
        k1, k2 = c2, c1
    else:
        return []

    changed = tree.copy()
    changed.set("joins", [])
    sub = exp.Select(expressions=[sql_canon.make_column(k2.name)]).from_(
        exp.Table(this=sql_canon.make_identifier(t2_name))
    )
    in_pred = exp.In(this=k1.copy(), query=exp.Subquery(this=sub))
    w = changed.args.get("where")
    new_where = exp.And(this=w.this.copy(), expression=in_pred) if (w is not None and w.this is not None) else in_pred
    changed.set("where", exp.Where(this=new_where))
    cand = changed.sql(dialect="sqlite")
    if catalog is not None:
        chk = schema_validator.validate_sql_against_schema(cand, catalog)
        if not chk["parse_ok"] or chk["has_hard_error"]:
            return []
    return _dedup_valid(sql, [cand], limit=1)


def repair_not_exists_outer_pred(sql: str) -> list[str]:
    """Rewrite `SELECT ... WHERE NOT EXISTS (SELECT ... WHERE ... AND outer_tbl.col op val)`
    into `SELECT ... EXCEPT SELECT ... WHERE outer_tbl.col op val` when outer predicates
    were mistakenly placed inside the negated EXISTS subquery.
    """
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    where = tree.args.get("where")
    if where is None or where.this is None:
        return []
    outer_tables = {al.casefold() for _tn, al, _f in _scope_tables(tree)}
    if not outer_tables:
        return []

    top_preds = _split_and_predicates(where.this)
    candidates: list[str] = []
    for pred_idx, top_pred in enumerate(top_preds):
        node = top_pred.this if isinstance(top_pred, exp.Paren) else top_pred
        if not (isinstance(node, exp.Not) and isinstance(node.this, exp.Exists)):
            continue
        ex_n = node.this
        sub_sel = ex_n.this.this if isinstance(ex_n.this, exp.Subquery) else ex_n.this
        if not isinstance(sub_sel, exp.Select) or sub_sel.args.get("where") is None:
            continue
        sub_tbls = {tb.alias_or_name.casefold() for tb in sub_sel.find_all(exp.Table)}
        moved_preds: list[exp.Expression] = []
        for sp in _split_and_predicates(sub_sel.args["where"].this):
            sp_inner = sp.this if isinstance(sp, exp.Paren) else sp
            if isinstance(sp_inner, exp.EQ) and isinstance(sp_inner.this, exp.Column) and isinstance(sp_inner.expression, exp.Column):
                continue
            cols = list(sp.find_all(exp.Column))
            if cols and all(
                c.table and c.table.casefold() in outer_tables and c.table.casefold() not in sub_tbls
                for c in cols
            ):
                moved_preds.append(sp.copy())
        if not moved_preds:
            continue

        remaining_outer = [p.copy() for i, p in enumerate(top_preds) if i != pred_idx]
        lhs = tree.copy()
        lhs.set("distinct", None)
        lhs.set(
            "where",
            exp.Where(this=_combine_and_predicates(remaining_outer)) if remaining_outer else None,
        )
        rhs = lhs.copy()
        rhs_preds = remaining_outer + moved_preds
        rhs.set("where", exp.Where(this=_combine_and_predicates(rhs_preds)))
        cand = exp.Except(this=lhs, expression=rhs, distinct=True).sql(dialect="sqlite")
        candidates.append(cand)

    return _dedup_valid(sql, candidates, limit=2)


def repair_most_groupby_sum(
    sql: str,
    question: str = "",
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """On `pub_FAIL` 1-row scalar vs 1-row `ORDER BY num LIMIT 1` (no GROUP BY, superlative cue),
    rewrite `SELECT g FROM t ORDER BY num LIMIT 1` into `SELECT g FROM t GROUP BY g ORDER BY SUM(num) DESC/ASC LIMIT 1`.
    """
    if feedback is None or example is None or not feedback.get("ok"):
        return []
    fb_rc = feedback.get("row_count", len(feedback.get("rows") or []))
    ex_rc = example.get("row_count", len(example.get("rows") or []))
    if fb_rc != 1 or ex_rc != 1:
        return []
    if not re.search(r"\b(most|highest|largest|greatest|lowest|smallest|least|total)\b", question or "", re.I):
        return []

    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select) or tree.args.get("group") or tree.args.get("having"):
        return []
    if len(tree.expressions) != 1 or any(e.find(exp.AggFunc) for e in tree.expressions):
        return []
    ord_n = tree.args.get("order")
    lim_n = tree.args.get("limit")
    if ord_n is None or lim_n is None or len(ord_n.expressions) != 1:
        return []
    p0 = tree.expressions[0].unalias()
    o0 = ord_n.expressions[0]
    if not isinstance(p0, exp.Column) or not isinstance(o0.this, exp.Column):
        return []
    if p0.name.casefold() == o0.this.name.casefold():
        return []

    prefer_asc = bool(re.search(r"\b(lowest|smallest|least)\b", question or "", re.I)) and not bool(
        re.search(r"\b(most|highest|largest|greatest)\b", question or "", re.I)
    )
    directions = (False, True) if prefer_asc else (True, False)
    candidates: list[str] = []
    for desc in directions:
        changed = tree.copy()
        changed.set("distinct", None)
        changed.set("group", exp.Group(expressions=[p0.copy()]))
        changed.set("order", exp.Order(expressions=[exp.Ordered(this=exp.Sum(this=o0.this.copy()), desc=desc)]))
        candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates, limit=2)


def repair_unmentioned_leaf_count_join(
    sql: str,
    question: str = "",
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
) -> list[str]:
    """Trim an unmentioned leaf JOIN on 2+-join COUNT(leaf.col) queries when `col` exists on
    the preceding joined table, rewriting COUNT(leaf.col) to COUNT(*).
    """
    if not question or schema is None:
        return []
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    joins = list(tree.args.get("joins") or [])
    if len(joins) < 2:
        return []
    last_j, prev_j = joins[-1], joins[-2]
    if not (isinstance(last_j.this, exp.Table) and isinstance(prev_j.this, exp.Table)):
        return []
    j_name = last_j.this.name
    j_al = last_j.this.alias_or_name.casefold()
    parent_name = prev_j.this.name
    q_low = question.lower()
    j_toks = re.findall(r"[a-z]{4,}", (j_name or "").lower())
    if not j_toks or any(tok in q_low or tok.rstrip("s") in q_low for tok in j_toks):
        return []

    catalog = schema_validator._as_catalog(schema)
    matching_cnt = False
    for expr in tree.expressions:
        for cnt in expr.find_all(exp.Count):
            if isinstance(cnt.this, exp.Column) and cnt.this.table and cnt.this.table.casefold() == j_al:
                if catalog.has_column(parent_name, cnt.this.name):
                    matching_cnt = True
    if not matching_cnt:
        return []

    for clause in ("where", "group", "having", "order"):
        clause_node = tree.args.get(clause)
        if clause_node is not None and any(
            c.table and c.table.casefold() == j_al for c in clause_node.find_all(exp.Column)
        ):
            return []

    changed = tree.copy()
    changed.set("joins", [j.copy() for j in joins[:-1]])
    for expr in changed.expressions:
        for cnt in expr.find_all(exp.Count):
            if isinstance(cnt.this, exp.Column) and cnt.this.table and cnt.this.table.casefold() == j_al:
                cnt.set("this", exp.Star())
    cand = changed.sql(dialect="sqlite")
    chk = schema_validator.validate_sql_against_schema(cand, catalog)
    if not chk["parse_ok"] or chk["has_hard_error"]:
        return []
    return _dedup_valid(sql, [cand], limit=1)


def repair_both_exists_to_intersect(
    sql: str,
    question: str = "",
) -> list[str]:
    """On `both ...` queries with `col = 'A' AND EXISTS (... col2 = 'B')` (non-negated),
    rewrite into `SELECT ... WHERE col = 'A' INTERSECT SELECT ... WHERE col = 'B'`.
    """
    if not question or not re.search(r"\bboth\b", question, re.I):
        return []
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    where = tree.args.get("where")
    if where is None or where.this is None:
        return []
    exists_nodes = [
        n for n in where.find_all(exp.Exists)
        if not isinstance(n.parent, exp.Not)
    ]
    if not exists_nodes:
        return []

    preds = _split_and_predicates(where.this)
    eq_lits: list[tuple[exp.Column, str]] = []
    for p in preds:
        pair = _pred_eq_string_col_and_lit(p)
        if pair is not None:
            eq_lits.append(pair)
    if len(eq_lits) != 1:
        return []
    c_main, lit_main = eq_lits[0]

    candidates: list[str] = []
    for ex_n in exists_nodes:
        for p_sub in ex_n.find_all(exp.EQ):
            sub_pair = _pred_eq_string_col_and_lit(p_sub)
            if sub_pair is None:
                continue
            _c_sub, lit_sub = sub_pair
            if lit_sub == lit_main:
                continue
            s1 = tree.copy()
            s1.set("distinct", None)
            s1.set("where", exp.Where(this=exp.EQ(this=c_main.copy(), expression=exp.Literal.string(lit_main))))
            s2 = tree.copy()
            s2.set("distinct", None)
            s2.set("where", exp.Where(this=exp.EQ(this=c_main.copy(), expression=exp.Literal.string(lit_sub))))
            candidates.append(exp.Intersect(this=s1, expression=s2, distinct=True).sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates, limit=2)


# ---------------------------------------------------------------------------
# 10. v7 pure-CPU generalizable operators
# ---------------------------------------------------------------------------


def _const_literal_text(node: exp.Expression) -> str | None:
    if isinstance(node, exp.Literal):
        return str(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        return f"-{node.this.this}"
    return None


def _combine_and_preds(preds: list[exp.Expression]) -> exp.Expression:
    expr = preds[0].copy()
    for p in preds[1:]:
        p_copy = p.copy()
        if isinstance(p_copy, exp.Or):
            p_copy = exp.Paren(this=p_copy)
        expr = exp.And(this=expr, expression=p_copy)
    return expr


def repair_or_and_precedence(
    sql: str,
    question: str = "",
) -> list[str]:
    """On `either ...` questions with `col IN (v1, v2) AND rest`, generate `col = v1 OR (col = v2 AND rest)`
    re-groupings so OR/AND operator precedence matches natural language scope.
    """
    if not question or not re.search(r"\beither\b", question, re.I):
        return []
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    where = tree.args.get("where")
    if where is None or where.this is None:
        return []

    preds = _split_and_predicates(where.this)
    if len(preds) < 2:
        return []

    q_low = question.lower()
    candidates: list[str] = []

    for idx, p in enumerate(preds):
        if not isinstance(p, exp.In) or isinstance(p.parent, exp.Not):
            continue
        if p.args.get("query") is not None or not isinstance(p.this, exp.Column):
            continue
        vals = list(p.expressions or [])
        if len(vals) != 2:
            continue
        t0, t1 = _const_literal_text(vals[0]), _const_literal_text(vals[1])
        if t0 is None or t1 is None:
            continue
        rest_preds = [q for j, q in enumerate(preds) if j != idx]
        if not rest_preds:
            continue
        rest_expr = _combine_and_preds(rest_preds)
        if isinstance(rest_expr, exp.Or):
            rest_expr = exp.Paren(this=rest_expr)

        # Prioritize the ordering where the first literal mentioned in the question stands alone
        # before `OR (... AND ...)`, while retaining the alternative as fallback.
        m0 = re.search(rf"(?<![a-z0-9]){re.escape(t0.lower())}(?![a-z0-9])", q_low)
        m1 = re.search(rf"(?<![a-z0-9]){re.escape(t1.lower())}(?![a-z0-9])", q_low)
        pos0 = m0.start() if m0 else len(q_low) + 1
        pos1 = m1.start() if m1 else len(q_low) + 1
        pairings = (
            [(vals[1], vals[0]), (vals[0], vals[1])]
            if pos1 < pos0
            else [(vals[0], vals[1]), (vals[1], vals[0])]
        )
        can_union = (
            not tree.args.get("order")
            and not tree.args.get("limit")
            and not any(tree.find_all(exp.AggFunc))
        )
        union_cands: list[str] = []
        or_cands: list[str] = []
        for va, vb in pairings:
            lhs_eq = exp.EQ(this=p.this.copy(), expression=va.copy())
            rhs_and = exp.And(
                this=exp.EQ(this=p.this.copy(), expression=vb.copy()),
                expression=rest_expr.copy(),
            )
            if can_union:
                s1 = tree.copy()
                s1.set("distinct", None)
                s1.set("where", exp.Where(this=lhs_eq.copy()))
                s2 = tree.copy()
                s2.set("distinct", None)
                s2.set("where", exp.Where(this=rhs_and.copy()))
                union_cands.append(exp.Union(this=s1, expression=s2, distinct=True).sql(dialect="sqlite"))

            changed = tree.copy()
            changed.set("where", exp.Where(this=exp.Or(this=lhs_eq, expression=exp.Paren(this=rhs_and))))
            or_cands.append(changed.sql(dialect="sqlite"))
        candidates.extend(union_cands + or_cands)

    return _dedup_valid(sql, candidates, limit=3)


def repair_in_subquery_fk_col(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog,
) -> list[str]:
    """Repair `T_outer.k [NOT] IN (SELECT T_inner.non_fk ...)` when schema links `(T_outer, k)`
    to a different column on `T_inner`.
    """
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []
    catalog = schema_validator.SchemaCatalog(schema)
    candidates: list[str] = []

    def _find_in_subqs(root: exp.Expression) -> list[tuple[exp.Select, exp.In]]:
        found: list[tuple[exp.Select, exp.In]] = []
        for sel in root.find_all(exp.Select):
            for clause in (sel.args.get("where"), sel.args.get("having")):
                if clause is None:
                    continue
                for n in clause.find_all(exp.In):
                    if n.args.get("query") is not None and isinstance(n.this, exp.Column):
                        found.append((sel, n))
        return found

    matches = _find_in_subqs(tree)
    for idx, (sel, in_node) in enumerate(matches):
        sub_wrap = in_node.args.get("query")
        inner_sel = sub_wrap.this if isinstance(sub_wrap, exp.Subquery) else sub_wrap
        if not isinstance(inner_sel, exp.Select) or len(inner_sel.expressions) != 1:
            continue
        inner_proj = inner_sel.expressions[0].unalias()
        if not isinstance(inner_proj, exp.Column) or isinstance(inner_proj.this, exp.Star):
            continue

        t_out, c_out = _resolve_table_for_column(sel, in_node.this, catalog)
        t_in, c_in = _resolve_table_for_column(inner_sel, inner_proj, catalog)
        if not t_out or not c_out or not t_in or not c_in:
            continue
        t_out_cf, c_out_cf = t_out.casefold(), c_out.casefold()
        t_in_cf, c_in_cf = t_in.casefold(), c_in.casefold()
        if t_out_cf == t_in_cf:
            continue
        cur_pair = ((t_out_cf, c_out_cf), (t_in_cf, c_in_cf))
        if cur_pair in catalog.declared_fks or cur_pair in catalog.implicit_fks:
            continue

        fk_targets: list[str] = []
        for (a_t, a_c), (b_t, b_c) in sorted(catalog.declared_fks):
            if a_t == t_out_cf and a_c == c_out_cf and b_t == t_in_cf and b_c != c_in_cf:
                fk_targets.append(b_c)
        if not fk_targets:
            for (a_t, a_c), (b_t, b_c) in sorted(catalog.implicit_fks):
                if a_t == t_out_cf and a_c == c_out_cf and b_t == t_in_cf and b_c != c_in_cf:
                    fk_targets.append(b_c)

        in_tbl_entry = catalog.tables.get(t_in_cf)
        if not fk_targets or not in_tbl_entry:
            continue

        for target_c_low in fk_targets:
            col_info = in_tbl_entry["columns"].get(target_c_low)
            if not col_info:
                continue
            changed = tree.copy()
            _sel_c, in_c = _find_in_subqs(changed)[idx]
            sub_c = in_c.args.get("query")
            inner_c = sub_c.this if isinstance(sub_c, exp.Subquery) else sub_c
            if not isinstance(inner_c, exp.Select) or not inner_c.expressions:
                continue
            proj_expr = inner_c.expressions[0]
            col_node = proj_expr.this if isinstance(proj_expr, exp.Alias) else proj_expr
            if isinstance(col_node, exp.Column):
                new_col = sql_canon.make_column(col_info["name"], table=col_node.table or None)
                col_node.replace(new_col)
                candidates.append(changed.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates, limit=3)


def repair_groupby_to_in_subquery(
    sql: str,
    feedback: dict[str, Any] | None = None,
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Expand a single-table collapsed `GROUP BY grp HAVING ...` query projecting non-agg cols
    into `WHERE grp IN (SELECT grp FROM ... GROUP BY grp HAVING ...)` when `0 < fb_rc < ex_rc`.
    """
    if feedback is not None and example is not None:
        ex_rc = example.get("row_count", len(example.get("rows") or []))
        fb_rc = feedback.get("row_count") or 0
        if ex_rc <= 0 or fb_rc <= 0 or fb_rc >= ex_rc:
            return []

    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select) or tree.args.get("joins"):
        return []
    if len(_scope_tables(tree)) != 1:
        return []

    group = tree.args.get("group")
    having = tree.args.get("having")
    if group is None or having is None or len(group.expressions or []) != 1:
        return []
    grp_expr = group.expressions[0]
    if not isinstance(grp_expr, exp.Column) or isinstance(grp_expr.this, exp.Star):
        return []

    # Require non-aggregate projection strictly different from the grouped column.
    if not tree.expressions or any(any(e.find_all(exp.AggFunc)) for e in tree.expressions):
        return []
    proj_cols = [e.unalias() for e in tree.expressions]
    if not all(isinstance(c, exp.Column) and not isinstance(c.this, exp.Star) for c in proj_cols):
        return []
    grp_low = grp_expr.name.casefold()
    if any(c.name.casefold() == grp_low for c in proj_cols):
        return []

    order = tree.args.get("order")
    if order is not None and any(order.find_all(exp.AggFunc)):
        return []

    from_arg = tree.args.get("from") or tree.args.get("from_")
    if from_arg is None:
        return []
    old_where = tree.args.get("where")
    sub_sel = tree.copy()
    sub_sel.set("expressions", [grp_expr.copy()])
    sub_sel.set("order", None)
    sub_sel.set("limit", None)
    sub_sel.set("distinct", None)
    in_pred = exp.In(this=grp_expr.copy(), query=exp.Subquery(this=sub_sel))

    candidates: list[str] = []
    # Variant 1: preserve existing WHERE predicate alongside `grp IN (SELECT ...)`.
    out1 = tree.copy()
    out1.set("group", None)
    out1.set("having", None)
    if old_where is not None and old_where.this is not None:
        w_inner = old_where.this.copy()
        if isinstance(w_inner, exp.Or):
            w_inner = exp.Paren(this=w_inner)
        out1.set("where", exp.Where(this=exp.And(this=w_inner, expression=in_pred.copy())))
    else:
        out1.set("where", exp.Where(this=in_pred.copy()))
    candidates.append(out1.sql(dialect="sqlite"))

    # Variant 2 (when outer WHERE existed): apply outer WHERE only inside subquery.
    if old_where is not None and old_where.this is not None:
        out2 = tree.copy()
        out2.set("group", None)
        out2.set("having", None)
        out2.set("where", exp.Where(this=in_pred.copy()))
        candidates.append(out2.sql(dialect="sqlite"))

    return _dedup_valid(sql, candidates, limit=2)


def build_in_scope_probe_query(
    sql: str,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None,
    limit: int = 8,
) -> dict[str, Any] | None:
    """Build a single compound `UNION ALL` probe checking string filter literals across all
    compatible text columns of every table in scope (`SELECT DISTINCT 'tbl', 'col', "col" ... LIMIT N`).
    """
    if schema is None:
        return None
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return None
    catalog = schema_validator.SchemaCatalog(schema)
    targets = extract_string_filter_targets(sql, schema=catalog)
    if not targets:
        return None

    limit_val = max(1, min(int(limit), 50))
    for tgt in targets:
        if tgt["op"] not in ("eq", "in"):
            continue
        clean_lits = [lit.strip().strip("%_") for lit in tgt["literals"] if lit.strip().strip("%_") and _has_alpha(lit)]
        if not clean_lits:
            continue

        # Find matching Select scope for this target.
        tgt_tbl_low = (tgt["table"] or "").casefold()
        tgt_col_low = (tgt["column"] or "").casefold()
        scope_tbls: list[tuple[str, str, bool]] = []
        for sel in tree.find_all(exp.Select):
            cur_scope = _scope_tables(sel)
            if len(cur_scope) >= 2 and (not tgt_tbl_low or any(t.casefold() == tgt_tbl_low for t, _a, _f in cur_scope)):
                scope_tbls = cur_scope
                break
        if len(scope_tbls) < 2:
            continue

        # Collect candidate (tbl_canon, col_canon), prioritizing other tables in scope first.
        other_arms: list[tuple[str, str]] = []
        same_arms: list[tuple[str, str]] = []
        seen_tc: set[tuple[str, str]] = set()
        for tname, _al, _is_frm in scope_tbls:
            t_low = tname.casefold()
            entry = catalog.tables.get(t_low)
            if not entry:
                continue
            t_canon = entry["name"]
            for cname in entry["column_order"]:
                c_low = cname.casefold()
                if t_low == tgt_tbl_low and c_low == tgt_col_low:
                    continue
                if (t_low, c_low) in seen_tc:
                    continue
                seen_tc.add((t_low, c_low))
                info = entry["columns"][c_low]
                if info["type_family"] not in ("TEXT", "DATETIME", "UNKNOWN", "OTHER"):
                    continue
                dest = same_arms if t_low == tgt_tbl_low else other_arms
                dest.append((t_canon, info["name"]))

        col_pairs = (other_arms + same_arms)[:16]
        if not col_pairs:
            continue

        arms: list[exp.Select] = []
        for t_canon, c_canon in col_pairs:
            t_ident = exp.Table(this=exp.to_identifier(t_canon, quoted=True))
            c_ident = exp.column(c_canon, quoted=True)
            like_conds = [
                exp.Like(this=c_ident.copy(), expression=exp.Literal.string(f"%{cl}%"))
                for cl in clean_lits
            ]
            cond = like_conds[0]
            for extra in like_conds[1:]:
                cond = exp.Or(this=cond, expression=extra)
            arms.append(
                exp.select(
                    exp.Literal.string(t_canon),
                    exp.Literal.string(c_canon),
                    c_ident.copy(),
                )
                .distinct()
                .from_(t_ident)
                .where(cond)
            )

        compound: exp.Expression = arms[0]
        for arm in arms[1:]:
            compound = exp.Union(this=compound, expression=arm, distinct=False)
        compound = compound.limit(limit_val)
        compound_sql = compound.sql(dialect="sqlite")
        if sql_canon.parse_query(compound_sql) is None:
            continue
        return {
            "sql": compound_sql,
            "table": tgt["table"],
            "column": tgt["column"],
            "literals": list(tgt["literals"]),
            "op": tgt["op"],
            "probe_kind": "in_scope_union",
            "is_in_scope_compound": True,
        }

    return None


def rewrite_in_scope_literal_from_probe(
    sql: str,
    obs_rows: list[Any],
    target_literals: list[str],
    target_table: str | None = None,
    target_column: str | None = None,
    schema: list[dict[str, Any]] | schema_validator.SchemaCatalog | None = None,
    jointrim_max_hops: int = 3,
) -> list[str]:
    """Rewrite a failing string predicate onto an in-scope `(table, column)` discovered by
    `build_in_scope_probe_query`, then apply progressive `repair_jointrim` to drop unused joins.
    """
    tree = sql_canon.parse_query(sql)
    if tree is None or not obs_rows or not target_literals:
        return []
    catalog = schema_validator.SchemaCatalog(schema) if schema is not None else None

    hits_by_tc: dict[tuple[str, str], tuple[str, str, list[str]]] = {}
    for row in obs_rows:
        if not isinstance(row, (list, tuple)) or len(row) < 3:
            continue
        t_hit, c_hit, v_hit = row[0], row[1], row[2]
        if not t_hit or not c_hit or v_hit is None:
            continue
        t_s, c_s, v_s = str(t_hit), str(c_hit), str(v_hit)
        key = (t_s.casefold(), c_s.casefold())
        if key not in hits_by_tc:
            hits_by_tc[key] = (t_s, c_s, [])
        if v_s not in hits_by_tc[key][2]:
            hits_by_tc[key][2].append(v_s)

    if not hits_by_tc:
        return []

    allowed_lits = {lit.casefold() for lit in target_literals}
    tgt_col_low = target_column.casefold() if target_column else None

    def _find_target_nodes(root: exp.Expression) -> list[tuple[exp.Select, exp.Expression]]:
        found: list[tuple[exp.Select, exp.Expression]] = []
        for sel in root.find_all(exp.Select):
            for clause in (sel.args.get("where"), sel.args.get("having")):
                if clause is None:
                    continue
                for n in clause.walk():
                    if isinstance(n, exp.EQ):
                        col = _unwrap_string_col(n.this)
                        lit = _extract_string_literal(n.expression)
                        if col is None or lit is None:
                            continue
                        if tgt_col_low and col.name.casefold() != tgt_col_low:
                            continue
                        if lit.casefold() in allowed_lits:
                            found.append((sel, n))
                    elif isinstance(n, exp.In):
                        col = _unwrap_string_col(n.this)
                        if col is None or not n.expressions:
                            continue
                        if tgt_col_low and col.name.casefold() != tgt_col_low:
                            continue
                        lits = [_extract_string_literal(e) for e in n.expressions]
                        if lits and all(v is not None and v.casefold() in allowed_lits for v in lits):
                            found.append((sel, n))
        return found

    matches = _find_target_nodes(tree)
    if not matches:
        return []

    # Score candidate (tbl, col, vals) by exact/ci-exact literal hit quality.
    lit_cfs = {lit.strip().casefold() for lit in target_literals}
    ranked_hits = sorted(
        hits_by_tc.values(),
        key=lambda item: (
            0 if any(v.strip() in target_literals for v in item[2]) else (
                1 if any(v.strip().casefold() in lit_cfs for v in item[2]) else 2
            ),
            0 if target_table and item[0].casefold() != target_table.casefold() else 1,
            -len(item[2]),
        ),
    )

    swapped_cands: list[str] = []
    for idx, (sel, orig_node) in enumerate(matches):
        scope_tbls = _scope_tables(sel)
        if not scope_tbls:
            continue
        alias_for_tbl = {t.casefold(): al for t, al, _f in scope_tbls}

        for t_hit, c_hit, obs_vals in ranked_hits:
            al_hit = alias_for_tbl.get(t_hit.casefold())
            if not al_hit:
                continue
            new_col_node = sql_canon.make_column(c_hit, table=al_hit if len(scope_tbls) > 1 or orig_node.this.table else None)

            if isinstance(orig_node, exp.EQ):
                lit = _extract_string_literal(orig_node.expression)
                if lit is None:
                    continue
                if lit in obs_vals:
                    rw_pairs = [("exact", lit)]
                else:
                    rw_pairs = _match_literal_against_observed(lit, obs_vals)
                if not rw_pairs:
                    continue
                for kind, val in rw_pairs[:2]:
                    changed = tree.copy()
                    node_c = _find_target_nodes(changed)[idx][1]
                    if kind == "exact":
                        node_c.set("this", new_col_node.copy())
                        node_c.set("expression", exp.Literal.string(val))
                    elif kind == "lower":
                        node_c.set("this", exp.Lower(this=new_col_node.copy()))
                        node_c.set("expression", exp.Lower(this=exp.Literal.string(val)))
                    elif kind == "like":
                        node_c.replace(exp.Like(this=new_col_node.copy(), expression=exp.Literal.string(val)))
                    swapped_cands.append(changed.sql(dialect="sqlite"))

            elif isinstance(orig_node, exp.In):
                orig_lits = [_extract_string_literal(e) or "" for e in orig_node.expressions]
                new_lits: list[str] = []
                for lit in orig_lits:
                    if lit in obs_vals:
                        new_lits.append(lit)
                    else:
                        rw = _match_literal_against_observed(lit, obs_vals)
                        ex_choice = next((v for k, v in rw if k == "exact"), None)
                        new_lits.append(ex_choice if ex_choice is not None else lit)
                changed = tree.copy()
                node_c = _find_target_nodes(changed)[idx][1]
                node_c.set("this", new_col_node.copy())
                node_c.set("expressions", [exp.Literal.string(v) for v in new_lits])
                swapped_cands.append(changed.sql(dialect="sqlite"))

    # Expand progressive jointrim up to `jointrim_max_hops`, preferring cleanest trimmed SQL first.
    trimmed_cands: list[str] = []
    seen_ids: set[str] = set()
    frontier = list(swapped_cands)
    for _hop in range(max(0, int(jointrim_max_hops))):
        next_frontier: list[str] = []
        for s_cur in frontier:
            for jt in repair_jointrim(s_cur, schema=catalog):
                cid = sql_canon.canonical_identity(jt)
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    trimmed_cands.append(jt)
                    next_frontier.append(jt)
        if not next_frontier:
            break
        frontier = next_frontier

    trimmed_cands.sort(key=lambda s: sql_canon.extract_ast_features(s)["join_count"])
    return _dedup_valid(sql, trimmed_cands + swapped_cands, limit=4)
