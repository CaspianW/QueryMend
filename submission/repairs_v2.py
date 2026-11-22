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
            diff = classify_feedback_diff(feedback, example, sql=sql)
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


def _match_literal_against_observed(lit: str, observed: list[str]) -> list[tuple[str, str]]:
    """Return prioritized [(rewrite_kind, value_or_pattern), ...] for a single string literal.

    Priority order (prevents LIKE '%rock%' -> 'Rock And Roll' false positives):
      1. Exact case-insensitive or whitespace-trimmed match -> ("exact", obs) and ("lower", obs)
      2. Formatted delimiter prefix (e.g. '4' vs '4:12', '4:05') -> ("like", '4:%')
         OR unique observed prefix/token/abbreviation match -> ("exact", unique_obs)
      3. Last resort only: substring match -> ("like", f"%{lit}%")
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
            rewrites = _match_literal_against_observed(lit, observed)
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
                rw = _match_literal_against_observed(lit, observed)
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
