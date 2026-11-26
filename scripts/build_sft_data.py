"""Build a train-only SFT dataset for Qwen/Qwen3-0.6B LoRA SQL repair.

STRICT DATA ISOLATION GUARANTEES:
- Training inputs & targets come EXCLUSIVELY from `train` (`train.jsonl`,
  `train_references.json`, `train_memory.jsonl`, `repair_hints.json`,
  `public_results.json`, `manifest.json`, and `train` SQLite DBs).
- NEVER opens or reads `test_references.json` or `validation_references.json`.
- Reads ONLY `(id, db_id)` from `validation.jsonl` and `test.jsonl` to hard-assert
  0 ID overlap and 0 DB overlap with `train`.
- Holds out a DB-disjoint subset of `train` DBs as `sft_val.jsonl` for LoRA
  checkpoint selection (NEVER using `validation.jsonl` for training/early stop).
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any, Mapping, Sequence

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "vendor" / "MP3_SQL_student_package" / "mp3_sql" / "data"
DEFAULT_OUT_DIR = ROOT / "outputs" / "lora_data"

# Ensure repo root is on sys.path (NEVER prepend submission/, which would shadow
# the PEP 420 `submission` namespace package via submission/submission.py).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from submission import llm_backend, sql_canon  # noqa: E402
except ImportError:
    import llm_backend  # type: ignore[no-redef]  # noqa: E402
    import sql_canon  # type: ignore[no-redef]  # noqa: E402

PACKAGE = ROOT / "vendor" / "MP3_SQL_student_package"
V4_CONFIG_PATH = ROOT / "configs" / "v4.json"

ALLOWED_SQLITE_FUNCTIONS = frozenset(
    (
        "count sum avg total min max abs round coalesce ifnull nullif lower upper length "
        "trim ltrim rtrim substr substring replace instr like glob printf format date "
        "datetime time julianday strftime unixepoch typeof group_concat hex unicode "
        "char concat concat_ws iif sign ceil ceiling floor pow power sqrt log log10 ln "
        "json_extract json_array_length json_valid row_number rank dense_rank lag lead "
        "ntile first_value last_value nth_value cume_dist percent_rank"
    ).split()
)

FORBIDDEN_REFERENCE_FILENAMES = frozenset({"test_references.json", "validation_references.json"})


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    )
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def result_fingerprint(result: Mapping[str, Any], ordered: bool = False) -> str:
    """Exact copy of mp3_sql.common.result_fingerprint for offline verification."""
    if not result["ok"]:
        raise ValueError("A failed execution has no result fingerprint")
    rows: list[str] = []
    for row in result["rows"]:
        cells = []
        for cell in row:
            if cell is None:
                cells.append(["null"])
            elif isinstance(cell, (int, float)):
                number = str(cell) if isinstance(cell, int) else format(round(cell, 6), ".6f")
                if "." in number:
                    number = number.rstrip("0").rstrip(".")
                cells.append(["number", "0" if number == "-0" else number])
            else:
                cells.append(["text", cell])
        rows.append(json.dumps(cells, sort_keys=True, ensure_ascii=True))
    if not ordered:
        rows.sort()
    value = {"columns": len(result["columns"]), "rows": rows}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def execute_readonly_sqlite(
    db_path: Path,
    sql: str,
    tables: Sequence[str],
    timeout_seconds: float = 0.6,
) -> dict[str, Any]:
    """Fast in-process read-only SQLite execution matching mp3_sql/sqlite_tool.py."""
    try:
        llm_backend.validate_readonly_sql(sql)
    except ValueError as error:
        return {
            "ok": False,
            "columns": [],
            "rows": [],
            "error": {"type": "InvalidSQL", "message": str(error)},
        }

    allowed_tables = {name.casefold() for name in tables}

    def authorize(action: int, arg1: Any, arg2: Any, database: Any, source: Any) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if (
            action == sqlite3.SQLITE_READ
            and (arg1 or "").casefold() in allowed_tables
            and database in ("main", None)
        ):
            return sqlite3.SQLITE_OK
        if (
            action == sqlite3.SQLITE_FUNCTION
            and (arg2 or arg1 or "").lower() in ALLOWED_SQLITE_FUNCTIONS
        ):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    deadline = time.monotonic() + timeout_seconds
    steps = 0

    def progress() -> int:
        nonlocal steps
        steps += 1000
        return 1 if (steps > 5_000_000 or time.monotonic() > deadline) else 0

    try:
        uri = db_path.resolve().as_uri() + "?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.enable_load_extension(False)
            conn.execute("PRAGMA query_only=ON")
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
            conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 16_000)
            conn.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 100)
            conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 100)
            conn.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 20)
            conn.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP, 100_000)
            conn.set_authorizer(authorize)
            conn.set_progress_handler(progress, 1000)
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(5001)
            if len(rows) > 5000:
                raise ValueError("Result exceeds 5000 rows")
            output = []
            for row in rows:
                cells = []
                for value in row:
                    if isinstance(value, bytes):
                        value = "blob:" + value.hex()
                    if isinstance(value, str) and len(value.encode("utf-8")) > 4000:
                        raise ValueError("Result cell exceeds 4000 bytes")
                    if isinstance(value, float) and not math.isfinite(value):
                        raise ValueError("Non-finite SQL result")
                    cells.append(value)
                output.append(cells)
            result = {
                "ok": True,
                "columns": [item[0] for item in (cursor.description or [])],
                "rows": output,
                "error": None,
            }
            encoded = json.dumps(result, ensure_ascii=True, allow_nan=False)
            if len(encoded) > 2_000_000:
                return {
                    "ok": False,
                    "columns": [],
                    "rows": [],
                    "error": {"type": "OutputLimit", "message": "Result exceeds 2 MB"},
                }
            return result
        finally:
            conn.close()
    except (sqlite3.Error, ValueError, MemoryError) as error:
        return {
            "ok": False,
            "columns": [],
            "rows": [],
            "error": {"type": type(error).__name__, "message": str(error)[:300]},
        }


def make_check_feedback(
    raw_result: Mapping[str, Any],
    expected_fp: str,
    ordered: bool,
) -> dict[str, Any]:
    """Convert raw SQLite result into official `check` tool feedback format."""
    feedback = {
        "ok": bool(raw_result["ok"]),
        "columns": list(raw_result["columns"]),
        "rows": list(raw_result["rows"][:8]),
        "row_count": len(raw_result["rows"]),
        "truncated": len(raw_result["rows"]) > 8,
        "error": raw_result["error"],
    }
    feedback["matches_example"] = bool(
        raw_result["ok"] and result_fingerprint(raw_result, ordered) == expected_fp
    )
    return feedback


def check_sql_all_train_instances(
    data_dir: Path,
    sql: str,
    tables: Sequence[str],
    ordered: bool,
    cases: Sequence[Mapping[str, Any]],
    exec_cache: dict[tuple[str, str], dict[str, Any]],
) -> bool:
    """Check whether SQL matches all 3 grading DB instances for a train task."""
    for case in cases:
        db_rel = str(case["path"])
        key = (case["database_sha256"], sql)
        res = exec_cache.get(key)
        if res is None:
            res = execute_readonly_sqlite(data_dir / db_rel, sql, tables)
            exec_cache[key] = res
        if not res["ok"] or result_fingerprint(res, ordered) != case["expected"]:
            return False
    return True


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9_]*|\d+", text.lower())


class TrainMemoryRetriever:
    """Exact BM25-like retriever over `train_memory.jsonl` with split/ID guards."""

    def __init__(self, library: Sequence[Mapping[str, Any]], db_by_id: Mapping[str, str]) -> None:
        self.library = list(library)
        self.db_by_id = dict(db_by_id)
        self.bags = [
            Counter(_words(f"{item['question']} {item['issue_sql']}")) for item in self.library
        ]
        freq = Counter(word for bag in self.bags for word in bag)
        n = len(self.bags)
        self.idf = {
            word: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for word, count in freq.items()
        }

    def retrieve(
        self,
        query: str,
        *,
        exclude_task_id: str,
        excluded_db_ids: set[str] | None = None,
        top_k: int = 2,
    ) -> list[dict[str, Any]]:
        tokens = set(_words(query))
        scores: list[tuple[float, int, dict[str, Any]]] = []
        for idx, (item, bag) in enumerate(zip(self.library, self.bags)):
            item_id = item["id"]
            if item_id == exclude_task_id:
                continue
            if excluded_db_ids and self.db_by_id.get(item_id) in excluded_db_ids:
                continue
            score = sum(
                self.idf.get(word, 0.0) * bag[word] / (bag[word] + 1.2)
                for word in tokens
            )
            scores.append((score, -idx, dict(item)))
        scores.sort(key=lambda entry: entry[:2], reverse=True)
        return [entry[2] for entry in scores[:top_k]]


def assert_split_isolation(
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    memory_rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Hard-assert zero ID overlap and zero DB overlap across benchmark splits."""
    train_ids = {row["id"] for row in train_rows}
    val_ids = {row["id"] for row in val_rows}
    test_ids = {row["id"] for row in test_rows}
    mem_ids = {row["id"] for row in memory_rows}

    train_dbs = {row["db_id"] for row in train_rows}
    val_dbs = {row["db_id"] for row in val_rows}
    test_dbs = {row["db_id"] for row in test_rows}

    checks = {
        "train_val_id_overlap": len(train_ids & val_ids),
        "train_test_id_overlap": len(train_ids & test_ids),
        "val_test_id_overlap": len(val_ids & test_ids),
        "train_val_db_overlap": len(train_dbs & val_dbs),
        "train_test_db_overlap": len(train_dbs & test_dbs),
        "val_test_db_overlap": len(val_dbs & test_dbs),
        "memory_non_train_ids": len(mem_ids - train_ids),
    }
    violations = {k: v for k, v in checks.items() if v != 0}
    if violations:
        raise ValueError(f"Split isolation violation detected: {violations}")
    return checks


def split_train_databases(
    train_db_ids: Sequence[str],
    *,
    val_db_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[set[str], set[str]]:
    """Deterministically partition `train` DBs into DB-disjoint sft_train and sft_val."""
    unique_dbs = sorted(set(train_db_ids))
    if len(unique_dbs) < 2:
        return set(unique_dbs), set()
    rng = random.Random(seed)
    shuffled = list(unique_dbs)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(unique_dbs) * val_db_ratio)))
    if n_val >= len(unique_dbs):
        n_val = len(unique_dbs) - 1
    sft_val_dbs = set(shuffled[:n_val])
    sft_train_dbs = set(shuffled[n_val:])
    assert len(sft_train_dbs & sft_val_dbs) == 0
    return sft_train_dbs, sft_val_dbs


def _percentiles(values: Sequence[int]) -> dict[str, int | float]:
    if not values:
        return {"count": 0, "min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0, "mean": 0.0}
    ordered = sorted(values)
    n = len(ordered)

    def pct(p: float) -> int:
        idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
        return ordered[idx]

    return {
        "count": n,
        "min": ordered[0],
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": ordered[-1],
        "mean": round(sum(ordered) / n, 2),
    }


def _dedupe_hints(raw_hints: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for hint in raw_hints:
        text = str(hint).strip()
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def _safe_canon_key(sql: str) -> str:
    try:
        return sql_canon.canonical_identity(sql)
    except Exception:
        return re.sub(r"\s+", " ", sql.strip()).casefold()


def _schema_maps(
    schema: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[str, str, str, str]]]:
    cols_by_table: dict[str, list[dict[str, Any]]] = {}
    fks: list[tuple[str, str, str, str]] = []
    for tbl in schema:
        tname = str(tbl.get("name", ""))
        cols_by_table[tname.casefold()] = list(tbl.get("columns", []))
        for fk in tbl.get("foreign_keys", []):
            fks.append(
                (
                    tname,
                    str(fk.get("from", "")),
                    str(fk.get("table", "")),
                    str(fk.get("to", "")),
                )
            )
    return cols_by_table, fks


def _table_aliases(select: exp.Select) -> dict[str, str]:
    """Map lowercase alias_or_table_name -> real table name for a Select."""
    mapping: dict[str, str] = {}
    from_node = select.args.get("from")
    if isinstance(from_node, exp.From) and isinstance(from_node.this, exp.Table):
        t = from_node.this
        mapping[(t.alias_or_name or t.name).casefold()] = t.name
    for j in select.args.get("joins") or ():
        if isinstance(j, exp.Join) and isinstance(j.this, exp.Table):
            t = j.this
            mapping[(t.alias_or_name or t.name).casefold()] = t.name
    return mapping


def _render_sql(tree: exp.Expression) -> str | None:
    try:
        sql = tree.sql(dialect="sqlite")
        if not sql or len(sql.encode("utf-8")) > llm_backend.MAX_SQL_BYTES:
            return None
        return sql
    except SqlglotError:
        return None


def _conjuncts(expr: exp.Expression | None) -> list[exp.Expression]:
    if expr is None:
        return []
    if isinstance(expr, exp.Paren):
        return _conjuncts(expr.this)
    if isinstance(expr, exp.And):
        return _conjuncts(expr.left) + _conjuncts(expr.right)
    return [expr]


def _rebuild_and(parts: Sequence[exp.Expression]) -> exp.Expression | None:
    if not parts:
        return None
    cur = parts[0].copy()
    for p in parts[1:]:
        cur = exp.And(this=cur, expression=p.copy())
    return cur


def generate_ast_mutations(
    gold_sql: str,
    schema: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """Generate diverse pure-SQLite semantic AST mutations from a train gold_sql."""
    try:
        parsed = sqlglot.parse_one(gold_sql, read="sqlite")
    except Exception:
        return []
    if not isinstance(parsed, (exp.Select, exp.SetOperation)):
        return []

    cols_by_table, fks = _schema_maps(schema)
    real_tables = {str(t.get("name", "")).casefold(): str(t.get("name", "")) for t in schema}
    mutations: list[tuple[str, str]] = []

    def add_mut(tag: str, node: exp.Expression | str | None) -> None:
        sql = node if isinstance(node, str) else (_render_sql(node) if node is not None else None)
        if not sql:
            return
        try:
            llm_backend.validate_readonly_sql(sql)
        except ValueError:
            return
        mutations.append((tag, sql))

    # 1. Set-operation mutations (INTERSECT -> IN/OR, EXCEPT -> != / NOT IN, UNION -> left)
    if isinstance(parsed, exp.Intersect):
        left = parsed.left.copy()
        right = parsed.right.copy()
        if isinstance(left, exp.Select):
            add_mut("intersect_dropped_branch", left)
            if isinstance(right, exp.Select) and right.args.get("where") is not None:
                lw = left.args.get("where")
                rw = right.args.get("where")
                if lw is not None and rw is not None:
                    comb = left.copy()
                    comb.set("where", exp.Where(this=exp.Or(this=lw.this.copy(), expression=rw.this.copy())))
                    add_mut("intersect_to_or", comb)
        if left.expressions and isinstance(right, exp.Select):
            col_expr = left.expressions[0]
            if isinstance(left, exp.Select):
                sub = right.copy()
                comb2 = left.copy()
                pred = exp.In(this=col_expr.copy(), query=sub.subquery())
                old_w = comb2.args.get("where")
                comb2.set(
                    "where",
                    exp.Where(this=exp.And(this=old_w.this.copy(), expression=pred) if old_w else pred),
                )
                add_mut("intersect_to_in", comb2)

    if isinstance(parsed, exp.Except):
        left = parsed.left.copy()
        right = parsed.right.copy()
        if isinstance(left, exp.Select):
            add_mut("except_dropped_branch", left)
            if isinstance(right, exp.Select) and right.args.get("where") is not None:
                rw_expr = right.args["where"].this
                if isinstance(rw_expr, exp.EQ):
                    neq_pred = exp.NEQ(this=rw_expr.left.copy(), expression=rw_expr.right.copy())
                    comb = left.copy()
                    old_w = comb.args.get("where")
                    comb.set(
                        "where",
                        exp.Where(this=exp.And(this=old_w.this.copy(), expression=neq_pred) if old_w else neq_pred),
                    )
                    add_mut("except_to_neq", comb)

    if isinstance(parsed, exp.Union):
        add_mut("union_dropped_branch", parsed.left.copy())

    if not isinstance(parsed, exp.Select):
        return mutations

    aliases = _table_aliases(parsed)
    used_real_tables = {t.casefold() for t in aliases.values()}

    # 2. DISTINCT toggle (spurious or missing DISTINCT)
    t_dist = parsed.copy()
    if t_dist.args.get("distinct"):
        t_dist.set("distinct", None)
        add_mut("missing_distinct", t_dist)
    else:
        t_dist.set("distinct", exp.Distinct())
        add_mut("spurious_distinct", t_dist)

    # 3. JOIN mutations (LEFT<->INNER, drop_join, extra_join)
    joins = list(parsed.args.get("joins") or ())
    if joins:
        for idx, j in enumerate(joins):
            if not isinstance(j, exp.Join):
                continue
            t_j = parsed.copy()
            j_copy = t_j.args["joins"][idx]
            if isinstance(j.side, str) and j.side.upper() == "LEFT":
                j_copy.set("side", None)
                add_mut("left_to_inner_join", t_j)
            else:
                j_copy.set("side", "LEFT")
                add_mut("inner_to_left_join", t_j)
            break

        # Drop last join if query stays valid (or swap join ON col if multi-join)
        t_drop = parsed.copy()
        if len(joins) == 1:
            t_drop.set("joins", None)
        else:
            t_drop.set("joins", [jn.copy() for jn in joins[:-1]])
        add_mut("missing_join", t_drop)

    # Add an extra FK-connected join if available
    for src_tbl, src_col, dst_tbl, dst_col in fks:
        s_cf, d_cf = src_tbl.casefold(), dst_tbl.casefold()
        candidate_join: tuple[str, str, str, str] | None = None
        if s_cf in used_real_tables and d_cf not in used_real_tables:
            existing_ref = next((al for al, rt in aliases.items() if rt.casefold() == s_cf), src_tbl)
            candidate_join = (dst_tbl, dst_col, existing_ref, src_col)
        elif d_cf in used_real_tables and s_cf not in used_real_tables:
            existing_ref = next((al for al, rt in aliases.items() if rt.casefold() == d_cf), dst_tbl)
            candidate_join = (src_tbl, src_col, existing_ref, dst_col)
        if candidate_join is not None:
            new_tbl, new_col, ref_alias, ref_col = candidate_join
            t_add = parsed.copy()
            join_node = exp.Join(
                this=exp.Table(this=sql_canon.make_identifier(new_tbl)),
                on=exp.EQ(
                    this=sql_canon.make_column(new_col, new_tbl),
                    expression=sql_canon.make_column(ref_col, ref_alias),
                ),
            )
            cur_joins = list(t_add.args.get("joins") or ())
            cur_joins.append(join_node)
            t_add.set("joins", cur_joins)
            add_mut("extra_join", t_add)
            break

    # 4. Aggregate & projected column mutations
    agg_swaps = {
        exp.Sum: exp.Avg,
        exp.Avg: exp.Sum,
        exp.Min: exp.Max,
        exp.Max: exp.Min,
    }
    for idx, proj in enumerate(parsed.expressions):
        inner = proj.this if isinstance(proj, exp.Alias) else proj
        if isinstance(inner, exp.Count):
            t_cnt = parsed.copy()
            target = t_cnt.expressions[idx]
            c_node = target.this if isinstance(target, exp.Alias) else target
            if isinstance(c_node.this, exp.Star):
                # COUNT(*) -> COUNT(DISTINCT first_col) if we know a column
                first_tbl_cf = next(iter(used_real_tables), None)
                if first_tbl_cf and cols_by_table.get(first_tbl_cf):
                    cname = str(cols_by_table[first_tbl_cf][0]["name"])
                    c_node.set("this", exp.Distinct(expressions=[sql_canon.make_column(cname)]))
                    add_mut("wrong_agg_count", t_cnt)
            elif isinstance(c_node.this, exp.Distinct):
                c_node.set("this", exp.Star())
                add_mut("wrong_agg_count", t_cnt)
            break
        elif type(inner) in agg_swaps:
            t_agg = parsed.copy()
            target = t_agg.expressions[idx]
            a_node = target.this if isinstance(target, exp.Alias) else target
            new_cls = agg_swaps[type(inner)]
            new_node = new_cls(this=a_node.this.copy())
            if isinstance(target, exp.Alias):
                target.set("this", new_node)
            else:
                t_agg.expressions[idx] = new_node
            add_mut("wrong_agg", t_agg)
            # Also unwrap spurious outer aggregate
            t_unw = parsed.copy()
            t_unw.expressions[idx] = a_node.this.copy()
            add_mut("spurious_outer_agg", t_unw)
            break

    # Swap one projected Column to another column from same table
    for idx, proj in enumerate(parsed.expressions):
        col_node = proj.this if isinstance(proj, exp.Alias) else proj
        if isinstance(col_node, exp.Column) and col_node.name:
            tbl_key = (
                aliases.get(col_node.table.casefold(), col_node.table).casefold()
                if col_node.table
                else (next(iter(used_real_tables), "") if len(used_real_tables) == 1 else "")
            )
            tbl_cols = cols_by_table.get(tbl_key, [])
            alt = next(
                (str(c["name"]) for c in tbl_cols if str(c["name"]).casefold() != col_node.name.casefold()),
                None,
            )
            if alt:
                t_col = parsed.copy()
                p_tgt = t_col.expressions[idx]
                c_tgt = p_tgt.this if isinstance(p_tgt, exp.Alias) else p_tgt
                c_tgt.set("this", sql_canon.make_identifier(alt))
                add_mut("wrong_column", t_col)
                break

    # 5. HAVING boundary & GROUP BY mutations
    having_node = parsed.args.get("having")
    if isinstance(having_node, exp.Having):
        t_hav_drop = parsed.copy()
        t_hav_drop.set("having", None)
        add_mut("dropped_having", t_hav_drop)

        op_flip = {
            exp.EQ: exp.GTE,
            exp.GTE: exp.EQ,
            exp.GT: exp.GTE,
            exp.LT: exp.LTE,
            exp.LTE: exp.LT,
        }
        hav_expr = having_node.this
        if type(hav_expr) in op_flip:
            t_hav = parsed.copy()
            new_cmp = op_flip[type(hav_expr)](
                this=hav_expr.left.copy(), expression=hav_expr.right.copy()
            )
            t_hav.set("having", exp.Having(this=new_cmp))
            add_mut("wrong_having_boundary", t_hav)

    group_node = parsed.args.get("group")
    if isinstance(group_node, exp.Group) and group_node.expressions:
        g_col = group_node.expressions[0]
        if isinstance(g_col, exp.Column):
            tbl_key = (
                aliases.get(g_col.table.casefold(), g_col.table).casefold()
                if g_col.table
                else (next(iter(used_real_tables), "") if len(used_real_tables) == 1 else "")
            )
            tbl_cols = cols_by_table.get(tbl_key, [])
            alt_g = next(
                (str(c["name"]) for c in tbl_cols if str(c["name"]).casefold() != g_col.name.casefold()),
                None,
            )
            if alt_g:
                t_grp = parsed.copy()
                t_grp.args["group"].expressions[0].set("this", sql_canon.make_identifier(alt_g))
                add_mut("wrong_group_by", t_grp)

    # 6. ORDER BY / LIMIT 1 mutations
    order_node = parsed.args.get("order")
    limit_node = parsed.args.get("limit")
    if isinstance(limit_node, exp.Limit):
        t_nolim = parsed.copy()
        t_nolim.set("limit", None)
        add_mut("missing_limit", t_nolim)
    if isinstance(order_node, exp.Order) and order_node.expressions:
        t_ord = parsed.copy()
        first_ord = t_ord.args["order"].expressions[0]
        if isinstance(first_ord, exp.Ordered):
            first_ord.set("desc", not bool(first_ord.args.get("desc")))
            add_mut("wrong_order_dir", t_ord)

        ord_inner = order_node.expressions[0].this if isinstance(order_node.expressions[0], exp.Ordered) else order_node.expressions[0]
        if isinstance(ord_inner, exp.Column):
            tbl_key = (
                aliases.get(ord_inner.table.casefold(), ord_inner.table).casefold()
                if ord_inner.table
                else (next(iter(used_real_tables), "") if len(used_real_tables) == 1 else "")
            )
            tbl_cols = cols_by_table.get(tbl_key, [])
            alt_o = next(
                (str(c["name"]) for c in tbl_cols if str(c["name"]).casefold() != ord_inner.name.casefold()),
                None,
            )
            if alt_o:
                t_ocol = parsed.copy()
                oe = t_ocol.args["order"].expressions[0]
                target_c = oe.this if isinstance(oe, exp.Ordered) else oe
                target_c.set("this", sql_canon.make_identifier(alt_o))
                add_mut("wrong_order_col", t_ocol)

    # 7. > ALL / < ANY syntax error mutation from scalar MAX/MIN subquery
    for cmp_node in parsed.find_all((exp.GT, exp.LT, exp.GTE, exp.LTE)):
        rhs = cmp_node.right
        if isinstance(rhs, exp.Subquery) and isinstance(rhs.this, exp.Select) and len(rhs.this.expressions) == 1:
            agg_e = rhs.this.expressions[0]
            if isinstance(agg_e, exp.Alias):
                agg_e = agg_e.this
            if isinstance(agg_e, (exp.Max, exp.Min)):
                sub_sel = rhs.this.copy()
                sub_sel.expressions[0] = agg_e.this.copy()
                op_str = {exp.GT: ">", exp.LT: "<", exp.GTE: ">=", exp.LTE: "<="}[type(cmp_node)]
                quant = "ALL" if (isinstance(agg_e, exp.Max) and isinstance(cmp_node, (exp.GT, exp.GTE))) or (isinstance(agg_e, exp.Min) and isinstance(cmp_node, (exp.LT, exp.LTE))) else "ANY"
                lhs_sql = cmp_node.left.sql(dialect="sqlite")
                sub_sql = sub_sel.sql(dialect="sqlite")
                old_frag = cmp_node.sql(dialect="sqlite")
                raw_mut = gold_sql.replace(old_frag, f"{lhs_sql} {op_str} {quant} ({sub_sql})", 1)
                if raw_mut != gold_sql:
                    add_mut("all_any_syntax", raw_mut)
                break

    # 8. WHERE filter mutations (dropped filter, case mismatch, boundary flip, hallucinated filter)
    where_node = parsed.args.get("where")
    if isinstance(where_node, exp.Where):
        parts = _conjuncts(where_node.this)
        if len(parts) >= 2:
            t_dw = parsed.copy()
            t_dw.set("where", exp.Where(this=_rebuild_and(parts[:-1])))
            add_mut("dropped_filter", t_dw)
        elif len(parts) == 1:
            t_dw = parsed.copy()
            t_dw.set("where", None)
            add_mut("dropped_filter", t_dw)

        # Case mismatch on string literal in WHERE
        for lit_idx, lit in enumerate(where_node.find_all(exp.Literal)):
            if lit.is_string and isinstance(lit.this, str) and any(c.isalpha() for c in lit.this):
                orig_s = lit.this
                flipped = orig_s.lower() if orig_s != orig_s.lower() else orig_s.upper()
                if flipped != orig_s:
                    t_cf = parsed.copy()
                    for j, l2 in enumerate(t_cf.args["where"].find_all(exp.Literal)):
                        if j == lit_idx:
                            l2.set("this", flipped)
                            break
                    add_mut("case_mismatch", t_cf)
                    break

        # Boundary flip in WHERE (> <-> >=, < <-> <=, = <-> !=)
        w_flip = {
            exp.GT: exp.GTE,
            exp.GTE: exp.GT,
            exp.LT: exp.LTE,
            exp.LTE: exp.LT,
            exp.EQ: exp.NEQ,
            exp.NEQ: exp.EQ,
        }
        if type(parts[0]) in w_flip:
            t_wf = parsed.copy()
            p0 = parts[0]
            new_p0 = w_flip[type(p0)](this=p0.left.copy(), expression=p0.right.copy())
            t_wf.set("where", exp.Where(this=_rebuild_and([new_p0, *parts[1:]])))
            add_mut("wrong_where_op", t_wf)
    else:
        # Hallucinate a filter when no WHERE exists
        first_tbl_cf = next(iter(used_real_tables), None)
        if first_tbl_cf and cols_by_table.get(first_tbl_cf):
            col_meta = cols_by_table[first_tbl_cf][-1]
            cname = str(col_meta["name"])
            ref_pfx = next((al for al, rt in aliases.items() if rt.casefold() == first_tbl_cf), None)
            col_expr = sql_canon.make_column(cname, aliases.get(ref_pfx) and ref_pfx if len(aliases) > 1 else None)
            ctype = str(col_meta.get("type", "")).upper()
            val_expr: exp.Expression = exp.Literal.number(1) if any(k in ctype for k in ("INT", "NUM", "REAL", "DEC", "FLOAT")) else exp.Literal.string("unknown")
            t_hf = parsed.copy()
            t_hf.set("where", exp.Where(this=exp.EQ(this=col_expr, expression=val_expr)))
            add_mut("hallucinated_filter", t_hf)

    return mutations


def _generate_v2_targeted_attempts(
    gold_sql: str,
    schema: Sequence[Mapping[str, Any]],
    *,
    include_syntax_probe: bool = False,
) -> list[tuple[str, str]]:
    """Build targeted failure candidates (missing GROUP BY, AST bugs, optional SQL error)."""
    out: list[tuple[str, str]] = []
    parsed = sql_canon.parse_query(gold_sql)
    if isinstance(parsed, exp.Select) and isinstance(parsed.args.get("group"), exp.Group):
        if any(True for _ in parsed.find_all(exp.AggFunc)):
            no_gb = parsed.copy()
            no_gb.set("group", None)
            no_gb.set("having", None)
            rendered = _render_sql(no_gb)
            if rendered and rendered != gold_sql:
                out.append(("missing_group_by", rendered))

    if include_syntax_probe and isinstance(parsed, exp.Select) and parsed.expressions:
        # Bad column reference gives realistic SQLite OperationalError feedback.
        bad_col = parsed.copy()
        first_proj = bad_col.expressions[0]
        if isinstance(first_proj, exp.Column):
            first_proj.set("this", sql_canon.make_identifier("nonexistent_col_probe"))
            rendered = _render_sql(bad_col)
            if rendered:
                out.append(("invalid_column_ref", rendered))
        elif len(parsed.expressions) >= 1:
            # Missing comma / malformed syntax probe for SQLite parse-error training.
            raw_err = re.sub(r"\bFROM\b", "FROMM", gold_sql, count=1, flags=re.IGNORECASE)
            if raw_err != gold_sql:
                out.append(("syntax_error_kw", raw_err))

    for tag, sql_mut in generate_ast_mutations(gold_sql, schema):
        out.append((tag, sql_mut))
    return out


class _PublicOnlyTrainTools:
    """In-process official Tools surface backed strictly by train public DBs."""

    def __init__(
        self,
        *,
        data_dir: Path,
        manifest: Mapping[str, Any],
        public_results: Mapping[str, str],
        hints_map: Mapping[str, Any],
        retriever: TrainMemoryRetriever,
        exec_cache: dict[tuple[str, str], dict[str, Any]],
    ) -> None:
        self.data_dir = data_dir
        self.manifest = manifest
        self.public_results = public_results
        self.hints_map = hints_map
        self.retriever = retriever
        self.exec_cache = exec_cache

    def schema(self, row: Mapping[str, Any]) -> list[dict[str, Any]]:
        return copy.deepcopy(self.manifest["databases"][row["db_id"]]["schema"])

    def query(self, row: Mapping[str, Any], sql: str, check: bool) -> dict[str, Any]:
        meta = self.manifest["databases"][row["db_id"]]
        tables = [t["name"] for t in meta["schema"]]
        key = (str(meta["public_sha256"]), sql)
        raw = self.exec_cache.get(key)
        if raw is None:
            raw = execute_readonly_sqlite(self.data_dir / meta["public_path"], sql, tables)
            self.exec_cache[key] = raw
        fb = {
            "ok": bool(raw["ok"]),
            "columns": list(raw["columns"]),
            "rows": list(raw["rows"][:8]),
            "row_count": len(raw["rows"]),
            "truncated": len(raw["rows"]) > 8,
            "error": raw["error"],
        }
        if check:
            fb["matches_example"] = bool(
                raw["ok"]
                and result_fingerprint(raw, bool(row["ordered"])) == self.public_results[row["id"]]
            )
        return fb

    def retrieve(self, row: Mapping[str, Any], query: str) -> list[dict[str, Any]]:
        return self.retriever.retrieve(query, exclude_task_id=row["id"], top_k=3)

    def repair_hint(self, row: Mapping[str, Any]) -> list[str]:
        record = self.hints_map.get(row["id"])
        if not record:
            raise ValueError("No prepared repair hints for task")
        return copy.deepcopy(record.get("suggestions", []))


def _emit_v2_matched_samples(
    *,
    row: Mapping[str, Any],
    row_idx: int,
    data_dir: Path,
    public_db_path: Path,
    public_sha: str,
    schema: Sequence[Mapping[str, Any]],
    tables: Sequence[str],
    expected_pub_fp: str,
    train_cases: Sequence[Mapping[str, Any]],
    gold_sql: str,
    issue_sql: str,
    issue_feedback: Mapping[str, Any],
    issue_passes_all3: bool,
    unique_hints: Sequence[str],
    hint_entries: Sequence[tuple[str, dict[str, Any], bool]],
    exec_cache: dict[tuple[str, str], dict[str, Any]],
    catalog: Any,
    v4_agent: Any,
    public_tools: _PublicOnlyTrainTools,
    rollout_fn: Any,
    repairs_v2_mod: Any,
    sub_mod: Any,
    rng: random.Random,
    emit_sample: Any,
    mutation_tag_counts: Counter[str],
    mutation_pub_status_counts: Counter[str],
) -> tuple[bool, bool]:
    """Emit Buckets 1-4 for one train task in Stage-5 inference-matched v2_matched mode."""
    ordered = bool(row["ordered"])
    example = row["example"]

    v4_res = rollout_fn(row, public_tools, v4_agent)
    checked_events = [ev for ev in v4_res["trace"] if ev.get("tool") == "check"]
    orig_canon = _safe_canon_key(issue_sql)
    gold_canon = _safe_canon_key(gold_sql)

    orig_event = next(
        (e for e in checked_events if e["sql"] == issue_sql),
        checked_events[0] if checked_events else None,
    )
    v4_issue_fb = dict(orig_event["observation"]) if orig_event is not None else dict(issue_feedback)
    ex_diff = repairs_v2_mod.classify_feedback_diff(
        v4_issue_fb, example, ordered=ordered, sql=issue_sql
    )
    uninformative_example = bool(ex_diff["empty_pub_fp_risk"])
    if uninformative_example and v4_issue_fb.get("matches_example"):
        orig_tag = sub_mod._describe_example_defect(
            issue_sql, v4_issue_fb, example, ordered, catalog
        )
        if orig_tag:
            v4_issue_fb["tag"] = orig_tag

    def _tag_for_fb(sql_text: str, fb_dict: Mapping[str, Any]) -> str | None:
        if fb_dict.get("matches_example") and uninformative_example:
            return (
                sub_mod._describe_example_defect(
                    sql_text, dict(fb_dict), example, ordered, catalog
                )
                or "empty_pub_pass"
            )
        return None

    seen_v4_keys: set[str] = {orig_canon}
    v4_checked_payload: list[dict[str, Any]] = []
    v4_had_all3 = False
    wrong_pool: list[tuple[str, dict[str, Any], str | None, str]] = []
    seen_wrong_keys: set[str] = {orig_canon, gold_canon}

    for ev in checked_events:
        c_sql = str(ev["sql"])
        c_canon = _safe_canon_key(c_sql)
        if c_canon in seen_v4_keys:
            continue
        seen_v4_keys.add(c_canon)
        c_fb = dict(ev["observation"])
        c_tag = _tag_for_fb(c_sql, c_fb)
        entry: dict[str, Any] = {"sql": c_sql, "feedback": c_fb}
        if c_tag:
            entry["tag"] = c_tag
        v4_checked_payload.append(entry)

        c_all3 = check_sql_all_train_instances(
            data_dir, c_sql, tables, ordered, train_cases, exec_cache
        )
        if c_all3:
            v4_had_all3 = True
        elif c_canon not in seen_wrong_keys:
            seen_wrong_keys.add(c_canon)
            wrong_pool.append((c_sql, c_fb, c_tag, c_canon))

    unchecked_payload = [s for s in unique_hints if _safe_canon_key(s) not in seen_v4_keys]

    # Bucket 1 (~480): real_v4_trajectory
    emit_sample(
        "real_v4_trajectory",
        draft_sql=issue_sql,
        draft_feedback=v4_issue_fb,
        draft_all3=issue_passes_all3,
        checked_candidates=v4_checked_payload,
        unchecked_hints=unchecked_payload,
    )

    # Complement wrong_pool with wrong/FP hints from repair_hints.json.
    for h_sql, h_fb, h_all3 in hint_entries:
        if h_all3:
            continue
        h_canon = _safe_canon_key(h_sql)
        if h_canon in seen_wrong_keys:
            continue
        seen_wrong_keys.add(h_canon)
        wrong_pool.append((h_sql, dict(h_fb), _tag_for_fb(h_sql, h_fb), h_canon))

    # Build targeted failure attempts (missing GROUP BY, AST structural bugs, occasional SQL error).
    targeted_raw = _generate_v2_targeted_attempts(
        gold_sql, schema, include_syntax_probe=(row_idx % 6 == 0)
    )
    mut_wrong_entries: list[tuple[str, str, dict[str, Any], str]] = []
    seen_mut_canons: set[str] = {gold_canon, orig_canon}
    for m_tag, m_sql in targeted_raw:
        m_canon = _safe_canon_key(m_sql)
        if m_canon in seen_mut_canons:
            continue
        seen_mut_canons.add(m_canon)
        m_key = (public_sha, m_sql)
        m_raw = exec_cache.get(m_key)
        if m_raw is None:
            m_raw = execute_readonly_sqlite(public_db_path, m_sql, tables)
            exec_cache[m_key] = m_raw
        m_fb = make_check_feedback(m_raw, expected_pub_fp, ordered)
        m_all3 = check_sql_all_train_instances(
            data_dir, m_sql, tables, ordered, train_cases, exec_cache
        )
        if m_all3:
            continue
        mut_wrong_entries.append((m_tag, m_sql, m_fb, m_canon))
        if len(mut_wrong_entries) >= 4:
            break

    # Bucket 2 (~350-450): hard_wrong_candidates — strip all all3=True candidates.
    emitted_b2 = False
    b2_entries = list(wrong_pool[:4])
    b1_canons = [_safe_canon_key(e["sql"]) for e in v4_checked_payload[:5]]
    b2_canons = [e[3] for e in b2_entries]
    need_b2_augment = (
        len(b2_entries) < 2
        or (b2_canons == b1_canons and not unchecked_payload and not v4_had_all3)
    )
    if need_b2_augment and mut_wrong_entries:
        for _m_tag, m_sql, m_fb, m_canon in reversed(mut_wrong_entries):
            if m_canon not in seen_wrong_keys:
                seen_wrong_keys.add(m_canon)
                b2_entries.append((m_sql, m_fb, _tag_for_fb(m_sql, m_fb), m_canon))
                if len(b2_entries) >= 2 and [e[3] for e in b2_entries] != b1_canons:
                    break
        b2_canons = [e[3] for e in b2_entries]
    if (
        b2_entries
        and (row_idx % 8 != 7)
        and (b2_canons != b1_canons or bool(unchecked_payload) or v4_had_all3 or len(b2_entries) > 1)
    ):
        if b2_canons == b1_canons and len(b2_entries) > 1:
            rng.shuffle(b2_entries)
        b2_payload = [
            {"sql": s, "feedback": fb, **({"tag": tg} if tg else {})}
            for s, fb, tg, _ in b2_entries[:4]
        ]
        emit_sample(
            "hard_wrong_candidates",
            draft_sql=issue_sql,
            draft_feedback=v4_issue_fb,
            draft_all3=issue_passes_all3,
            checked_candidates=b2_payload,
        )
        emitted_b2 = True

    # Bucket 3 (~350-450): iter_failed_attempt_repair — 1-2 failed attempts in <failed_attempts>.
    emitted_b3 = False
    attempt_pool: list[tuple[str, str, dict[str, Any], str]] = []
    seen_att_canons: set[str] = {gold_canon, orig_canon}
    for m_tag, m_sql, m_fb, m_canon in mut_wrong_entries:
        if m_canon not in seen_att_canons:
            seen_att_canons.add(m_canon)
            attempt_pool.append((m_tag, m_sql, m_fb, m_canon))
    for w_sql, w_fb, _, w_canon in wrong_pool:
        if w_canon not in seen_att_canons:
            seen_att_canons.add(w_canon)
            attempt_pool.append(("wrong_candidate", w_sql, w_fb, w_canon))

    if attempt_pool and (row_idx % 7 != 6):
        num_attempts = 2 if (len(attempt_pool) >= 2 and (row_idx % 3 != 0)) else 1
        chosen_attempts = attempt_pool[:num_attempts]
        chosen_canons = {item[3] for item in chosen_attempts}
        failed_attempts_payload: list[dict[str, Any]] = []
        for m_tag, att_sql, att_fb, _ in chosen_attempts:
            if att_fb.get("matches_example") and uninformative_example:
                f_tag = (
                    sub_mod._describe_example_defect(
                        att_sql, att_fb, example, ordered, catalog
                    )
                    or "empty_pub_defect"
                )
            else:
                f_tag = "llm_check_failed"
            failed_attempts_payload.append({"sql": att_sql, "feedback": att_fb, "tag": f_tag})
            pub_status = (
                "pub_FP"
                if att_fb.get("matches_example")
                else ("pub_ERR" if not att_fb.get("ok") else "pub_FAIL")
            )
            mutation_tag_counts[m_tag] += 1
            mutation_pub_status_counts[pub_status] += 1

        prior_checked_b3 = [
            {"sql": s, "feedback": fb, **({"tag": tg} if tg else {})}
            for s, fb, tg, c in wrong_pool
            if c not in chosen_canons
        ][:3]
        emit_sample(
            "iter_failed_attempt_repair",
            draft_sql=issue_sql,
            draft_feedback=v4_issue_fb,
            draft_all3=issue_passes_all3,
            checked_candidates=prior_checked_b3,
            failed_attempts=failed_attempts_payload,
        )
        emitted_b3 = True

    # Bucket 4 (480, 1x only): no_hint_repair
    emit_sample(
        "no_hint_repair",
        draft_sql=issue_sql,
        draft_feedback=v4_issue_fb,
        draft_all3=issue_passes_all3,
    )
    return emitted_b2, emitted_b3


def build_dataset(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUT_DIR,
    val_db_ratio: float = 0.10,
    seed: int = 42,
    verify_gold: bool = True,
    mode: str = "legacy",
    include_styles: Sequence[str] = (
        "no_hint_repair",
        "hint_feedback_repair",
        "hard_no_gold_hint_repair",
        "ast_mutated_repair",
    ),
    max_retrieved: int = 0,
    max_mutations_per_task: int = 3,
    full_train: bool = False,
    limit_tasks: int | None = None,
) -> dict[str, Any]:
    """Generate train-only SFT JSONL files and summary provenance report."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)

    # Guard against accidentally pointing at forbidden reference files.
    train_path = data_dir / "train.jsonl"
    train_ref_path = data_dir / "train_references.json"
    memory_path = data_dir / "train_memory.jsonl"
    hints_path = data_dir / "repair_hints.json"
    public_results_path = data_dir / "public_results.json"
    manifest_path = data_dir / "manifest.json"
    val_path = data_dir / "validation.jsonl"
    test_path = data_dir / "test.jsonl"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_rows = read_jsonl(train_path)
    memory_rows = read_jsonl(memory_path)
    val_rows = read_jsonl(val_path) if val_path.is_file() else []
    test_rows = read_jsonl(test_path) if test_path.is_file() else []

    isolation = assert_split_isolation(train_rows, val_rows, test_rows, memory_rows)

    train_refs = json.loads(train_ref_path.read_text(encoding="utf-8"))
    if train_refs.get("bank_sha256") != sha256_file(train_path):
        raise ValueError("train_references.json bank_sha256 does not match train.jsonl")

    public_results = json.loads(public_results_path.read_text(encoding="utf-8"))
    hints_map = json.loads(hints_path.read_text(encoding="utf-8"))

    gold_by_id = {item["id"]: item["gold_sql"].strip() for item in memory_rows}
    db_by_id = {row["id"]: row["db_id"] for row in train_rows}

    if limit_tasks is not None:
        train_rows = train_rows[:limit_tasks]

    train_ids = {row["id"] for row in train_rows}
    val_ids = {row["id"] for row in val_rows}
    test_ids = {row["id"] for row in test_rows}
    val_dbs = {row["db_id"] for row in val_rows}
    test_dbs = {row["db_id"] for row in test_rows}

    if full_train:
        sft_train_dbs = {row["db_id"] for row in train_rows}
        sft_val_dbs: set[str] = set()
    else:
        sft_train_dbs, sft_val_dbs = split_train_databases(
            [row["db_id"] for row in train_rows],
            val_db_ratio=val_db_ratio,
            seed=seed,
        )
    retriever = TrainMemoryRetriever(memory_rows, db_by_id)
    exec_cache: dict[tuple[str, str], dict[str, Any]] = {}
    rng = random.Random(seed)

    if mode not in ("legacy", "v2_matched"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'legacy' or 'v2_matched')")
    if mode == "v2_matched":
        if str(PACKAGE) not in sys.path:
            sys.path.append(str(PACKAGE))
        from mp3_sql.environment import rollout as _mp3_rollout  # noqa: E402
        from submission import repairs_v2 as _repairs_v2  # noqa: E402
        from submission import schema_validator as _schema_validator  # noqa: E402
        from submission import submission as _sub_mod  # noqa: E402

        v4_config_path = V4_CONFIG_PATH
        if not v4_config_path.is_file():
            raise FileNotFoundError(f"Missing v4 config for v2_matched mode: {v4_config_path}")
        v4_agent_factory = _sub_mod.create_agent
        public_tools = _PublicOnlyTrainTools(
            data_dir=data_dir,
            manifest=manifest,
            public_results=public_results,
            hints_map=hints_map,
            retriever=retriever,
            exec_cache=exec_cache,
        )
        catalog_by_db: dict[str, Any] = {}
    else:
        _mp3_rollout = None
        _repairs_v2 = None
        _schema_validator = None
        _sub_mod = None
        v4_config_path = None
        v4_agent_factory = None
        public_tools = None
        catalog_by_db = {}

    style_set = set(include_styles)
    all_samples: list[dict[str, Any]] = []
    sft_train_samples: list[dict[str, Any]] = []
    sft_val_samples: list[dict[str, Any]] = []

    gold_verified_count = 0
    gold_failed_ids: list[str] = []
    self_retrieval_hits = 0
    same_db_retrieval_hits = 0
    mutation_tag_counts: Counter[str] = Counter()
    mutation_pub_status_counts: Counter[str] = Counter()

    for row_idx, row in enumerate(train_rows):
        task_id = row["id"]
        db_id = row["db_id"]
        question = row["question"]
        issue_sql = row["issue_sql"]
        ordered = bool(row["ordered"])
        example = row["example"]

        # Hard per-item split safety assertions.
        if task_id in val_ids or task_id in test_ids:
            raise ValueError(f"Leakage detected: task_id={task_id} belongs to val/test")
        if db_id in val_dbs or db_id in test_dbs:
            raise ValueError(f"Leakage detected: db_id={db_id} belongs to val/test")

        db_meta = manifest["databases"][db_id]
        schema = db_meta["schema"]
        tables = [t["name"] for t in schema]
        public_db_path = data_dir / db_meta["public_path"]
        public_sha = db_meta["public_sha256"]
        expected_pub_fp = public_results[task_id]
        train_cases = train_refs["tasks"][task_id]

        gold_sql = gold_by_id[task_id]
        if verify_gold:
            gold_ok = check_sql_all_train_instances(
                data_dir, gold_sql, tables, ordered, train_cases, exec_cache
            )
            if gold_ok:
                gold_verified_count += 1
            else:
                gold_failed_ids.append(task_id)
                continue
        else:
            gold_ok = False

        # Execute issue_sql on public DB for realistic execution feedback.
        issue_key = (public_sha, issue_sql)
        issue_raw = exec_cache.get(issue_key)
        if issue_raw is None:
            issue_raw = execute_readonly_sqlite(public_db_path, issue_sql, tables)
            exec_cache[issue_key] = issue_raw
        issue_feedback = make_check_feedback(issue_raw, expected_pub_fp, ordered)
        issue_passes_all3 = check_sql_all_train_instances(
            data_dir, issue_sql, tables, ordered, train_cases, exec_cache
        )

        # Gather deduplicated repair hints + real public-DB feedback.
        raw_hints = hints_map.get(task_id, {}).get("suggestions", [])
        unique_hints = _dedupe_hints(raw_hints)
        hint_entries: list[tuple[str, dict[str, Any], bool]] = []
        for hint_sql in unique_hints:
            h_key = (public_sha, hint_sql)
            h_raw = exec_cache.get(h_key)
            if h_raw is None:
                h_raw = execute_readonly_sqlite(public_db_path, hint_sql, tables)
                exec_cache[h_key] = h_raw
            h_fb = make_check_feedback(h_raw, expected_pub_fp, ordered)
            h_all3 = check_sql_all_train_instances(
                data_dir, hint_sql, tables, ordered, train_cases, exec_cache
            )
            hint_entries.append((hint_sql, h_fb, h_all3))

        # Leave-one-DB-out retrieval ONLY when max_retrieved > 0.
        if max_retrieved > 0:
            retrieved = retriever.retrieve(
                f"{question} {issue_sql}",
                exclude_task_id=task_id,
                excluded_db_ids=sft_val_dbs | {db_id},
                top_k=max_retrieved,
            )
        else:
            retrieved = []
        retrieved_ids = [item["id"] for item in retrieved]
        if task_id in retrieved_ids:
            self_retrieval_hits += 1
            raise ValueError(f"Self-retrieval detected for {task_id}")
        if any(db_by_id.get(rid) == db_id for rid in retrieved_ids):
            same_db_retrieval_hits += 1
            raise ValueError(f"Same-DB retrieval detected for {task_id} ({db_id})")
        if any(rid in val_ids or rid in test_ids for rid in retrieved_ids):
            raise ValueError(f"Val/test leakage in retrieved_ids for {task_id}")

        target_content = llm_backend.format_target_sql(gold_sql)
        sample_split = "sft_val" if db_id in sft_val_dbs else "sft_train"

        def emit_sample(
            style: str,
            *,
            sample_suffix: str = "",
            draft_sql: str = issue_sql,
            draft_feedback: Mapping[str, Any] = issue_feedback,
            draft_all3: bool = issue_passes_all3,
            checked_candidates: Sequence[Any] = (),
            unchecked_hints: Sequence[Any] = (),
            failed_attempts: Sequence[Mapping[str, Any]] | None = None,
            mutation_tag: str | None = None,
        ) -> None:
            messages = llm_backend.build_repair_messages(
                question=question,
                schema=schema,
                issue_sql=draft_sql,
                example=example,
                ordered=ordered,
                issue_feedback=draft_feedback,
                checked_candidates=checked_candidates,
                unchecked_hints=unchecked_hints,
                retrieved_examples=retrieved,
                failed_attempts=failed_attempts,
                task_id=task_id,
                max_retrieved=max_retrieved,
            )
            full_messages = [*messages, {"role": "assistant", "content": target_content}]
            prompt_text = llm_backend.render_fallback_prompt(messages)
            est_prompt_tokens = llm_backend.estimate_token_count(prompt_text)
            est_completion_tokens = llm_backend.estimate_token_count(target_content)
            sid = f"{task_id}__{style}" + (f"__{sample_suffix}" if sample_suffix else "")
            record: dict[str, Any] = {
                "sample_id": sid,
                "task_id": task_id,
                "db_id": db_id,
                "split": sample_split,
                "source_split": "train",
                "sample_style": style,
                "ordered": ordered,
                "issue_passes_public": bool(draft_feedback.get("matches_example", False)),
                "issue_passes_all3": bool(draft_all3),
                "gold_verified_all3": bool(gold_ok),
                "retrieved_ids": retrieved_ids,
                "messages": full_messages,
                "gold_sql": gold_sql,
                "est_prompt_tokens": est_prompt_tokens,
                "est_completion_tokens": est_completion_tokens,
                "est_total_tokens": est_prompt_tokens + est_completion_tokens,
            }
            if mutation_tag is not None:
                record["mutation_tag"] = mutation_tag
            all_samples.append(record)
            if sample_split == "sft_val":
                sft_val_samples.append(record)
            else:
                sft_train_samples.append(record)

        if mode == "v2_matched":
            assert _mp3_rollout is not None and _repairs_v2 is not None and _schema_validator is not None and _sub_mod is not None
            assert v4_agent_factory is not None and v4_config_path is not None and public_tools is not None
            catalog = catalog_by_db.get(db_id)
            if catalog is None:
                catalog = _schema_validator.SchemaCatalog(schema)
                catalog_by_db[db_id] = catalog
            _emit_v2_matched_samples(
                row=row,
                row_idx=row_idx,
                data_dir=data_dir,
                public_db_path=public_db_path,
                public_sha=public_sha,
                schema=schema,
                tables=tables,
                expected_pub_fp=expected_pub_fp,
                train_cases=train_cases,
                gold_sql=gold_sql,
                issue_sql=issue_sql,
                issue_feedback=issue_feedback,
                issue_passes_all3=issue_passes_all3,
                unique_hints=unique_hints,
                hint_entries=hint_entries,
                exec_cache=exec_cache,
                catalog=catalog,
                v4_agent=v4_agent_factory(str(v4_config_path)),
                public_tools=public_tools,
                rollout_fn=_mp3_rollout,
                repairs_v2_mod=_repairs_v2,
                sub_mod=_sub_mod,
                rng=rng,
                emit_sample=emit_sample,
                mutation_tag_counts=mutation_tag_counts,
                mutation_pub_status_counts=mutation_pub_status_counts,
            )
            continue

        # Bucket (a): no-hint repair on all train tasks (forces schema+question+feedback synthesis).
        if "no_hint_repair" in style_set:
            emit_sample("no_hint_repair")

        # Bucket (b): all deduplicated hints WITH their real public-DB feedback.
        if "hint_feedback_repair" in style_set:
            checked_payload = [{"sql": h_sql, "feedback": h_fb} for h_sql, h_fb, _ in hint_entries]
            emit_sample("hint_feedback_repair", checked_candidates=checked_payload)

        # Bucket (c): hard_no_gold_hint_repair — strip all3=True hints and present ONLY wrong hints.
        if "hard_no_gold_hint_repair" in style_set:
            wrong_hints = [
                {"sql": h_sql, "feedback": h_fb}
                for h_sql, h_fb, h_all3 in hint_entries
                if not h_all3
            ]
            if wrong_hints:
                # Rotate/shuffle wrong hints when identical to hint_feedback_repair to avoid byte duplicates.
                if len(wrong_hints) == len(hint_entries) and len(wrong_hints) > 1:
                    wrong_hints = list(wrong_hints)
                    rng.shuffle(wrong_hints)
                emit_sample("hard_no_gold_hint_repair", checked_candidates=wrong_hints)

        # Bucket (d): AST semantic mutations of gold_sql executed on public DB for real feedback.
        if "ast_mutated_repair" in style_set and max_mutations_per_task > 0:
            raw_muts = generate_ast_mutations(gold_sql, schema)
            # Prioritize diverse structural mutations before common DISTINCT/filter toggles, then shuffle ties.
            rng.shuffle(raw_muts)
            priority_tags = {
                "all_any_syntax": 0,
                "intersect_to_in": 0,
                "intersect_to_or": 0,
                "intersect_dropped_branch": 0,
                "except_to_neq": 0,
                "except_dropped_branch": 0,
                "union_dropped_branch": 0,
                "left_to_inner_join": 1,
                "inner_to_left_join": 1,
                "extra_join": 1,
                "missing_join": 1,
                "wrong_having_boundary": 1,
                "dropped_having": 1,
                "wrong_group_by": 1,
                "spurious_outer_agg": 1,
                "wrong_agg": 2,
                "wrong_agg_count": 2,
                "wrong_column": 2,
                "wrong_order_col": 2,
                "wrong_order_dir": 2,
                "missing_limit": 2,
                "case_mismatch": 2,
                "wrong_where_op": 2,
                "dropped_filter": 3,
                "hallucinated_filter": 3,
                "spurious_distinct": 4,
                "missing_distinct": 4,
            }
            raw_muts.sort(key=lambda pair: priority_tags.get(pair[0], 3))

            gold_canon = _safe_canon_key(gold_sql)
            issue_canon = _safe_canon_key(issue_sql)
            seen_mut_canons: set[str] = {gold_canon, issue_canon}
            emitted_muts = 0
            for mut_tag, mut_sql in raw_muts:
                m_canon = _safe_canon_key(mut_sql)
                if m_canon in seen_mut_canons:
                    continue
                seen_mut_canons.add(m_canon)

                m_key = (public_sha, mut_sql)
                m_raw = exec_cache.get(m_key)
                if m_raw is None:
                    m_raw = execute_readonly_sqlite(public_db_path, mut_sql, tables)
                    exec_cache[m_key] = m_raw
                m_fb = make_check_feedback(m_raw, expected_pub_fp, ordered)
                m_all3 = check_sql_all_train_instances(
                    data_dir, mut_sql, tables, ordered, train_cases, exec_cache
                )
                if m_all3:
                    continue

                pub_status = "pub_FP" if m_fb.get("matches_example") else ("pub_ERR" if not m_fb.get("ok") else "pub_FAIL")
                mutation_tag_counts[mut_tag] += 1
                mutation_pub_status_counts[pub_status] += 1
                emitted_muts += 1
                emit_sample(
                    "ast_mutated_repair",
                    sample_suffix=f"{emitted_muts}_{mut_tag}",
                    draft_sql=mut_sql,
                    draft_feedback=m_fb,
                    draft_all3=False,
                    mutation_tag=mut_tag,
                )
                if emitted_muts >= max_mutations_per_task:
                    break

        # Legacy optional styles if explicitly requested.
        if "direct_issue_repair" in style_set:
            emit_sample("direct_issue_repair", unchecked_hints=unique_hints)

        if "failed_hint_feedback_repair" in style_set and hint_entries:
            failed_attempts = [
                {"sql": h_sql, "feedback": h_fb}
                for h_sql, h_fb, h_all3 in hint_entries
                if not h_all3
            ][:2]
            if failed_attempts:
                emit_sample(
                    "failed_hint_feedback_repair",
                    unchecked_hints=unique_hints,
                    failed_attempts=failed_attempts,
                )

    # Final post-generation leakage assertions on emitted samples.
    assert len({r["db_id"] for r in sft_train_samples} & {r["db_id"] for r in sft_val_samples}) == 0
    for sample in all_samples:
        assert sample["source_split"] == "train"
        assert sample["task_id"] in train_ids
        assert sample["task_id"] not in val_ids and sample["task_id"] not in test_ids
        assert sample["db_id"] not in val_dbs and sample["db_id"] not in test_dbs
        assert sample["task_id"] not in sample["retrieved_ids"]
        assert all(db_by_id.get(rid) != sample["db_id"] for rid in sample["retrieved_ids"])

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "sft_train.jsonl", sft_train_samples)
    write_jsonl(output_dir / "sft_val.jsonl", sft_val_samples)
    write_jsonl(output_dir / "sft_all.jsonl", all_samples)

    total_tokens = [s["est_total_tokens"] for s in all_samples]
    prompt_tokens = [s["est_prompt_tokens"] for s in all_samples]
    completion_tokens = [s["est_completion_tokens"] for s in all_samples]
    style_counts = dict(Counter(s["sample_style"] for s in all_samples))

    summary = {
        "official_base_model": llm_backend.OFFICIAL_BASE_MODEL,
        "official_base_revision": llm_backend.OFFICIAL_BASE_REVISION,
        "mode": mode,
        "source_split": "train",
        "seed": seed,
        "val_db_ratio": 0.0 if full_train else val_db_ratio,
        "full_train": bool(full_train),
        "max_retrieved": max_retrieved,
        "verify_gold": verify_gold,
        "leakage_audit": {
            **isolation,
            "sft_train_val_db_overlap": 0,
            "self_retrieval_hits": self_retrieval_hits,
            "same_db_retrieval_hits": same_db_retrieval_hits,
            "leave_one_db_out_retrieval": True,
            "test_references_accessed": False,
            "validation_references_accessed": False,
        },
        "source_hashes": {
            "train.jsonl": sha256_file(train_path),
            "train_references.json": sha256_file(train_ref_path),
            "train_memory.jsonl": sha256_file(memory_path),
            "repair_hints.json": sha256_file(hints_path),
            "manifest.json": sha256_file(manifest_path),
        },
        "counts": {
            "train_tasks_input": len(train_rows),
            "gold_verified_all3": gold_verified_count if verify_gold else None,
            "gold_failed_all3": len(gold_failed_ids),
            "sft_train_dbs": len(sft_train_dbs),
            "sft_val_dbs": len(sft_val_dbs),
            "sft_train_samples": len(sft_train_samples),
            "sft_val_samples": len(sft_val_samples),
            "sft_all_samples": len(all_samples),
            "by_style": style_counts,
            "mutation_pub_status": dict(mutation_pub_status_counts),
            "mutation_tags": dict(mutation_tag_counts),
        },
        "token_estimates": {
            "prompt": _percentiles(prompt_tokens),
            "completion": _percentiles(completion_tokens),
            "total": _percentiles(total_tokens),
            "pct_le_1536": round(
                100.0 * sum(t <= 1536 for t in total_tokens) / max(1, len(total_tokens)), 2
            ),
            "pct_le_2048": round(
                100.0 * sum(t <= 2048 for t in total_tokens) / max(1, len(total_tokens)), 2
            ),
        },
        "sft_val_db_ids": sorted(sft_val_dbs),
        "outputs": {
            "sft_train": str(output_dir / "sft_train.jsonl"),
            "sft_val": str(output_dir / "sft_val.jsonl"),
            "sft_all": str(output_dir / "sft_all.jsonl"),
        },
    }
    write_json(output_dir / "dataset_summary.json", summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build train-only SFT SQL repair dataset for Qwen3-0.6B LoRA."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--val-db-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        default="legacy",
        choices=["legacy", "v2_matched"],
        help="SFT dataset generation recipe ('legacy' or Stage-5 inference-matched 'v2_matched').",
    )
    parser.add_argument("--no-verify-gold", action="store_true")
    parser.add_argument("--max-retrieved", type=int, default=0)
    parser.add_argument("--max-mutations-per-task", type=int, default=3)
    parser.add_argument("--full-train", action="store_true")
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument(
        "--styles",
        nargs="+",
        default=[
            "no_hint_repair",
            "hint_feedback_repair",
            "hard_no_gold_hint_repair",
            "ast_mutated_repair",
        ],
        choices=[
            "no_hint_repair",
            "hint_feedback_repair",
            "hard_no_gold_hint_repair",
            "ast_mutated_repair",
            "direct_issue_repair",
            "failed_hint_feedback_repair",
        ],
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    summary = build_dataset(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        val_db_ratio=args.val_db_ratio,
        seed=args.seed,
        verify_gold=not args.no_verify_gold,
        mode=args.mode,
        include_styles=args.styles,
        max_retrieved=args.max_retrieved,
        max_mutations_per_task=args.max_mutations_per_task,
        full_train=args.full_train,
        limit_tasks=args.limit_tasks,
    )
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
