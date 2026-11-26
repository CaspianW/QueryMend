"""Schema catalog, static SQL-vs-schema sanity checker, and safe schema-guided repairs.

Pure Python stdlib + sqlglot only. Designed to eliminate false-positive empty-DB
joins (tautology joins, non-FK type-incompatible joins, invalid non-FK shortcuts)
and generate high-precision repairs for ambiguous/missing columns and tables.
"""
from __future__ import annotations

from collections import deque
from difflib import SequenceMatcher
import re
from typing import Any

from sqlglot import exp

try:
    from . import sql_canon
except ImportError:
    import sql_canon


_TOKEN_RE = re.compile(r"[a-z0-9]+")

_GENERIC_NON_KEY_COLS = frozenset(
    {
        "name",
        "firstname",
        "lastname",
        "first_name",
        "last_name",
        "fname",
        "lname",
        "sex",
        "gender",
        "age",
        "date",
        "time",
        "datetime",
        "timestamp",
        "year",
        "month",
        "day",
        "type",
        "status",
        "state",
        "country",
        "city",
        "address",
        "description",
        "desc",
        "details",
        "detail",
        "notes",
        "note",
        "comment",
        "email",
        "phone",
        "grade",
        "score",
        "salary",
        "price",
        "cost",
        "amount",
        "value",
        "total",
        "count",
        "title",
        "rank",
        "level",
        "size",
        "weight",
        "height",
        "color",
        "created_at",
        "updated_at",
    }
)


def _norm_ident(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _ident_tokens(name: str) -> list[str]:
    # Split camelCase and underscores into lowercase alphanumeric tokens.
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name or "")
    return _TOKEN_RE.findall(spaced.lower())


def _singularize(word: str) -> str:
    w = (word or "").lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("ses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def type_family(raw_type: str | None) -> str:
    """Classify a SQLite declared column type string into a coarse type family."""
    u = (raw_type or "").strip().upper()
    if not u:
        return "UNKNOWN"
    if "BLOB" in u:
        return "BLOB"
    if any(tok in u for tok in ("CHAR", "CLOB", "TEXT")):
        return "TEXT"
    if any(tok in u for tok in ("DATE", "TIME")):
        return "DATETIME"
    if any(tok in u for tok in ("BOOL", "BIT")):
        return "BOOL"
    if any(tok in u for tok in ("INT", "YEAR")):
        return "INTEGER"
    if any(tok in u for tok in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return "REAL"
    return "OTHER"


def are_types_compatible(type_a: str | None, type_b: str | None) -> bool:
    """Return True if two SQLite column types can plausibly be joined in a non-FK predicate."""
    fa = type_a if type_a in {"INTEGER", "REAL", "TEXT", "DATETIME", "BOOL", "BLOB", "UNKNOWN", "OTHER"} else type_family(type_a)
    fb = type_b if type_b in {"INTEGER", "REAL", "TEXT", "DATETIME", "BOOL", "BLOB", "UNKNOWN", "OTHER"} else type_family(type_b)
    if fa == fb:
        return True
    if "UNKNOWN" in (fa, fb) or "OTHER" in (fa, fb):
        return True
    pair = {fa, fb}
    if pair == {"INTEGER", "REAL"}:
        return True
    if pair == {"DATETIME", "TEXT"}:
        return True
    if pair == {"BOOL", "INTEGER"}:
        return True
    return False


def _looks_like_key_col(col_name: str) -> bool:
    low = (col_name or "").lower()
    if low in _GENERIC_NON_KEY_COLS:
        return False
    if low == "id" or low.endswith("_id") or (len(low) > 2 and low.endswith("id")):
        return True
    if any(low.endswith(sfx) for sfx in ("_no", "_num", "_number", "_code", "_key", "ssn", "dnumber", "pnumber")):
        return True
    return False


def _is_distinct_entity_id_pair(col_a: str, col_b: str) -> bool:
    """Return True when both columns look like entity IDs for unrelated entities (e.g. product_id vs order_id)."""
    ta = _ident_tokens(col_a)
    tb = _ident_tokens(col_b)
    if not ta or not tb:
        return False
    if ta[-1] != "id" or tb[-1] != "id":
        return False
    stem_a = {_singularize(t) for t in ta[:-1] if len(t) > 1}
    stem_b = {_singularize(t) for t in tb[:-1] if len(t) > 1}
    if not stem_a or not stem_b:
        return False
    return stem_a.isdisjoint(stem_b)


class SchemaCatalog:
    """Structured index over the `schema` tool payload."""

    def __init__(self, schema: list[dict[str, Any]] | "SchemaCatalog") -> None:
        if isinstance(schema, SchemaCatalog):
            self.raw_schema = schema.raw_schema
            self.tables = schema.tables
            self.col_to_tables = schema.col_to_tables
            self.declared_fks = schema.declared_fks
            self.declared_fk_graph = schema.declared_fk_graph
            self.has_declared_fks = schema.has_declared_fks
            self.implicit_fks = schema.implicit_fks
            self.implicit_fk_graph = schema.implicit_fk_graph
            return

        self.raw_schema: list[dict[str, Any]] = list(schema or [])
        self.tables: dict[str, dict[str, Any]] = {}
        self.col_to_tables: dict[str, list[tuple[str, str]]] = {}
        self.declared_fks: set[tuple[tuple[str, str], tuple[str, str]]] = set()
        self.declared_fk_graph: dict[str, list[tuple[str, str, str]]] = {}
        self.implicit_fks: set[tuple[tuple[str, str], tuple[str, str]]] = set()
        self.implicit_fk_graph: dict[str, list[tuple[str, str, str]]] = {}

        for tbl in self.raw_schema:
            tname = str(tbl.get("name", ""))
            tlow = tname.casefold()
            if not tlow:
                continue
            cols: dict[str, dict[str, Any]] = {}
            col_order: list[str] = []
            pks: list[str] = []
            for col in tbl.get("columns") or []:
                cname = str(col.get("name", ""))
                clow = cname.casefold()
                if not clow:
                    continue
                raw_type = str(col.get("type", "") or "")
                pk_val = col.get("pk", 0)
                is_pk = bool(pk_val)
                info = {
                    "name": cname,
                    "type": raw_type,
                    "type_family": type_family(raw_type),
                    "pk": pk_val,
                    "is_pk": is_pk,
                    "not_null": bool(col.get("not_null", False)),
                }
                cols[clow] = info
                col_order.append(cname)
                if is_pk:
                    pks.append(cname)
                self.col_to_tables.setdefault(clow, []).append((tname, cname))
            self.tables[tlow] = {
                "name": tname,
                "columns": cols,
                "column_order": col_order,
                "primary_keys": pks,
            }
            self.declared_fk_graph.setdefault(tlow, [])
            self.implicit_fk_graph.setdefault(tlow, [])

        # Parse declared foreign keys.
        for tbl in self.raw_schema:
            src_name = str(tbl.get("name", ""))
            src_low = src_name.casefold()
            if src_low not in self.tables:
                continue
            for fk in tbl.get("foreign_keys") or []:
                dst_raw = str(fk.get("table", "") or "")
                dst_low = dst_raw.casefold()
                from_col = str(fk.get("from", "") or "")
                to_col = str(fk.get("to", "") or "")
                if dst_low not in self.tables or not from_col:
                    continue
                dst_entry = self.tables[dst_low]
                if not to_col and len(dst_entry["primary_keys"]) == 1:
                    to_col = dst_entry["primary_keys"][0]
                if not to_col:
                    continue
                src_col_info = self.tables[src_low]["columns"].get(from_col.casefold())
                dst_col_info = dst_entry["columns"].get(to_col.casefold())
                src_col_canon = src_col_info["name"] if src_col_info else from_col
                dst_col_canon = dst_col_info["name"] if dst_col_info else to_col
                dst_name_canon = dst_entry["name"]

                edge_a = ((src_low, from_col.casefold()), (dst_low, to_col.casefold()))
                edge_b = ((dst_low, to_col.casefold()), (src_low, from_col.casefold()))
                self.declared_fks.add(edge_a)
                self.declared_fks.add(edge_b)
                self.declared_fk_graph[src_low].append((dst_name_canon, src_col_canon, dst_col_canon))
                self.declared_fk_graph[dst_low].append((self.tables[src_low]["name"], dst_col_canon, src_col_canon))

        self.has_declared_fks = bool(self.declared_fks)
        self._build_implicit_fks()

    def _add_implicit_fk(self, t1_low: str, c1_name: str, t2_low: str, c2_name: str) -> None:
        c1_low, c2_low = c1_name.casefold(), c2_name.casefold()
        edge = ((t1_low, c1_low), (t2_low, c2_low))
        if edge in self.declared_fks or edge in self.implicit_fks:
            return
        self.implicit_fks.add(edge)
        self.implicit_fks.add(((t2_low, c2_low), (t1_low, c1_low)))
        self.implicit_fk_graph[t1_low].append((self.tables[t2_low]["name"], c1_name, c2_name))
        self.implicit_fk_graph[t2_low].append((self.tables[t1_low]["name"], c2_name, c1_name))

    def _build_implicit_fks(self) -> None:
        table_keys = list(self.tables.keys())
        # 1. Shared same-name key/ID columns (and non-generic shared columns when no FKs are declared).
        for clow, owners in self.col_to_tables.items():
            if len(owners) < 2:
                continue
            for i in range(len(owners)):
                t1_name, c1_name = owners[i]
                t1_low = t1_name.casefold()
                info1 = self.tables[t1_low]["columns"][clow]
                for j in range(i + 1, len(owners)):
                    t2_name, c2_name = owners[j]
                    t2_low = t2_name.casefold()
                    if t1_low == t2_low:
                        continue
                    info2 = self.tables[t2_low]["columns"][clow]
                    if not are_types_compatible(info1["type_family"], info2["type_family"]):
                        continue
                    is_key = (
                        info1["is_pk"]
                        or info2["is_pk"]
                        or _looks_like_key_col(c1_name)
                        or (not self.has_declared_fks and clow not in _GENERIC_NON_KEY_COLS)
                    )
                    if is_key:
                        self._add_implicit_fk(t1_low, c1_name, t2_low, c2_name)

        # 2. PK `id` matched against `{table}_id` / `*_{table}_id` in another table.
        for t1_low in table_keys:
            t1_entry = self.tables[t1_low]
            if len(t1_entry["primary_keys"]) != 1:
                continue
            pk_name = t1_entry["primary_keys"][0]
            pk_low = pk_name.casefold()
            if pk_low != "id":
                continue
            pk_info = t1_entry["columns"][pk_low]
            t1_stem = _singularize(t1_low)
            suffix_candidates = {f"{t1_low}_id", f"{t1_stem}_id"}
            for t2_low in table_keys:
                if t2_low == t1_low:
                    continue
                for c2_low, c2_info in self.tables[t2_low]["columns"].items():
                    if not are_types_compatible(pk_info["type_family"], c2_info["type_family"]):
                        continue
                    if c2_low in suffix_candidates or any(
                        c2_low.endswith("_" + sfx) for sfx in suffix_candidates
                    ):
                        self._add_implicit_fk(t1_low, pk_name, t2_low, c2_info["name"])

    def has_table(self, name: str) -> bool:
        return (name or "").casefold() in self.tables

    def get_table(self, name: str) -> dict[str, Any] | None:
        return self.tables.get((name or "").casefold())

    def has_column(self, table_name: str, col_name: str) -> bool:
        tbl = self.get_table(table_name)
        return bool(tbl is not None and (col_name or "").casefold() in tbl["columns"])

    def get_column(self, table_name: str, col_name: str) -> dict[str, Any] | None:
        tbl = self.get_table(table_name)
        if tbl is None:
            return None
        return tbl["columns"].get((col_name or "").casefold())

    def is_declared_fk(self, t1: str, c1: str, t2: str, c2: str) -> bool:
        return ((t1.casefold(), c1.casefold()), (t2.casefold(), c2.casefold())) in self.declared_fks

    def is_implicit_fk(self, t1: str, c1: str, t2: str, c2: str) -> bool:
        return ((t1.casefold(), c1.casefold()), (t2.casefold(), c2.casefold())) in self.implicit_fks

    def neighbors(self, table_name: str, allow_implicit: bool = True) -> list[tuple[str, str, str, bool]]:
        tlow = (table_name or "").casefold()
        result: list[tuple[str, str, str, bool]] = []
        seen: set[tuple[str, str, str]] = set()
        for dst, fc, tc in self.declared_fk_graph.get(tlow, []):
            key = (dst.casefold(), fc.casefold(), tc.casefold())
            if key not in seen:
                seen.add(key)
                result.append((dst, fc, tc, True))
        if allow_implicit:
            for dst, fc, tc in self.implicit_fk_graph.get(tlow, []):
                key = (dst.casefold(), fc.casefold(), tc.casefold())
                if key not in seen:
                    seen.add(key)
                    result.append((dst, fc, tc, False))
        return result

    def all_fk_paths(
        self,
        src_table: str,
        dst_table: str,
        max_hops: int = 2,
        allow_implicit: bool = True,
        limit: int = 4,
    ) -> list[list[tuple[str, str, str, str]]]:
        """Return up to `limit` shortest FK paths from src_table to dst_table."""
        s_low = (src_table or "").casefold()
        d_low = (dst_table or "").casefold()
        if s_low not in self.tables or d_low not in self.tables or s_low == d_low:
            return []

        def _search(use_implicit: bool) -> list[list[tuple[str, str, str, str]]]:
            paths: list[list[tuple[str, str, str, str]]] = []
            seen_sigs: set[tuple[tuple[str, str, str, str], ...]] = set()
            queue: deque[tuple[str, list[tuple[str, str, str, str]], set[str]]] = deque(
                [(s_low, [], {s_low})]
            )
            best_len: int | None = None
            while queue:
                cur, path, visited = queue.popleft()
                if best_len is not None and len(path) >= best_len:
                    continue
                if len(path) >= max_hops:
                    continue
                cur_name = self.tables[cur]["name"]
                for nxt_name, fc, tc, _is_decl in self.neighbors(cur, allow_implicit=use_implicit):
                    nxt_low = nxt_name.casefold()
                    step = (cur_name, fc, nxt_name, tc)
                    new_path = path + [step]
                    if nxt_low == d_low:
                        sig = tuple((a.casefold(), b.casefold(), c.casefold(), d.casefold()) for a, b, c, d in new_path)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            paths.append(new_path)
                            best_len = len(new_path)
                            if len(paths) >= limit:
                                return paths
                    elif nxt_low not in visited and (best_len is None or len(new_path) < best_len):
                        queue.append((nxt_low, new_path, visited | {nxt_low}))
            return paths

        declared = _search(use_implicit=False)
        if declared or not allow_implicit:
            return declared
        return _search(use_implicit=True)

    def shortest_fk_path(
        self,
        src_table: str,
        dst_table: str,
        max_hops: int = 3,
        allow_implicit: bool = True,
    ) -> list[tuple[str, str, str, str]] | None:
        """Find shortest FK path from src_table to dst_table as [(t_a, col_a, t_b, col_b), ...]."""
        s_low = (src_table or "").casefold()
        d_low = (dst_table or "").casefold()
        if s_low not in self.tables or d_low not in self.tables:
            return None
        if s_low == d_low:
            return []

        def _bfs(use_implicit: bool) -> list[tuple[str, str, str, str]] | None:
            queue: deque[tuple[str, list[tuple[str, str, str, str]]]] = deque([(s_low, [])])
            visited = {s_low}
            while queue:
                cur, path = queue.popleft()
                if len(path) >= max_hops:
                    continue
                cur_name = self.tables[cur]["name"]
                for nxt_name, fc, tc, _is_decl in self.neighbors(cur, allow_implicit=use_implicit):
                    nxt_low = nxt_name.casefold()
                    step = (cur_name, fc, nxt_name, tc)
                    if nxt_low == d_low:
                        return path + [step]
                    if nxt_low not in visited:
                        visited.add(nxt_low)
                        queue.append((nxt_low, path + [step]))
            return None

        # Prefer declared FK paths over implicit ones.
        declared = _bfs(use_implicit=False)
        if declared is not None or not allow_implicit:
            return declared
        return _bfs(use_implicit=True)


def _as_catalog(schema: list[dict[str, Any]] | SchemaCatalog) -> SchemaCatalog:
    return schema if isinstance(schema, SchemaCatalog) else SchemaCatalog(schema)


def _output_cols_for_query(node: exp.Expression) -> set[str] | None:
    """Return output column names of a CTE/derived query, or None if unknown (e.g. SELECT *)."""
    cur = node
    while isinstance(cur, exp.SetOperation):
        cur = cur.this
    if not isinstance(cur, exp.Select):
        return None
    cols: set[str] = set()
    for expr in cur.expressions:
        unaliased = expr.unalias()
        if isinstance(unaliased, exp.Star) or (
            isinstance(unaliased, exp.Column) and isinstance(unaliased.this, exp.Star)
        ):
            return None
        alias = expr.alias if isinstance(expr, exp.Alias) and expr.alias else None
        if alias:
            cols.add(alias.casefold())
        elif isinstance(unaliased, exp.Column) and unaliased.name:
            cols.add(unaliased.name.casefold())
        else:
            cols.add(unaliased.sql(dialect="sqlite").casefold())
    return cols


def validate_sql_against_schema(
    sql: str,
    schema: list[dict[str, Any]] | SchemaCatalog,
) -> dict[str, Any]:
    """Statically validate SQL against a schema payload (pure Python + sqlglot).

    Checks:
      (a) tautology joins (`a.col = a.col`, literal=literal, self-join on sole PK)
      (b) type-incompatible non-FK join predicates (e.g. INT vs TEXT/VARCHAR)
      (c) suspicious non-FK / non-shared-key cross-table joins when a proper FK path exists
      (d) unresolved table or column references
      (e) ambiguous unqualified column references across joined tables
    """
    catalog = _as_catalog(schema)
    issues: list[dict[str, Any]] = []
    counts = {
        "unresolved_table": 0,
        "unresolved_column": 0,
        "ambiguous_column": 0,
        "tautology_join": 0,
        "type_incompatible_join": 0,
        "suspicious_non_fk_join": 0,
    }

    tree = sql_canon.parse_query(sql)
    if tree is None:
        return {
            "valid": False,
            "parse_ok": False,
            "issues": [
                {
                    "kind": "parse_error",
                    "severity": "error",
                    "message": "SQL failed safety/syntax validation",
                    "details": {},
                }
            ],
            "counts": counts,
            "has_hard_error": True,
            "has_join_defect": False,
        }

    def _add_issue(kind: str, severity: str, message: str, details: dict[str, Any]) -> None:
        if kind in counts:
            counts[kind] += 1
        issues.append(
            {
                "kind": kind,
                "severity": severity,
                "message": message,
                "details": details,
            }
        )

    def _resolve_col_table(
        col: exp.Column,
        scope_aliases: dict[str, dict[str, Any]],
        scope_sources: list[dict[str, Any]],
        outer_aliases: dict[str, dict[str, Any]],
        outer_sources: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str]:
        """Resolve a column to its source entry and canonical column name, or (None, col.name)."""
        cname = col.name
        clow = cname.casefold()
        if col.table:
            tkey = col.table.casefold()
            src = scope_aliases.get(tkey) or outer_aliases.get(tkey)
            return src, cname
        matches = [
            s
            for s in scope_sources
            if s["kind"] == "base" and catalog.has_column(s["table"], clow)
            or (s["kind"] == "virtual" and s["columns"] is not None and clow in s["columns"])
        ]
        if len(matches) == 1:
            return matches[0], cname
        if not matches:
            outer_matches = [
                s
                for s in outer_sources
                if s["kind"] == "base" and catalog.has_column(s["table"], clow)
                or (s["kind"] == "virtual" and s["columns"] is not None and clow in s["columns"])
            ]
            if len(outer_matches) == 1:
                return outer_matches[0], cname
        return None, cname

    def _check_join_eq(
        eq: exp.EQ,
        in_join_on: bool,
        scope_aliases: dict[str, dict[str, Any]],
        scope_sources: list[dict[str, Any]],
        outer_aliases: dict[str, dict[str, Any]],
        outer_sources: list[dict[str, Any]],
    ) -> None:
        left, right = eq.this, eq.expression
        if left is None or right is None:
            return

        # Literal = identical literal inside JOIN ON (e.g., ON 1 = 1)
        if in_join_on and isinstance(left, exp.Literal) and isinstance(right, exp.Literal):
            if left.sql(dialect="sqlite") == right.sql(dialect="sqlite"):
                _add_issue(
                    "tautology_join",
                    "error",
                    f"Tautological literal join predicate: {eq.sql(dialect='sqlite')}",
                    {"predicate": eq.sql(dialect="sqlite")},
                )
            return

        if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
            return

        l_alias = (left.table or "").casefold()
        r_alias = (right.table or "").casefold()
        l_col = left.name.casefold()
        r_col = right.name.casefold()

        # (a) Tautology: identical alias+column (`a.x = a.x`) or unqualified `x = x`.
        if (l_alias == r_alias and l_col == r_col) and (in_join_on or l_alias):
            _add_issue(
                "tautology_join",
                "error",
                f"Tautology predicate: {eq.sql(dialect='sqlite')}",
                {"predicate": eq.sql(dialect="sqlite"), "column": left.name},
            )
            return

        l_src, _ = _resolve_col_table(left, scope_aliases, scope_sources, outer_aliases, outer_sources)
        r_src, _ = _resolve_col_table(right, scope_aliases, scope_sources, outer_aliases, outer_sources)
        if not l_src or not r_src or l_src["kind"] != "base" or r_src["kind"] != "base":
            return

        t1, t2 = l_src["table"], r_src["table"]
        t1_low, t2_low = t1.casefold(), t2.casefold()
        c1_info = catalog.get_column(t1, l_col)
        c2_info = catalog.get_column(t2, r_col)
        if c1_info is None or c2_info is None:
            return

        # Same table instance referenced via resolved alias (e.g. one qualified, one unqualified).
        if l_src["alias"].casefold() == r_src["alias"].casefold() and l_col == r_col:
            _add_issue(
                "tautology_join",
                "error",
                f"Tautology predicate on same table instance: {eq.sql(dialect='sqlite')}",
                {"predicate": eq.sql(dialect="sqlite"), "table": t1, "column": c1_info["name"]},
            )
            return

        # Self-join on sole primary key (`e1.id = e2.id` where `id` is the single PK).
        if in_join_on and t1_low == t2_low and l_col == r_col:
            pks = catalog.tables[t1_low]["primary_keys"]
            if len(pks) == 1 and pks[0].casefold() == l_col:
                _add_issue(
                    "tautology_join",
                    "error",
                    f"Redundant self-join on primary key {t1}.{pks[0]}",
                    {"predicate": eq.sql(dialect="sqlite"), "table": t1, "column": pks[0]},
                )
                return

        if t1_low == t2_low:
            return

        # Declared foreign keys are ALWAYS valid (even if Spider declared INT vs TEXT types).
        if catalog.is_declared_fk(t1, l_col, t2, r_col):
            return

        # (b) Type-incompatible non-FK join predicate.
        types_ok = are_types_compatible(c1_info["type_family"], c2_info["type_family"])
        if not types_ok:
            # Guard: in no-FK schemas, identical ID column names may still be an intentional key.
            if not (not catalog.has_declared_fks and l_col == r_col and _looks_like_key_col(l_col)):
                _add_issue(
                    "type_incompatible_join",
                    "error",
                    f"Type-incompatible non-FK join: {t1}.{c1_info['name']} ({c1_info['type']}) = {t2}.{c2_info['name']} ({c2_info['type']})",
                    {
                        "left_table": t1,
                        "left_col": c1_info["name"],
                        "left_type": c1_info["type"],
                        "right_table": t2,
                        "right_col": c2_info["name"],
                        "right_type": c2_info["type"],
                    },
                )

        # (c) Suspicious non-FK / non-shared-key cross-table join.
        if in_join_on and not catalog.is_implicit_fk(t1, l_col, t2, r_col) and l_col != r_col:
            fk_path = catalog.shortest_fk_path(t1, t2, max_hops=3, allow_implicit=not catalog.has_declared_fks)
            if fk_path is not None or _is_distinct_entity_id_pair(c1_info["name"], c2_info["name"]):
                _add_issue(
                    "suspicious_non_fk_join",
                    "warning",
                    f"Suspicious non-FK join {t1}.{c1_info['name']} = {t2}.{c2_info['name']}",
                    {
                        "left_table": t1,
                        "left_col": c1_info["name"],
                        "right_table": t2,
                        "right_col": c2_info["name"],
                        "fk_path": fk_path,
                    },
                )

    def _validate_scope(
        node: exp.Expression,
        outer_aliases: dict[str, dict[str, Any]],
        outer_sources: list[dict[str, Any]],
        cte_cols: dict[str, set[str] | None],
    ) -> None:
        local_ctes = dict(cte_cols)
        with_clause = node.args.get("with_") or node.args.get("with")
        if isinstance(with_clause, exp.With):
            for cte in with_clause.expressions:
                if isinstance(cte, exp.CTE):
                    if cte.this is not None:
                        _validate_scope(cte.this, outer_aliases, outer_sources, local_ctes)
                    cname = (cte.alias_or_name or "").casefold()
                    if cname:
                        local_ctes[cname] = _output_cols_for_query(cte.this) if cte.this is not None else None

        if isinstance(node, exp.SetOperation):
            if node.this is not None:
                _validate_scope(node.this, outer_aliases, outer_sources, local_ctes)
            if node.expression is not None:
                _validate_scope(node.expression, outer_aliases, outer_sources, local_ctes)
            return

        if not isinstance(node, exp.Select):
            return

        scope_aliases: dict[str, dict[str, Any]] = {}
        scope_sources: list[dict[str, Any]] = []
        handled_subqueries: set[int] = set()

        from_clause = node.args.get("from") or node.args.get("from_")
        joins = node.args.get("joins") or []
        raw_sources: list[exp.Expression] = []
        if isinstance(from_clause, exp.From) and from_clause.this is not None:
            raw_sources.append(from_clause.this)
        for join in joins:
            if join.this is not None:
                raw_sources.append(join.this)

        for src in raw_sources:
            if isinstance(src, exp.Table):
                tname = src.name or ""
                tlow = tname.casefold()
                alias = src.alias_or_name or tname
                if tlow in local_ctes:
                    entry = {
                        "kind": "virtual",
                        "table": tname,
                        "alias": alias,
                        "columns": local_ctes[tlow],
                    }
                    scope_aliases[alias.casefold()] = entry
                    scope_sources.append(entry)
                elif catalog.has_table(tlow):
                    entry = {
                        "kind": "base",
                        "table": catalog.tables[tlow]["name"],
                        "alias": alias,
                        "columns": set(catalog.tables[tlow]["columns"].keys()),
                    }
                    scope_aliases[alias.casefold()] = entry
                    scope_sources.append(entry)
                else:
                    _add_issue(
                        "unresolved_table",
                        "error",
                        f"Unknown table: {tname}",
                        {"table": tname},
                    )
                    entry = {
                        "kind": "unknown",
                        "table": tname,
                        "alias": alias,
                        "columns": None,
                    }
                    scope_aliases[alias.casefold()] = entry
                    scope_sources.append(entry)
            elif isinstance(src, exp.Subquery):
                handled_subqueries.add(id(src))
                if src.this is not None:
                    _validate_scope(src.this, outer_aliases, outer_sources, local_ctes)
                alias = src.alias or ""
                entry = {
                    "kind": "virtual",
                    "table": alias,
                    "alias": alias,
                    "columns": _output_cols_for_query(src.this) if src.this is not None else None,
                }
                if alias:
                    scope_aliases[alias.casefold()] = entry
                scope_sources.append(entry)

        # Explicit SELECT-list aliases (SQLite resolves these in GROUP BY / HAVING / ORDER BY).
        select_aliases: set[str] = set()
        for expr in node.expressions:
            if isinstance(expr, exp.Alias) and expr.alias:
                select_aliases.add(expr.alias.casefold())

        has_unknown_source = any(
            s["kind"] == "unknown" or (s["kind"] == "virtual" and s["columns"] is None)
            for s in scope_sources
        )
        has_outer_unknown = any(
            s["kind"] == "unknown" or (s["kind"] == "virtual" and s["columns"] is None)
            for s in outer_sources
        )

        def _in_nested_query(expr_node: exp.Expression, root_clause: exp.Expression) -> bool:
            cur_p = expr_node
            while cur_p is not None and cur_p is not root_clause:
                if cur_p is not expr_node and isinstance(cur_p, (exp.Select, exp.SetOperation)):
                    return True
                cur_p = cur_p.parent
            return False

        # Check JOIN ON & USING clauses.
        has_cross_join = False
        for join in joins:
            if (join.kind or "").upper() == "CROSS":
                has_cross_join = True
            on_clause = join.args.get("on")
            if on_clause is not None:
                for eq in on_clause.find_all(exp.EQ):
                    if not _in_nested_query(eq, on_clause):
                        _check_join_eq(eq, True, scope_aliases, scope_sources, outer_aliases, outer_sources)

        where_clause = node.args.get("where")
        if where_clause is not None:
            for eq in where_clause.find_all(exp.EQ):
                if not _in_nested_query(eq, where_clause):
                    _check_join_eq(
                        eq,
                        in_join_on=has_cross_join,
                        scope_aliases=scope_aliases,
                        scope_sources=scope_sources,
                        outer_aliases=outer_aliases,
                        outer_sources=outer_sources,
                    )

        def _in_post_select_clause(col: exp.Column) -> bool:
            cur = col.parent
            while cur is not None and cur is not node:
                if isinstance(cur, (exp.Order, exp.Group, exp.Having)):
                    return True
                cur = cur.parent
            return False

        merged_aliases = {**outer_aliases, **scope_aliases}
        merged_sources = scope_sources + outer_sources

        def _visit(cur: exp.Expression) -> None:
            for arg_key, val in cur.args.items():
                if cur is node and arg_key in ("with_", "with"):
                    continue
                items = val if isinstance(val, list) else [val]
                for item in items:
                    if not isinstance(item, exp.Expression):
                        continue
                    if isinstance(item, exp.Subquery) and id(item) in handled_subqueries:
                        continue
                    if isinstance(item, (exp.Select, exp.SetOperation)):
                        _validate_scope(item, merged_aliases, merged_sources, local_ctes)
                        continue
                    if isinstance(item, exp.Column):
                        if isinstance(item.this, exp.Star):
                            if item.table and item.table.casefold() not in merged_aliases:
                                _add_issue(
                                    "unresolved_table",
                                    "error",
                                    f"Unknown table/alias qualifier: {item.table}",
                                    {"table": item.table},
                                )
                            continue
                        cname = item.name
                        clow = cname.casefold()
                        if item.table:
                            tkey = item.table.casefold()
                            src = scope_aliases.get(tkey) or outer_aliases.get(tkey)
                            if src is None:
                                _add_issue(
                                    "unresolved_table",
                                    "error",
                                    f"Unknown table/alias qualifier: {item.table}",
                                    {"table": item.table, "column": cname},
                                )
                            elif src["kind"] == "base":
                                if not catalog.has_column(src["table"], clow):
                                    _add_issue(
                                        "unresolved_column",
                                        "error",
                                        f"Column {cname!r} does not exist in table {src['table']!r}",
                                        {"table": src["table"], "alias": item.table, "column": cname},
                                    )
                            elif src["kind"] == "virtual" and src["columns"] is not None:
                                if clow not in src["columns"]:
                                    _add_issue(
                                        "unresolved_column",
                                        "error",
                                        f"Column {cname!r} not in derived table {src['alias']!r}",
                                        {"table": src["alias"], "alias": item.table, "column": cname},
                                    )
                        else:
                            # Unqualified column reference.
                            if _in_post_select_clause(item) and clow in select_aliases:
                                continue
                            local_owners = [
                                s
                                for s in scope_sources
                                if (s["kind"] == "base" and catalog.has_column(s["table"], clow))
                                or (s["kind"] == "virtual" and s["columns"] is not None and clow in s["columns"])
                            ]
                            if len(local_owners) >= 2:
                                _add_issue(
                                    "ambiguous_column",
                                    "error",
                                    f"Ambiguous column name: {cname}",
                                    {
                                        "column": cname,
                                        "candidate_tables": [s["table"] for s in local_owners],
                                        "candidate_aliases": [s["alias"] for s in local_owners],
                                    },
                                )
                            elif len(local_owners) == 0 and not has_unknown_source:
                                outer_owners = [
                                    s
                                    for s in outer_sources
                                    if (s["kind"] == "base" and catalog.has_column(s["table"], clow))
                                    or (s["kind"] == "virtual" and s["columns"] is not None and clow in s["columns"])
                                ]
                                if len(outer_owners) == 0 and not has_outer_unknown:
                                    # SQLite DQS_DML: unresolved double-quoted identifier in value
                                    # position (e.g. WHERE city = "San Francisco") is a string literal.
                                    is_dqs = (
                                        isinstance(item.this, exp.Identifier)
                                        and bool(item.this.quoted)
                                        and (
                                            (
                                                isinstance(
                                                    item.parent,
                                                    (exp.EQ, exp.NEQ, exp.Like, exp.ILike, exp.GT, exp.GTE, exp.LT, exp.LTE),
                                                )
                                                and item.parent.expression is item
                                            )
                                            or (
                                                isinstance(item.parent, exp.In)
                                                and item in (item.parent.expressions or [])
                                            )
                                        )
                                    )
                                    if not is_dqs:
                                        _add_issue(
                                            "unresolved_column",
                                            "error",
                                            f"Unresolved column: {cname}",
                                            {"column": cname},
                                        )
                        continue
                    _visit(item)

        _visit(node)

    _validate_scope(tree, {}, [], {})

    has_hard_error = (
        counts["unresolved_table"] > 0
        or counts["unresolved_column"] > 0
        or counts["ambiguous_column"] > 0
    )
    has_join_defect = (
        counts["tautology_join"] > 0
        or counts["type_incompatible_join"] > 0
        or counts["suspicious_non_fk_join"] > 0
    )
    valid = not has_hard_error and counts["tautology_join"] == 0 and counts["type_incompatible_join"] == 0
    return {
        "valid": valid,
        "parse_ok": True,
        "issues": issues,
        "counts": counts,
        "has_hard_error": has_hard_error,
        "has_join_defect": has_join_defect,
    }


def _scope_tables(select: exp.Select) -> list[tuple[str, str, bool]]:
    """Return [(table_name, alias_or_name, is_from), ...] for base tables directly in `select`."""
    result: list[tuple[str, str, bool]] = []
    from_clause = select.args.get("from") or select.args.get("from_")
    if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table):
        result.append((from_clause.this.name, from_clause.this.alias_or_name, True))
    for join in select.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            result.append((join.this.name, join.this.alias_or_name, False))
    return result


def _direct_columns_in_select(select: exp.Select) -> list[exp.Column]:
    """Return all exp.Column nodes belonging directly to `select` (excluding nested subqueries)."""
    cols: list[exp.Column] = []

    def _walk(cur: exp.Expression) -> None:
        for arg_key, val in cur.args.items():
            if cur is select and arg_key in ("with_", "with"):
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


def _other_side_alias_in_eq(col: exp.Column) -> str | None:
    """If `col` is one side of an `exp.EQ` against a qualified column, return the other side's alias."""
    parent = col.parent
    if not isinstance(parent, exp.EQ):
        return None
    other = parent.expression if parent.this is col else parent.this
    if isinstance(other, exp.Column) and other.table:
        return other.table.casefold()
    return None


def disambiguate_ambiguous_column(
    sql: str,
    column_name: str,
    schema: list[dict[str, Any]] | SchemaCatalog,
    question: str = "",
    example: dict[str, Any] | None = None,
) -> list[str]:
    """Generate safe, ranked disambiguations for an ambiguous unqualified column.

    Uses table ownership (column-name prefix, PK ownership, FROM precedence,
    question token overlap) and strictly forbids creating tautology joins.
    """
    catalog = _as_catalog(schema)
    tree = sql_canon.parse_query(sql)
    if tree is None or not column_name:
        return []

    target_low = column_name.strip().casefold()
    q_tokens = set(_ident_tokens(question))
    col_tokens = set(_ident_tokens(column_name))
    ex_cols = {c.casefold() for c in (example or {}).get("columns", [])}

    # Find Select scopes where `target_low` is unqualified and owned by >= 2 tables.
    target_scopes: list[tuple[int, list[tuple[str, str, bool]]]] = []
    selects = list(tree.find_all(exp.Select))
    for idx, sel in enumerate(selects):
        tables = _scope_tables(sel)
        owners = [t for t in tables if catalog.has_column(t[0], target_low)]
        if len(owners) < 2:
            continue
        direct_cols = _direct_columns_in_select(sel)
        has_unqual = any(
            not c.table and not isinstance(c.this, exp.Star) and c.name.casefold() == target_low
            for c in direct_cols
        )
        if has_unqual:
            target_scopes.append((idx, owners))

    if not target_scopes:
        return []

    # Score candidate owners for the primary target scope.
    scope_idx, owners = target_scopes[0]

    def _owner_score(owner: tuple[str, str, bool], rank_idx: int) -> tuple[float, int]:
        tname, _alias, is_from = owner
        t_tokens = {_singularize(t) for t in _ident_tokens(tname)}
        col_stems = {_singularize(t) for t in col_tokens if t not in {"id", "name", "code", "date"}}
        score = 0.0
        # Strongest signal: column name explicitly embeds the table stem (e.g. artist_name -> artist).
        if t_tokens & col_stems:
            score += 4.0
        # Primary key owner (entity table).
        cinfo = catalog.get_column(tname, target_low)
        if cinfo and cinfo["is_pk"]:
            score += 2.0
        # Question mentions table tokens near the start (entity being asked about).
        if t_tokens & q_tokens:
            score += 1.5
        # Column appears in example['columns'] and this table is the FROM table.
        if is_from:
            score += 1.0 + (0.5 if target_low in ex_cols else 0.0)
        return (score, -rank_idx)

    ranked_owners = sorted(
        enumerate(owners),
        key=lambda pair: _owner_score(pair[1], pair[0]),
        reverse=True,
    )

    results: list[str] = []
    seen_ids: set[str] = {sql_canon.canonical_identity(sql)}
    base_check = validate_sql_against_schema(sql, catalog)
    base_errors = (
        base_check["counts"]["unresolved_table"]
        + base_check["counts"]["unresolved_column"]
        + base_check["counts"]["ambiguous_column"]
    )

    for _orig_idx, (tname, alias, _is_from) in ranked_owners:
        changed = tree.copy()
        sel = list(changed.find_all(exp.Select))[scope_idx]
        direct_cols = _direct_columns_in_select(sel)
        modified = False
        for col in direct_cols:
            if col.table or isinstance(col.this, exp.Star) or col.name.casefold() != target_low:
                continue
            other_alias = _other_side_alias_in_eq(col)
            chosen_alias = alias
            # Never create a tautology `a.col = a.col` inside an equality predicate!
            if other_alias and other_alias == alias.casefold():
                alt = next((o[1] for o in owners if o[1].casefold() != other_alias), None)
                if alt is None:
                    continue
                chosen_alias = alt
            col.set("table", sql_canon.make_identifier(chosen_alias))
            modified = True
        if not modified:
            continue
        candidate_sql = changed.sql(dialect="sqlite")
        cand_id = sql_canon.canonical_identity(candidate_sql)
        if cand_id in seen_ids:
            continue
        cand_check = validate_sql_against_schema(candidate_sql, catalog)
        if not cand_check["parse_ok"]:
            continue
        c = cand_check["counts"]
        if c["tautology_join"] > 0 or c["type_incompatible_join"] > 0:
            continue
        cand_errors = c["unresolved_table"] + c["unresolved_column"] + c["ambiguous_column"]
        if cand_errors < base_errors or (base_errors == 0 and cand_errors == 0):
            seen_ids.add(cand_id)
            results.append(candidate_sql)

    return results


def _auto_qualify_existing_unqualified(
    select: exp.Select,
    new_table_name: str,
    catalog: SchemaCatalog,
) -> None:
    """Qualify existing unqualified columns in `select` if `new_table_name` also defines them."""
    existing_tables = _scope_tables(select)
    if not existing_tables:
        return
    new_tbl = catalog.get_table(new_table_name)
    if new_tbl is None:
        return
    new_cols = set(new_tbl["columns"].keys())
    select_aliases = {
        e.alias.casefold() for e in select.expressions if isinstance(e, exp.Alias) and e.alias
    }
    for col in _direct_columns_in_select(select):
        if col.table or isinstance(col.this, exp.Star):
            continue
        clow = col.name.casefold()
        if clow not in new_cols:
            continue
        # Don't qualify explicit SELECT-list aliases in GROUP/HAVING/ORDER.
        cur = col.parent
        in_post = False
        while cur is not None and cur is not select:
            if isinstance(cur, (exp.Order, exp.Group, exp.Having)):
                in_post = True
                break
            cur = cur.parent
        if in_post and clow in select_aliases:
            continue
        owners = [alias for tname, alias, _ in existing_tables if catalog.has_column(tname, clow)]
        if len(owners) == 1:
            col.set("table", sql_canon.make_identifier(owners[0]))


def repair_single_table_from_swap(
    sql: str,
    missing_col: str,
    schema: list[dict[str, Any]] | SchemaCatalog,
    question: str = "",
    require_higher_q_overlap: bool = False,
) -> list[str]:
    """Swap `FROM T1` -> `FROM T2` on single-table queries failing with `no such column`
    when every direct column in the query resolves cleanly against `T2`.
    """
    catalog = _as_catalog(schema)
    tree = sql_canon.parse_query(sql)
    if tree is None or not missing_col:
        return []
    raw_missing = missing_col.strip().strip('"`[]')
    if "." in raw_missing:
        missing_alias, missing_field = raw_missing.rsplit(".", 1)
    else:
        missing_alias, missing_field = "", raw_missing
    missing_full_low = raw_missing.casefold()
    missing_field_low = missing_field.casefold()
    q_tokens = set(_ident_tokens(question))

    selects = list(tree.find_all(exp.Select))
    target_scope_idx: int | None = None
    for idx, sel in enumerate(selects):
        for col in _direct_columns_in_select(sel):
            if isinstance(col.this, exp.Star):
                continue
            full = ".".join(p.name for p in col.parts).casefold()
            if full == missing_full_low or (
                not missing_alias and not col.table and col.name.casefold() == missing_field_low
            ):
                target_scope_idx = idx
                break
        if target_scope_idx is not None:
            break
    if target_scope_idx is None:
        return []

    scope_sel = selects[target_scope_idx]
    tables_in_scope = _scope_tables(scope_sel)
    if len(tables_in_scope) != 1 or scope_sel.args.get("joins"):
        return []
    t1_name, t1_alias, is_frm = tables_in_scope[0]
    if not is_frm:
        return []
    t1_q_ov = len(set(_ident_tokens(t1_name)) & q_tokens)
    direct_cols = [c for c in _direct_columns_in_select(scope_sel) if not isinstance(c.this, exp.Star)]
    t2_cands: list[tuple[int, str]] = []
    for t_low, t_entry in catalog.tables.items():
        if t_low == t1_name.casefold():
            continue
        if not catalog.has_column(t_entry["name"], missing_field_low):
            continue
        if not all(catalog.has_column(t_entry["name"], c.name) for c in direct_cols):
            continue
        t2_q_ov = len(set(_ident_tokens(t_entry["name"])) & q_tokens)
        if require_higher_q_overlap and t2_q_ov <= t1_q_ov:
            continue
        t2_cands.append((t2_q_ov, t_entry["name"]))
    t2_cands.sort(key=lambda x: (-x[0], x[1]))

    results: list[str] = []
    seen_ids: set[str] = {sql_canon.canonical_identity(sql)}
    for _ov, t2_name in t2_cands[:3]:
        changed = tree.copy()
        sel_c = list(changed.find_all(exp.Select))[target_scope_idx]
        sel_c.set("from", exp.From(this=exp.Table(this=sql_canon.make_identifier(t2_name))))
        for col in _direct_columns_in_select(sel_c):
            if isinstance(col.this, exp.Star):
                continue
            if col.table and col.table.casefold() in (t1_alias.casefold(), t1_name.casefold()):
                col.set("table", sql_canon.make_identifier(t2_name))
        cand = changed.sql(dialect="sqlite")
        cid = sql_canon.canonical_identity(cand)
        if cid in seen_ids:
            continue
        chk = validate_sql_against_schema(cand, catalog)
        if chk["parse_ok"] and not chk["has_hard_error"]:
            seen_ids.add(cid)
            results.append(cand)
    return results


def _has_self_table_join_on(sql: str) -> bool:
    """Return True if any JOIN ... ON compares two columns from the same table alias without any cross-alias EQ."""
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return False
    for sel in tree.find_all(exp.Select):
        for j in sel.args.get("joins") or []:
            on_expr = j.args.get("on")
            if on_expr is None:
                continue
            eqs = [
                n
                for n in on_expr.find_all(exp.EQ)
                if isinstance(n.this, exp.Column) and isinstance(n.expression, exp.Column)
            ]
            if not eqs:
                continue
            has_cross = False
            has_self = False
            for eq_n in eqs:
                t1 = (eq_n.this.table or "").casefold()
                t2 = (eq_n.expression.table or "").casefold()
                if t1 and t2:
                    if t1 == t2:
                        has_self = True
                    else:
                        has_cross = True
            if has_self and not has_cross:
                return True
    return False


def repair_missing_column(
    sql: str,
    missing_col: str,
    schema: list[dict[str, Any]] | SchemaCatalog,
    question: str = "",
    allow_fk: bool = True,
    min_similarity: float = 0.72,
    allow_single_table_swap: bool = False,
    forbid_self_join_on: bool = False,
) -> list[str]:
    """High-precision `no such column` repair: wrong-alias fix, FK-guided table join, and safe fuzzy match.

    Strictly forbids generating self-tautology joins (`x.col = x.col`) or type-incompatible joins.
    """
    catalog = _as_catalog(schema)
    tree = sql_canon.parse_query(sql)
    if tree is None or not missing_col:
        return []

    raw_missing = missing_col.strip().strip('"`[]')
    if "." in raw_missing:
        missing_alias, missing_field = raw_missing.rsplit(".", 1)
    else:
        missing_alias, missing_field = "", raw_missing
    missing_full_low = raw_missing.casefold()
    missing_alias_low = missing_alias.casefold()
    missing_field_low = missing_field.casefold()
    missing_field_norm = _norm_ident(missing_field)
    q_tokens = set(_ident_tokens(question))

    selects = list(tree.find_all(exp.Select))
    target_scope_idx: int | None = None
    for idx, sel in enumerate(selects):
        for col in _direct_columns_in_select(sel):
            if isinstance(col.this, exp.Star):
                continue
            full = ".".join(p.name for p in col.parts).casefold()
            if full == missing_full_low or (not missing_alias and not col.table and col.name.casefold() == missing_field_low):
                target_scope_idx = idx
                break
        if target_scope_idx is not None:
            break
    if target_scope_idx is None:
        return []

    base_check = validate_sql_against_schema(sql, catalog)
    base_errors = (
        base_check["counts"]["unresolved_table"]
        + base_check["counts"]["unresolved_column"]
        + base_check["counts"]["ambiguous_column"]
    )
    results: list[str] = []
    seen_ids: set[str] = {sql_canon.canonical_identity(sql)}

    def _accept(candidate_sql: str) -> None:
        cid = sql_canon.canonical_identity(candidate_sql)
        if cid in seen_ids:
            return
        chk = validate_sql_against_schema(candidate_sql, catalog)
        if not chk["parse_ok"]:
            return
        c = chk["counts"]
        if c["tautology_join"] > 0 or c["type_incompatible_join"] > 0:
            return
        if forbid_self_join_on and _has_self_table_join_on(candidate_sql):
            return
        cand_errors = c["unresolved_table"] + c["unresolved_column"] + c["ambiguous_column"]
        if cand_errors < base_errors:
            seen_ids.add(cid)
            results.append(candidate_sql)

    def _matches_target(col: exp.Column) -> bool:
        if isinstance(col.this, exp.Star):
            return False
        full = ".".join(p.name for p in col.parts).casefold()
        if full == missing_full_low:
            return True
        if not missing_alias and not col.table and col.name.casefold() == missing_field_low:
            return True
        return False

    scope_sel = selects[target_scope_idx]
    tables_in_scope = _scope_tables(scope_sel)
    alias_to_table = {alias.casefold(): tname for tname, alias, _ in tables_in_scope}
    present_table_lows = {tname.casefold() for tname, _, _ in tables_in_scope}

    # Check if missing column appears inside a JOIN ON predicate; if so, prefer the FK column!
    target_cols = [c for c in _direct_columns_in_select(scope_sel) if _matches_target(c)]
    for col in target_cols:
        other_alias = _other_side_alias_in_eq(col)
        if other_alias and isinstance(col.parent, exp.EQ) and col.table:
            other_expr = col.parent.expression if col.parent.this is col else col.parent.this
            if isinstance(other_expr, exp.Column) and other_alias in alias_to_table:
                my_tbl = alias_to_table.get(col.table.casefold())
                other_tbl = alias_to_table[other_alias]
                if my_tbl and other_tbl and my_tbl.casefold() != other_tbl.casefold():
                    for dst_name, fc, tc, _is_decl in catalog.neighbors(my_tbl, allow_implicit=True):
                        if dst_name.casefold() == other_tbl.casefold() and tc.casefold() == other_expr.name.casefold():
                            changed = tree.copy()
                            sel_c = list(changed.find_all(exp.Select))[target_scope_idx]
                            for c2 in _direct_columns_in_select(sel_c):
                                if _matches_target(c2):
                                    c2.replace(sql_canon.make_column(fc, table=col.table))
                            _accept(changed.sql(dialect="sqlite"))

    # Strategy A: Exact column name exists in another already-present table (wrong alias prefix).
    if missing_alias:
        for tname, alias, _ in tables_in_scope:
            if alias.casefold() == missing_alias_low:
                continue
            cinfo = catalog.get_column(tname, missing_field_low)
            if cinfo is not None:
                changed = tree.copy()
                sel_c = list(changed.find_all(exp.Select))[target_scope_idx]
                for col in _direct_columns_in_select(sel_c):
                    if _matches_target(col):
                        col.replace(sql_canon.make_column(cinfo["name"], table=alias))
                _accept(changed.sql(dialect="sqlite"))

    # Optional v6 Strategy D helper: when single-table FROM T1 fails on `no such column`,
    # swap FROM T1 -> FROM T2 if every column in the query exists on T2.
    def _emit_single_table_swaps(require_higher_q_overlap: bool) -> None:
        if not allow_single_table_swap:
            return
        for cand in repair_single_table_from_swap(
            sql,
            missing_col,
            catalog,
            question=question,
            require_higher_q_overlap=require_higher_q_overlap,
        ):
            _accept(cand)

    _emit_single_table_swaps(require_higher_q_overlap=True)

    # Strategy B: FK-guided missing table join (1-hop from any table already in scope).
    if allow_fk:
        fk_candidates: list[tuple[float, str, str, str, str, str]] = []
        for tname, alias, _ in tables_in_scope:
            for dst_name, from_col, to_col, is_declared in catalog.neighbors(
                tname, allow_implicit=not catalog.has_declared_fks
            ):
                dst_low = dst_name.casefold()
                if dst_low in present_table_lows:
                    continue
                dst_tbl = catalog.get_table(dst_low)
                if dst_tbl is None:
                    continue
                best_col: tuple[float, str] | None = None
                for clow, cinfo in dst_tbl["columns"].items():
                    if clow == missing_field_low:
                        best_col = (2.0, cinfo["name"])
                        break
                    if _norm_ident(clow) == missing_field_norm and missing_field_norm:
                        best_col = (1.8, cinfo["name"])
                    else:
                        sim = SequenceMatcher(None, missing_field_low, clow).ratio()
                        if sim >= 0.82 and (best_col is None or sim > best_col[0]):
                            best_col = (sim, cinfo["name"])
                if best_col is not None:
                    score = best_col[0] + (0.5 if is_declared else 0.0)
                    fk_candidates.append((score, alias, from_col, dst_name, to_col, best_col[1]))

        fk_candidates.sort(key=lambda x: -x[0])
        for _score, src_alias, from_col, dst_name, to_col, matched_col in fk_candidates[:4]:
            changed = tree.copy()
            sel_c = list(changed.find_all(exp.Select))[target_scope_idx]
            _auto_qualify_existing_unqualified(sel_c, dst_name, catalog)
            on_expr = sql_canon.make_column(from_col, table=src_alias).eq(
                sql_canon.make_column(to_col, table=dst_name)
            )
            join_node = exp.Join(this=exp.Table(this=sql_canon.make_identifier(dst_name)), on=on_expr)
            existing_joins = list(sel_c.args.get("joins") or [])
            existing_joins.append(join_node)
            sel_c.set("joins", existing_joins)
            for col in _direct_columns_in_select(sel_c):
                if _matches_target(col):
                    col.replace(sql_canon.make_column(matched_col, table=dst_name))
            _accept(changed.sql(dialect="sqlite"))

    # Strategy C: High-precision column match in referenced tables.
    fuzzy_choices: list[tuple[float, str, str]] = []
    preferred_tables = (
        [(alias_to_table[missing_alias_low], missing_alias)]
        if missing_alias_low in alias_to_table
        else [(tname, alias) for tname, alias, _ in tables_in_scope]
    )
    # Also consider other tables in scope with a slight penalty if alias wasn't strictly valid.
    search_tables = list(preferred_tables)
    if missing_alias_low in alias_to_table:
        for tname, alias, _ in tables_in_scope:
            if alias.casefold() != missing_alias_low:
                search_tables.append((tname, alias))

    for idx_t, (tname, alias) in enumerate(search_tables):
        tbl = catalog.get_table(tname)
        if tbl is None:
            continue
        is_target_alias = idx_t < len(preferred_tables)
        for clow, cinfo in tbl["columns"].items():
            cname = cinfo["name"]
            if _norm_ident(cname) == missing_field_norm and missing_field_norm:
                sim = 1.0
            else:
                sim = SequenceMatcher(None, missing_field_low, clow).ratio()
                if sim < min_similarity:
                    continue
            bonus = 0.25 if is_target_alias else 0.0
            if set(_ident_tokens(cname)) & q_tokens:
                bonus += 0.1
            fuzzy_choices.append((sim + bonus, alias, cname))

    fuzzy_choices.sort(key=lambda x: -x[0])
    for _score, alias, cname in fuzzy_choices[:5]:
        changed = tree.copy()
        sel_c = list(changed.find_all(exp.Select))[target_scope_idx]
        use_qualifier = len(tables_in_scope) > 1 or bool(missing_alias)
        for col in _direct_columns_in_select(sel_c):
            if _matches_target(col):
                replacement = (
                    sql_canon.make_column(cname, table=alias)
                    if use_qualifier
                    else sql_canon.make_column(cname)
                )
                col.replace(replacement)
        _accept(changed.sql(dialect="sqlite"))

    _emit_single_table_swaps(require_higher_q_overlap=False)
    return results


def repair_missing_table(
    sql: str,
    missing_table: str,
    schema: list[dict[str, Any]] | SchemaCatalog,
    question: str = "",
) -> list[str]:
    """Repair `no such table: X` using schema table-name similarity, column coverage, and FK connectivity."""
    catalog = _as_catalog(schema)
    tree = sql_canon.parse_query(sql)
    if tree is None or not missing_table:
        return []

    target_low = missing_table.strip().strip('"`[]').casefold()
    target_norm = _norm_ident(target_low)
    target_sing = _singularize(target_low)
    q_tokens = set(_ident_tokens(question))

    # Collect columns referenced via `missing_table` (or unqualified in its scope) and co-occurring valid tables.
    referenced_cols: set[str] = set()
    co_tables: set[str] = set()
    has_target_table = False
    for sel in tree.find_all(exp.Select):
        tables = _scope_tables(sel)
        matching_aliases = {alias.casefold() for tname, alias, _ in tables if tname.casefold() == target_low}
        if not matching_aliases:
            continue
        has_target_table = True
        for tname, _, _ in tables:
            if tname.casefold() != target_low and catalog.has_table(tname):
                co_tables.add(tname.casefold())
        for col in _direct_columns_in_select(sel):
            if isinstance(col.this, exp.Star):
                continue
            if col.table and col.table.casefold() in matching_aliases:
                referenced_cols.add(col.name.casefold())
            elif not col.table:
                # Only count unqualified columns not owned by another known table in scope.
                if not any(catalog.has_column(ct, col.name) for ct in co_tables):
                    referenced_cols.add(col.name.casefold())

    if not has_target_table:
        # Fallback: repair dangling unknown table/alias column qualifiers (e.g. `T3.col`
        # when only `T1`, `T2` exist in scope and one present table uniquely owns `col`).
        base_chk_dq = validate_sql_against_schema(sql, catalog)
        bc_dq = base_chk_dq["counts"]
        base_err_dq = bc_dq["unresolved_table"] + bc_dq["unresolved_column"] + bc_dq["ambiguous_column"]
        changed = tree.copy()
        modified_dq = False
        for sel in changed.find_all(exp.Select):
            scope_tbls = _scope_tables(sel)
            if not scope_tbls:
                continue
            for col in _direct_columns_in_select(sel):
                if isinstance(col.this, exp.Star) or not col.table:
                    continue
                if col.table.casefold() != target_low:
                    continue
                owners = [
                    (tname, alias, catalog.get_column(tname, col.name))
                    for tname, alias, _ in scope_tbls
                    if catalog.has_column(tname, col.name)
                ]
                if len(owners) == 1 and owners[0][2] is not None:
                    _tname, own_alias, cinfo = owners[0]
                    col.replace(sql_canon.make_column(cinfo["name"], table=own_alias))
                    modified_dq = True
        if not modified_dq:
            return []
        cand_sql_dq = changed.sql(dialect="sqlite")
        cand_chk_dq = validate_sql_against_schema(cand_sql_dq, catalog)
        cc_dq = cand_chk_dq["counts"]
        cand_err_dq = cc_dq["unresolved_table"] + cc_dq["unresolved_column"] + cc_dq["ambiguous_column"]
        if (
            cand_chk_dq["parse_ok"]
            and cc_dq["tautology_join"] == 0
            and cc_dq["type_incompatible_join"] == 0
            and cand_err_dq < base_err_dq
        ):
            return [cand_sql_dq]
        return []

    scored_tables: list[tuple[float, str]] = []
    for tlow, entry in catalog.tables.items():
        tname = entry["name"]
        # Name similarity (including singular/plural and underscore normalization).
        if _norm_ident(tlow) == target_norm or _singularize(tlow) == target_sing:
            name_sim = 1.0
        else:
            name_sim = max(
                SequenceMatcher(None, target_low, tlow).ratio(),
                SequenceMatcher(None, target_sing, _singularize(tlow)).ratio(),
            )
        # Column coverage: how many referenced columns actually exist in this candidate table?
        if referenced_cols:
            hits = sum(1 for c in referenced_cols if c in entry["columns"])
            col_cov = hits / len(referenced_cols)
        else:
            col_cov = 0.0
        # FK connectivity to co-occurring tables in the query.
        fk_bonus = 0.0
        if co_tables:
            for ct in co_tables:
                path = catalog.shortest_fk_path(tname, ct, max_hops=1, allow_implicit=True)
                if path is not None:
                    fk_bonus += 0.5
        q_bonus = 0.15 if (set(_ident_tokens(tname)) & q_tokens) else 0.0
        total_score = 2.0 * col_cov + 1.5 * name_sim + fk_bonus + q_bonus
        if name_sim >= 0.45 or col_cov >= 0.5 or (fk_bonus > 0 and col_cov > 0):
            scored_tables.append((total_score, tname))

    scored_tables.sort(key=lambda x: -x[0])

    base_check = validate_sql_against_schema(sql, catalog)
    base_unresolved_tbl = base_check["counts"]["unresolved_table"]
    results: list[str] = []
    seen_ids: set[str] = {sql_canon.canonical_identity(sql)}

    for _score, cand_table in scored_tables[:5]:
        changed = tree.copy()
        for sel in changed.find_all(exp.Select):
            unaliased_replaced = False
            from_clause = sel.args.get("from") or sel.args.get("from_")
            tbl_nodes: list[exp.Table] = []
            if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table):
                tbl_nodes.append(from_clause.this)
            for join in sel.args.get("joins") or []:
                if isinstance(join.this, exp.Table):
                    tbl_nodes.append(join.this)
            for tbl_node in tbl_nodes:
                if tbl_node.name.casefold() == target_low:
                    had_alias = bool(tbl_node.alias)
                    tbl_node.set("this", sql_canon.make_identifier(cand_table))
                    if not had_alias:
                        unaliased_replaced = True
            if unaliased_replaced:
                for col in _direct_columns_in_select(sel):
                    if col.table and col.table.casefold() == target_low:
                        col.set("table", sql_canon.make_identifier(cand_table))

        cand_sql = changed.sql(dialect="sqlite")
        cid = sql_canon.canonical_identity(cand_sql)
        if cid in seen_ids:
            continue
        chk = validate_sql_against_schema(cand_sql, catalog)
        if not chk["parse_ok"]:
            continue
        c = chk["counts"]
        if c["tautology_join"] > 0 or c["type_incompatible_join"] > 0:
            continue
        if c["unresolved_table"] < base_unresolved_tbl:
            seen_ids.add(cid)
            results.append(cand_sql)

    return results


def repair_suspicious_join(
    sql: str,
    schema: list[dict[str, Any]] | SchemaCatalog,
    question: str = "",
    max_hops: int = 2,
) -> list[str]:
    """Repair suspicious non-FK or type-incompatible cross-table JOIN predicates using SchemaCatalog FK paths.

    Supports:
      - 1-hop FK key rewrite (e.g. `election.District = party.Party_ID` -> `election.Party = party.Party_ID`)
      - 2-hop junction-table insertion (e.g. `Products JOIN Customer_Orders ON product_id = order_id`
        -> `Products JOIN Order_Items ... JOIN Customer_Orders ...`)
    Uses `sql_canon.make_identifier` / `make_column` so SQLite keywords & special chars are properly quoted.
    """
    catalog = _as_catalog(schema)
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return []

    base_check = validate_sql_against_schema(sql, catalog)
    base_bad_joins = (
        base_check["counts"]["suspicious_non_fk_join"]
        + base_check["counts"]["type_incompatible_join"]
    )
    if base_bad_joins == 0:
        return []

    q_tokens = set(_ident_tokens(question))
    results: list[str] = []
    seen_ids: set[str] = {sql_canon.canonical_identity(sql)}

    def _accept(cand_sql: str) -> None:
        cid = sql_canon.canonical_identity(cand_sql)
        if cid in seen_ids:
            return
        chk = validate_sql_against_schema(cand_sql, catalog)
        if not chk["parse_ok"] or chk["has_hard_error"]:
            return
        c = chk["counts"]
        if c["tautology_join"] > 0 or c["type_incompatible_join"] > 0:
            return
        cand_bad = c["suspicious_non_fk_join"] + c["type_incompatible_join"]
        if cand_bad < base_bad_joins:
            seen_ids.add(cid)
            results.append(cand_sql)

    selects = list(tree.find_all(exp.Select))
    for sel_idx, sel in enumerate(selects):
        frm = sel.args.get("from") or sel.args.get("from_")
        joins = list(sel.args.get("joins") or [])
        if not joins or not isinstance(frm, exp.From) or not isinstance(frm.this, exp.Table):
            continue

        # Track (table_name, alias_or_name) in FROM + JOIN introduction order.
        ordered_sources: list[tuple[str, str]] = [(frm.this.name, frm.this.alias_or_name)]
        for j in joins:
            if isinstance(j.this, exp.Table):
                ordered_sources.append((j.this.name, j.this.alias_or_name))
            else:
                ordered_sources.append(("", ""))
        alias_to_pos = {
            alias.casefold(): (pos, tname, alias)
            for pos, (tname, alias) in enumerate(ordered_sources)
            if tname and alias
        }
        table_to_aliases: dict[str, list[tuple[int, str]]] = {}
        for pos, (tname, alias) in enumerate(ordered_sources):
            if tname and alias:
                table_to_aliases.setdefault(tname.casefold(), []).append((pos, alias))

        for j_idx, join in enumerate(joins):
            on_clause = join.args.get("on")
            if on_clause is None:
                continue
            eq_nodes = [
                eq
                for eq in on_clause.find_all(exp.EQ)
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column)
            ]
            for eq_idx, eq in enumerate(eq_nodes):
                left, right = eq.this, eq.expression
                # Resolve both columns to (pos, table_name, alias, col_name).
                def _res(col: exp.Column) -> tuple[int, str, str, str] | None:
                    if col.table:
                        hit = alias_to_pos.get(col.table.casefold())
                        if hit and catalog.has_column(hit[1], col.name):
                            return (hit[0], hit[1], hit[2], col.name)
                        return None
                    owners = [
                        (pos, tname, alias)
                        for pos, (tname, alias) in enumerate(ordered_sources)
                        if tname and catalog.has_column(tname, col.name)
                    ]
                    if len(owners) == 1:
                        return (owners[0][0], owners[0][1], owners[0][2], col.name)
                    return None

                r_left = _res(left)
                r_right = _res(right)
                if r_left is None or r_right is None:
                    continue
                pos1, t1, a1, c1 = r_left
                pos2, t2, a2, c2 = r_right
                if t1.casefold() == t2.casefold():
                    continue
                if catalog.is_declared_fk(t1, c1, t2, c2) or catalog.is_implicit_fk(t1, c1, t2, c2):
                    continue
                # Ensure (src_pos < dst_pos) so src is introduced BEFORE dst (which is at j_idx + 1).
                if pos1 > pos2:
                    pos1, t1, a1, c1, pos2, t2, a2, c2 = pos2, t2, a2, c2, pos1, t1, a1, c1

                paths = catalog.all_fk_paths(t1, t2, max_hops=max_hops, allow_implicit=True, limit=4)
                if not paths:
                    continue

                # Rank paths by question token overlap on edge/junction names.
                def _path_rank(path: list[tuple[str, str, str, str]]) -> tuple[int, int]:
                    toks: set[str] = set()
                    for ta, ca, tb, cb in path:
                        toks.update(_ident_tokens(ta))
                        toks.update(_ident_tokens(ca))
                        toks.update(_ident_tokens(tb))
                        toks.update(_ident_tokens(cb))
                    return (-len(path), len(toks & q_tokens))

                paths.sort(key=_path_rank, reverse=True)

                for path in paths[:3]:
                    if len(path) == 1:
                        _ta, col_a, _tb, col_b = path[0]
                        changed = tree.copy()
                        sel_c = list(changed.find_all(exp.Select))[sel_idx]
                        join_c = list(sel_c.args.get("joins") or [])[j_idx]
                        eq_c = [
                            n
                            for n in join_c.args["on"].find_all(exp.EQ)
                            if isinstance(n.this, exp.Column) and isinstance(n.expression, exp.Column)
                        ][eq_idx]
                        new_eq = sql_canon.make_column(col_a, table=a1).eq(
                            sql_canon.make_column(col_b, table=a2)
                        )
                        if eq_c is join_c.args["on"]:
                            join_c.set("on", new_eq)
                        else:
                            eq_c.replace(new_eq)
                        _accept(changed.sql(dialect="sqlite"))

                    elif len(path) == 2:
                        _ta, col_a1, t_mid, col_m1 = path[0]
                        _tm, col_m2, _tb, col_b2 = path[1]
                        changed = tree.copy()
                        sel_c = list(changed.find_all(exp.Select))[sel_idx]
                        joins_c = list(sel_c.args.get("joins") or [])
                        join_c = joins_c[j_idx]

                        # Check if junction table t_mid is already introduced BEFORE j_idx.
                        prior_mid = next(
                            (al for p_pos, al in table_to_aliases.get(t_mid.casefold(), []) if p_pos <= j_idx),
                            None,
                        )
                        if prior_mid is not None:
                            mid_alias = prior_mid
                            insert_junction = False
                        else:
                            _auto_qualify_existing_unqualified(sel_c, t_mid, catalog)
                            existing_aliases = set(alias_to_pos.keys())
                            mid_alias = t_mid
                            if mid_alias.casefold() in existing_aliases:
                                k = 1
                                while f"_j{k}" in existing_aliases:
                                    k += 1
                                mid_alias = f"_j{k}"
                            insert_junction = True

                        # Rewrite existing join's suspicious EQ to link mid_alias -> a2.
                        eq_c = [
                            n
                            for n in join_c.args["on"].find_all(exp.EQ)
                            if isinstance(n.this, exp.Column) and isinstance(n.expression, exp.Column)
                        ][eq_idx]
                        second_eq = sql_canon.make_column(col_m2, table=mid_alias).eq(
                            sql_canon.make_column(col_b2, table=a2)
                        )
                        if eq_c is join_c.args["on"]:
                            join_c.set("on", second_eq)
                        else:
                            eq_c.replace(second_eq)

                        if insert_junction:
                            tbl_node = exp.Table(this=sql_canon.make_identifier(t_mid))
                            if mid_alias != t_mid:
                                tbl_node.set("alias", exp.TableAlias(this=sql_canon.make_identifier(mid_alias)))
                            first_eq = sql_canon.make_column(col_a1, table=a1).eq(
                                sql_canon.make_column(col_m1, table=mid_alias)
                            )
                            mid_join = exp.Join(this=tbl_node, on=first_eq)
                            joins_c.insert(j_idx, mid_join)
                            sel_c.set("joins", joins_c)

                        _accept(changed.sql(dialect="sqlite"))

    return results


def repair_schema_error(
    sql: str,
    error_message: str,
    schema: list[dict[str, Any]] | SchemaCatalog,
    question: str = "",
    example: dict[str, Any] | None = None,
    allow_fk: bool = True,
    allow_single_table_swap: bool = False,
    forbid_self_join_on: bool = False,
) -> list[str]:
    """Dispatch SQLite schema error messages to the matching safe schema repair generator."""
    msg = (error_message or "").strip()
    if not msg:
        return []
    m = re.search(r"ambiguous column(?: name)?:\s*([^\s;]+)", msg, re.I)
    if m:
        return disambiguate_ambiguous_column(sql, m.group(1), schema, question=question, example=example)
    m = re.search(r"no such column:\s*([^\s;]+)", msg, re.I)
    if m:
        return repair_missing_column(
            sql,
            m.group(1),
            schema,
            question=question,
            allow_fk=allow_fk,
            allow_single_table_swap=allow_single_table_swap,
            forbid_self_join_on=forbid_self_join_on,
        )
    m = re.search(r"no such table:\s*([^\s;]+)", msg, re.I)
    if m:
        return repair_missing_table(sql, m.group(1), schema, question=question)
    return []
