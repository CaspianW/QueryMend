"""Safe SQLite SQL parsing, structural canonicalization, and AST signal extraction.

Pure Python stdlib + sqlglot only (no numpy/scipy/sklearn/torch; safe under
Linux `ulimit -v 2097152` 2 GiB virtual-memory cap).
"""
from __future__ import annotations

import re
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, SqlglotError, TokenError

MAX_SQL_BYTES = 16000

_DISALLOWED_NODE_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Create",
    "Drop",
    "Command",
    "Into",
    "Pragma",
    "Alter",
    "Transaction",
    "Commit",
    "Rollback",
    "Attach",
    "Detach",
)
DISALLOWED_NODES = tuple(
    getattr(exp, name) for name in _DISALLOWED_NODE_NAMES if hasattr(exp, name)
)

SYSTEM_TABLES = frozenset(
    {
        "sqlite_master",
        "sqlite_temp_master",
        "sqlite_schema",
        "sqlite_temp_schema",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SIMPLE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Complete SQLite reserved / context-sensitive keywords that require quoting as identifiers.
SQLITE_KEYWORDS = frozenset(
    {
        "abort", "action", "add", "after", "all", "alter", "always", "analyze",
        "and", "as", "asc", "attach", "autoincrement", "before", "begin", "between",
        "by", "cascade", "case", "cast", "check", "collate", "column", "commit",
        "conflict", "constraint", "create", "cross", "current", "current_date",
        "current_time", "current_timestamp", "database", "default", "deferrable",
        "deferred", "delete", "desc", "detach", "distinct", "do", "drop", "each",
        "else", "end", "escape", "except", "exclude", "exclusive", "exists",
        "explain", "fail", "filter", "first", "following", "for", "foreign", "from",
        "full", "generated", "glob", "group", "groups", "having", "if", "ignore",
        "immediate", "in", "index", "indexed", "initially", "inner", "insert",
        "instead", "intersect", "into", "is", "isnull", "join", "key", "last",
        "left", "like", "limit", "match", "materialized", "natural", "no", "not",
        "nothing", "notnull", "null", "nulls", "of", "offset", "on", "or", "order",
        "others", "outer", "over", "partition", "plan", "pragma", "preceding",
        "primary", "query", "raise", "range", "recursive", "references", "regexp",
        "reindex", "release", "rename", "replace", "restrict", "returning", "right",
        "rollback", "row", "rows", "savepoint", "select", "set", "table", "temp",
        "temporary", "then", "ties", "to", "transaction", "trigger", "unbounded",
        "union", "unique", "update", "using", "vacuum", "values", "view", "virtual",
        "when", "where", "window", "with", "without",
    }
)


def needs_quoting(name: str) -> bool:
    """Return True if a SQLite table/column/alias identifier requires double-quoting."""
    if not name or not _SIMPLE_IDENT_RE.match(name):
        return True
    return name.lower() in SQLITE_KEYWORDS


def make_identifier(name: str) -> exp.Identifier:
    """Construct a sqlglot Identifier, quoting automatically for SQLite keywords/special chars."""
    return exp.to_identifier(name, quoted=needs_quoting(name))


def make_column(col: str, table: str | None = None) -> exp.Column:
    """Construct a sqlglot Column, quoting table/column parts whenever SQLite requires it."""
    col_ident = make_identifier(col)
    if table:
        return exp.Column(this=col_ident, table=make_identifier(table))
    return exp.Column(this=col_ident)


def validate_sql(sql: str) -> exp.Expression:
    """Validate SQL matching mp3_sql.sqlite_tool.validate_sql plus system-table blocking.

    Raises ValueError if SQL is invalid, too large, multi-statement, non-SELECT/
    SetOperation, triggers RecursionError, or contains DML/DDL/Into/sqlite_master.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be a nonempty string")
    if len(sql.encode("utf-8")) > MAX_SQL_BYTES:
        raise ValueError("SQL exceeds the 16000-byte limit")
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except (ParseError, TokenError, SqlglotError, RecursionError) as error:
        raise ValueError("SQL parse error: " + str(error)[:200]) from error
    if (
        len(statements) != 1
        or statements[0] is None
        or not isinstance(statements[0], (exp.Select, exp.SetOperation))
    ):
        raise ValueError("Exactly one SELECT/WITH query is permitted")
    root = statements[0]
    try:
        for node in root.walk():
            if isinstance(node, DISALLOWED_NODES):
                raise ValueError("Only read-only SQL is permitted")
            if isinstance(node, exp.Table):
                table_name = (node.name or "").casefold()
                if table_name in SYSTEM_TABLES:
                    raise ValueError(f"Access to system table {node.name!r} is not permitted")
                db_name = (node.db or "").casefold()
                if db_name and db_name != "main":
                    raise ValueError(f"Access to database {node.db!r} is not permitted")
    except RecursionError as error:
        raise ValueError("SQL exceeds maximum AST nesting depth") from error
    return root


def parse_query(sql: str) -> exp.Expression | None:
    """Safely parse and validate a read-only SQLite query; return None if invalid."""
    try:
        return validate_sql(sql)
    except ValueError:
        return None


_ATOMIC_UNWRAP_TYPES = (
    exp.Column,
    exp.Literal,
    exp.Star,
    exp.AggFunc,
    exp.Boolean,
    exp.Null,
    exp.Paren,
)


def _is_atomic_call(node: exp.Expression) -> bool:
    return isinstance(node, exp.Func) and not isinstance(
        node, (exp.Binary, exp.Connector, exp.Unary, exp.Not, exp.Condition)
    )

_COMPARISON_UNWRAP_TYPES = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.Like,
    exp.ILike,
    exp.In,
    exp.Is,
    exp.Between,
)

_CONTAINER_UNWRAP_PARENTS = (
    exp.Where,
    exp.Having,
    exp.Select,
    exp.Alias,
    exp.Order,
    exp.Ordered,
    exp.Group,
    exp.Join,
    exp.Paren,
)


def _can_unwrap_paren(paren: exp.Paren) -> bool:
    child = paren.this
    if child is None or isinstance(child, (exp.Select, exp.SetOperation, exp.Subquery)):
        return False
    parent = paren.parent
    if parent is None:
        return True
    if isinstance(child, _ATOMIC_UNWRAP_TYPES) or _is_atomic_call(child):
        return True
    if isinstance(parent, _CONTAINER_UNWRAP_PARENTS):
        return True
    if isinstance(parent, exp.And):
        return isinstance(child, (exp.And, *_COMPARISON_UNWRAP_TYPES))
    if isinstance(parent, exp.Or):
        return isinstance(child, (exp.Or, exp.And, *_COMPARISON_UNWRAP_TYPES))
    return False


def _strip_redundant_parens(tree: exp.Expression) -> None:
    changed = True
    while changed:
        changed = False
        for node in list(tree.find_all(exp.Paren)):
            if node.parent is None and node is not tree:
                continue
            if _can_unwrap_paren(node):
                node.replace(node.this)
                changed = True


def _normalize_identifiers_and_syntax(tree: exp.Expression) -> None:
    for ident in tree.find_all(exp.Identifier):
        if not ident.quoted and isinstance(ident.this, str):
            ident.set("this", ident.this.lower())

    for join in tree.find_all(exp.Join):
        side = (join.side or "").upper()
        kind = (join.kind or "").upper()
        if not side and kind == "INNER":
            join.set("kind", None)
        elif side == "LEFT" and kind == "OUTER":
            join.set("kind", None)

    for ordered in tree.find_all(exp.Ordered):
        if not ordered.args.get("desc"):
            ordered.set("desc", None)
            if ordered.args.get("nulls_first") is True:
                ordered.set("nulls_first", True)


def _canonicalize_scope(
    node: exp.Expression,
    outer_aliases: dict[str, str],
    cte_map: dict[str, str],
    counter: list[int],
    cte_counter: list[int],
) -> None:
    local_cte_map = dict(cte_map)
    with_clause = node.args.get("with_") or node.args.get("with")
    if isinstance(with_clause, exp.With):
        for cte in with_clause.expressions:
            if isinstance(cte, exp.CTE):
                if cte.this is not None:
                    _canonicalize_scope(cte.this, outer_aliases, local_cte_map, counter, cte_counter)
                alias_node = cte.args.get("alias")
                old_cte_name = cte.alias_or_name.casefold()
                new_cte_name = f"cte{cte_counter[0]}"
                cte_counter[0] += 1
                if isinstance(alias_node, exp.TableAlias):
                    alias_node.set("this", exp.to_identifier(new_cte_name))
                else:
                    cte.set("alias", exp.TableAlias(this=exp.to_identifier(new_cte_name)))
                if old_cte_name:
                    local_cte_map[old_cte_name] = new_cte_name

    if isinstance(node, exp.SetOperation):
        if node.this is not None:
            _canonicalize_scope(node.this, outer_aliases, local_cte_map, counter, cte_counter)
        if node.expression is not None:
            _canonicalize_scope(node.expression, outer_aliases, local_cte_map, counter, cte_counter)
        return

    if not isinstance(node, exp.Select):
        return

    sources: list[tuple[exp.Expression, str]] = []
    local_aliases: dict[str, str] = {}

    from_clause = node.args.get("from") or node.args.get("from_")
    raw_sources: list[exp.Expression] = []
    if isinstance(from_clause, exp.From) and from_clause.this is not None:
        raw_sources.append(from_clause.this)
    for join in node.args.get("joins") or []:
        if join.this is not None:
            raw_sources.append(join.this)

    for src in raw_sources:
        if isinstance(src, exp.Table):
            raw_name = (src.name or "").casefold()
            old_ref = (src.alias_or_name or "").casefold()
            if raw_name in local_cte_map:
                src.set("this", exp.to_identifier(local_cte_map[raw_name]))
            canon_alias = f"t{counter[0]}"
            counter[0] += 1
            src.set("alias", exp.TableAlias(this=exp.to_identifier(canon_alias)))
            if old_ref:
                local_aliases[old_ref] = canon_alias
            sources.append((src, canon_alias))
        elif isinstance(src, exp.Subquery):
            if src.this is not None:
                _canonicalize_scope(src.this, outer_aliases, local_cte_map, counter, cte_counter)
            old_ref = (src.alias or "").casefold()
            canon_alias = f"t{counter[0]}"
            counter[0] += 1
            src.set("alias", exp.TableAlias(this=exp.to_identifier(canon_alias)))
            if old_ref:
                local_aliases[old_ref] = canon_alias
            sources.append((src, canon_alias))

    select_aliases: set[str] = set()
    for expr in node.expressions:
        if isinstance(expr, exp.Alias) and expr.alias:
            select_aliases.add(expr.alias.casefold())

    merged_aliases = {**outer_aliases, **local_aliases}
    sole_alias = sources[0][1] if (len(sources) == 1 and not outer_aliases) else None

    def _in_post_select_clause(col: exp.Column) -> bool:
        cur = col.parent
        while cur is not None and cur is not node:
            if isinstance(cur, (exp.Order, exp.Group, exp.Having)):
                return True
            cur = cur.parent
        return False

    def _is_possible_dqs_literal(col: exp.Column) -> bool:
        """SQLite treats double-quoted identifiers in value positions as string literals (DQS_DML)."""
        if col.table or not isinstance(col.this, exp.Identifier) or not col.this.quoted:
            return False
        parent = col.parent
        if isinstance(parent, (exp.EQ, exp.NEQ, exp.Like, exp.ILike, exp.GT, exp.GTE, exp.LT, exp.LTE)):
            return parent.expression is col
        if isinstance(parent, exp.In):
            return col in (parent.expressions or [])
        return False

    def _visit(cur: exp.Expression) -> None:
        for arg_key, val in cur.args.items():
            if cur is node and arg_key in ("with_", "with"):
                continue
            items = val if isinstance(val, list) else [val]
            for item in items:
                if not isinstance(item, exp.Expression):
                    continue
                if isinstance(item, (exp.Select, exp.SetOperation)):
                    # Skip subqueries already canonicalized in FROM/JOIN sources.
                    if isinstance(item.parent, exp.Subquery) and any(
                        item.parent is s for s, _ in sources
                    ):
                        continue
                    _canonicalize_scope(item, merged_aliases, local_cte_map, counter, cte_counter)
                    continue
                if isinstance(item, exp.Subquery) and any(item is s for s, _ in sources):
                    continue
                if isinstance(item, exp.Column):
                    if item.table:
                        key = item.table.casefold()
                        if key in merged_aliases:
                            item.set("table", exp.to_identifier(merged_aliases[key]))
                    elif sole_alias is not None and not isinstance(item.this, exp.Star):
                        col_name = (item.name or "").casefold()
                        if not _is_possible_dqs_literal(item) and not (
                            _in_post_select_clause(item) and col_name in select_aliases
                        ):
                            item.set("table", exp.to_identifier(sole_alias))
                    continue
                _visit(item)

    _visit(node)


def _is_quoted_unqual_col(node: exp.Expression) -> bool:
    return (
        isinstance(node, exp.Column)
        and not node.table
        and isinstance(node.this, exp.Identifier)
        and bool(node.this.quoted)
    )


def _normalize_symmetric_equalities(tree: exp.Expression) -> None:
    for eq in tree.find_all(exp.EQ):
        left, right = eq.this, eq.expression
        if left is None or right is None:
            continue
        if isinstance(left, exp.Column) and isinstance(right, exp.Column):
            if _is_quoted_unqual_col(left) and not _is_quoted_unqual_col(right):
                eq.set("this", right.copy())
                eq.set("expression", left.copy())
            elif _is_quoted_unqual_col(right) and not _is_quoted_unqual_col(left):
                continue
            else:
                lsql = left.sql(dialect="sqlite")
                rsql = right.sql(dialect="sqlite")
                if lsql > rsql:
                    eq.set("this", right.copy())
                    eq.set("expression", left.copy())
        elif isinstance(left, exp.Literal) and isinstance(right, exp.Column):
            eq.set("this", right.copy())
            eq.set("expression", left.copy())


def canonicalize_tree(tree: exp.Expression) -> exp.Expression:
    """Return a structurally canonicalized copy of a validated SQL AST."""
    copy = tree.copy()
    _strip_redundant_parens(copy)
    _normalize_identifiers_and_syntax(copy)
    _canonicalize_scope(copy, {}, {}, [0], [0])
    _normalize_symmetric_equalities(copy)
    return copy


def canonical_identity(sql: str) -> str:
    """Return deterministic canonical SQL identity for vote-merging & deduplication.

    Equivalent queries differing only in unquoted casing, redundant parentheses,
    table alias names (including omitted alias vs explicit alias), INNER JOIN vs
    JOIN, or swapped equality operand order map to the exact same string.
    """
    tree = parse_query(sql)
    if tree is None:
        return re.sub(r"\s+", " ", sql.strip()) if isinstance(sql, str) else ""
    try:
        return canonicalize_tree(tree).sql(dialect="sqlite")
    except (SqlglotError, RecursionError):
        return re.sub(r"\s+", " ", sql.strip())


def _as_tree(tree_or_sql: exp.Expression | str) -> exp.Expression | None:
    if isinstance(tree_or_sql, exp.Expression):
        return tree_or_sql
    if isinstance(tree_or_sql, str):
        return parse_query(tree_or_sql)
    return None


def _leftmost_select(tree: exp.Expression) -> exp.Select | None:
    cur = tree
    while isinstance(cur, exp.SetOperation):
        cur = cur.this
    return cur if isinstance(cur, exp.Select) else None


def _collect_cte_names(tree: exp.Expression) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        name = (cte.alias_or_name or "").strip()
        key = name.casefold()
        if name and key not in seen:
            seen.add(key)
            names.append(name)
    return names


def _norm_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _agg_name(node: exp.AggFunc) -> str:
    cls_name = type(node).__name__.lower()
    mapping = {
        "count": "count",
        "avg": "avg",
        "sum": "sum",
        "min": "min",
        "max": "max",
        "groupconcat": "group_concat",
    }
    return mapping.get(cls_name, cls_name)


def projection_signatures(tree_or_sql: exp.Expression | str) -> list[dict[str, Any]]:
    """Extract normalized projection signatures for top-level SELECT expressions."""
    tree = _as_tree(tree_or_sql)
    if tree is None:
        return []
    select = _leftmost_select(tree)
    if select is None:
        return []

    sigs: list[dict[str, Any]] = []
    for expr in select.expressions:
        alias = expr.alias if isinstance(expr, exp.Alias) and expr.alias else None
        unaliased = expr.unalias()
        is_star = isinstance(unaliased, exp.Star) or (
            isinstance(unaliased, exp.Column) and isinstance(unaliased.this, exp.Star)
        )
        agg: str | None = None
        is_distinct_agg = False
        col_name: str | None = None
        tbl_name: str | None = None

        if isinstance(unaliased, exp.AggFunc):
            agg = _agg_name(unaliased)
            inner = unaliased.this
            if isinstance(inner, exp.Distinct):
                is_distinct_agg = True
                inner_exprs = inner.expressions
                inner = inner_exprs[0] if inner_exprs else None
            if isinstance(inner, exp.Column) and not isinstance(inner.this, exp.Star):
                col_name = inner.name.lower()
                tbl_name = inner.table.lower() if inner.table else None
            elif isinstance(inner, exp.Star):
                col_name = "*"
        elif isinstance(unaliased, exp.Column) and not isinstance(unaliased.this, exp.Star):
            col_name = unaliased.name.lower()
            tbl_name = unaliased.table.lower() if unaliased.table else None
        else:
            nested_agg = unaliased.find(exp.AggFunc)
            if nested_agg is not None:
                agg = _agg_name(nested_agg)
                if isinstance(nested_agg.this, exp.Distinct):
                    is_distinct_agg = True
            nested_col = unaliased.find(exp.Column)
            if nested_col is not None and not isinstance(nested_col.this, exp.Star):
                col_name = nested_col.name.lower()
                tbl_name = nested_col.table.lower() if nested_col.table else None

        tokens: list[str] = []
        if agg:
            tokens.append(agg)
        if is_distinct_agg:
            tokens.append("distinct")
        if col_name and col_name != "*":
            tokens.extend(_norm_tokens(col_name))
        if alias:
            for tok in _norm_tokens(alias):
                if tok not in tokens:
                    tokens.append(tok)

        sigs.append(
            {
                "agg": agg,
                "is_distinct_agg": is_distinct_agg,
                "column": col_name,
                "table": tbl_name,
                "alias": alias.lower() if alias else None,
                "is_star": is_star,
                "tokens": tokens,
                "sql": unaliased.sql(dialect="sqlite").lower(),
            }
        )
    return sigs


def extract_table_list(tree_or_sql: exp.Expression | str) -> list[str]:
    """Return ordered deduplicated base table names referenced in the query (excluding CTEs)."""
    tree = _as_tree(tree_or_sql)
    if tree is None:
        return []
    cte_low = {name.casefold() for name in _collect_cte_names(tree)}
    tables: list[str] = []
    seen: set[str] = set()
    for tbl in tree.find_all(exp.Table):
        name = (tbl.name or "").strip()
        key = name.casefold()
        if not name or key in cte_low or key in seen:
            continue
        seen.add(key)
        tables.append(name)
    return tables


def _join_kind_label(join: exp.Join) -> str:
    side = (join.side or "").upper()
    kind = (join.kind or "").upper()
    if side == "LEFT":
        return "LEFT"
    if side == "RIGHT":
        return "RIGHT"
    if side == "FULL":
        return "FULL"
    if kind == "CROSS":
        return "CROSS"
    return "INNER"


def extract_join_edges(tree_or_sql: exp.Expression | str) -> list[dict[str, Any]]:
    """Extract structured join edges from explicit JOIN ON/USING and comma-join WHERE predicates."""
    tree = _as_tree(tree_or_sql)
    if tree is None:
        return []
    cte_low = {name.casefold() for name in _collect_cte_names(tree)}
    edges: list[dict[str, Any]] = []

    for select in tree.find_all(exp.Select):
        aliases: dict[str, str] = {}
        from_clause = select.args.get("from") or select.args.get("from_")
        from_table_alias: str | None = None
        if isinstance(from_clause, exp.From) and isinstance(from_clause.this, exp.Table):
            tname = from_clause.this.name
            alias = from_clause.this.alias_or_name
            aliases[alias.casefold()] = tname
            from_table_alias = alias

        joins = select.args.get("joins") or []
        has_cross_join = False
        for join in joins:
            if isinstance(join.this, exp.Table):
                aliases[join.this.alias_or_name.casefold()] = join.this.name
            if _join_kind_label(join) == "CROSS":
                has_cross_join = True

        def _append_eq_edge(left_col: exp.Column, right_col: exp.Column, kind: str, source: str) -> None:
            l_alias = left_col.table or ""
            r_alias = right_col.table or ""
            l_tbl = aliases.get(l_alias.casefold(), l_alias) if l_alias else None
            r_tbl = aliases.get(r_alias.casefold(), r_alias) if r_alias else None
            l_name = left_col.name
            r_name = right_col.name
            same_ref = (
                bool(l_alias)
                and l_alias.casefold() == r_alias.casefold()
                and l_name.casefold() == r_name.casefold()
            ) or (not l_alias and not r_alias and l_name.casefold() == r_name.casefold())
            edges.append(
                {
                    "left_table": l_tbl,
                    "left_alias": l_alias or None,
                    "left_col": l_name,
                    "right_table": r_tbl,
                    "right_alias": r_alias or None,
                    "right_col": r_name,
                    "join_kind": kind,
                    "source": source,
                    "is_tautology": same_ref,
                    "is_self_table": bool(
                        l_tbl and r_tbl and l_tbl.casefold() == r_tbl.casefold()
                    ),
                    "involves_cte": bool(
                        (l_tbl and l_tbl.casefold() in cte_low)
                        or (r_tbl and r_tbl.casefold() in cte_low)
                    ),
                }
            )

        prev_alias = from_table_alias
        for join in joins:
            kind = _join_kind_label(join)
            on_clause = join.args.get("on")
            if on_clause is not None:
                for eq in on_clause.find_all(exp.EQ):
                    if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                        _append_eq_edge(eq.this, eq.expression, kind, "on")
            using_cols = join.args.get("using") or []
            if using_cols and isinstance(join.this, exp.Table) and prev_alias:
                right_alias = join.this.alias_or_name
                for ident in using_cols:
                    cname = ident.name
                    l_col = exp.column(cname, table=prev_alias)
                    r_col = exp.column(cname, table=right_alias)
                    _append_eq_edge(l_col, r_col, kind, "using")
            if isinstance(join.this, exp.Table):
                prev_alias = join.this.alias_or_name

        if has_cross_join:
            where = select.args.get("where")
            if where is not None:
                for eq in where.find_all(exp.EQ):
                    if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
                        if eq.this.table and eq.expression.table:
                            _append_eq_edge(eq.this, eq.expression, "CROSS", "where")

    return edges


def _extract_limit_value(tree: exp.Expression) -> int | None:
    limit = tree.args.get("limit")
    if limit is None:
        return None
    expr = limit.expression if hasattr(limit, "expression") else limit.args.get("expression")
    if isinstance(expr, exp.Literal) and not expr.is_string:
        try:
            return int(expr.this)
        except ValueError:
            return None
    return None


def extract_ast_features(sql_or_tree: exp.Expression | str) -> dict[str, Any]:
    """Extract top-level and structural AST features for reranking and repair dispatch."""
    tree = _as_tree(sql_or_tree)
    if tree is None:
        return {
            "valid": False,
            "has_order_by": False,
            "order_directions": [],
            "has_limit": False,
            "limit_value": None,
            "has_distinct": False,
            "projection_count": 0,
            "has_star": False,
            "projection_signatures": [],
            "join_edges": [],
            "join_count": 0,
            "table_list": [],
            "has_left_join": False,
            "is_set_op": False,
            "set_op_kind": None,
            "has_group_by": False,
            "has_having": False,
            "has_where": False,
            "has_subquery": False,
            "select_count": 0,
            "cte_names": [],
        }

    is_set_op = isinstance(tree, exp.SetOperation)
    set_op_kind = type(tree).__name__.upper() if is_set_op else None
    top_select = _leftmost_select(tree)

    order_clause = tree.args.get("order")
    has_order_by = order_clause is not None and bool(order_clause.expressions)
    order_directions = (
        ["DESC" if item.args.get("desc") else "ASC" for item in order_clause.expressions]
        if has_order_by
        else []
    )
    has_limit = tree.args.get("limit") is not None
    limit_value = _extract_limit_value(tree)

    has_distinct = bool(top_select is not None and top_select.args.get("distinct"))
    proj_sigs = projection_signatures(tree)
    has_star = any(sig["is_star"] for sig in proj_sigs)

    joins = list(tree.find_all(exp.Join))
    has_left_join = any((j.side or "").upper() == "LEFT" for j in joins)
    join_edges = extract_join_edges(tree)
    table_list = extract_table_list(tree)
    cte_names = _collect_cte_names(tree)
    select_count = len(list(tree.find_all(exp.Select)))
    has_subquery = any(tree.find_all(exp.Subquery)) or (
        select_count > 1 and not is_set_op
    )

    return {
        "valid": True,
        "has_order_by": has_order_by,
        "order_directions": order_directions,
        "has_limit": has_limit,
        "limit_value": limit_value,
        "has_distinct": has_distinct,
        "projection_count": len(proj_sigs),
        "has_star": has_star,
        "projection_signatures": proj_sigs,
        "join_edges": join_edges,
        "join_count": len(joins),
        "table_list": table_list,
        "has_left_join": has_left_join,
        "is_set_op": is_set_op,
        "set_op_kind": set_op_kind,
        "has_group_by": bool(top_select is not None and top_select.args.get("group")),
        "has_having": bool(top_select is not None and top_select.args.get("having")),
        "has_where": bool(top_select is not None and top_select.args.get("where")),
        "has_subquery": has_subquery,
        "select_count": select_count,
        "cte_names": cte_names,
    }
