"""QueryMend: deterministic, tool-feedback-driven SQLite repair.

Only observations enter the controller. No dataset, database, network, grading
reference or task-ID lookup is used. Pure Python stdlib + sqlglot at runtime
(safe under Linux `ulimit -v 2097152`); optional offline live-LLM backend is
strictly disabled unless explicitly enabled via config.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import importlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
import sys
from typing import Any

import sqlglot
from sqlglot import exp


_SIBLING_DIR = Path(__file__).resolve().parent


def _load_sibling_module(name: str, optional: bool = False):
    """Import a sibling module under `submission/` safely in BOTH package and file-path load modes.

    Works identically under:
      1. `from submission.submission import ...` (`unittest discover`)
      2. `importlib.util.spec_from_file_location("sql_student_method", "submission/submission.py")`
         (`mp3_sql.predict` and `scripts/fast_eval.py`) without mutating `sys.path`
         (avoiding PEP 420 shadowing of the `submission` package).
    """
    if __package__:
        try:
            return importlib.import_module(f".{name}", package=__package__)
        except ImportError:
            if optional:
                return None
            raise
    if name in sys.modules:
        return sys.modules[name]
    sibling_path = _SIBLING_DIR / f"{name}.py"
    if not sibling_path.is_file():
        if optional:
            return None
        raise ImportError(f"Sibling module not found: {sibling_path}")
    spec = importlib.util.spec_from_file_location(name, sibling_path)
    if spec is None or spec.loader is None:
        if optional:
            return None
        raise ImportError(f"Cannot load sibling module: {sibling_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sql_canon = _load_sibling_module("sql_canon")
schema_validator = _load_sibling_module("schema_validator")
repairs_v2 = _load_sibling_module("repairs_v2")
_reranker_mod = _load_sibling_module("reranker", optional=True)

_RERANKER_MODEL_CACHE: dict[str, dict[str, Any] | None] = {}


def _get_reranker_module():
    global _reranker_mod
    if _reranker_mod is None:
        _reranker_mod = _load_sibling_module("reranker", optional=True)
    return _reranker_mod


def _load_cached_reranker_model(model_path: str | None) -> dict[str, Any] | None:
    mod = _get_reranker_module()
    if mod is None:
        return None
    cache_key = str(model_path or "__default__")
    if cache_key in _RERANKER_MODEL_CACHE:
        return _RERANKER_MODEL_CACHE[cache_key]
    try:
        loaded = mod.load_reranker_model(model_path)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        loaded = None
    _RERANKER_MODEL_CACHE[cache_key] = loaded
    return loaded


# ---------------------------------------------------------------------------
# Legacy v1 helpers (kept intact for 100% exact reproduction of full / freqdiff)
# ---------------------------------------------------------------------------

def parse_query(sql):
    if not isinstance(sql, str) or len(sql.encode('utf-8')) > 16000:
        return None
    try:
        trees = sqlglot.parse(sql, read='sqlite')
        if len(trees) == 1 and isinstance(trees[0], exp.Query):
            return trees[0]
    except (sqlglot.errors.SqlglotError, RecursionError):
        pass
    return None


def identity(sql):
    tree = parse_query(sql)
    return tree.sql(dialect='sqlite') if tree is not None else sql.strip()


def variants(sql, ordered):
    """Small AST edits, subsequently validated by real tools, never by example fitting."""
    tree = parse_query(sql)
    if not isinstance(tree, exp.Select):
        return []
    results = []
    if not tree.args.get('group') and not any(tree.find_all(exp.AggFunc)):
        changed = tree.copy()
        changed.set('distinct', None if tree.args.get('distinct') else exp.Distinct())
        results.append(changed.sql(dialect='sqlite'))
    if ordered and tree.args.get('order'):
        changed = tree.copy()
        for item in changed.args['order'].expressions:
            item.set('desc', not bool(item.args.get('desc')))
            item.set('nulls_first', not bool(item.args.get('nulls_first')))
        results.append(changed.sql(dialect='sqlite'))
    return results


def projection_variants(sql, example, grouped=False):
    """Reorder/subset existing expressions; never invent columns or example values."""
    tree = parse_query(sql)
    columns = example.get('columns', [])
    if not isinstance(tree, exp.Select) or not columns:
        return []
    expressions = tree.expressions
    n, k = len(expressions), len(columns)
    if not 1 <= k <= n <= 4 or any(e.find(exp.Star) and not (grouped and isinstance(e.unalias(), exp.Count)) for e in expressions):
        return []
    # Ordinal GROUP/ORDER BY references would change meaning after reordering.
    for clause in (tree.args.get('group'), tree.args.get('order')):
        if clause and any(isinstance(e, exp.Literal) and not e.is_string
                          for e in clause.walk()):
            return []

    def normalized(value):
        return re.sub(r'[^a-z0-9]', '', value.lower())

    def alignment(indices):
        return sum(normalized(columns[j]) in {
            normalized(expressions[i].alias_or_name),
            normalized(expressions[i].sql(dialect='sqlite'))}
            for j, i in enumerate(indices))

    orders = list(itertools.permutations(range(n), k))
    orders.sort(key=lambda indices: -alignment(indices))
    result = []
    for indices in orders:
        if indices == tuple(range(n)):
            continue
        selected = [expressions[i].copy() for i in indices]
        # Removing the only aggregate can turn one row into many rows.
        if (any(e.find(exp.AggFunc) for e in expressions)
                and not any(e.find(exp.AggFunc) for e in selected)
                and not (grouped and tree.args.get("group"))):
            continue
        changed = tree.copy()
        if grouped and changed.args.get('order'):
            removed = {e.alias.casefold(): e.unalias() for i, e in enumerate(expressions)
                       if i not in indices and e.alias}
            for col in list(changed.args['order'].find_all(exp.Column)):
                if not col.table and col.name.casefold() in removed:
                    col.replace(removed[col.name.casefold()].copy())
        changed.set('expressions', selected)
        result.append(changed.sql(dialect='sqlite'))
    return result[:12]


def column_repairs(sql, missing, schema, fk=False):
    tree = parse_query(sql)
    if not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Select))) != 1:
        return
    targets = [col for col in tree.find_all(exp.Column)
               if ".".join(part.name for part in col.parts).casefold() == missing.casefold()]
    if not targets:
        return
    catalog = {table['name'].casefold(): table['columns'] for table in schema}
    choices = []
    for table in tree.find_all(exp.Table):
        for field in catalog.get(table.name.casefold(), []):
            name = field['name']
            similarity = SequenceMatcher(None, targets[0].name.casefold(), name.casefold()).ratio()
            if similarity >= 0.65:
                choices.append((similarity, table.alias_or_name, name))
    if fk:
        tables = {t.name.casefold(): t.alias_or_name for t in tree.find_all(exp.Table)}
        field = targets[0].name.casefold()
        for source in schema:
            for key in source['foreign_keys']:
                for first, left, second, right in [
                    (source['name'], key['from'], key['table'], key['to']),
                    (key['table'], key['to'], source['name'], key['from'])
                ]:
                    if first.casefold() not in tables or second.casefold() in tables or not right:
                        continue
                    names = [c['name'] for c in catalog.get(second.casefold(), []) if c['name'].casefold() == field]
                    if not names:
                        continue
                    on = exp.column(left, table=tables[first.casefold()], quoted=True).eq(
                        exp.column(right, table=second, quoted=True))
                    changed = tree.join(exp.Table(this=exp.to_identifier(second, quoted=True)), on=on)
                    for col in changed.find_all(exp.Column):
                        if ".".join(part.name for part in col.parts).casefold() == missing.casefold():
                            col.replace(exp.column(names[0], table=second, quoted=True))
                    yield changed.sql(dialect='sqlite')
    for _, alias, name in sorted(choices, reverse=True)[:3]:
        changed = tree.copy()
        for col in changed.find_all(exp.Column):
            if ".".join(part.name for part in col.parts).casefold() == missing.casefold():
                col.replace(exp.column(name, table=alias, quoted=True))
        yield changed.sql(dialect='sqlite')


def semantic_variants(sql, mode, example, question):
    tree = parse_query(sql)
    if mode == 'frequency' and isinstance(tree, exp.Select):
        match = re.search(r'\bat least (two|three|four|five|[2-9])\b', question, re.I)
        source = tree.args.get('from') or tree.args.get('from_')
        if (match and source and isinstance(source.this, exp.Table) and not tree.args.get('joins')
                and len(tree.expressions) == 1 and isinstance(tree.expressions[0].unalias(), exp.Column)):
            token = match[1].lower()
            threshold = dict(two=2, three=3, four=4, five=5).get(token, token)
            col = tree.expressions[0].unalias()
            query = exp.select(col.copy()).from_(source.this.copy()).group_by(col.copy())
            yield query.having(exp.GTE(this=exp.Count(this=exp.Star()), expression=exp.Literal.number(threshold))).sql(dialect='sqlite')
        return
    if not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Select))) != 1:
        return
    if mode == 'casefold':
        for i, predicate in enumerate(tree.find_all(exp.EQ)):
            if isinstance(predicate.this, exp.Column) and isinstance(predicate.expression, exp.Literal) and predicate.expression.is_string:
                changed = tree.copy()
                target = list(changed.find_all(exp.EQ))[i]
                target.set('this', exp.Lower(this=target.this.copy()))
                target.set('expression', exp.Lower(this=target.expression.copy()))
                yield changed.sql(dialect='sqlite')
    elif mode == 'jointrim':
        joins = tree.args.get('joins', [])
        if len(joins) == 1 and isinstance(joins[0].this, exp.Table):
            changed = tree.copy()
            changed.set('joins', [])
            alias = joins[0].this.alias_or_name.casefold()
            if all(c.table and c.table.casefold() != alias for c in changed.find_all(exp.Column)):
                yield changed.sql(dialect='sqlite')
    elif mode == 'groupkey':
        group = tree.args.get('group')
        if group and len(tree.expressions) + 1 == len(example.get('columns', [])):
            for key in group.expressions:
                if isinstance(key, exp.Column) and all(key != e.unalias() for e in tree.expressions):
                    for pos in range(len(tree.expressions) + 1):
                        changed = tree.copy()
                        fields = list(changed.expressions)
                        fields.insert(pos, key.copy())
                        changed.set('expressions', fields)
                        yield changed.sql(dialect='sqlite')
    elif mode == 'aggregate':
        functions = [(r'\b(average|mean)\b', exp.Avg), (r'\b(total|sum)\b', exp.Sum),
                     (r'\b(maximum|highest)\b', exp.Max), (r'\b(minimum|lowest)\b', exp.Min)]
        aggs = list(tree.find_all(exp.AggFunc))
        if len(aggs) == 1 and isinstance(aggs[0].this, exp.Column):
            for pattern, func in functions:
                if re.search(pattern, question, re.I) and not isinstance(aggs[0], func):
                    changed = tree.copy()
                    target = changed.find(exp.AggFunc)
                    target.replace(func(this=target.this.copy()))
                    yield changed.sql(dialect='sqlite')
    elif mode == 'boundary':
        pairs = [(r'\bat least\b', exp.GT, exp.GTE), (r'\bat most\b', exp.LT, exp.LTE),
                 (r'\b(more than|above)\b', exp.GTE, exp.GT), (r'\b(less than|below)\b', exp.LTE, exp.LT)]
        for pattern, old, new in pairs:
            if re.search(pattern, question, re.I):
                for i, predicate in enumerate(tree.find_all(old)):
                    if isinstance(predicate.expression, exp.Literal) and not predicate.expression.is_string:
                        changed = tree.copy()
                        target = list(changed.find_all(old))[i]
                        target.replace(new(this=target.this.copy(), expression=target.expression.copy()))
                        yield changed.sql(dialect='sqlite')
    elif mode == 'toplimit':
        top = re.search(r'\btop\s+([1-9]\d?)\b', question, re.I)
        if top and tree.args.get('order'):
            yield tree.limit(int(top[1])).sql(dialect='sqlite')
    elif mode == 'unlimit':
        if tree.args.get('limit') and re.search(r'\b(all|each|every)\b', question, re.I):
            tree.set('limit', None)
            yield tree.sql(dialect='sqlite')
    elif mode == 'sortwords':
        direction = re.search(r'\b(descending|ascending|alphabetical)\b', question, re.I)
        if direction and tree.args.get('order'):
            for item in tree.args['order'].expressions:
                desc = direction[1].lower() == 'descending'
                item.set('desc', desc)
                item.set('nulls_first', not desc)
            yield tree.sql(dialect='sqlite')
    elif mode == 'textmatch':
        for i, predicate in enumerate(tree.find_all(exp.EQ)):
            value = predicate.expression
            if isinstance(predicate.this, exp.Column) and isinstance(value, exp.Literal) and value.is_string:
                if value.this and value.this.casefold() in question.casefold() and not any(c in value.this for c in '%_'):
                    changed = tree.copy()
                    target = list(changed.find_all(exp.EQ))[i]
                    target.replace(exp.Like(this=target.this.copy(), expression=exp.Literal.string('%' + value.this + '%')))
                    yield changed.sql(dialect='sqlite')
    elif mode == 'rowcount':
        for i, count in enumerate(tree.find_all(exp.Count)):
            if isinstance(count.this, exp.Column):
                changed = tree.copy()
                list(changed.find_all(exp.Count))[i].set('this', exp.Star())
                yield changed.sql(dialect='sqlite')
    elif mode == 'groupdrop':
        if tree.args.get('group') and not tree.args.get('having') and not re.search(r'\b(each|per|every)\b', question, re.I):
            if all(e.find(exp.AggFunc) for e in tree.expressions):
                tree.set('group', None)
                yield tree.sql(dialect='sqlite')
    elif mode == 'setdiff':
        where = tree.args.get('where')
        if where and re.search(r'\b(never|not)\b', question, re.I):
            pred = where.this
            positive = pred.this if isinstance(pred, exp.Not) else None
            if isinstance(pred, exp.NEQ):
                positive = exp.EQ(this=pred.this.copy(), expression=pred.expression.copy())
            if positive is not None and not tree.args.get('group') and not tree.args.get('limit') and not tree.args.get('order'):
                left, right = tree.copy(), tree.copy()
                left.set('where', None)
                right.set('where', exp.Where(this=positive.copy()))
                yield exp.Except(this=left, expression=right, distinct=True).sql(dialect='sqlite')
    elif mode == 'groupunique':
        if tree.args.get('group') and not tree.args.get('distinct'):
            tree.set('distinct', exp.Distinct())
            yield tree.sql(dialect='sqlite')


def single_table_form(sql):
    tree = parse_query(sql)
    if not isinstance(tree, exp.Select) or len(list(tree.find_all(exp.Table))) != 1 or len(list(tree.find_all(exp.Select))) != 1:
        return None
    table = tree.find(exp.Table)
    for col in tree.find_all(exp.Column):
        if col.table and col.table.casefold() != table.alias_or_name.casefold():
            return None
        col.set('table', None)
    table.set('alias', None)
    return tree.sql(dialect='sqlite', normalize=True)


# ---------------------------------------------------------------------------
# v2 helper utilities
# ---------------------------------------------------------------------------

def _norm_header_alignment(sql: str, example: dict[str, Any]) -> float:
    ex_cols = list((example or {}).get('columns') or [])
    if not ex_cols:
        return 0.0
    sigs = sql_canon.projection_signatures(sql)
    if not sigs:
        return 0.0
    specs = [repairs_v2.parse_example_column_spec(c) for c in ex_cols]
    width_bonus = 2.0 if len(sigs) == len(specs) else -2.0 * abs(len(sigs) - len(specs))
    aligned = sum(
        repairs_v2._header_match_score(sigs[i], specs[i])
        for i in range(min(len(sigs), len(specs)))
    )
    return width_bonus + aligned / max(1, len(specs))


def _describe_example_defect(
    sql: str,
    feedback: dict[str, Any],
    example: dict[str, Any],
    ordered: bool,
    catalog: Any,
) -> str | None:
    """Return concise defect tag if a passing candidate has a structural/ordered/header/schema defect."""
    diff = repairs_v2.classify_feedback_diff(feedback, example, ordered=ordered, sql=sql)
    if diff['missing_or_spurious_order_by'] is not None:
        return f"defect:{diff['missing_or_spurious_order_by']}"
    if diff['ex_has_agg_mismatch']:
        return 'defect:agg_mismatch'
    if diff['example_is_empty'] and repairs_v2.align_empty_public_projection(sql, example) is not None:
        return 'defect:empty_col_order'
    if catalog is not None:
        chk = schema_validator.validate_sql_against_schema(sql, catalog)
        if not chk['valid']:
            return 'defect:schema_error'
        if chk['has_join_defect']:
            return 'defect:join_defect'
    return None


def _has_example_defect(
    sql: str,
    feedback: dict[str, Any],
    example: dict[str, Any],
    ordered: bool,
    catalog: Any,
) -> bool:
    """Return True if a passing candidate has a structural/ordered/header/schema defect."""
    return _describe_example_defect(sql, feedback, example, ordered, catalog) is not None


def _has_blocking_example_defect(
    sql: str,
    feedback: dict[str, Any],
    example: dict[str, Any],
    ordered: bool,
    catalog: Any,
) -> bool:
    """Return True for structural/schema/semantic defects, excluding benign ordered=False ORDER BY."""
    tag = _describe_example_defect(sql, feedback, example, ordered, catalog)
    return tag is not None and tag != 'defect:spurious'


def _autofix_llm_candidate(
    sql: str,
    catalog: Any,
    question: str,
    example: dict[str, Any] | None,
    allow_fk: bool,
) -> tuple[str | None, dict[str, Any]]:
    """Validate candidate SQL against schema and run 0-cost in-memory repairs if defective."""
    chk = schema_validator.validate_sql_against_schema(sql, catalog)
    c = chk['counts']
    needs_fix = (
        chk['has_hard_error']
        or c['tautology_join'] > 0
        or c['type_incompatible_join'] > 0
    )
    if not needs_fix:
        return sql, chk

    def _step_cands(cur_sql: str, cur_chk: dict[str, Any]) -> list[str]:
        cc = cur_chk['counts']
        out: list[str] = []
        if cc['unresolved_table'] > 0:
            for iss in cur_chk['issues']:
                if iss['kind'] == 'unresolved_table':
                    tbl = iss['details'].get('table', '')
                    if tbl:
                        out.extend(
                            schema_validator.repair_schema_error(
                                cur_sql,
                                f"no such table: {tbl}",
                                catalog,
                                question=question,
                                example=example,
                                allow_fk=allow_fk,
                            )
                        )
        if cc['unresolved_column'] > 0:
            for iss in cur_chk['issues']:
                if iss['kind'] == 'unresolved_column':
                    det = iss['details']
                    cname = det.get('column', '')
                    alias = det.get('alias')
                    tbl = det.get('table')
                    ref = f"{alias}.{cname}" if alias else (f"{tbl}.{cname}" if tbl else cname)
                    if ref:
                        out.extend(
                            schema_validator.repair_schema_error(
                                cur_sql,
                                f"no such column: {ref}",
                                catalog,
                                question=question,
                                example=example,
                                allow_fk=allow_fk,
                            )
                        )
        if cc['ambiguous_column'] > 0:
            for iss in cur_chk['issues']:
                if iss['kind'] == 'ambiguous_column':
                    cname = iss['details'].get('column', '')
                    if cname:
                        out.extend(
                            schema_validator.repair_schema_error(
                                cur_sql,
                                f"ambiguous column name: {cname}",
                                catalog,
                                question=question,
                                example=example,
                                allow_fk=allow_fk,
                            )
                        )
        if cc['type_incompatible_join'] > 0 or cc['suspicious_non_fk_join'] > 0:
            out.extend(
                schema_validator.repair_suspicious_join(cur_sql, catalog, question=question)
            )
        if cc['tautology_join'] > 0:
            out.extend(repairs_v2.repair_jointrim(cur_sql, schema=catalog))
        return out

    cur_sql = sql
    cur_chk = chk
    for _ in range(2):
        cands = _step_cands(cur_sql, cur_chk)
        best_cand = None
        best_chk = None
        best_score = (
            sum(cur_chk['counts'].values()),
            cur_chk['counts']['tautology_join'] + cur_chk['counts']['type_incompatible_join'],
        )
        for cand in cands:
            cand_chk = schema_validator.validate_sql_against_schema(cand, catalog)
            rc = cand_chk['counts']
            cand_clean = (
                not cand_chk['has_hard_error']
                and rc['tautology_join'] == 0
                and rc['type_incompatible_join'] == 0
            )
            if cand_clean:
                return cand, cand_chk
            sc = (sum(rc.values()), rc['tautology_join'] + rc['type_incompatible_join'])
            if sc < best_score:
                best_score = sc
                best_cand = cand
                best_chk = cand_chk
        if best_cand is None or best_chk is None:
            break
        cur_sql, cur_chk = best_cand, best_chk
    return None, chk


def _is_single_table_no_subquery_sql(sql: str) -> bool:
    """Return True if SQL parses as a single-table SELECT with zero JOINs, subqueries, or set ops."""
    tree = sql_canon.parse_query(sql)
    if not isinstance(tree, exp.Select):
        return False
    feats = sql_canon.extract_ast_features(tree)
    if feats['join_count'] != 0 or feats['set_op_kind'] is not None:
        return False
    # Exclude scalar/IN/EXISTS subqueries so two-table rewrites aren't mistaken for single-table queries.
    if any(True for _ in tree.find_all(exp.Subquery)) or any(True for _ in tree.find_all(exp.Exists)):
        return False
    return len(feats['table_list']) == 1


def _has_joined_name_groupby(sql_str: str) -> bool:
    """Return True if SQL is a joined SELECT with single-column `GROUP BY <display_name>`."""
    t_gp = sql_canon.parse_query(sql_str)
    if not isinstance(t_gp, exp.Select) or not t_gp.args.get('joins'):
        return False
    grp_gp = t_gp.args.get('group')
    if grp_gp is None or len(grp_gp.expressions) != 1:
        return False
    gcol_gp = grp_gp.expressions[0]
    if not isinstance(gcol_gp, exp.Column) or isinstance(gcol_gp.this, exp.Star):
        return False
    return bool(repairs_v2._GROUPBY_DISPLAY_NAME_RE.match(gcol_gp.name or ''))


_NONEMPTY_OB_SUM_MOST_TIMES_RE = re.compile(
    r'\b(most\s+(?:times|often|frequently|commonly|popular)|ordered\s+most|most\s+ordered)\b',
    re.I,
)


def _detect_nonempty_risky_trigger(
    sql: str,
    original: str,
    question: str,
    example: dict[str, Any] | None = None,
    allow_v6: bool = False,
) -> str | None:
    """Detect high-precision semantic risk patterns on non-empty public-DB passing queries."""
    if not sql:
        return None
    tree = sql_canon.parse_query(sql)
    if tree is None:
        return None
    feats = sql_canon.extract_ast_features(tree)
    wants_distinct = bool(re.search(r'\b(distinct|unique|different)\b', question, re.I))
    if feats['has_distinct'] and (not wants_distinct) and (not feats['has_left_join']):
        orig_feats = sql_canon.extract_ast_features(original) if original else {'has_distinct': False}
        if not orig_feats['has_distinct']:
            return 'spur_distinct'
    if (
        re.search(r'ORDER\s+BY\s+SUM\s*\(', sql.upper())
        and _NONEMPTY_OB_SUM_MOST_TIMES_RE.search(question)
    ):
        return 'ob_sum_most_times'
    if allow_v6:
        if not wants_distinct and re.search(r'ORDER\s+BY\s+COUNT\s*\(\s*DISTINCT\b', sql, re.I):
            return 'ob_count_distinct_nocue'
        if (
            isinstance(tree, exp.Select)
            and feats['join_count'] >= 1
            and tree.args.get('limit') is not None
            and tree.args.get('where') is not None
            and any(
                isinstance(n, exp.EQ)
                and isinstance(n.expression, (exp.Subquery, exp.Select))
                and any(isinstance(ag, (exp.Max, exp.Min)) for ag in n.expression.find_all(exp.AggFunc))
                for n in tree.args['where'].find_all(exp.EQ)
            )
        ):
            return 'eq_subq_maxmin_join_lim1'
        ex_cols = list((example or {}).get('columns') or [])
        if (
            ex_cols == ['count(*)']
            and isinstance(tree, exp.Select)
            and len(tree.expressions) == 1
            and feats['join_count'] == 0
            and not wants_distinct
        ):
            c0 = tree.expressions[0].unalias()
            if isinstance(c0, exp.Count) and isinstance(c0.this, exp.Distinct):
                return 'excol_count_star_vs_single_distinct'
    return None


LLM_TRIGGER_MODES = (
    'fail_only',
    'fail_uninformative',
    'fail_uninformative_ties',
    'fail_uninformative_risky',
)


class QueryMendAgent:
    def __init__(
        self,
        use_hints=True,
        local_repairs=True,
        projection_repairs=False,
        conservative_distinct=False,
        schema_repairs=False,
        fk=False,
        grouped=False,
        early=False,
        memo=False,
        count_repair=False,
        # v2 controller switches
        v2=False,
        canon_dedup=False,
        empty_fp_defense=False,
        empty_col_align=False,
        schema_fp_check=False,
        feedback_scheduler=False,
        value_probes=False,
        compose_repairs=False,
        left_to_inner=False,
        order_align=False,
        numeral_boundary=False,
        use_reranker=False,
        v2_heuristic_select=False,
        reranker_model_path=None,
        # v3 Phase 3 switches (all default False so v2.json stays 100% reproducible)
        repair_suspicious_joins=False,
        probe_priority=False,
        schema_on_col_mismatch=False,
        empty_casefold_refine=False,
        # v4 switches (all default False so v3.json stays 100% reproducible)
        all_any_rewrite=False,
        pub_fail_ast_v4=False,
        pass_numeral_boundary=False,
        unblock_empty_zero_repair=False,
        fix_casefold_probes_v4=False,
        # v5 switches (all default False so v4.json stays 100% reproducible)
        lexical_col_sub_v5=False,
        alpha_order_fk_v5=False,
        groupby_name_to_pk_v6=False,
        # v6 high-precision switches (all default False so v5 stays 100% reproducible)
        hallucinated_filter_v6=False,
        proj_on_high_vote_hint_v6=False,
        avg_sum_unused_join_to_in_v6=False,
        not_exists_outer_pred_fix_v6=False,
        most_groupby_sum_pub_fail_v6=False,
        single_tbl_swap_pub_fail_v6=False,
        stage6_count_star_lex_v6=False,
        drop_unment_leaf_count_join_v6=False,
        both_exists_to_intersect_v6=False,
        # v7 switches (all default False so v3..v6 stay 100% reproducible)
        or_and_precedence_v7=False,
        in_subq_fk_col_fix_v7=False,
        groupby_to_in_subq_v7=False,
        in_scope_lit_swap_v7=False,
        stage6_is_not_null_nocue_v7=False,
        stage6_both_intersect_v7=False,
        stage6_uninf_or_union_v7=False,
        skip_misaligned_parent_v7=False,
        # optional offline live-LLM / LoRA switches (strictly OFF in CPU configs)
        use_llm=False,
        llm_use_retrieve=False,
        llm_max_generations=2,
        llm_uninf_max_generations=None,
        llm_max_new_tokens=512,
        llm_base_model=None,
        llm_adapter_dir=None,
        llm_trace_log_path=None,
        llm_dtype="auto",
        llm_device="auto",
        cpu_threads=4,
        llm_trigger_mode="fail_only",
        llm_seeded_retry=True,
        llm_vote_bonus=True,
        llm_schema_autofix=False,
        llm_nonempty_risky_verify=False,
        llm_nonempty_risky_v6=False,
        llm_uninf_verify_override_v6=False,
        llm_uninf_spur_distinct_verify=False,
        llm_generator=None,
        **experiments,
    ):
        self.experiments = [name for name, enabled in experiments.items() if enabled]
        self.v2 = bool(v2)
        self.canon_dedup = bool(canon_dedup)
        self.empty_fp_defense = bool(empty_fp_defense)
        self.empty_col_align = bool(empty_col_align)
        self.schema_fp_check = bool(schema_fp_check)
        self.feedback_scheduler = bool(feedback_scheduler)
        self.value_probes = bool(value_probes)
        self.compose_repairs = bool(compose_repairs)
        self.left_to_inner = bool(left_to_inner)
        self.order_align = bool(order_align)
        self.numeral_boundary = bool(numeral_boundary)
        self.use_reranker = bool(use_reranker)
        self.v2_heuristic_select = bool(v2_heuristic_select)
        self.reranker_model_path = reranker_model_path
        self.repair_suspicious_joins = bool(repair_suspicious_joins)
        self.probe_priority = bool(probe_priority)
        self.schema_on_col_mismatch = bool(schema_on_col_mismatch)
        self.empty_casefold_refine = bool(empty_casefold_refine)
        self.all_any_rewrite = bool(all_any_rewrite)
        self.pub_fail_ast_v4 = bool(pub_fail_ast_v4)
        self.pass_numeral_boundary = bool(pass_numeral_boundary)
        self.unblock_empty_zero_repair = bool(unblock_empty_zero_repair)
        self.fix_casefold_probes_v4 = bool(fix_casefold_probes_v4)
        self.lexical_col_sub_v5 = bool(lexical_col_sub_v5)
        self.alpha_order_fk_v5 = bool(alpha_order_fk_v5)
        self.groupby_name_to_pk_v6 = bool(groupby_name_to_pk_v6)
        self.hallucinated_filter_v6 = bool(hallucinated_filter_v6)
        self.proj_on_high_vote_hint_v6 = bool(proj_on_high_vote_hint_v6)
        self.avg_sum_unused_join_to_in_v6 = bool(avg_sum_unused_join_to_in_v6)
        self.not_exists_outer_pred_fix_v6 = bool(not_exists_outer_pred_fix_v6)
        self.most_groupby_sum_pub_fail_v6 = bool(most_groupby_sum_pub_fail_v6)
        self.single_tbl_swap_pub_fail_v6 = bool(single_tbl_swap_pub_fail_v6)
        self.stage6_count_star_lex_v6 = bool(stage6_count_star_lex_v6)
        self.drop_unment_leaf_count_join_v6 = bool(drop_unment_leaf_count_join_v6)
        self.both_exists_to_intersect_v6 = bool(both_exists_to_intersect_v6)

        self.use_llm = bool(use_llm)
        self.llm_use_retrieve = bool(llm_use_retrieve)
        self.llm_max_generations = llm_max_generations
        self.llm_uninf_max_generations = (
            None if llm_uninf_max_generations is None else int(llm_uninf_max_generations)
        )
        self.llm_max_new_tokens = llm_max_new_tokens
        self.llm_base_model = llm_base_model
        self.llm_adapter_dir = llm_adapter_dir
        self.llm_trace_log_path = llm_trace_log_path
        self.llm_dtype = "auto" if llm_dtype is None else str(llm_dtype)
        self.llm_device = "auto" if llm_device is None else str(llm_device)
        self.cpu_threads = 4 if cpu_threads is None else int(cpu_threads)
        if llm_trigger_mode not in LLM_TRIGGER_MODES:
            raise ValueError(f"Unsupported llm_trigger_mode: {llm_trigger_mode!r}")
        self.llm_trigger_mode = llm_trigger_mode
        self.llm_seeded_retry = bool(llm_seeded_retry)
        self.llm_vote_bonus = bool(llm_vote_bonus)
        self.llm_schema_autofix = bool(llm_schema_autofix)
        self.llm_nonempty_risky_verify = bool(llm_nonempty_risky_verify)
        self.llm_nonempty_risky_v6 = bool(llm_nonempty_risky_v6)
        self.llm_uninf_verify_override_v6 = bool(llm_uninf_verify_override_v6)
        self.llm_uninf_spur_distinct_verify = bool(llm_uninf_spur_distinct_verify)
        self.or_and_precedence_v7 = bool(or_and_precedence_v7)
        self.in_subq_fk_col_fix_v7 = bool(in_subq_fk_col_fix_v7)
        self.groupby_to_in_subq_v7 = bool(groupby_to_in_subq_v7)
        self.in_scope_lit_swap_v7 = bool(in_scope_lit_swap_v7)
        self.stage6_is_not_null_nocue_v7 = bool(stage6_is_not_null_nocue_v7)
        self.stage6_both_intersect_v7 = bool(stage6_both_intersect_v7)
        self.stage6_uninf_or_union_v7 = bool(stage6_uninf_or_union_v7)
        self.skip_misaligned_parent_v7 = bool(skip_misaligned_parent_v7)
        self._llm_generator = llm_generator
        self._llm_client = None

        key_fn = sql_canon.canonical_identity if (self.v2 and self.canon_dedup) else identity
        self.key = lru_cache(maxsize=128)(key_fn) if (memo or self.v2) else key_fn
        self.count_repair = count_repair
        self.fk, self.grouped, self.early = fk, grouped, early
        self.schema_repairs = schema_repairs
        self.use_hints = use_hints
        self.local_repairs = local_repairs
        self.projection_repairs = projection_repairs
        self.conservative_distinct = conservative_distinct

        # Episode-local tracking (for probe mapping, hop tracking, and LLM state).
        self._probe_meta: dict[str, dict[str, Any]] = {}
        self._source_hops: dict[str, int] = {}
        self._inherited_votes: dict[str, int] = {}
        self._empty_aligned_keys: set[str] = set()
        self._empty_casefold_parents: dict[str, str] = {}
        self._numeral_boundary_parents: dict[str, str] = {}
        self._alpha_order_parents: dict[str, str] = {}
        self._hallucinated_filter_parents: dict[str, str] = {}
        self._groupby_pk_parents: dict[str, str] = {}
        self._avg_sum_in_parents: dict[str, str] = {}
        self._not_exists_except_parents: dict[str, str] = {}
        self._unment_leaf_count_parents: dict[str, str] = {}
        self._both_exists_intersect_parents: dict[str, str] = {}
        self._n2_unchecked_hint_keys: set[str] = set()
        self._llm_failed_attempts: list[dict[str, Any]] = []
        self._llm_verified_keys: set[str] = set()
        self._llm_new_keys: set[str] = set()
        self._llm_new_pass_keys: set[str] = set()
        self._llm_autofix_raw: dict[str, tuple[str, str]] = {}
        self._llm_autofix_recorded: set[str] = set()
        self._llm_retry_count = 0
        self._stage5_schema_requested = False
        self._llm_nonempty_verify_done = False
        self._llm_nonempty_override_keys: set[str] = set()

    def act(self, observation):
        if self.v2:
            return self._act_v2(observation)
        return self._act_v1(observation)

    # ------------------------------------------------------------------
    # Legacy v1 act (preserved verbatim for full / freqdiff parity)
    # ------------------------------------------------------------------
    def _act_v1(self, observation):
        original = observation['issue_sql']
        history = observation['history']
        if not history and observation['remaining']:
            return {'tool': 'check', 'sql': original}

        checked = [event for event in history if event['tool'] == 'check']
        seen = {self.key(event['sql']) for event in checked}
        hints = next((event['observation'] for event in history
                      if event['tool'] == 'repair_hint'), None)
        if self.use_hints and hints is None and observation['remaining']:
            return {'tool': 'repair_hint'}

        suggestions = [sql for sql in (hints or []) if parse_query(sql) is not None]
        votes = Counter(self.key(sql) for sql in suggestions)
        candidates = list(dict.fromkeys(suggestions))
        candidates.sort(key=lambda sql: -votes[self.key(sql)])
        if self.early:
            for sql in candidates:
                match = next((e for e in checked if self.key(e['sql']) == self.key(sql)), None)
                if match is None:
                    break
                if match['observation'].get('matches_example'):
                    candidates = []
                    break
        if observation['remaining']:
            for sql in candidates:
                if self.key(sql) not in seen:
                    return {'tool': 'check', 'sql': sql}

        passed = [event for event in checked if event['observation'].get('matches_example')]
        if not passed and self.local_repairs and observation['remaining']:
            sources = sorted(checked, key=lambda e: not e['observation'].get('ok'))
            for event in sources:
                if event['sql'] != original and event['sql'] not in candidates:
                    continue
                for sql in variants(event['sql'], observation.get('ordered', False)):
                    if self.key(sql) not in seen:
                        return {'tool': 'check', 'sql': sql}

        if not passed and self.projection_repairs and observation['remaining']:
            for event in checked:
                if (event['observation'].get('ok') and
                        (event['sql'] == original or event['sql'] in candidates)):
                    for sql in projection_variants(event['sql'], observation['example'], self.grouped):
                        if self.key(sql) not in seen:
                            return {'tool': 'check', 'sql': sql}

        if self.schema_repairs and not passed and observation['remaining']:
            schema = next((e['observation'] for e in history if e['tool'] == 'schema'), None)
            for event in reversed(checked):
                error = event['observation'].get('error') or {}
                match = re.fullmatch(r'no such column: ([\w.]+)', error.get('message', ''))
                if not match:
                    continue
                if schema is None:
                    if observation['remaining'] >= 2:
                        return {'tool': 'schema'}
                    break
                for sql in column_repairs(event['sql'], match[1], schema, self.fk):
                    if self.key(sql) not in seen:
                        return {'tool': 'check', 'sql': sql}

        if self.count_repair and not passed and observation['remaining']:
            question = observation['task']['question']
            wants_distinct = bool(re.search(r'\b(distinct|unique|different)\b', question, re.I))
            for event in checked:
                if not event['observation'].get('ok'):
                    continue
                tree = parse_query(event['sql'])
                if not isinstance(tree, exp.Select):
                    continue
                counts = list(tree.find_all(exp.Count))
                if len(counts) != 1:
                    continue
                arg = counts[0].this
                if wants_distinct and isinstance(arg, exp.Column):
                    counts[0].set('this', exp.Distinct(expressions=[arg.copy()]))
                elif not wants_distinct and isinstance(arg, exp.Distinct) and len(arg.expressions) == 1:
                    counts[0].set('this', arg.expressions[0].copy())
                else:
                    continue
                sql = tree.sql(dialect='sqlite')
                if self.key(sql) not in seen:
                    return {'tool': 'check', 'sql': sql}

        if self.experiments and not passed and observation['remaining']:
            for event in checked:
                if not event['observation'].get('ok') or event['sql'] not in [original, *suggestions]:
                    continue
                for mode in self.experiments:
                    if mode == 'keepjoin':
                        continue
                    for sql in semantic_variants(event['sql'], mode, observation['example'], observation['task']['question']):
                        if self.key(sql) not in seen and len(sql.encode()) <= 16000:
                            return {'tool': 'check', 'sql': sql}

        pool = passed or [event for event in checked if event['observation'].get('ok')]
        if pool:
            best = max(pool, key=lambda e: (votes[self.key(e['sql'])], e['sql'] == original))
            if (self.conservative_distinct and passed and best['sql'] != original
                    and any(event['sql'] == original for event in passed)
                    and not re.search(r'\b(distinct|unique|different)\b', observation['task']['question'], re.I)):
                tree = parse_query(best['sql'])
                if isinstance(tree, exp.Select) and tree.args.get('distinct'):
                    tree.set('distinct', None)
                    if tree.sql(dialect='sqlite') == self.key(original):
                        return {'tool': 'submit', 'sql': original}
            if ('keepjoin' in self.experiments and best['sql'] != original
                    and any(e['sql'] == original for e in passed)):
                form = single_table_form(original)
                if form and any(single_table_form(sql) == form for sql in
                                semantic_variants(best['sql'], 'jointrim', {}, '')):
                    return {'tool': 'submit', 'sql': original}
            return {'tool': 'submit', 'sql': best['sql']}
        return {'tool': 'submit', 'sql': original}

    # ------------------------------------------------------------------
    # v2 feedback-driven controller
    # ------------------------------------------------------------------
    def _ensure_llm_client(self, task_id: str | None):
        if self._llm_client is not None:
            return self._llm_client
        llm_mod = _load_sibling_module("llm_backend", optional=True)
        if llm_mod is None:
            return None
        cfg = llm_mod.LLMConfig(
            enabled=(self._llm_generator is None),
            base_model=self.llm_base_model,
            adapter_dir=self.llm_adapter_dir,
            max_generations=self.llm_max_generations,
            max_new_tokens=self.llm_max_new_tokens,
            device=self.llm_device,
            dtype=self.llm_dtype,
            cpu_threads=self.cpu_threads,
            trace_log_path=self.llm_trace_log_path,
        )
        backend = llm_mod.get_shared_backend(cfg, generator=self._llm_generator)
        self._llm_client = backend.start_episode(task_id=task_id)
        return self._llm_client

    def _act_v2(self, observation):
        original = observation['issue_sql']
        question = observation['task']['question']
        task_id = observation['task'].get('id')
        example = observation.get('example') or {}
        ordered = bool(observation.get('ordered', False))
        remaining = observation['remaining']
        history = observation['history']

        # Call 1: always check exact original issue_sql first (protocol requirement before repair_hint).
        if not history and remaining:
            self._source_hops[self.key(original)] = 0
            return {'tool': 'check', 'sql': original}

        checked = [e for e in history if e['tool'] == 'check']
        executed = [e for e in history if e['tool'] == 'execute']
        hints = next((e['observation'] for e in history if e['tool'] == 'repair_hint'), None)
        schema = next((e['observation'] for e in history if e['tool'] == 'schema'), None)
        retrieved = next((e['observation'] for e in history if e['tool'] == 'retrieve'), None)
        catalog = schema_validator.SchemaCatalog(schema) if schema is not None else None

        # Call 2: fetch repair hints if enabled.
        if self.use_hints and hints is None and remaining:
            return {'tool': 'repair_hint'}

        exact_checked = {e['sql'] for e in checked}
        exact_executed = {e['sql'] for e in executed}
        seen_canon = {self.key(e['sql']) for e in checked}

        def _can_check(sql: str) -> bool:
            if not sql or sql in exact_checked:
                return False
            if sql_canon.parse_query(sql) is None:
                return False
            if self.key(sql) in seen_canon:
                return False
            return True

        def _eff_votes(ck: str) -> int:
            return max(votes[ck], self._inherited_votes.get(ck, 0))

        def _emit_check(
            sql: str,
            hops: int = 1,
            parent_sql: str | None = None,
            inherit_votes: bool = False,
        ) -> dict[str, Any]:
            ckey = self.key(sql)
            if ckey not in self._source_hops:
                self._source_hops[ckey] = hops
            if inherit_votes and parent_sql is not None:
                pkey = self.key(parent_sql)
                self._inherited_votes[ckey] = max(
                    self._inherited_votes.get(ckey, 0), _eff_votes(pkey)
                )
            return {'tool': 'check', 'sql': sql}

        # Validate and canonical-vote hints.
        raw_valid_hints = [s for s in (hints or []) if sql_canon.parse_query(s) is not None]
        alt_all_any_hints: list[str] = []
        if self.all_any_rewrite:
            valid_hints: list[str] = []
            for s in raw_valid_hints:
                t_hint = sql_canon.parse_query(s)
                if t_hint is not None and any(
                    isinstance(n, (exp.All, exp.Any)) for n in t_hint.walk()
                ):
                    rw = repairs_v2.repair_all_any_subquery(s, question=question)
                    if rw:
                        valid_hints.append(rw[0])
                        alt_all_any_hints.extend(rw[1:])
                        continue
                valid_hints.append(s)
        else:
            valid_hints = raw_valid_hints
        votes = Counter(self.key(s) for s in valid_hints)
        total_hint_votes = len(valid_hints)
        hint_canon_keys = set(votes.keys())
        orig_key = self.key(original)
        self._source_hops.setdefault(orig_key, 0)
        for hk in hint_canon_keys:
            self._source_hops.setdefault(hk, 0)

        # Deduplicate hints by canonical key (preserving first representative per equivalence class).
        unique_hints: list[str] = []
        seen_hint_keys: set[str] = set()
        for s in valid_hints:
            ck = self.key(s)
            if ck not in seen_hint_keys:
                seen_hint_keys.add(ck)
                unique_hints.append(s)
        unique_hints.sort(key=lambda s: -votes[self.key(s)])

        # Inspect example informativeness (empty or [[0]]).
        ex_probe_diff = repairs_v2.classify_feedback_diff(
            checked[0]['observation'] if checked else {},
            example,
            ordered=ordered,
            sql=original,
        )
        uninformative_example = ex_probe_diff['empty_pub_fp_risk']
        example_is_empty = ex_probe_diff['example_is_empty']

        # Smart early stop on hints:
        # On uninformative (empty/[[0]]) examples with empty_fp_defense=True, do NOT early-stop
        # unless a high-consensus (>=3 votes) candidate already passed cleanly with no defects.
        hint_queue = list(unique_hints)
        if self.early and hint_queue:
            for sql in hint_queue:
                match = next((e for e in checked if self.key(e['sql']) == self.key(sql)), None)
                if match is None:
                    break
                if match['observation'].get('matches_example'):
                    if not self.empty_fp_defense:
                        hint_queue = []
                        break
                    has_defect = _has_example_defect(
                        match['sql'], match['observation'], example, ordered, catalog
                    )
                    if not uninformative_example and not has_defect:
                        hint_queue = []
                        break
                    if (
                        uninformative_example
                        and not has_defect
                        and votes[self.key(match['sql'])] >= 3
                        and not sql_canon.extract_ast_features(match['sql'])['has_left_join']
                    ):
                        hint_queue = []
                        break
                    break

        if remaining:
            for sql in hint_queue:
                if _can_check(sql):
                    return _emit_check(sql, hops=0)

        passed = [e for e in checked if e['observation'].get('matches_example')]

        # ------------------------------------------------------------------
        # Stage 3: Public-FP Defense when `passed` is non-empty
        # ------------------------------------------------------------------
        if passed and remaining and not self._stage5_schema_requested:
            # 3a. Empty-public column-order alignment (+3/-0 verified on train!).
            if self.empty_col_align and example_is_empty:
                ordered_passed = sorted(
                    passed,
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                for ev in ordered_passed:
                    aligned = repairs_v2.align_empty_public_projection(ev['sql'], example)
                    if aligned and _can_check(aligned):
                        ak = self.key(aligned)
                        self._inherited_votes[ak] = max(
                            self._inherited_votes.get(ak, 0), _eff_votes(self.key(ev['sql']))
                        )
                        self._empty_aligned_keys.add(ak)
                        return _emit_check(aligned, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # 3b. Schema inspection for FP defense on uninformative (empty/[[0]]) passing candidates.
            if self.schema_fp_check and schema is None and remaining >= 1:
                distinct_passed_keys = {self.key(e['sql']) for e in passed}
                any_join_in_passed = any(
                    sql_canon.extract_ast_features(e['sql'])['join_count'] > 0 for e in passed
                )
                # When only 1 distinct passing candidate exists, we need >=2 remaining calls
                # (1 for schema + >=1 for repair); >=1 suffices when >=2 distinct passing candidates tie.
                need_schema_for_fp = uninformative_example and (
                    len(distinct_passed_keys) >= 2 or (any_join_in_passed and remaining >= 2)
                )
                if (
                    not need_schema_for_fp
                    and self.unblock_empty_zero_repair
                    and uninformative_example
                    and remaining >= 2
                    and all(_eff_votes(self.key(e['sql'])) == 0 for e in passed)
                    and any(
                        not e['observation'].get('ok')
                        and _eff_votes(self.key(e['sql'])) > 0
                        and repairs_v2.classify_feedback_diff(e['observation'], example)['error_kind']
                        in ('ambiguous_column', 'no_such_column', 'no_such_table')
                        for e in checked
                    )
                ):
                    need_schema_for_fp = True
                if need_schema_for_fp:
                    return {'tool': 'schema'}

            # 3b2. v4: Unblock schema repair on failing high-vote hints & high-vote LEFT->INNER
            # when `passed` on uninformative (empty/[[0]]) public DB came ONLY from 0-vote candidates.
            if (
                self.unblock_empty_zero_repair
                and uninformative_example
                and all(_eff_votes(self.key(e['sql'])) == 0 for e in passed)
            ):
                has_ok_hint_derived = any(
                    e['observation'].get('ok') and _eff_votes(self.key(e['sql'])) > 0
                    for e in checked
                )
                if not has_ok_hint_derived and self.schema_repairs and catalog is not None:
                    err_hints = [
                        e for e in checked
                        if not e['observation'].get('ok')
                        and _eff_votes(self.key(e['sql'])) > 0
                        and repairs_v2.classify_feedback_diff(e['observation'], example)['error_kind']
                        in ('ambiguous_column', 'no_such_column', 'no_such_table')
                    ]
                    err_hints.sort(key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] == original))
                    for ev in err_hints:
                        ev_key = self.key(ev['sql'])
                        err_msg = (ev['observation'].get('error') or {}).get('message', '')
                        reps = schema_validator.repair_schema_error(
                            ev['sql'],
                            err_msg,
                            catalog,
                            question=question,
                            example=example,
                            allow_fk=self.fk,
                        )
                        for cand in reps[:2]:
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(ev_key, 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )
                if self.left_to_inner:
                    left_fail_hints = [
                        e for e in checked
                        if e['observation'].get('ok')
                        and not e['observation'].get('matches_example')
                        and _eff_votes(self.key(e['sql'])) >= 2
                        and sql_canon.extract_ast_features(e['sql'])['has_left_join']
                    ]
                    left_fail_hints.sort(key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] == original))
                    for ev in left_fail_hints:
                        ev_key = self.key(ev['sql'])
                        for cand in repairs_v2.repair_left_to_inner_join(ev['sql']):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(ev_key, 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

            # 3c. Repair spurious ORDER BY on passing candidates if NONE is ordered-clean yet.
            if self.order_align and not ordered:
                any_clean_ob = any(
                    not (
                        sql_canon.extract_ast_features(e['sql'])['has_order_by']
                        and not sql_canon.extract_ast_features(e['sql'])['has_limit']
                    )
                    for e in passed
                )
                if not any_clean_ob:
                    for ev in passed:
                        for cand in repairs_v2.repair_order_by(ev['sql'], ordered=False, question=question):
                            if _can_check(cand):
                                ck = self.key(cand)
                                self._inherited_votes[ck] = max(
                                    self._inherited_votes.get(ck, 0), _eff_votes(self.key(ev['sql']))
                                )
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # 3e. P0: On empty-pub where ALL passing candidates have a suspicious non-FK / type-mismatch join,
            # try FK-guided suspicious-join repair (1-hop key rewrite or 2-hop junction insertion)!
            if self.repair_suspicious_joins and uninformative_example and catalog is not None and remaining >= 1:
                all_suspicious = all(
                    (
                        schema_validator.validate_sql_against_schema(e['sql'], catalog)['counts']['suspicious_non_fk_join'] > 0
                        or schema_validator.validate_sql_against_schema(e['sql'], catalog)['counts']['type_incompatible_join'] > 0
                    )
                    for e in passed
                )
                if all_suspicious:
                    ordered_passed = sorted(
                        passed,
                        key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                    )
                    for ev in ordered_passed:
                        for cand in schema_validator.repair_suspicious_join(
                            ev['sql'], catalog, question=question, max_hops=2
                        )[:2]:
                            if _can_check(cand):
                                ck = self.key(cand)
                                self._inherited_votes[ck] = max(
                                    self._inherited_votes.get(ck, 0), _eff_votes(self.key(ev['sql']))
                                )
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # 3f. P3: Empty/zero-public string `LOWER()` refinement (verified 0 regressions on train+val).
            _cf_uninf_3f = uninformative_example if self.fix_casefold_probes_v4 else example_is_empty
            if self.empty_casefold_refine and _cf_uninf_3f and remaining >= 1 and not self._empty_casefold_parents:
                def _clean_pass_key(e: dict[str, Any]) -> tuple[int, int, bool]:
                    bad = 0
                    if catalog is not None:
                        c = schema_validator.validate_sql_against_schema(e['sql'], catalog)['counts']
                        bad = c['tautology_join'] + c['type_incompatible_join'] + c['suspicious_non_fk_join']
                    return (bad, -_eff_votes(self.key(e['sql'])), e['sql'] != original)

                ordered_passed = sorted(passed, key=_clean_pass_key)
                for ev in ordered_passed:
                    ev_key = self.key(ev['sql'])
                    if ev_key in self._empty_casefold_parents:
                        continue
                    if (
                        self.skip_misaligned_parent_v7
                        and example_is_empty
                        and self._empty_aligned_keys
                    ):
                        al_ev = repairs_v2.align_empty_public_projection(ev['sql'], example)
                        if al_ev and self.key(al_ev) in self._empty_aligned_keys:
                            continue
                    cf_list = repairs_v2.casefold_repairs(ev['sql'])
                    if cf_list and _can_check(cf_list[0]):
                        ck = self.key(cf_list[0])
                        self._inherited_votes[ck] = max(
                            self._inherited_votes.get(ck, 0), _eff_votes(ev_key)
                        )
                        self._empty_casefold_parents[ck] = ev_key
                        return _emit_check(cf_list[0], hops=self._source_hops.get(ev_key, 0) + 1)

            # 3g. On empty-pub where ALL passing candidates have a LEFT JOIN:
            if self.empty_fp_defense and uninformative_example and remaining >= 1:
                all_have_left = all(sql_canon.extract_ast_features(e['sql'])['has_left_join'] for e in passed)
                if self.left_to_inner and all_have_left:
                    for ev in passed:
                        for cand in repairs_v2.repair_left_to_inner_join(ev['sql']):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # 3h. v4: Exact numeral boundary (`>= N` -> `= N`) on passing queries when question has no range cue.
            if self.pass_numeral_boundary and not repairs_v2._question_has_range_cue(question):
                ordered_passed = sorted(
                    passed,
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                for ev in ordered_passed:
                    ev_key = self.key(ev['sql'])
                    for cand in repairs_v2.repair_numeral_boundary(ev['sql'], question=question):
                        if _can_check(cand):
                            ck = self.key(cand)
                            self._numeral_boundary_parents[ck] = ev_key
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(ev_key, 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )

            # 3i. v5: Alphabetical/lexicographical ORDER BY *_id/PK/FK -> referenced descriptive text col.
            if (
                self.alpha_order_fk_v5
                and not self._alpha_order_parents
                and re.search(r'\b(alphabetical|lexicographical|alphabetically)\b', question, re.I)
            ):
                def _has_key_order_by(sql_str: str) -> bool:
                    t_ord = sql_canon.parse_query(sql_str)
                    if not isinstance(t_ord, exp.Select) or t_ord.args.get('order') is None:
                        return False
                    for item in t_ord.args['order'].expressions:
                        inner = item.this
                        if isinstance(inner, exp.Column) and not isinstance(inner.this, exp.Star):
                            low = inner.name.casefold()
                            if (
                                low == 'id'
                                or low.endswith('_id')
                                or schema_validator._looks_like_key_col(inner.name)
                            ):
                                return True
                    return False

                ordered_passed_alpha = sorted(
                    (e for e in passed if _has_key_order_by(e['sql'])),
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                if ordered_passed_alpha:
                    if schema is None and remaining >= 2:
                        return {'tool': 'schema'}
                    if catalog is not None:
                        for ev in ordered_passed_alpha:
                            ev_key = self.key(ev['sql'])
                            for cand in repairs_v2.repair_alpha_order_fk(
                                ev['sql'], catalog, question=question, ordered=ordered
                            ):
                                if _can_check(cand):
                                    ck = self.key(cand)
                                    self._alpha_order_parents[ck] = ev_key
                                    return _emit_check(
                                        cand,
                                        hops=self._source_hops.get(ev_key, 0) + 1,
                                        parent_sql=ev['sql'],
                                        inherit_votes=True,
                                    )

            # 3k. v6: Refine `GROUP BY joined_entity.name/title` -> `GROUP BY joined_entity.PK`.
            if self.groupby_name_to_pk_v6 and not self._groupby_pk_parents and remaining >= 1:
                name_grp_passed = sorted(
                    (e for e in passed if _has_joined_name_groupby(e['sql'])),
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                if name_grp_passed:
                    if schema is None and remaining >= 2:
                        return {'tool': 'schema'}
                    if catalog is not None:
                        for ev in name_grp_passed:
                            ev_key = self.key(ev['sql'])
                            for cand in repairs_v2.repair_groupby_name_to_pk(ev['sql'], catalog):
                                if _can_check(cand):
                                    ck = self.key(cand)
                                    self._groupby_pk_parents[ck] = ev_key
                                    return _emit_check(
                                        cand,
                                        hops=self._source_hops.get(ev_key, 0) + 1,
                                        parent_sql=ev['sql'],
                                        inherit_votes=True,
                                    )

            # 3l. v6: Hallucinated filter stripping (`col = 'Lit'` / unmentioned `col = TRUE/FALSE` + contaminated alias + multi-hop jointrim).
            if (
                self.hallucinated_filter_v6
                and uninformative_example
                and remaining >= 1
                and not self._hallucinated_filter_parents
            ):
                ordered_passed_hf6 = sorted(
                    passed,
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                for ev in ordered_passed_hf6:
                    ev_key = self.key(ev['sql'])
                    cands_hf6 = repairs_v2.repair_hallucinated_filter(
                        ev['sql'],
                        question=question,
                        schema=catalog,
                        include_unmentioned_bool=True,
                        drop_contaminated_alias_preds=True,
                        jointrim_hops=3,
                    )
                    if cands_hf6:
                        if schema is None and sql_canon.extract_ast_features(ev['sql'])['join_count'] >= 1 and remaining >= 2:
                            return {'tool': 'schema'}
                        for cand in cands_hf6:
                            if _can_check(cand):
                                ck = self.key(cand)
                                self._hallucinated_filter_parents[ck] = ev_key
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(ev_key, 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

            # 3m. v6: Rewrite `AVG/SUM(T1.col) FROM T1 JOIN T2` (T2 unused outside ON) -> `IN (SELECT k2 FROM T2)`.
            if self.avg_sum_unused_join_to_in_v6 and not self._avg_sum_in_parents and remaining >= 1:
                ordered_passed_as = sorted(
                    passed,
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                for ev in ordered_passed_as:
                    ev_key = self.key(ev['sql'])
                    for cand in repairs_v2.repair_avg_sum_unused_join_to_in(ev['sql'], schema=catalog):
                        if _can_check(cand):
                            ck = self.key(cand)
                            self._avg_sum_in_parents[ck] = ev_key
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(ev_key, 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )

            # 3n. v6: Rewrite `NOT EXISTS (... outer_pred)` -> `T1 EXCEPT T1 WHERE outer_pred`.
            if self.not_exists_outer_pred_fix_v6 and not self._not_exists_except_parents and remaining >= 1:
                ordered_passed_ne = sorted(
                    passed,
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                for ev in ordered_passed_ne:
                    ev_key = self.key(ev['sql'])
                    for cand in repairs_v2.repair_not_exists_outer_pred(ev['sql']):
                        if _can_check(cand):
                            ck = self.key(cand)
                            self._not_exists_except_parents[ck] = ev_key
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(ev_key, 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )

            # 3o. v6: When weak passed exists (`max_p_votes < 3`) and a high-vote (>=3) hint
            #     matched row_count with wider columns, project-repair that high-vote hint.
            if self.proj_on_high_vote_hint_v6 and remaining >= 1:
                ex_rows_3o = list(example.get('rows') or [])
                ex_cols_3o = list(example.get('columns') or [])
                if ex_rows_3o and ex_cols_3o:
                    max_p_votes_3o = max(_eff_votes(self.key(e['sql'])) for e in passed)
                    high_hint_evs = [
                        e for e in checked
                        if not e['observation'].get('matches_example')
                        and e['observation'].get('ok')
                        and votes[self.key(e['sql'])] >= 3
                        and votes[self.key(e['sql'])] > max_p_votes_3o
                        and (e['observation'].get('row_count') or 0) == len(ex_rows_3o)
                        and len(e['observation'].get('columns') or []) > len(ex_cols_3o)
                    ]
                    high_hint_evs.sort(key=lambda e: (-votes[self.key(e['sql'])], e['sql'] != original))
                    for h_ev in high_hint_evs:
                        for cand in repairs_v2.repair_projection_by_example(
                            h_ev['sql'],
                            example,
                            schema=catalog,
                            grouped=self.grouped,
                            feedback=h_ev['observation'],
                            ordered=ordered,
                        ):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(h_ev['sql']), 0) + 1,
                                    parent_sql=h_ev['sql'],
                                    inherit_votes=True,
                                )

            # 3p. v6: Drop unmentioned leaf JOIN on 2+-join COUNT(leaf.col) empty/uninf passes when col exists on parent.
            if (
                self.drop_unment_leaf_count_join_v6
                and uninformative_example
                and not self._unment_leaf_count_parents
                and remaining >= 1
            ):
                def _needs_leaf_count_trim_schema(sql_str: str) -> bool:
                    t_lc = sql_canon.parse_query(sql_str)
                    if not isinstance(t_lc, exp.Select):
                        return False
                    js = list(t_lc.args.get('joins') or [])
                    if len(js) < 2 or not isinstance(js[-1].this, exp.Table):
                        return False
                    j_al_lc = js[-1].this.alias_or_name.casefold()
                    j_toks_lc = re.findall(r'[a-z]{4,}', (js[-1].this.name or '').lower())
                    q_low_lc = question.lower()
                    if not j_toks_lc or any(tok in q_low_lc or tok.rstrip('s') in q_low_lc for tok in j_toks_lc):
                        return False
                    return any(
                        isinstance(cnt.this, exp.Column)
                        and cnt.this.table
                        and cnt.this.table.casefold() == j_al_lc
                        for expr in t_lc.expressions
                        for cnt in expr.find_all(exp.Count)
                    )

                leaf_count_cands = sorted(
                    (e for e in passed if _needs_leaf_count_trim_schema(e['sql'])),
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                if leaf_count_cands:
                    if schema is None and remaining >= 2:
                        return {'tool': 'schema'}
                    if catalog is not None:
                        for ev in leaf_count_cands:
                            ev_key = self.key(ev['sql'])
                            for cand in repairs_v2.repair_unmentioned_leaf_count_join(
                                ev['sql'], question=question, schema=catalog
                            ):
                                if _can_check(cand):
                                    ck = self.key(cand)
                                    self._unment_leaf_count_parents[ck] = ev_key
                                    return _emit_check(
                                        cand,
                                        hops=self._source_hops.get(ev_key, 0) + 1,
                                        parent_sql=ev['sql'],
                                        inherit_votes=True,
                                    )

            # 3q. v6: Rewrite `both ...` + `col = 'A' AND EXISTS(... col2 = 'B')` -> `INTERSECT` on uninformative passes.
            if (
                self.both_exists_to_intersect_v6
                and uninformative_example
                and not self._both_exists_intersect_parents
                and remaining >= 1
            ):
                ordered_passed_be = sorted(
                    passed,
                    key=lambda e: (-_eff_votes(self.key(e['sql'])), e['sql'] != original),
                )
                for ev in ordered_passed_be:
                    ev_key = self.key(ev['sql'])
                    for cand in repairs_v2.repair_both_exists_to_intersect(
                        ev['sql'], question=question
                    ):
                        if _can_check(cand):
                            ck = self.key(cand)
                            self._both_exists_intersect_parents[ck] = ev_key
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(ev_key, 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )

        # ------------------------------------------------------------------
        # Stage 4: Feedback-Driven Repair Scheduler (when `not passed` OR all empty-pub passes have hard schema defects)
        # ------------------------------------------------------------------
        all_passed_hard_defective = False
        if passed and self.empty_fp_defense and uninformative_example and catalog is not None:
            all_passed_hard_defective = all(
                (
                    schema_validator.validate_sql_against_schema(e['sql'], catalog)['counts']['tautology_join'] > 0
                    or schema_validator.validate_sql_against_schema(e['sql'], catalog)['counts']['type_incompatible_join'] > 0
                    or (
                        self.repair_suspicious_joins
                        and schema_validator.validate_sql_against_schema(e['sql'], catalog)['counts']['suspicious_non_fk_join'] > 0
                    )
                )
                for e in passed
            )

        if (
            (not passed or all_passed_hard_defective)
            and remaining
            and not self._stage5_schema_requested
            and not self._llm_new_keys
        ):
            max_source_hops = 1 if self.compose_repairs else 0
            all_sources = [
                e for e in checked
                if self._source_hops.get(self.key(e['sql']), 99) <= max_source_hops
                and (not all_passed_hard_defective or e not in passed)
            ]
            ex_rc = example.get('row_count', len(example.get('rows') or []))
            ok_sources = [e for e in all_sources if e['observation'].get('ok')]
            if self.probe_priority:
                # P1: prioritize highest-vote ok=True candidate closest to ex_rc ahead of 0-vote issue_sql.
                ok_sources.sort(
                    key=lambda e: (
                        -_eff_votes(self.key(e['sql'])),
                        self._source_hops.get(self.key(e['sql']), 0),
                        abs((e['observation'].get('row_count') or 0) - ex_rc),
                        e['sql'] != original,
                    )
                )
            else:
                ok_sources.sort(
                    key=lambda e: (
                        self._source_hops.get(self.key(e['sql']), 0),
                        -votes[self.key(e['sql'])],
                        abs((e['observation'].get('row_count') or 0) - ex_rc),
                        e['sql'] != original,
                    )
                )
            err_sources = [e for e in all_sources if not e['observation'].get('ok')]
            err_sources.sort(
                key=lambda e: (
                    self._source_hops.get(self.key(e['sql']), 0),
                    -votes[self.key(e['sql'])],
                    e['sql'] == original,
                )
            )

            diffs = {
                id(e): repairs_v2.classify_feedback_diff(e['observation'], example, ordered=ordered, sql=e['sql'])
                for e in all_sources
            }

            def _try_schema_repairs(max_per_event: int = 2) -> dict[str, Any] | None:
                if not self.schema_repairs or not err_sources:
                    return None
                actionable_errs = [
                    ev for ev in err_sources
                    if diffs[id(ev)]['error_kind'] in ('ambiguous_column', 'no_such_column', 'no_such_table')
                ]
                if not actionable_errs:
                    return None
                if schema is None:
                    if remaining >= 2:
                        return {'tool': 'schema'}
                    return None
                for ev in actionable_errs:
                    err_msg = (ev['observation'].get('error') or {}).get('message', '')
                    repairs = schema_validator.repair_schema_error(
                        ev['sql'],
                        err_msg,
                        catalog,
                        question=question,
                        example=example,
                        allow_fk=self.fk,
                        allow_single_table_swap=(self.single_tbl_swap_pub_fail_v6 and not passed),
                        forbid_self_join_on=self.in_scope_lit_swap_v7,
                    )
                    for cand in repairs[:max_per_event]:
                        if _can_check(cand):
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=self.unblock_empty_zero_repair,
                            )
                return None

            # --- 4.0: Consume any pending DB value probe results immediately! ---
            if self.value_probes and executed:
                for ex_ev in reversed(executed):
                    meta = self._probe_meta.get(ex_ev['sql'])
                    if not meta or not ex_ev['observation'].get('ok'):
                        continue
                    obs_rows = ex_ev['observation'].get('rows') or []
                    if not obs_rows:
                        continue
                    src_sql = meta['source_sql']
                    src_hops = self._source_hops.get(self.key(src_sql), 0)
                    if self.in_scope_lit_swap_v7 and meta.get('is_in_scope_compound'):
                        for cand in repairs_v2.rewrite_in_scope_literal_from_probe(
                            src_sql,
                            obs_rows,
                            target_literals=meta['literals'],
                            target_table=meta.get('table'),
                            target_column=meta.get('column'),
                            schema=catalog,
                            jointrim_max_hops=3,
                        ):
                            if _can_check(cand):
                                return _emit_check(cand, hops=src_hops + 1)
                        continue
                    for cand in repairs_v2.rewrite_literals_from_probe(
                        src_sql,
                        meta['column'],
                        obs_rows,
                        target_table=meta['table'],
                        target_literals=meta['literals'],
                        allow_binary_map=self.fix_casefold_probes_v4,
                    ):
                        if _can_check(cand):
                            return _emit_check(cand, hops=src_hops + 1)

            # --- 4.0b: Repair schema immediately if NO ok_sources exist OR if NO hint (or repaired query) executed ok. ---
            has_ok_hint_or_repaired = any(
                self.key(e['sql']) in hint_canon_keys or self._source_hops.get(self.key(e['sql']), 0) > 0
                for e in ok_sources
            )
            has_err_hint = any(self.key(e['sql']) in hint_canon_keys for e in err_sources)
            if (not ok_sources) or (not has_ok_hint_or_repaired and has_err_hint):
                act_sch = _try_schema_repairs(max_per_event=3 if not ok_sources else 2)
                if act_sch is not None:
                    return act_sch

            # --- 4.0c: v4 ALL/ANY subquery fallback on errored sources / alternative ANY rewrites ---
            if self.all_any_rewrite:
                for ev in err_sources:
                    for cand in repairs_v2.repair_all_any_subquery(ev['sql'], question=question):
                        if _can_check(cand):
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )
                if not passed and alt_all_any_hints:
                    for cand in alt_all_any_hints:
                        if _can_check(cand):
                            return _emit_check(cand, hops=1)

            # --- 4.0d: v4 Strictly pub_FAIL-only generalizable AST operators (zero risk to passing tasks) ---
            if self.pub_fail_ast_v4 and not passed:
                # 1. Unwrap spurious outer SUM/AVG/MIN/MAX(col) when ex_rc > 1 & example['columns'] has no agg.
                for ev in ok_sources:
                    for cand in repairs_v2.repair_unwrap_spurious_aggregate(
                        ev['sql'], feedback=ev['observation'], example=example
                    ):
                        if _can_check(cand):
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )

                # 2. `both ... and` + `WHERE col IN (v1, v2)` -> `INTERSECT` (strictly on pub_FAIL).
                for ev in ok_sources:
                    for cand in repairs_v2.repair_both_in_to_intersect(ev['sql'], question=question):
                        if _can_check(cand):
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )

                # 3. `HAVING COUNT(*) = (SELECT MIN/MAX(...))` -> `ORDER BY COUNT(*) ASC/DESC LIMIT 1`
                #    on ordered=True, ex_rc=1, fb_rc > 1 once projection width already matches.
                for ev in ok_sources:
                    if diffs[id(ev)]['col_count_diff'] == 0:
                        for cand in repairs_v2.repair_having_minmax_to_order_limit1(
                            ev['sql'], ordered=ordered, feedback=ev['observation'], example=example
                        ):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                # 4. Duplicate-group-key `GROUP BY non_pk -> PK` strictly when example['rows'] has duplicate keys.
                ex_rows_cur = list(example.get('rows') or [])
                ex_cols_cur = list(example.get('columns') or [])
                if ex_rc >= 2 and len(ex_rows_cur) >= 2 and ex_cols_cur:
                    ex_specs_cur = [repairs_v2.parse_example_column_spec(c) for c in ex_cols_cur]
                    non_agg_idx = [i for i, sp in enumerate(ex_specs_cur) if sp['agg'] is None]
                    if non_agg_idx and len(non_agg_idx) < len(ex_specs_cur):
                        key_tups = [
                            tuple(repairs_v2._norm_cell(r[i]) for i in non_agg_idx if i < len(r))
                            for r in ex_rows_cur
                        ]
                        if len(set(key_tups)) < len(key_tups):
                            has_collapsed_grp = any(
                                (ev['observation'].get('row_count') or 0) < ex_rc
                                and sql_canon.extract_ast_features(ev['sql'])['has_group_by']
                                for ev in ok_sources
                            )
                            if has_collapsed_grp:
                                if schema is None and remaining >= 2:
                                    return {'tool': 'schema'}
                                if catalog is not None:
                                    for ev in ok_sources:
                                        for cand in repairs_v2.repair_duplicate_groupby_to_pk(
                                            ev['sql'], catalog, feedback=ev['observation'], example=example
                                        ):
                                            if _can_check(cand):
                                                return _emit_check(
                                                    cand,
                                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                                    parent_sql=ev['sql'],
                                                    inherit_votes=True,
                                                )

                # 5. Bogus 2-table `suspicious_non_fk_join` projecting same-named column -> `UNION`.
                if len(ex_cols_cur) == 1:
                    need_union_schema = False
                    for ev in ok_sources:
                        fb_rc_ev = ev['observation'].get('row_count') or 0
                        if ex_rc <= fb_rc_ev:
                            continue
                        t_ev = sql_canon.parse_query(ev['sql'])
                        if (
                            isinstance(t_ev, exp.Select)
                            and len(list(t_ev.args.get('joins') or [])) == 1
                            and t_ev.args.get('group') is None
                            and len(t_ev.expressions) in (1, 2)
                        ):
                            proj_cols = [e.unalias() for e in t_ev.expressions]
                            if all(isinstance(p, exp.Column) and not isinstance(p.this, exp.Star) for p in proj_cols):
                                if len(proj_cols) == 2 and proj_cols[0].name.casefold() == proj_cols[1].name.casefold():
                                    need_union_schema = True
                                    break
                    if need_union_schema and schema is None and remaining >= 2:
                        return {'tool': 'schema'}
                    if catalog is not None:
                        for ev in ok_sources:
                            for cand in repairs_v2.repair_bogus_join_to_union(
                                ev['sql'], catalog, feedback=ev['observation'], example=example
                            ):
                                if _can_check(cand):
                                    return _emit_check(
                                        cand,
                                        hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                        parent_sql=ev['sql'],
                                        inherit_votes=True,
                                    )

                # 6. Missing GROUP BY when projecting agg + bare non-agg column(s) (`fb_rc == 1 < ex_rc`).
                for ev in ok_sources:
                    for cand in repairs_v2.repair_missing_groupby_on_agg_col(
                        ev['sql'], feedback=ev['observation'], example=example
                    ):
                        if _can_check(cand):
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=True,
                            )

            # --- 4.0e: v7 Strictly pub_FAIL-only generalizable AST operators ---
            if not passed:
                if self.or_and_precedence_v7:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_or_and_precedence(ev['sql'], question=question):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                if self.in_subq_fk_col_fix_v7:
                    has_in_subq = False
                    for ev in ok_sources:
                        t_isq = sql_canon.parse_query(ev['sql'])
                        if t_isq is not None and any(
                            isinstance(n, exp.In) and n.args.get('query') is not None
                            for n in t_isq.walk()
                        ):
                            has_in_subq = True
                            break
                    if has_in_subq:
                        if schema is None and remaining >= 2:
                            return {'tool': 'schema'}
                        if catalog is not None:
                            for ev in ok_sources:
                                for cand in repairs_v2.repair_in_subquery_fk_col(ev['sql'], catalog):
                                    if _can_check(cand):
                                        return _emit_check(
                                            cand,
                                            hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                            parent_sql=ev['sql'],
                                            inherit_votes=True,
                                        )

                if self.groupby_to_in_subq_v7:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_groupby_to_in_subquery(
                            ev['sql'], feedback=ev['observation'], example=example
                        ):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

            # --- 4.0e: v6 Single-table `no such column` FROM-table swap on pub_FAIL ---
            if self.single_tbl_swap_pub_fail_v6 and not passed and err_sources:
                single_col_errs = [
                    ev for ev in err_sources
                    if diffs[id(ev)]['error_kind'] == 'no_such_column'
                    and _is_single_table_no_subquery_sql(ev['sql'])
                ]
                if single_col_errs:
                    if schema is None and remaining >= 2:
                        return {'tool': 'schema'}
                    if catalog is not None:
                        for ev in single_col_errs:
                            err_msg = (ev['observation'].get('error') or {}).get('message', '')
                            m_col = re.search(r'no such column:\s*([\w.]+)', err_msg, re.I)
                            if not m_col:
                                continue
                            for cand in schema_validator.repair_single_table_from_swap(
                                ev['sql'],
                                m_col.group(1),
                                catalog,
                                question=question,
                                require_higher_q_overlap=False,
                            )[:2]:
                                if _can_check(cand):
                                    return _emit_check(
                                        cand,
                                        hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                        parent_sql=ev['sql'],
                                        inherit_votes=True,
                                    )

            # --- 4.1: Composed 2-in-1 quick shot (ok query with BOTH proj diff AND empty result!) ---
            if self.compose_repairs and self.projection_repairs and ('casefold' in self.experiments or self.value_probes):
                for ev in ok_sources:
                    d = diffs[id(ev)]
                    has_proj_diff = d['width_too_wide'] or d['width_too_narrow'] or d['col_permutation'] or d['ex_has_agg_mismatch']
                    has_empty_filter = d['empty_result_on_nonempty_example'] or d['zero_count_on_nonzero_example']
                    if has_proj_diff and has_empty_filter:
                        cf_list = repairs_v2.casefold_repairs(ev['sql'])
                        if cf_list:
                            proj_list = repairs_v2.repair_projection_by_example(
                                cf_list[0],
                                example,
                                schema=catalog,
                                grouped=self.grouped,
                                feedback=ev['observation'],
                                ordered=(ordered if self.fix_casefold_probes_v4 else None),
                            )
                            if proj_list and _can_check(proj_list[0]):
                                return _emit_check(proj_list[0], hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # --- 4.2: High-precision `example['columns']` Projection & Aggregate repairs (ONLY on genuine proj defects!) ---
            if self.projection_repairs:
                ex_cols = list(example.get('columns') or [])
                ex_specs = [repairs_v2.parse_example_column_spec(c) for c in ex_cols]
                ex_plain_counts = Counter(
                    sp['inner_norm'] for sp in ex_specs if sp['agg'] is None and sp['inner_norm']
                )
                for ev in ok_sources:
                    d = diffs[id(ev)]
                    needs_proj = (
                        d['width_too_narrow']
                        or d['width_too_wide']
                        or d['col_permutation']
                        or d['ex_has_agg_mismatch']
                    )
                    has_missing_col_name = False
                    if ex_specs and d['col_count_diff'] == 0:
                        sigs = sql_canon.projection_signatures(ev['sql'])
                        if len(sigs) == len(ex_specs):
                            proj_plain_counts = Counter(
                                repairs_v2._norm_alnum(s.get('column') or '')
                                for s in sigs
                                if s.get('agg') is None and s.get('column')
                            )
                            for col_norm, cnt in ex_plain_counts.items():
                                if cnt > proj_plain_counts[col_norm]:
                                    has_missing_col_name = True
                                    needs_proj = True
                                    break
                            if not needs_proj:
                                for sig, spec in zip(sigs, ex_specs):
                                    if spec['agg'] is None and sig['agg'] is None and spec['inner_norm']:
                                        if repairs_v2._norm_alnum(sig.get('column') or '') != spec['inner_norm']:
                                            needs_proj = True
                                            break
                    if not needs_proj:
                        continue
                    # P2: when n == k and a non-agg example['columns'] name is absent from SELECT,
                    # fetch schema BEFORE blind column permutations so exact schema column substitution runs first!
                    if (
                        self.schema_on_col_mismatch
                        and has_missing_col_name
                        and schema is None
                        and remaining >= 2
                        and d['detected_permutation'] is None
                    ):
                        return {'tool': 'schema'}
                    cands = repairs_v2.repair_projection_by_example(
                        ev['sql'],
                        example,
                        schema=catalog,
                        grouped=self.grouped,
                        feedback=ev['observation'],
                        ordered=(ordered if self.fix_casefold_probes_v4 else None),
                    )
                    cap = 3 if (d['width_too_wide'] or d['width_too_narrow'] or d['detected_permutation'] is not None) else 2
                    if cands:
                        for cand in cands[:cap]:
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)
                    if (d['width_too_narrow'] or d['width_too_wide']) and schema is None and remaining >= 2:
                        sigs_cur = sql_canon.projection_signatures(ev['sql'])
                        cur_norms = {repairs_v2._norm_alnum(s.get('column') or '') for s in sigs_cur}
                        if d['width_too_narrow'] or any(
                            sp['agg'] is None and sp['inner_norm'] and sp['inner_norm'] not in cur_norms
                            for sp in ex_specs
                        ):
                            return {'tool': 'schema'}

            # --- 4.2b: P0 suspicious-join FK repair on ok_sources whenever schema is already available ---
            if self.repair_suspicious_joins and catalog is not None:
                for ev in ok_sources:
                    for cand in schema_validator.repair_suspicious_join(
                        ev['sql'], catalog, question=question, max_hops=2
                    )[:2]:
                        if _can_check(cand):
                            return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # --- 4.3: Exact feedback-matched structural signals (extra_duplicates, order_mismatch, ordered) ---
            for ev in ok_sources:
                d = diffs[id(ev)]
                if d['extra_duplicates']:
                    for cand in repairs_v2.repair_distinct_toggle(ev['sql']):
                        if _can_check(cand):
                            return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)
                if self.order_align and (d['order_mismatch'] or d['missing_or_spurious_order_by'] is not None):
                    for cand in repairs_v2.repair_order_by(
                        ev['sql'], ordered=ordered, feedback=ev['observation'], example=example, question=question
                    ):
                        if _can_check(cand):
                            return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # --- 4.3b: v4 Same-named projected column table swap (`T1.col -> T2.col`) on pub_FAIL with 0 row overlap ---
            if self.pub_fail_ast_v4 and not passed and ex_rc > 0:
                ex_rows_cur = list(example.get('rows') or [])
                if ex_rows_cur:
                    ex_norm_set = {repairs_v2._norm_row(r) for r in ex_rows_cur}
                    ex_cell_sets = {frozenset(r_norm) for r_norm in ex_norm_set}
                    zero_overlap_joined = [
                        ev for ev in ok_sources
                        if diffs[id(ev)]['col_count_diff'] == 0
                        and not diffs[id(ev)]['col_permutation']
                        and diffs[id(ev)]['header_permutation'] is None
                        and not diffs[id(ev)]['ex_has_agg_mismatch']
                        and (ev['observation'].get('row_count') or 0) > 0
                        and sql_canon.extract_ast_features(ev['sql'])['join_count'] >= 1
                        and not ({repairs_v2._norm_row(r) for r in (ev['observation'].get('rows') or [])} & ex_norm_set)
                        and not ({frozenset(repairs_v2._norm_row(r)) for r in (ev['observation'].get('rows') or [])} & ex_cell_sets)
                    ]
                    if zero_overlap_joined:
                        if schema is None and remaining >= 2:
                            return {'tool': 'schema'}
                        if catalog is not None:
                            zero_overlap_joined.sort(
                                key=lambda e: (
                                    abs((e['observation'].get('row_count') or 0) - ex_rc),
                                    -_eff_votes(self.key(e['sql'])),
                                    self._source_hops.get(self.key(e['sql']), 0),
                                )
                            )
                            for ev in zero_overlap_joined:
                                for cand in repairs_v2.repair_same_col_table_swap(
                                    ev['sql'], catalog, feedback=ev['observation'], example=example
                                ):
                                    if _can_check(cand):
                                        return _emit_check(
                                            cand,
                                            hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                            parent_sql=ev['sql'],
                                            inherit_votes=True,
                                        )

            # --- 4.4: String literal repairs (casefold + P1 immediate DB value probe) ---
            empty_res_sources = [
                ev for ev in ok_sources
                if diffs[id(ev)]['empty_result_on_nonempty_example'] or diffs[id(ev)]['zero_count_on_nonzero_example']
            ]

            def _pick_probe_action(target_sources: list[dict[str, Any]]) -> dict[str, Any] | None:
                if not self.value_probes or remaining < 2 or len(executed) >= 2:
                    return None
                already_tried_compound = any(
                    (self._probe_meta.get(ex_ev['sql']) or {}).get('is_in_scope_compound')
                    for ex_ev in executed
                )
                def _try_in_scope_compound() -> dict[str, Any] | None:
                    if not (
                        self.in_scope_lit_swap_v7
                        and not passed
                        and not already_tried_compound
                    ):
                        return None
                    if catalog is None:
                        if schema is None and remaining >= 3:
                            for ev in target_sources:
                                if ev not in empty_res_sources:
                                    continue
                                t_ms = sql_canon.parse_query(ev['sql'])
                                if isinstance(t_ms, exp.Select) and len(repairs_v2._scope_tables(t_ms)) >= 2:
                                    tgts_ms = repairs_v2.extract_string_filter_targets(ev['sql'], schema=None)
                                    if any(
                                        t['op'] in ('eq', 'in') and any(repairs_v2._has_alpha(l) for l in t['literals'])
                                        for t in tgts_ms
                                    ):
                                        return {'tool': 'schema'}
                        return None
                    for ev in target_sources:
                        if ev not in empty_res_sources:
                            continue
                        cp = repairs_v2.build_in_scope_probe_query(ev['sql'], schema=catalog, limit=8)
                        if cp and cp['sql'] not in exact_executed:
                            self._probe_meta[cp['sql']] = {**cp, 'source_sql': ev['sql']}
                            return {'tool': 'execute', 'sql': cp['sql']}
                    return None

                # When down to final execute+check pair (or after a 0-row probe), scan all in-scope tables in 1 compound probe.
                if remaining == 2 or (len(executed) >= 1 and not any(ex_ev['observation'].get('rows') for ex_ev in executed)):
                    cp_act = _try_in_scope_compound()
                    if cp_act is not None:
                        return cp_act

                need_schema_for_probe = False
                for ev in target_sources:
                    probes = repairs_v2.build_value_probe_queries(
                        ev['sql'],
                        schema=catalog,
                        max_probes=(4 if self.fix_casefold_probes_v4 else 2),
                        limit=8,
                    )
                    if not probes and schema is None and remaining >= 3:
                        raw_targets = repairs_v2.extract_string_filter_targets(ev['sql'], schema=None)
                        if any(t['table'] is None and t['op'] != 'like' for t in raw_targets):
                            need_schema_for_probe = True
                    # Smart probe priority: NEQ prefers DISTINCT sample first;
                    # EQ / IN prefer targeted LIKE probe first (beats 8-row truncation on large tables
                    # such as '4' -> '4:12', and falls back to DISTINCT if LIKE returns 0 rows).
                    def _probe_order(p: dict[str, Any]) -> int:
                        if p['op'] == 'neq':
                            return 0 if p['probe_kind'] == 'distinct' else 1
                        return 0 if p['probe_kind'] == 'like' else 1

                    probes.sort(key=_probe_order)
                    # Skip launching a 2nd probe on the same (table, col) if a previous probe already returned rows!
                    for probe in probes:
                        if probe['sql'] in exact_executed:
                            continue
                        already_got_rows = any(
                            ex_ev['observation'].get('ok')
                            and bool(ex_ev['observation'].get('rows'))
                            and (self._probe_meta.get(ex_ev['sql']) or {}).get('table') == probe['table']
                            and (self._probe_meta.get(ex_ev['sql']) or {}).get('column') == probe['column']
                            for ex_ev in executed
                        )
                        if already_got_rows:
                            continue
                        self._probe_meta[probe['sql']] = {**probe, 'source_sql': ev['sql']}
                        return {'tool': 'execute', 'sql': probe['sql']}
                cp_act = _try_in_scope_compound()
                if cp_act is not None:
                    return cp_act
                if need_schema_for_probe:
                    return {'tool': 'schema'}
                return None

            if self.probe_priority:
                # P1: run at most 1 casefold per unique string-filter target, then cheap 1-call
                # structural fixes (jointrim / setdiff), then IMMEDIATELY probe DB values on ANY
                # remaining ok=True, matches_example=False query with string = / != / IN filters
                # (skipping filters where LOWER() already turned 0 rows into >0 rows!).
                str_filter_sources = [
                    ev for ev in ok_sources
                    if any(
                        t['op'] in ('eq', 'neq', 'in')
                        for t in repairs_v2.extract_string_filter_targets(ev['sql'], schema=catalog)
                    )
                ]
                str_filter_sources.sort(
                    key=lambda ev: (
                        0 if ev in empty_res_sources else 1,
                        -_eff_votes(self.key(ev['sql'])),
                        self._source_hops.get(self.key(ev['sql']), 0),
                    )
                )
                if str_filter_sources and ('casefold' in self.experiments or self.value_probes):
                    def _cf_shape_44(sql_str: str) -> tuple[bool, bool]:
                        if not self.use_llm:
                            return (False, False)
                        t_cf = sql_canon.parse_query(sql_str)
                        if t_cf is None:
                            return (False, False)
                        return (isinstance(t_cf, exp.SetOperation), False)

                    already_folded_sigs: set[tuple[bool, bool, str, tuple[str, ...]]] = set()
                    for ev_c in checked:
                        if 'LOWER(' in ev_c['sql'].upper():
                            sh_c = _cf_shape_44(ev_c['sql'])
                            for t in repairs_v2.extract_string_filter_targets(ev_c['sql'], schema=catalog):
                                already_folded_sigs.add((*sh_c, t['column'].casefold(), tuple(sorted(t['literals']))))
                    for ev in str_filter_sources:
                        sh_ev = _cf_shape_44(ev['sql'])
                        tgts = repairs_v2.extract_string_filter_targets(ev['sql'], schema=catalog)
                        sigs_ev = {(*sh_ev, t['column'].casefold(), tuple(sorted(t['literals']))) for t in tgts if t['op'] in ('eq', 'neq', 'in')}
                        if sigs_ev and sigs_ev.issubset(already_folded_sigs):
                            continue
                        cf_cands = repairs_v2.casefold_repairs(ev['sql'])
                        if cf_cands and _can_check(cf_cands[0]):
                            return _emit_check(cf_cands[0], hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            # Bug A (Stage 5 budget reservation on pub_FAIL): after 4.0-4.3 + 1st-pass casefold,
            # break out before late Stage 4 probes/4.5-4.7 so Stage 5 retains schema + 1-2 checks.
            _reserve_stage5 = bool(
                self.use_llm and not passed and remaining <= (3 if schema is None else 2)
            )
            if not _reserve_stage5 and self.probe_priority:
                def _is_nonempty_nonzero(obs: dict[str, Any]) -> bool:
                    if not obs.get('ok'):
                        return False
                    rc = obs.get('row_count') or 0
                    if rc <= 0:
                        return False
                    rows = obs.get('rows') or []
                    if rc == 1 and len(rows) == 1 and isinstance(rows[0], (list, tuple)) and len(rows[0]) == 1:
                        if rows[0][0] in (0, 0.0, None):
                            return False
                    return True

                def _launch_value_probe(sources: list[dict[str, Any]]) -> dict[str, Any] | None:
                    if not sources:
                        return None
                    casefold_resolved_sigs: set[tuple[str, tuple[str, ...]]] = set()
                    for ev_c in checked:
                        if _is_nonempty_nonzero(ev_c['observation']) and 'LOWER(' in ev_c['sql'].upper():
                            for t in repairs_v2.extract_string_filter_targets(ev_c['sql'], schema=catalog):
                                if t['op'] == 'eq':
                                    casefold_resolved_sigs.add((t['column'].casefold(), tuple(sorted(t['literals']))))
                    probe_targets = [
                        ev for ev in sources
                        if not any(
                            (t['column'].casefold(), tuple(sorted(t['literals']))) in casefold_resolved_sigs
                            for t in repairs_v2.extract_string_filter_targets(ev['sql'], schema=catalog)
                            if t['op'] == 'eq'
                        )
                    ]
                    return _pick_probe_action(probe_targets)

                # Once schema is already fetched on an empty-result string-filter failure,
                # immediately execute the pending DB value probe BEFORE jointrim/setdiff!
                if catalog is not None and empty_res_sources:
                    probe_act = _launch_value_probe([ev for ev in str_filter_sources if ev in empty_res_sources])
                    if probe_act is not None:
                        return probe_act

                # Cheap 1-call jointrim & setdiff before 2-call execute DB value probe!
                if 'jointrim' in self.experiments:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_jointrim(ev['sql'], schema=catalog):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                if 'setdiff' in self.experiments:
                    # Run joined setdiff (base-table LHS EXCEPT joined RHS) before value probes;
                    # defer single-table setdiff until after value probes so `WHERE col != '1'` probes first!
                    for ev in ok_sources:
                        if sql_canon.extract_ast_features(ev['sql'])['join_count'] >= 1:
                            for cand in repairs_v2.repair_setdiff(ev['sql'], question=question, schema=catalog)[:1]:
                                if _can_check(cand):
                                    return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                # Immediately launch live DB value probe on remaining string-filter failures
                # (excluding filters where LOWER() already matched non-empty, non-zero rows!).
                probe_act = _launch_value_probe(str_filter_sources)
                if probe_act is not None:
                    return probe_act

            # High-ROI deterministic LEFT -> INNER repair on failing queries (after 4.4 setdiff, before Stage 5).
            if self.use_llm and self.left_to_inner and schema is not None:
                for ev in ok_sources:
                    for cand in repairs_v2.repair_left_to_inner_join(ev['sql']):
                        if _can_check(cand):
                            return _emit_check(
                                cand,
                                hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                parent_sql=ev['sql'],
                                inherit_votes=self.unblock_empty_zero_repair,
                            )

            if not _reserve_stage5 and not self.probe_priority:
                if empty_res_sources:
                    if 'casefold' in self.experiments or self.value_probes:
                        for ev in empty_res_sources:
                            for cand in repairs_v2.casefold_repairs(ev['sql']):
                                if _can_check(cand):
                                    return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)
                    if 'jointrim' in self.experiments:
                        for ev in empty_res_sources:
                            for cand in repairs_v2.repair_jointrim(ev['sql'], schema=catalog):
                                if _can_check(cand):
                                    return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

            if not _reserve_stage5:
                # --- 4.5: High-ROI generalizable AST repairs on ok_sources ---
                if 'jointrim' in self.experiments:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_jointrim(ev['sql'], schema=catalog):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                if self.left_to_inner:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_left_to_inner_join(ev['sql']):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=self.unblock_empty_zero_repair,
                                )

                if 'setdiff' in self.experiments:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_setdiff(ev['sql'], question=question, schema=catalog):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                # --- 4.5b: Live `execute` DB value probing (v2 fallback position when probe_priority=False) ---
                if not self.probe_priority and self.value_probes and empty_res_sources and remaining >= 2 and len(executed) < 2:
                    need_schema_for_probe = False
                    for ev in empty_res_sources:
                        probes = repairs_v2.build_value_probe_queries(
                            ev['sql'], schema=catalog, max_probes=2, limit=8
                        )
                        if not probes and schema is None and remaining >= 3:
                            raw_targets = repairs_v2.extract_string_filter_targets(ev['sql'], schema=None)
                            if any(t['table'] is None and t['op'] != 'like' for t in raw_targets):
                                need_schema_for_probe = True
                        probes.sort(key=lambda p: 0 if p['probe_kind'] == 'like' else 1)
                        for probe in probes:
                            if probe['sql'] not in exact_executed:
                                self._probe_meta[probe['sql']] = {**probe, 'source_sql': ev['sql']}
                                return {'tool': 'execute', 'sql': probe['sql']}
                    if need_schema_for_probe:
                        return {'tool': 'schema'}

                # --- 4.5c: P0 fetch schema to check suspicious non-FK joins on failing joined queries ---
                if self.repair_suspicious_joins and schema is None and remaining >= 2:
                    if any(sql_canon.extract_ast_features(ev['sql'])['join_count'] >= 1 for ev in ok_sources):
                        return {'tool': 'schema'}

                if self.numeral_boundary:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_numeral_boundary(ev['sql'], question=question):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                if 'frequency' in self.experiments:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_frequency(ev['sql'], question=question):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                if self.count_repair:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_count_distinct(ev['sql'], question=question):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                if self.hallucinated_filter_v6 and empty_res_sources:
                    for ev in empty_res_sources:
                        for cand in repairs_v2.repair_hallucinated_filter(
                            ev['sql'],
                            question=question,
                            schema=catalog,
                            include_unmentioned_bool=True,
                            drop_contaminated_alias_preds=True,
                            jointrim_hops=3,
                        ):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                if self.avg_sum_unused_join_to_in_v6:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_avg_sum_unused_join_to_in(ev['sql'], schema=catalog):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                if self.not_exists_outer_pred_fix_v6:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_not_exists_outer_pred(ev['sql']):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                if self.most_groupby_sum_pub_fail_v6 and not passed:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_most_groupby_sum(
                            ev['sql'],
                            question=question,
                            feedback=ev['observation'],
                            example=example,
                        ):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                if self.lexical_col_sub_v5 and not passed and catalog is not None:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_lexical_column_substitution(
                            ev['sql'], catalog, question=question, limit=2
                        ):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                if self.alpha_order_fk_v5 and not passed and catalog is not None:
                    for ev in ok_sources:
                        for cand in repairs_v2.repair_alpha_order_fk(
                            ev['sql'],
                            catalog,
                            question=question,
                            ordered=ordered,
                            allow_without_alpha_cue=True,
                        ):
                            if _can_check(cand):
                                return _emit_check(
                                    cand,
                                    hops=self._source_hops.get(self.key(ev['sql']), 0) + 1,
                                    parent_sql=ev['sql'],
                                    inherit_votes=True,
                                )

                # Broader casefold on non-empty wrong results (e.g. IN / OR partial miss).
                if 'casefold' in self.experiments:
                    def _cf_shape(sql_str: str) -> tuple[bool, bool]:
                        t_cf = sql_canon.parse_query(sql_str)
                        if t_cf is None:
                            return (False, False)
                        return (
                            isinstance(t_cf, exp.SetOperation),
                            any(True for _ in t_cf.find_all(exp.Exists)),
                        )

                    folded_sigs_44: set[tuple[bool, bool, str, tuple[str, ...]]] = set()
                    if self.fix_casefold_probes_v4:
                        for ev_c in checked:
                            if 'LOWER(' in ev_c['sql'].upper():
                                sh = _cf_shape(ev_c['sql'])
                                for t in repairs_v2.extract_string_filter_targets(ev_c['sql'], schema=catalog):
                                    folded_sigs_44.add((*sh, t['column'].casefold(), tuple(sorted(t['literals']))))
                    for ev in ok_sources:
                        if self.fix_casefold_probes_v4 and folded_sigs_44:
                            sh_ev = _cf_shape(ev['sql'])
                            tgts_ev = repairs_v2.extract_string_filter_targets(ev['sql'], schema=catalog)
                            sigs_ev = {
                                (*sh_ev, t['column'].casefold(), tuple(sorted(t['literals'])))
                                for t in tgts_ev
                                if t['op'] in ('eq', 'neq', 'in')
                            }
                            if sigs_ev and sigs_ev.issubset(folded_sigs_44):
                                continue
                        for cand in repairs_v2.casefold_repairs(ev['sql']):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                # Local repairs on ok_sources (STRICTLY on ok_sources, NEVER on errored queries!).
                if self.local_repairs:
                    for ev in ok_sources:
                        # P1: never run DISTINCT toggle on a 0-row result (mathematically guaranteed no-op!).
                        if not (self.probe_priority and (ev['observation'].get('row_count') or 0) == 0):
                            for cand in repairs_v2.repair_distinct_toggle(ev['sql']):
                                if _can_check(cand):
                                    return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)
                        for cand in repairs_v2.repair_order_by(
                            ev['sql'], ordered=ordered, feedback=ev['observation'], example=example, question=question
                        ):
                            if _can_check(cand):
                                return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

                # --- 4.6: Deferred schema repairs on errored candidates (only after ok_sources repairs tried!) ---
                if ok_sources:
                    act_sch = _try_schema_repairs(max_per_event=2)
                    if act_sch is not None:
                        return act_sch

                if (
                    schema is None
                    and remaining >= 2
                    and not passed
                    and ok_sources
                    and (
                        self.lexical_col_sub_v5
                        or (
                            self.alpha_order_fk_v5
                            and (
                                ordered
                                or re.search(
                                    r'\b(alphabetical|lexicographical|alphabetically)\b',
                                    question,
                                    re.I,
                                )
                            )
                        )
                    )
                ):
                    return {'tool': 'schema'}

                # --- 4.7: Residual fallback (non-empty DB probes & legacy optional modes) ---
                if self.value_probes and remaining >= 2 and len(executed) < 2:
                    for ev in ok_sources:
                        probes = repairs_v2.build_value_probe_queries(
                            ev['sql'],
                            schema=catalog,
                            max_probes=(4 if self.fix_casefold_probes_v4 else 2),
                            limit=8,
                        )
                        probes.sort(key=lambda p: 0 if p['probe_kind'] == 'like' else 1)
                        for probe in probes:
                            if probe['sql'] not in exact_executed:
                                self._probe_meta[probe['sql']] = {**probe, 'source_sql': ev['sql']}
                                return {'tool': 'execute', 'sql': probe['sql']}

                extra_modes = [
                    m for m in self.experiments
                    if m not in ('keepjoin', 'jointrim', 'setdiff', 'frequency', 'casefold')
                ]
                if extra_modes:
                    for ev in ok_sources:
                        for mode in extra_modes:
                            for cand in semantic_variants(ev['sql'], mode, example, question):
                                if _can_check(cand):
                                    return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

        # ------------------------------------------------------------------
        # Stage 5: Optional Offline Live-LLM / LoRA Fallback (OFF in CPU configs)
        # ------------------------------------------------------------------
        # Record clean LLM-proposed queries that passed `check` on subsequent turns.
        if self.use_llm and self._llm_new_keys:
            for ev in passed:
                ev_k = self.key(ev['sql'])
                if ev_k in self._llm_new_keys and (
                    not uninformative_example
                    or not _has_example_defect(ev['sql'], ev['observation'], example, ordered, catalog)
                ):
                    self._llm_new_pass_keys.add(ev_k)

            # Bug C post-LLM guard: if an ok LLM check collapsed fb_rc==1 vs ex_rc>1 due to missing GROUP BY,
            # emit the deterministic GROUP BY repair immediately before burning another LLM generation.
            if self.pub_fail_ast_v4 and not passed and remaining >= 1:
                for ev in checked:
                    if self.key(ev['sql']) not in self._llm_new_keys:
                        continue
                    for cand in repairs_v2.repair_missing_groupby_on_agg_col(
                        ev['sql'], feedback=ev['observation'], example=example
                    ):
                        if _can_check(cand):
                            self._llm_new_keys.add(self.key(cand))
                            return _emit_check(cand, hops=1, parent_sql=ev['sql'])

        if self.use_llm and remaining >= 1:
            distinct_passed_keys = {self.key(e['sql']) for e in passed}
            max_passed_votes = max((_eff_votes(k) for k in distinct_passed_keys), default=0)
            any_passed_defective = bool(passed) and any(
                _has_blocking_example_defect(e['sql'], e['observation'], example, ordered, catalog)
                for e in passed
            )

            if self.llm_trigger_mode == 'fail_only':
                need_llm = not passed
            elif self.llm_trigger_mode == 'fail_uninformative':
                need_llm = (not passed) or uninformative_example
            elif self.llm_trigger_mode == 'fail_uninformative_ties':
                need_llm = (not passed) or uninformative_example or (len(distinct_passed_keys) >= 2)
            else:  # fail_uninformative_risky
                need_llm = (
                    (not passed)
                    or uninformative_example
                    or (len(distinct_passed_keys) >= 2)
                    or (bool(passed) and (max_passed_votes < 2 or any_passed_defective))
                )

            # Stop calling LLM once it has already verified a clean pass or produced a clean new pass.
            llm_satisfied = bool(self._llm_verified_keys or self._llm_new_pass_keys)
            if (
                self.llm_nonempty_risky_verify
                and passed
                and (not uninformative_example)
                and (not need_llm)
                and (not self._llm_nonempty_verify_done)
            ):
                top_pass_ev = max(
                    passed,
                    key=lambda e: (_eff_votes(self.key(e['sql'])), e['sql'] == original),
                )
                risky_kind = _detect_nonempty_risky_trigger(
                    top_pass_ev['sql'],
                    original,
                    question,
                    example=example,
                    allow_v6=self.llm_nonempty_risky_v6,
                )
                if risky_kind is not None:
                    if (
                        self.llm_nonempty_risky_v6
                        and risky_kind == 'eq_subq_maxmin_join_lim1'
                        and remaining >= (3 if schema is None else 2)
                        and len(self._n2_unchecked_hint_keys) < 2
                    ):
                        unchecked_n2 = [
                            s for s in unique_hints
                            if self.key(s) not in seen_canon
                            and self.key(s) not in self._n2_unchecked_hint_keys
                        ]
                        if unchecked_n2:
                            hs_n2 = unchecked_n2[0]
                            self._n2_unchecked_hint_keys.add(self.key(hs_n2))
                            return _emit_check(hs_n2, hops=0)
                    if schema is None and remaining >= 2:
                        self._stage5_schema_requested = True
                        return {'tool': 'schema'}
                    client = self._ensure_llm_client(task_id)
                    self._llm_nonempty_verify_done = True
                    if client is not None and client.can_generate():
                        proposed_sql, _rec = client.propose_sql(
                            question=question,
                            schema=schema,
                            issue_sql=original,
                            example=example,
                            ordered=ordered,
                            issue_feedback=None,
                            checked_candidates=[],
                            unchecked_hints=[],
                            retrieved_examples=None,
                            failed_attempts=[],
                        )
                        cand_sql = proposed_sql
                        if self.llm_schema_autofix and proposed_sql and catalog is not None:
                            fixed_sql, _schema_chk = _autofix_llm_candidate(
                                proposed_sql,
                                catalog,
                                question,
                                example,
                                allow_fk=self.fk,
                            )
                            cand_sql = fixed_sql
                        cand_tree_r = sql_canon.parse_query(cand_sql) if cand_sql else None
                        if cand_sql and cand_tree_r is not None:
                            top_key = self.key(top_pass_ev['sql'])
                            cand_key = self.key(cand_sql)
                            top_tree_r = sql_canon.parse_query(top_pass_ev['sql'])
                            preserves_limit = (
                                not isinstance(top_tree_r, exp.Select)
                                or top_tree_r.args.get('limit') is None
                                or (
                                    isinstance(cand_tree_r, exp.Select)
                                    and cand_tree_r.args.get('limit') is not None
                                )
                            )
                            if risky_kind == 'spur_distinct':
                                adopted = not sql_canon.extract_ast_features(cand_sql)['has_distinct']
                            elif risky_kind == 'ob_sum_most_times':
                                adopted = bool(re.search(r'ORDER\s+BY\s+COUNT\s*\(', cand_sql.upper()))
                            elif risky_kind == 'ob_count_distinct_nocue':
                                if (
                                    self.groupby_name_to_pk_v6
                                    and catalog is not None
                                    and _has_joined_name_groupby(cand_sql)
                                ):
                                    upgraded = repairs_v2.repair_groupby_name_to_pk(cand_sql, catalog)
                                    if upgraded:
                                        up_tree = sql_canon.parse_query(upgraded[0])
                                        if up_tree is not None:
                                            cand_sql = upgraded[0]
                                            cand_tree_r = up_tree
                                            cand_key = self.key(cand_sql)
                                top_feats_r = sql_canon.extract_ast_features(top_pass_ev['sql'])
                                cand_feats_r = sql_canon.extract_ast_features(cand_sql)
                                adopted = (
                                    cand_key != top_key
                                    and bool(re.search(r'ORDER\s+BY\s+COUNT\s*\(', cand_sql.upper()))
                                    and not re.search(r'ORDER\s+BY\s+COUNT\s*\(\s*DISTINCT\b', cand_sql, re.I)
                                    and preserves_limit
                                    and cand_feats_r['join_count'] <= top_feats_r['join_count']
                                    and not (
                                        not _has_joined_name_groupby(top_pass_ev['sql'])
                                        and _has_joined_name_groupby(cand_sql)
                                    )
                                )
                            elif risky_kind == 'eq_subq_maxmin_join_lim1':
                                adopted = (
                                    cand_key != top_key
                                    and preserves_limit
                                    and _detect_nonempty_risky_trigger(
                                        cand_sql,
                                        original,
                                        question,
                                        example=example,
                                        allow_v6=True,
                                    )
                                    != 'eq_subq_maxmin_join_lim1'
                                )
                            else:  # excol_count_star_vs_single_distinct
                                adopted = (
                                    cand_key != top_key
                                    and not sql_canon.extract_ast_features(cand_sql)['has_distinct']
                                )
                            if adopted:
                                self._llm_nonempty_override_keys.add(cand_key)
                                if _can_check(cand_sql):
                                    self._llm_new_keys.add(cand_key)
                                    return _emit_check(cand_sql, hops=0)
            if need_llm and not llm_satisfied:
                if schema is None and remaining >= 2:
                    self._stage5_schema_requested = True
                    return {'tool': 'schema'}
                if self.llm_use_retrieve and retrieved is None and remaining >= 2:
                    query_text = (question + " " + original)[:2000]
                    return {'tool': 'retrieve', 'query': query_text}
                client = self._ensure_llm_client(task_id)
                if client is not None:
                    orig_event = next((e for e in checked if e['sql'] == original), None) or (
                        checked[0] if checked else None
                    )
                    issue_fb = dict(orig_event['observation']) if orig_event is not None else None
                    if issue_fb is not None and uninformative_example and issue_fb.get('matches_example'):
                        orig_tag = _describe_example_defect(original, issue_fb, example, ordered, catalog)
                        if orig_tag:
                            issue_fb['tag'] = orig_tag

                    checked_payload: list[dict[str, Any]] = []
                    seen_payload_keys: set[str] = {orig_key}
                    real_llm_failures: list[dict[str, Any]] = []
                    for e in checked:
                        ek = self.key(e['sql'])
                        fb_item = e['observation']
                        if ek in self._llm_new_keys:
                            if ek not in self._llm_new_pass_keys:
                                if ek in self._llm_autofix_raw and ek not in self._llm_autofix_recorded:
                                    self._llm_autofix_recorded.add(ek)
                                    raw_bad_sql, raw_msg = self._llm_autofix_raw[ek]
                                    self._llm_failed_attempts.append(
                                        {
                                            'sql': raw_bad_sql,
                                            'feedback': {
                                                'ok': False,
                                                'error': {
                                                    'type': 'SchemaValidationError',
                                                    'message': raw_msg,
                                                },
                                            },
                                        }
                                    )
                                fail_tag = 'llm_check_failed'
                                if fb_item.get('matches_example') and uninformative_example:
                                    fail_tag = _describe_example_defect(e['sql'], fb_item, example, ordered, catalog) or 'empty_pub_defect'
                                real_llm_failures.append(
                                    {'sql': e['sql'], 'feedback': fb_item, 'tag': fail_tag}
                                )
                            continue
                        if ek in seen_payload_keys:
                            continue
                        seen_payload_keys.add(ek)
                        tag: str | None = None
                        if fb_item.get('matches_example') and uninformative_example:
                            tag = _describe_example_defect(e['sql'], fb_item, example, ordered, catalog)
                            if tag is None:
                                tag = 'empty_pub_pass'
                        entry: dict[str, Any] = {'sql': e['sql'], 'feedback': fb_item}
                        if tag:
                            entry['tag'] = tag
                        checked_payload.append(entry)

                    unchecked_payload = [
                        s for s in unique_hints if self.key(s) not in seen_payload_keys
                    ]

                    passed_clean_keys = {
                        self.key(e['sql'])
                        for e in passed
                        if not (
                            uninformative_example
                            and _has_blocking_example_defect(e['sql'], e['observation'], example, ordered, catalog)
                        )
                    }

                    episode_gen_cap = self.llm_max_generations
                    if passed and self.llm_uninf_max_generations is not None:
                        episode_gen_cap = min(episode_gen_cap, self.llm_uninf_max_generations)

                    def _apply_llm_autofix(proposed_sql: str | None) -> tuple[str | None, str | None]:
                        cand_sql = proposed_sql
                        schema_err_msg: str | None = None
                        if self.llm_schema_autofix and proposed_sql and catalog is not None:
                            fixed_sql, schema_chk = _autofix_llm_candidate(
                                proposed_sql,
                                catalog,
                                question,
                                example,
                                allow_fk=self.fk,
                            )
                            if fixed_sql is None:
                                cand_sql = None
                                issues = schema_chk.get('issues') or []
                                schema_err_msg = (
                                    issues[0]['message']
                                    if issues
                                    else 'Candidate failed static schema/join validation.'
                                )
                            else:
                                cand_sql = fixed_sql
                                if self.key(cand_sql) != self.key(proposed_sql):
                                    issues = schema_chk.get('issues') or []
                                    raw_msg = (
                                        issues[0]['message']
                                        if issues
                                        else 'Candidate failed static schema/join validation.'
                                    )
                                    self._llm_autofix_raw.setdefault(
                                        self.key(cand_sql),
                                        (proposed_sql, raw_msg),
                                    )
                        return cand_sql, schema_err_msg

                    def _record_llm_rejection(
                        proposed_sql: str | None,
                        cand_sql: str | None,
                        schema_err_msg: str | None,
                    ) -> None:
                        if schema_err_msg is not None:
                            err_type = 'SchemaValidationError'
                            rej_reason = schema_err_msg
                        else:
                            err_type = 'RejectedCandidate'
                            rej_reason = (
                                'Candidate passed public DB with structural/schema defect; fix the defect.'
                                if (cand_sql and self.key(cand_sql) in distinct_passed_keys)
                                else (
                                    'Candidate was already checked; generate a distinct SQL query.'
                                    if cand_sql
                                    else 'Completion did not yield a valid read-only SQLite SELECT query.'
                                )
                            )
                        self._llm_failed_attempts.append(
                            {
                                'sql': proposed_sql or '',
                                'feedback': {
                                    'ok': False,
                                    'error': {
                                        'type': err_type,
                                        'message': rej_reason,
                                    },
                                },
                            }
                        )

                    # Round 1 (used=0): greedy; Round 2 (used=1): greedy with Round-1 execution feedback;
                    # Rounds 3+ (used>=2) or in-loop duplicate/invalid retry: seeded sampling.
                    use_retry_sampling = bool(client.generations_used >= 2)
                    while client.generations_used < episode_gen_cap and client.can_generate():
                        failed_attempts_payload = (real_llm_failures[-2:] + self._llm_failed_attempts[-2:])[-3:]
                        gen_kwargs: dict[str, Any] = {}
                        if use_retry_sampling and self.llm_seeded_retry:
                            self._llm_retry_count += 1
                            gen_kwargs = {
                                'do_sample': True,
                                'temperature': 0.7,
                                'top_p': 0.95,
                                'seed': 42 + self._llm_retry_count,
                            }
                        proposed_sql, _rec = client.propose_sql(
                            question=question,
                            schema=schema,
                            issue_sql=original,
                            example=example,
                            ordered=ordered,
                            issue_feedback=issue_fb,
                            checked_candidates=checked_payload,
                            unchecked_hints=unchecked_payload,
                            retrieved_examples=retrieved if self.llm_use_retrieve else None,
                            failed_attempts=failed_attempts_payload,
                            **gen_kwargs,
                        )
                        cand_sql, schema_err_msg = _apply_llm_autofix(proposed_sql)
                        if cand_sql and _can_check(cand_sql):
                            self._llm_new_keys.add(self.key(cand_sql))
                            return _emit_check(cand_sql, hops=0)
                        if cand_sql and self.key(cand_sql) in passed_clean_keys:
                            # LLM verified an existing clean passing candidate in a tie/empty-pub pool.
                            self._llm_verified_keys.add(self.key(cand_sql))
                            break
                        _record_llm_rejection(proposed_sql, cand_sql, schema_err_msg)
                        use_retry_sampling = True

        # ------------------------------------------------------------------
        # Stage 6: Candidate Selection (Pluggable Reranker or v2 Heuristic)
        # ------------------------------------------------------------------
        pool = passed or [e for e in checked if e['observation'].get('ok')]
        if not pool:
            return {'tool': 'submit', 'sql': original}
        if len(pool) == 1:
            return {'tool': 'submit', 'sql': pool[0]['sql']}

        # Domain-invariant pool pre-filters before ranking:
        # 1. Hard schema-defect guard (#26): never pick tautology / INT=VARCHAR non-FK join
        #    or unresolved/ambiguous SQL when a hard-schema-clean passing candidate exists.
        if catalog is not None and len(pool) >= 2:
            hard_clean = []
            for ev in pool:
                chk = schema_validator.validate_sql_against_schema(ev['sql'], catalog)
                c = chk['counts']
                if not chk['has_hard_error'] and c['tautology_join'] == 0 and c['type_incompatible_join'] == 0:
                    hard_clean.append(ev)
            if hard_clean:
                pool = hard_clean
            # P0: also filter out suspicious_non_fk_join when a clean-FK passing candidate exists
            # (0/404 passing train predictions had suspicious_non_fk_join!).
            if self.repair_suspicious_joins and len(pool) >= 2:
                fk_clean = [
                    ev for ev in pool
                    if schema_validator.validate_sql_against_schema(ev['sql'], catalog)['counts']['suspicious_non_fk_join'] == 0
                ]
                if fk_clean:
                    pool = fk_clean

        # 1b. Hybrid LoRA guard: on uninformative examples with passing candidates, drop blocking defects
        #     (keeping benign ordered=False ORDER BY) whenever any clean passing candidate exists.
        if self.use_llm and passed and uninformative_example and len(pool) >= 2:
            ex_clean = [
                ev for ev in pool
                if not _has_blocking_example_defect(ev['sql'], ev['observation'], example, ordered, catalog)
            ]
            if ex_clean:
                pool = ex_clean

        # 1c. Verified non-empty risky override: when independent no-hint LLM proposed/confirmed
        #     a passing non-DISTINCT or ORDER BY COUNT(...) query on a flagged risky non-empty pass.
        if (
            self.use_llm
            and self.llm_nonempty_risky_verify
            and passed
            and (not uninformative_example)
            and self._llm_nonempty_override_keys
            and len(pool) >= 2
        ):
            ov_pool = [ev for ev in pool if self.key(ev['sql']) in self._llm_nonempty_override_keys]
            if ov_pool:
                pool = ov_pool

        # 1d. Structurally-verified uninformative-example spurious-DISTINCT override:
        #     adopt an already-checked non-DISTINCT LLM pass (or LLM-verified clean pass when v6 enabled)
        #     when all non-LLM candidates have spurious DISTINCT (no LEFT JOIN, no cue, non-DISTINCT issue_sql)
        #     and the LLM pass keeps the exact same table set, set_op_kind, and clean joins.
        llm_override_keys_1d = (
            (self._llm_new_pass_keys | self._llm_verified_keys)
            if self.llm_uninf_verify_override_v6
            else self._llm_new_pass_keys
        )
        if (
            self.use_llm
            and self.llm_uninf_spur_distinct_verify
            and passed
            and uninformative_example
            and len(pool) >= 2
            and llm_override_keys_1d
            and not re.search(r'\b(distinct|unique|different)\b', question, re.I)
            and not sql_canon.extract_ast_features(original)['has_distinct']
        ):
            llm_passes_1d = [ev for ev in pool if self.key(ev['sql']) in llm_override_keys_1d]
            non_llm_all_1d = [ev for ev in pool if self.key(ev['sql']) not in llm_override_keys_1d]
            non_orig_non_llm_1d = [ev for ev in non_llm_all_1d if ev['sql'] != original] or non_llm_all_1d
            if llm_passes_1d and non_orig_non_llm_1d and all(
                sql_canon.extract_ast_features(ev['sql'])['has_distinct']
                and not sql_canon.extract_ast_features(ev['sql'])['has_left_join']
                for ev in non_orig_non_llm_1d
            ):
                ref_ev_1d = max(
                    non_orig_non_llm_1d,
                    key=lambda e: (_eff_votes(self.key(e['sql'])), e['sql'] == original),
                )
                def _strip_top_distinct_key(sql_str: str) -> str:
                    t_s = sql_canon.parse_query(sql_str)
                    if isinstance(t_s, exp.Select) and t_s.args.get('distinct'):
                        t_c = t_s.copy()
                        t_c.set('distinct', None)
                        return self.key(t_c.sql(dialect='sqlite'))
                    return self.key(sql_str)

                ref_feats_1d = sql_canon.extract_ast_features(ref_ev_1d['sql'])
                ref_tables_1d = {t.casefold() for t in ref_feats_1d['table_list']}
                ref_setop_1d = ref_feats_1d['set_op_kind']
                ref_nodist_key_1d = _strip_top_distinct_key(ref_ev_1d['sql'])
                aligned_llm_1d = []
                for ev in llm_passes_1d:
                    ev_k_1d = self.key(ev['sql'])
                    lf = sql_canon.extract_ast_features(ev['sql'])
                    v6_1d_ok = True
                    if self.llm_uninf_verify_override_v6:
                        v6_1d_ok = (
                            lf['join_count'] == ref_feats_1d['join_count']
                            and lf['has_group_by'] == ref_feats_1d['has_group_by']
                            and lf['has_having'] == ref_feats_1d['has_having']
                            and (
                                ev_k_1d not in self._llm_verified_keys
                                or _strip_top_distinct_key(ev['sql']) == ref_nodist_key_1d
                            )
                        )
                    if (
                        not lf['has_distinct']
                        and {t.casefold() for t in lf['table_list']} == ref_tables_1d
                        and lf['set_op_kind'] == ref_setop_1d
                        and v6_1d_ok
                        and (
                            catalog is None
                            or schema_validator.validate_sql_against_schema(ev['sql'], catalog)['counts'][
                                'suspicious_non_fk_join'
                            ]
                            == 0
                        )
                    ):
                        aligned_llm_1d.append(ev)
                if aligned_llm_1d:
                    pool = aligned_llm_1d

        # 2. Generalized keepjoin: if cand_a is strictly cand_b + a completely unused JOIN
        #    and BOTH are in pool, drop the bloated unused-join candidate cand_a and transfer
        #    its votes transitively down descending join_count (2-join -> 1-join -> 0-join).
        if 'keepjoin' in self.experiments and len(pool) >= 2:
            pool_keys_now = {self.key(e['sql']) for e in pool}
            join_counts = {
                self.key(e['sql']): sql_canon.extract_ast_features(e['sql'])['join_count']
                for e in pool
            }
            ordered_by_joins = sorted(
                pool,
                key=lambda e: -join_counts[self.key(e['sql'])],
            )
            trimmed_out: set[str] = set()
            for ev in ordered_by_joins:
                ek = self.key(ev['sql'])
                if join_counts[ek] <= 0 or ek in trimmed_out:
                    continue
                trimmed = repairs_v2.repair_jointrim(ev['sql'], schema=catalog)
                # Prefer the simplest surviving equivalent candidate in pool.
                matches = [
                    self.key(t)
                    for t in trimmed
                    if self.key(t) in pool_keys_now
                    and self.key(t) != ek
                    and self.key(t) not in trimmed_out
                ]
                if matches:
                    target_key = min(matches, key=lambda k: join_counts.get(k, 99))
                    trimmed_out.add(ek)
                    self._inherited_votes[target_key] = (
                        _eff_votes(target_key) + _eff_votes(ek)
                    )
            kept_pool = [ev for ev in pool if self.key(ev['sql']) not in trimmed_out]
            if kept_pool:
                pool = kept_pool

        # 3. Empty-public aligned header guard: if an aligned empty-pub refinement passed,
        #    drop the unaligned swapped-header parent it replaced.
        if example_is_empty and self._empty_aligned_keys and len(pool) >= 2:
            aligned_in_pool = [ev for ev in pool if self.key(ev['sql']) in self._empty_aligned_keys]
            if aligned_in_pool:
                aligned_keys = {self.key(ev['sql']) for ev in aligned_in_pool}
                filtered_pool = []
                for ev in pool:
                    al = repairs_v2.align_empty_public_projection(ev['sql'], example)
                    if al and self.key(al) in aligned_keys:
                        continue
                    filtered_pool.append(ev)
                if filtered_pool:
                    pool = filtered_pool

        # 4. P3: Empty/zero-public LOWER() casefold guard: if a casefolded refinement of a passing
        #    uninformative query ALSO passed public, drop the non-casefolded parent.
        _cf_uninf_s6 = uninformative_example if self.fix_casefold_probes_v4 else example_is_empty
        if self.empty_casefold_refine and _cf_uninf_s6 and self._empty_casefold_parents and len(pool) >= 2:
            pool_keys_cf = {self.key(e['sql']) for e in pool}
            superseded = {
                parent_k
                for child_k, parent_k in self._empty_casefold_parents.items()
                if child_k in pool_keys_cf
            }
            if superseded:
                kept_cf = [ev for ev in pool if self.key(ev['sql']) not in superseded]
                if kept_cf:
                    pool = kept_cf

        # 5. v4: Exact numeral boundary guard: if `= N` refinement of `>= N` ALSO passed public,
        #    drop the `>= N` parent.
        if self.pass_numeral_boundary and self._numeral_boundary_parents and len(pool) >= 2:
            pool_keys_nb = {self.key(e['sql']) for e in pool}
            superseded_nb = {
                parent_k
                for child_k, parent_k in self._numeral_boundary_parents.items()
                if child_k in pool_keys_nb
            }
            if superseded_nb:
                kept_nb = [ev for ev in pool if self.key(ev['sql']) not in superseded_nb]
                if kept_nb:
                    pool = kept_nb

        # 5b. v5: Alphabetical ORDER BY FK-to-text guard: if repaired ORDER BY text ALSO passed public,
        #     drop the ORDER BY *_id parent.
        if self.alpha_order_fk_v5 and self._alpha_order_parents and len(pool) >= 2:
            pool_keys_ao = {self.key(e['sql']) for e in pool}
            superseded_ao = {
                parent_k
                for child_k, parent_k in self._alpha_order_parents.items()
                if child_k in pool_keys_ao
            }
            if superseded_ao:
                kept_ao = [ev for ev in pool if self.key(ev['sql']) not in superseded_ao]
                if kept_ao:
                    pool = kept_ao

        # 5c. v6: Hallucinated filter guard on empty/uninformative public DB: if stripped query
        #     ALSO passed public, drop the hallucinated-filter parent.
        if self.hallucinated_filter_v6 and self._hallucinated_filter_parents and len(pool) >= 2:
            pool_keys_hf = {self.key(e['sql']) for e in pool}
            superseded_hf = {
                parent_k
                for child_k, parent_k in self._hallucinated_filter_parents.items()
                if child_k in pool_keys_hf
            }
            if superseded_hf:
                kept_hf = [ev for ev in pool if self.key(ev['sql']) not in superseded_hf]
                if kept_hf:
                    pool = kept_hf

        # 5d. v6: GROUP BY entity.name/title -> entity.PK guard: if PK-grouped refinement ALSO
        #     passed public, drop the display-name parent.
        if self.groupby_name_to_pk_v6 and self._groupby_pk_parents and len(pool) >= 2:
            pool_keys_gp = {self.key(e['sql']) for e in pool}
            superseded_gp = {
                parent_k
                for child_k, parent_k in self._groupby_pk_parents.items()
                if child_k in pool_keys_gp
            }
            if superseded_gp:
                kept_gp = [ev for ev in pool if self.key(ev['sql']) not in superseded_gp]
                if kept_gp:
                    pool = kept_gp

        # 5e. v6: AVG/SUM unused-join -> `IN (SELECT ...)` guard: drop superseded parent.
        if self.avg_sum_unused_join_to_in_v6 and self._avg_sum_in_parents and len(pool) >= 2:
            pool_keys_as = {self.key(e['sql']) for e in pool}
            superseded_as = {
                parent_k
                for child_k, parent_k in self._avg_sum_in_parents.items()
                if child_k in pool_keys_as
            }
            if superseded_as:
                kept_as = [ev for ev in pool if self.key(ev['sql']) not in superseded_as]
                if kept_as:
                    pool = kept_as

        # 5f. v6: `NOT EXISTS (... outer_pred)` -> `EXCEPT` guard: drop superseded parent.
        if self.not_exists_outer_pred_fix_v6 and self._not_exists_except_parents and len(pool) >= 2:
            pool_keys_ne = {self.key(e['sql']) for e in pool}
            superseded_ne = {
                parent_k
                for child_k, parent_k in self._not_exists_except_parents.items()
                if child_k in pool_keys_ne
            }
            if superseded_ne:
                kept_ne = [ev for ev in pool if self.key(ev['sql']) not in superseded_ne]
                if kept_ne:
                    pool = kept_ne

        # 5g. v6: Unmentioned leaf COUNT join guard: drop bloated leaf-count parent.
        if self.drop_unment_leaf_count_join_v6 and self._unment_leaf_count_parents and len(pool) >= 2:
            pool_keys_lc = {self.key(e['sql']) for e in pool}
            superseded_lc = {
                parent_k
                for child_k, parent_k in self._unment_leaf_count_parents.items()
                if child_k in pool_keys_lc
            }
            if superseded_lc:
                kept_lc = [ev for ev in pool if self.key(ev['sql']) not in superseded_lc]
                if kept_lc:
                    pool = kept_lc

        # 5h. v6: `both ...` + `AND EXISTS` -> `INTERSECT` guard: drop any `AND EXISTS` parent
        #     whose INTERSECT rewrite is ALREADY in `pool` (covers LOWER() casefold siblings too!).
        if self.both_exists_to_intersect_v6 and self._both_exists_intersect_parents and len(pool) >= 2:
            pool_keys_be = {self.key(e['sql']) for e in pool}
            child_keys_be = set(self._both_exists_intersect_parents.keys()) & pool_keys_be
            if child_keys_be:
                superseded_be = {
                    parent_k
                    for child_k, parent_k in self._both_exists_intersect_parents.items()
                    if child_k in child_keys_be
                }
                for ev in pool:
                    ek = self.key(ev['sql'])
                    if ek in child_keys_be:
                        continue
                    for rc in repairs_v2.repair_both_exists_to_intersect(ev['sql'], question=question):
                        if self.key(rc) in child_keys_be:
                            superseded_be.add(ek)
                            break
                if superseded_be:
                    kept_be = [ev for ev in pool if self.key(ev['sql']) not in superseded_be]
                    if kept_be:
                        pool = kept_be

        # 5i. v7: On `both ...` queries, prefer a passing INTERSECT candidate when present.
        if (
            self.stage6_both_intersect_v7
            and passed
            and len(pool) >= 2
            and re.search(r'\bboth\b', question, re.I)
        ):
            def _has_intersect(sql_str: str) -> bool:
                t_bi = sql_canon.parse_query(sql_str)
                return t_bi is not None and any(isinstance(n, exp.Intersect) for n in t_bi.walk())

            inter_pool = [ev for ev in pool if _has_intersect(ev['sql'])]
            if inter_pool and len(inter_pool) < len(pool):
                pool = inter_pool

        # 5j. v7: On uninformative scalar-zero/null examples (`[[0]]`/`[[None]]`) with `\bor\b` in question,
        #     if a passing UNION candidate exists, drop candidates that have neither UNION nor OR.
        if (
            self.stage6_uninf_or_union_v7
            and passed
            and len(pool) >= 2
            and uninformative_example
            and not example_is_empty
            and re.search(r'\bor\b', question, re.I)
        ):
            def _has_union_op(sql_str: str) -> bool:
                t_uu = sql_canon.parse_query(sql_str)
                return t_uu is not None and any(isinstance(n, exp.Union) for n in t_uu.walk())

            def _has_or_pred(sql_str: str) -> bool:
                t_or = sql_canon.parse_query(sql_str)
                return t_or is not None and any(isinstance(n, exp.Or) for n in t_or.walk())

            if any(_has_union_op(ev['sql']) for ev in pool):
                kept_uu = [ev for ev in pool if _has_union_op(ev['sql']) or _has_or_pred(ev['sql'])]
                if kept_uu:
                    pool = kept_uu

        # 5k. v7: When question lacks nullness cues, prefer passing candidates without `IS NOT NULL`
        #     over candidates adding `IS NOT NULL`.
        if (
            self.stage6_is_not_null_nocue_v7
            and passed
            and len(pool) >= 2
            and not re.search(r'\b(null|nullable|empty|blank|missing|non[- ]?null|not\s+null)\b', question, re.I)
        ):
            def _has_is_not_null(sql_str: str) -> bool:
                t_inn = sql_canon.parse_query(sql_str)
                if t_inn is None:
                    return False
                return any(
                    isinstance(n, exp.Not)
                    and isinstance(n.this, exp.Is)
                    and isinstance(n.this.expression, exp.Null)
                    for n in t_inn.walk()
                )

            no_inn = [ev for ev in pool if not _has_is_not_null(ev['sql'])]
            if no_inn and len(no_inn) < len(pool):
                pool = no_inn

        # 6b. v6: When example['columns'] == ['count(*)'] and question lacks a distinct cue,
        #     prefer a passing single-column COUNT(*) query whose table tokens have strictly higher
        #     question lexical overlap over competing single-column COUNT(DISTINCT col) queries.
        if (
            self.stage6_count_star_lex_v6
            and passed
            and len(pool) >= 2
            and list(example.get('columns') or []) == ['count(*)']
            and not re.search(r'\b(distinct|unique|different)\b', question, re.I)
        ):
            q_toks_cs = set(re.findall(r'[a-z]+', question.lower()))

            def _count_proj_kind_and_ov(sql_str: str) -> tuple[str | None, int]:
                t_cs = sql_canon.parse_query(sql_str)
                if not isinstance(t_cs, exp.Select) or len(t_cs.expressions) != 1:
                    return (None, 0)
                c_node = t_cs.expressions[0].unalias()
                if not isinstance(c_node, exp.Count):
                    return (None, 0)
                tbl_toks = set(
                    re.findall(r'[a-z]+', ' '.join(sql_canon.extract_table_list(t_cs)).lower())
                )
                ov = len(tbl_toks & q_toks_cs)
                if isinstance(c_node.this, exp.Star):
                    return ('star', ov)
                if isinstance(c_node.this, exp.Distinct):
                    return ('distinct', ov)
                return (None, ov)

            star_ov_scores: list[int] = []
            distinct_ev_ovs: list[tuple[str, int]] = []
            for ev in pool:
                kind_cs, ov_cs = _count_proj_kind_and_ov(ev['sql'])
                if kind_cs == 'star':
                    star_ov_scores.append(ov_cs)
                elif kind_cs == 'distinct':
                    distinct_ev_ovs.append((self.key(ev['sql']), ov_cs))
            if star_ov_scores and distinct_ev_ovs:
                max_star_ov = max(star_ov_scores)
                drop_dist_keys = {ek for ek, d_ov in distinct_ev_ovs if d_ov < max_star_ov}
                if drop_dist_keys:
                    kept_cs = [ev for ev in pool if self.key(ev['sql']) not in drop_dist_keys]
                    if kept_cs:
                        pool = kept_cs

        if len(pool) == 1:
            return {'tool': 'submit', 'sql': pool[0]['sql']}

        min_passing_joins = min(
            sql_canon.extract_ast_features(e['sql'])['join_count'] for e in pool
        )
        has_high_consensus_nonempty = (
            self.use_llm
            and self.llm_vote_bonus
            and (not uninformative_example)
            and any(
                _eff_votes(self.key(ev['sql'])) >= 3
                and not _has_blocking_example_defect(ev['sql'], ev['observation'], example, ordered, catalog)
                for ev in pool
            )
        )
        non_llm_pool = [
            ev for ev in pool if self.key(ev['sql']) not in self._llm_new_pass_keys
        ]
        non_orig_non_llm_joins = [
            sql_canon.extract_ast_features(ev['sql'])['join_count']
            for ev in non_llm_pool
            if ev['sql'] != original
        ]
        llm_simplifies_overjoined_uninf = (
            self.use_llm
            and self.llm_vote_bonus
            and uninformative_example
            and bool(non_orig_non_llm_joins)
            and min(non_orig_non_llm_joins) >= 2
            and not any(_is_single_table_no_subquery_sql(ev['sql']) for ev in non_llm_pool)
            and any(
                self.key(ev['sql']) in self._llm_new_pass_keys
                and _is_single_table_no_subquery_sql(ev['sql'])
                for ev in pool
            )
        )

        # 6a. Learned JSON reranker (when enabled & submission/reranker.py + model exist).
        if self.use_reranker:
            reranker_mod = _get_reranker_module()
            model = _load_cached_reranker_model(self.reranker_model_path)
            if reranker_mod is not None and model is not None:
                effective_model = model
                use_llm_bonus = bool(
                    self.use_llm
                    and self.llm_vote_bonus
                    and (self._llm_verified_keys or self._llm_new_pass_keys)
                )
                if use_llm_bonus:
                    if has_high_consensus_nonempty:
                        new_pass_w = 0.0
                    elif llm_simplifies_overjoined_uninf:
                        new_pass_w = 0.45
                    else:
                        new_pass_w = 0.15
                    effective_model = {
                        **model,
                        'weights': {
                            **model.get('weights', {}),
                            'llm_verified_bonus': 0.45,
                            'llm_new_pass_bonus': new_pass_w,
                        },
                    }
                cand_dicts = []
                for idx, ev in enumerate(pool):
                    ck = self.key(ev['sql'])
                    edit_sim = (
                        reranker_mod.compute_edit_similarity(ev['sql'], original)
                        if hasattr(reranker_mod, 'compute_edit_similarity')
                        else SequenceMatcher(None, original, ev['sql']).ratio()
                    )
                    feats = reranker_mod.extract_candidate_features(
                        ev['sql'],
                        feedback=ev['observation'],
                        example=example,
                        question=question,
                        schema_catalog=catalog,
                        canonical_votes=_eff_votes(ck),
                        total_hint_votes=total_hint_votes,
                        is_original=(ev['sql'] == original),
                        is_hint=(ck in hint_canon_keys),
                        repair_hops=self._source_hops.get(ck, 0),
                        edit_sim_to_issue=edit_sim,
                        min_passing_joins=min_passing_joins,
                        ordered=ordered,
                    )
                    if use_llm_bonus:
                        feats['llm_verified_bonus'] = 1.0 if ck in self._llm_verified_keys else 0.0
                        feats['llm_new_pass_bonus'] = 1.0 if ck in self._llm_new_pass_keys else 0.0
                        tie_k: tuple[Any, ...] = (
                            ck in self._llm_verified_keys,
                            _eff_votes(ck),
                            ev['sql'] == original,
                            -idx,
                        )
                    else:
                        tie_k = (_eff_votes(ck), ev['sql'] == original, -idx)
                    cand_dicts.append(
                        {
                            'sql': ev['sql'],
                            'features': feats,
                            'tie_key': tie_k,
                        }
                    )
                chosen = reranker_mod.select_best_candidate(cand_dicts, model=effective_model)
                return {'tool': 'submit', 'sql': chosen['sql']}

        # 6b. Train-verified v2 heuristic selector fallback.
        pool_canon_keys = {self.key(e['sql']) for e in pool}
        if self.v2_heuristic_select:
            wants_distinct = bool(re.search(r'\b(distinct|unique|different)\b', question, re.I))

            def _heuristic_key(ev: dict[str, Any]) -> tuple[float, int, bool]:
                sql = ev['sql']
                ck = self.key(sql)
                ev_votes = _eff_votes(ck)
                feats = sql_canon.extract_ast_features(sql)
                score = 0.0
                # Strongest structural signals (verified on 480 train tasks):
                if catalog is not None:
                    chk = schema_validator.validate_sql_against_schema(sql, catalog)
                    c = chk['counts']
                    score -= 6.0 * (c['tautology_join'] + c['type_incompatible_join'])
                    score -= 4.0 * c['suspicious_non_fk_join']
                    score -= 5.0 * (c['unresolved_table'] + c['unresolved_column'] + c['ambiguous_column'])
                # Generalized keepjoin: if stripping a strictly unused JOIN yields another query ALREADY in pool!
                if 'keepjoin' in self.experiments and feats['join_count'] > min_passing_joins:
                    trimmed = repairs_v2.repair_jointrim(sql, schema=catalog)
                    if any(self.key(t) in pool_canon_keys for t in trimmed):
                        score -= 8.0
                # Exact `ordered` flag alignment (100% exact on train).
                if ordered and not feats['has_order_by']:
                    score -= 2.5
                elif (not ordered) and feats['has_order_by'] and not feats['has_limit']:
                    score -= 2.5
                # Header alignment with example['columns'] (critical on empty-pub).
                score += (1.5 if example_is_empty else 0.4) * _norm_header_alignment(sql, example)
                # Direct empty-pub alignment bonus.
                if ck in self._empty_aligned_keys:
                    score += 2.0
                if self.use_llm and self.llm_vote_bonus:
                    if ck in self._llm_verified_keys:
                        score += 2.0
                    elif ck in self._llm_new_pass_keys and not has_high_consensus_nonempty:
                        score += 1.0
                # Hint consensus under canonical AST identity.
                score += 1.5 * ev_votes
                # Mild penalty for extra joins beyond the simplest passing query.
                if feats['join_count'] > min_passing_joins:
                    score -= 0.75 * (feats['join_count'] - min_passing_joins)
                # Guarded distinct preference: ONLY penalize spurious DISTINCT on single-table + non-empty public!
                if (
                    feats['has_distinct']
                    and not wants_distinct
                    and feats['join_count'] == 0
                    and not example_is_empty
                ):
                    score -= 0.4
                # Mild preference against unnecessary LEFT JOIN when an INNER JOIN also passes.
                if feats['has_left_join'] and any(
                    not sql_canon.extract_ast_features(other['sql'])['has_left_join'] for other in pool
                ):
                    score -= 0.3
                return (round(score, 6), ev_votes, sql == original)

            best = max(pool, key=_heuristic_key)
            return {'tool': 'submit', 'sql': best['sql']}

        # 6c. Default v1-style vote selection (with inherited votes, empty-pub alignment & fixed guards).
        best = max(
            pool,
            key=lambda e: (
                _eff_votes(self.key(e['sql'])),
                bool(
                    self.use_llm
                    and self.llm_vote_bonus
                    and (
                        self.key(e['sql']) in self._llm_verified_keys
                        or (self.key(e['sql']) in self._llm_new_pass_keys and not has_high_consensus_nonempty)
                    )
                ),
                self.key(e['sql']) in self._empty_aligned_keys,
                e['sql'] == original,
            ),
        )
        if (
            self.conservative_distinct
            and passed
            and best['sql'] != original
            and any(e['sql'] == original for e in passed)
            and not example_is_empty
            and not re.search(r'\b(distinct|unique|different)\b', question, re.I)
        ):
            best_feats = sql_canon.extract_ast_features(best['sql'])
            if best_feats['join_count'] == 0 and best_feats['has_distinct']:
                tree = sql_canon.parse_query(best['sql'])
                if isinstance(tree, exp.Select) and tree.args.get('distinct'):
                    tree.set('distinct', None)
                    if self.key(tree.sql(dialect='sqlite')) == self.key(original):
                        return {'tool': 'submit', 'sql': original}
        if (
            'keepjoin' in self.experiments
            and best['sql'] != original
            and any(e['sql'] == original for e in passed)
        ):
            form = single_table_form(original)
            if form and any(
                single_table_form(sql) == form
                for sql in repairs_v2.repair_jointrim(best['sql'], schema=catalog)
            ):
                return {'tool': 'submit', 'sql': original}
        return {'tool': 'submit', 'sql': best['sql']}


_LEGACY_BOOL_SWITCHES = {
    'use_hints', 'local_repairs', 'projection_repairs', 'conservative_distinct',
    'schema_repairs', 'fk', 'grouped', 'early', 'memo', 'count_repair',
    'casefold', 'jointrim', 'groupkey', 'aggregate', 'boundary', 'toplimit',
    'unlimit', 'sortwords', 'textmatch', 'keepjoin', 'frequency', 'rowcount',
    'groupdrop', 'setdiff', 'groupunique',
}

_V2_BOOL_SWITCHES = {
    'v2', 'canon_dedup', 'empty_fp_defense', 'empty_col_align',
    'schema_fp_check', 'feedback_scheduler',
    'value_probes', 'compose_repairs', 'left_to_inner', 'order_align',
    'numeral_boundary', 'use_reranker', 'v2_heuristic_select',
    'repair_suspicious_joins', 'probe_priority', 'schema_on_col_mismatch',
    'empty_casefold_refine',
    'all_any_rewrite', 'pub_fail_ast_v4', 'pass_numeral_boundary',
    'unblock_empty_zero_repair', 'fix_casefold_probes_v4',
    'lexical_col_sub_v5', 'alpha_order_fk_v5',
    'groupby_name_to_pk_v6',
    'hallucinated_filter_v6', 'proj_on_high_vote_hint_v6', 'avg_sum_unused_join_to_in_v6',
    'not_exists_outer_pred_fix_v6', 'most_groupby_sum_pub_fail_v6', 'single_tbl_swap_pub_fail_v6',
    'stage6_count_star_lex_v6', 'drop_unment_leaf_count_join_v6', 'both_exists_to_intersect_v6',
    'use_llm', 'llm_use_retrieve', 'llm_seeded_retry', 'llm_vote_bonus', 'llm_schema_autofix',
    'llm_nonempty_risky_verify', 'llm_nonempty_risky_v6',
    'llm_uninf_verify_override_v6', 'llm_uninf_spur_distinct_verify',
    'or_and_precedence_v7', 'in_subq_fk_col_fix_v7', 'groupby_to_in_subq_v7',
    'in_scope_lit_swap_v7', 'stage6_is_not_null_nocue_v7',
    'stage6_both_intersect_v7', 'stage6_uninf_or_union_v7', 'skip_misaligned_parent_v7',
}

_INT_SWITCHES = {
    'llm_max_generations': (1, 6),
    'llm_max_new_tokens': (1, 2048),
    'cpu_threads': (1, 64),
}

_OPT_INT_SWITCHES = {
    'llm_uninf_max_generations': (1, 6),
}

_OPT_STR_SWITCHES = {
    'reranker_model_path', 'llm_base_model', 'llm_adapter_dir', 'llm_trace_log_path',
    'llm_dtype', 'llm_device', 'llm_trigger_mode',
}

_ALLOWED_LLM_DTYPES = frozenset({'auto', 'float32', 'fp32', 'bfloat16', 'bf16', 'float16', 'fp16'})


def create_agent(checkpoint=None):
    config = {} if checkpoint is None else json.loads(Path(checkpoint).read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Checkpoint must be a JSON object')
    allowed = (
        _LEGACY_BOOL_SWITCHES
        | _V2_BOOL_SWITCHES
        | set(_INT_SWITCHES)
        | set(_OPT_INT_SWITCHES)
        | _OPT_STR_SWITCHES
    )
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f'Unknown checkpoint keys: {sorted(unknown)}')
    for key, value in config.items():
        if key in _LEGACY_BOOL_SWITCHES or key in _V2_BOOL_SWITCHES:
            if type(value) is not bool:
                raise ValueError(f'Checkpoint switch {key!r} must be bool')
        elif key in _INT_SWITCHES:
            lo, hi = _INT_SWITCHES[key]
            if type(value) is not int or not (lo <= value <= hi):
                raise ValueError(f'Checkpoint setting {key!r} must be int in [{lo}, {hi}]')
        elif key in _OPT_INT_SWITCHES:
            if value is not None:
                lo, hi = _OPT_INT_SWITCHES[key]
                if type(value) is not int or not (lo <= value <= hi):
                    raise ValueError(f'Checkpoint setting {key!r} must be int in [{lo}, {hi}] or null')
        elif key in _OPT_STR_SWITCHES:
            if value is not None and not isinstance(value, str):
                raise ValueError(f'Checkpoint setting {key!r} must be str or null')
    if 'llm_trigger_mode' in config and config['llm_trigger_mode'] not in LLM_TRIGGER_MODES:
        raise ValueError(f"Unsupported llm_trigger_mode: {config['llm_trigger_mode']!r}")
    if config.get('llm_dtype') is not None and config['llm_dtype'] not in _ALLOWED_LLM_DTYPES:
        raise ValueError(f"Unsupported llm_dtype: {config['llm_dtype']!r}")
    if config.get('llm_device') is not None:
        dev = config['llm_device']
        if dev not in ('auto', 'cpu', 'cuda') and not re.fullmatch(r'cuda:\d+', dev):
            raise ValueError(f"Unsupported llm_device: {dev!r}")
    return QueryMendAgent(**config)
