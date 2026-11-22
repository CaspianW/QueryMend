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


def _has_example_defect(
    sql: str,
    feedback: dict[str, Any],
    example: dict[str, Any],
    ordered: bool,
    catalog: Any,
) -> bool:
    """Return True if a passing candidate has a structural/ordered/header/schema defect."""
    diff = repairs_v2.classify_feedback_diff(feedback, example, ordered=ordered, sql=sql)
    if diff['missing_or_spurious_order_by'] is not None:
        return True
    if diff['ex_has_agg_mismatch']:
        return True
    if diff['example_is_empty'] and repairs_v2.align_empty_public_projection(sql, example) is not None:
        return True
    if catalog is not None:
        chk = schema_validator.validate_sql_against_schema(sql, catalog)
        if not chk['valid'] or chk['has_join_defect']:
            return True
    return False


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
        empty_probe_check=False,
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
        # optional offline live-LLM / LoRA switches (strictly OFF in CPU configs)
        use_llm=False,
        llm_use_retrieve=False,
        llm_max_generations=2,
        llm_max_new_tokens=512,
        llm_base_model=None,
        llm_adapter_dir=None,
        llm_trace_log_path=None,
        llm_generator=None,
        **experiments,
    ):
        self.experiments = [name for name, enabled in experiments.items() if enabled]
        self.v2 = bool(v2)
        self.canon_dedup = bool(canon_dedup)
        self.empty_fp_defense = bool(empty_fp_defense)
        self.empty_col_align = bool(empty_col_align)
        self.schema_fp_check = bool(schema_fp_check)
        self.empty_probe_check = bool(empty_probe_check)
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

        self.use_llm = bool(use_llm)
        self.llm_use_retrieve = bool(llm_use_retrieve)
        self.llm_max_generations = llm_max_generations
        self.llm_max_new_tokens = llm_max_new_tokens
        self.llm_base_model = llm_base_model
        self.llm_adapter_dir = llm_adapter_dir
        self.llm_trace_log_path = llm_trace_log_path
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

        # Episode-local tracking (for probe mapping, hop tracking, and LLM dedup).
        self._probe_meta: dict[str, dict[str, Any]] = {}
        self._source_hops: dict[str, int] = {}
        self._inherited_votes: dict[str, int] = {}
        self._probe_grounded_keys: set[str] = set()
        self._empty_aligned_keys: set[str] = set()
        self._empty_casefold_parents: dict[str, str] = {}
        self._llm_checked_canon: set[str] = set()
        self._llm_attempts = 0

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

        def _emit_check(sql: str, hops: int = 1) -> dict[str, Any]:
            ckey = self.key(sql)
            if ckey not in self._source_hops:
                self._source_hops[ckey] = hops
            return {'tool': 'check', 'sql': sql}

        # Validate and canonical-vote hints.
        valid_hints = [s for s in (hints or []) if sql_canon.parse_query(s) is not None]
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

        def _eff_votes(ck: str) -> int:
            return max(votes[ck], self._inherited_votes.get(ck, 0))

        # ------------------------------------------------------------------
        # Stage 3: Public-FP Defense when `passed` is non-empty
        # ------------------------------------------------------------------
        if passed and remaining:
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
                if need_schema_for_fp:
                    return {'tool': 'schema'}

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

            # 3d. Empty-public string-filter DB value probe (catches case mismatch passing empty public DB!).
            if self.empty_probe_check and example_is_empty and remaining >= 1:
                best_pass = max(passed, key=lambda e: (_eff_votes(self.key(e['sql'])), e['sql'] == original))
                for ex_ev in executed:
                    meta = self._probe_meta.get(ex_ev['sql'])
                    if not meta or not ex_ev['observation'].get('ok'):
                        continue
                    obs_rows = ex_ev['observation'].get('rows') or []
                    if not obs_rows:
                        continue
                    for cand in repairs_v2.rewrite_literals_from_probe(
                        meta['source_sql'],
                        meta['column'],
                        obs_rows,
                        target_table=meta['table'],
                        target_literals=meta['literals'],
                    ):
                        if "LIKE '%" not in cand.upper() and _can_check(cand):
                            ck = self.key(cand)
                            self._inherited_votes[ck] = max(
                                self._inherited_votes.get(ck, 0), _eff_votes(self.key(meta['source_sql']))
                            )
                            self._probe_grounded_keys.add(ck)
                            return _emit_check(cand, hops=self._source_hops.get(self.key(meta['source_sql']), 0) + 1)

                if remaining >= 2 and not executed:
                    probes = repairs_v2.build_value_probe_queries(best_pass['sql'], schema=catalog, max_probes=2, limit=8)
                    probes.sort(key=lambda p: 0 if p['probe_kind'] == 'like' else 1)
                    for probe in probes:
                        if probe['sql'] not in exact_executed:
                            self._probe_meta[probe['sql']] = {**probe, 'source_sql': best_pass['sql']}
                            return {'tool': 'execute', 'sql': probe['sql']}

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

            # 3f. P3: Empty-public string `LOWER()` refinement (verified 0/38 regressions on train+val).
            if self.empty_casefold_refine and example_is_empty and remaining >= 1 and not self._empty_casefold_parents:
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

        if (not passed or all_passed_hard_defective) and remaining:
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
                    )
                    for cand in repairs[:max_per_event]:
                        if _can_check(cand):
                            return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)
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
                    for cand in repairs_v2.rewrite_literals_from_probe(
                        src_sql,
                        meta['column'],
                        obs_rows,
                        target_table=meta['table'],
                        target_literals=meta['literals'],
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
                                cf_list[0], example, schema=catalog, grouped=self.grouped, feedback=ev['observation']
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
                        ev['sql'], example, schema=catalog, grouped=self.grouped, feedback=ev['observation']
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

            # --- 4.4: String literal repairs (casefold + P1 immediate DB value probe) ---
            empty_res_sources = [
                ev for ev in ok_sources
                if diffs[id(ev)]['empty_result_on_nonempty_example'] or diffs[id(ev)]['zero_count_on_nonzero_example']
            ]

            def _pick_probe_action(target_sources: list[dict[str, Any]]) -> dict[str, Any] | None:
                if not self.value_probes or remaining < 2 or len(executed) >= 2:
                    return None
                need_schema_for_probe = False
                for ev in target_sources:
                    probes = repairs_v2.build_value_probe_queries(
                        ev['sql'], schema=catalog, max_probes=2, limit=8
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
                    already_folded_sigs: set[tuple[str, tuple[str, ...]]] = set()
                    for ev_c in checked:
                        if 'LOWER(' in ev_c['sql'].upper():
                            for t in repairs_v2.extract_string_filter_targets(ev_c['sql'], schema=catalog):
                                already_folded_sigs.add((t['column'].casefold(), tuple(sorted(t['literals']))))
                    for ev in str_filter_sources:
                        tgts = repairs_v2.extract_string_filter_targets(ev['sql'], schema=catalog)
                        sigs_ev = {(t['column'].casefold(), tuple(sorted(t['literals']))) for t in tgts if t['op'] in ('eq', 'neq', 'in')}
                        if sigs_ev and sigs_ev.issubset(already_folded_sigs):
                            continue
                        cf_cands = repairs_v2.casefold_repairs(ev['sql'])
                        if cf_cands and _can_check(cf_cands[0]):
                            return _emit_check(cf_cands[0], hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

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
            else:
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
                            return _emit_check(cand, hops=self._source_hops.get(self.key(ev['sql']), 0) + 1)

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

            # Broader casefold on non-empty wrong results (e.g. IN / OR partial miss).
            if 'casefold' in self.experiments:
                for ev in ok_sources:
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

            # --- 4.7: Residual fallback (non-empty DB probes & legacy optional modes) ---
            if self.value_probes and remaining >= 2 and len(executed) < 2:
                for ev in ok_sources:
                    probes = repairs_v2.build_value_probe_queries(
                        ev['sql'], schema=catalog, max_probes=2, limit=8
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
        if self.use_llm and remaining >= 1:
            need_llm = (not passed) or (
                uninformative_example
                and all(
                    _has_example_defect(e['sql'], e['observation'], example, ordered, catalog)
                    for e in passed
                )
            )
            if need_llm:
                if schema is None and remaining >= 2:
                    return {'tool': 'schema'}
                if self.llm_use_retrieve and retrieved is None and remaining >= 3:
                    query_text = (question + " " + original)[:2000]
                    return {'tool': 'retrieve', 'query': query_text}
                client = self._ensure_llm_client(task_id)
                if client is not None:
                    failed_attempts = [
                        {'sql': e['sql'], 'feedback': e['observation']}
                        for e in checked
                        if not e['observation'].get('matches_example')
                    ]
                    hint_payload = [
                        {
                            'sql': s,
                            'feedback': next(
                                (e['observation'] for e in checked if self.key(e['sql']) == self.key(s)),
                                None,
                            ),
                        }
                        for s in unique_hints
                    ]
                    while client.can_generate():
                        proposed_sql, _rec = client.propose_sql(
                            question=question,
                            schema=schema,
                            issue_sql=original,
                            example=example,
                            ordered=ordered,
                            execution_feedback=checked[0]['observation'] if checked else None,
                            hint_candidates=hint_payload,
                            retrieved_examples=retrieved,
                            failed_attempts=failed_attempts[-3:],
                        )
                        self._llm_attempts += 1
                        if proposed_sql and _can_check(proposed_sql):
                            return _emit_check(proposed_sql, hops=2)
                        failed_attempts.append(
                            {
                                'sql': proposed_sql or '',
                                'feedback': {
                                    'ok': False,
                                    'error': {
                                        'type': 'RejectedCandidate',
                                        'message': (
                                            'Candidate was already checked; generate a distinct SQL query.'
                                            if proposed_sql
                                            else 'Completion did not yield a valid read-only SQLite SELECT query.'
                                        ),
                                    },
                                },
                            }
                        )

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

        # 4. P3: Empty-public LOWER() casefold guard: if a casefolded refinement of a passing
        #    empty-pub query ALSO passed public, drop the non-casefolded parent.
        if self.empty_casefold_refine and example_is_empty and self._empty_casefold_parents and len(pool) >= 2:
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

        if len(pool) == 1:
            return {'tool': 'submit', 'sql': pool[0]['sql']}

        min_passing_joins = min(
            sql_canon.extract_ast_features(e['sql'])['join_count'] for e in pool
        )

        # 6a. Learned JSON reranker (when enabled & submission/reranker.py + model exist).
        if self.use_reranker:
            reranker_mod = _get_reranker_module()
            model = _load_cached_reranker_model(self.reranker_model_path)
            if reranker_mod is not None and model is not None:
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
                    cand_dicts.append(
                        {
                            'sql': ev['sql'],
                            'features': feats,
                            'tie_key': (_eff_votes(ck), ev['sql'] == original, -idx),
                        }
                    )
                chosen = reranker_mod.select_best_candidate(cand_dicts, model=model)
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
                # Direct empty-pub alignment / DB-probe-grounded refinement bonus.
                if ck in self._empty_aligned_keys:
                    score += 2.0
                if ck in self._probe_grounded_keys:
                    score += 2.0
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
                self.key(e['sql']) in self._empty_aligned_keys,
                self.key(e['sql']) in self._probe_grounded_keys,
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
    'schema_fp_check', 'empty_probe_check', 'feedback_scheduler',
    'value_probes', 'compose_repairs', 'left_to_inner', 'order_align',
    'numeral_boundary', 'use_reranker', 'v2_heuristic_select',
    'repair_suspicious_joins', 'probe_priority', 'schema_on_col_mismatch',
    'empty_casefold_refine',
    'use_llm', 'llm_use_retrieve',
}

_INT_SWITCHES = {
    'llm_max_generations': (1, 6),
    'llm_max_new_tokens': (1, 2048),
}

_OPT_STR_SWITCHES = {
    'reranker_model_path', 'llm_base_model', 'llm_adapter_dir', 'llm_trace_log_path',
}


def create_agent(checkpoint=None):
    config = {} if checkpoint is None else json.loads(Path(checkpoint).read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Checkpoint must be a JSON object')
    allowed = _LEGACY_BOOL_SWITCHES | _V2_BOOL_SWITCHES | set(_INT_SWITCHES) | _OPT_STR_SWITCHES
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
        elif key in _OPT_STR_SWITCHES:
            if value is not None and not isinstance(value, str):
                raise ValueError(f'Checkpoint setting {key!r} must be str or null')
    return QueryMendAgent(**config)
