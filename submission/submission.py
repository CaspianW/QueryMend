"""QueryMend: deterministic, tool-feedback-driven SQLite repair.

Only observations enter the controller. No dataset, database, network, grading
reference or task-ID lookup is used. The optional checkpoint holds switches only.
"""
import json
from functools import lru_cache
from difflib import SequenceMatcher
import itertools
import re
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp


def parse_query(sql):
    if not isinstance(sql, str) or len(sql.encode('utf-8')) > 16000:
        return None
    try:
        trees = sqlglot.parse(sql, read='sqlite')
        if len(trees) == 1 and isinstance(trees[0], exp.Query):
            return trees[0]
    except sqlglot.errors.SqlglotError:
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
        # Rebuild a frequency question from its projected key and base table.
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
        # Exclude entity keys via EXCEPT, avoiding NOT IN's treatment of NULLs.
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


class QueryMendAgent:
    def __init__(self, use_hints=True, local_repairs=True, projection_repairs=False, conservative_distinct=False, schema_repairs=False, fk=False, grouped=False, early=False, memo=False, count_repair=False, **experiments):
        self.experiments = [name for name, enabled in experiments.items() if enabled]
        self.key = lru_cache(maxsize=64)(identity) if memo else identity
        self.count_repair = count_repair
        self.fk, self.grouped, self.early = fk, grouped, early
        self.schema_repairs = schema_repairs
        self.use_hints = use_hints
        self.local_repairs = local_repairs
        self.projection_repairs = projection_repairs
        self.conservative_distinct = conservative_distinct

    def act(self, observation):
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
        # Stable ordering: consensus first; preserve hint order for ties.
        candidates.sort(key=lambda sql: -votes[self.key(sql)])
        if self.early:
            # A passing top-voted candidate cannot lose to any lower-ranked hint.
            for sql in candidates:
                match = next((e for e in checked if self.key(e['sql']) == self.key(sql)), None)
                if match is None:
                    break
                if match['observation'].get('matches_example'):
                    candidates = []  # use the existing final selection and tie-breaker
                    break
        if observation['remaining']:
            for sql in candidates:
                if self.key(sql) not in seen:
                    return {'tool': 'check', 'sql': sql}

        passed = [event for event in checked if event['observation'].get('matches_example')]
        if not passed and self.local_repairs and observation['remaining']:
            # Successful execution with a wrong result is a more useful repair
            # starting point than a query that did not parse or resolve names.
            sources = sorted(checked, key=lambda e: not e['observation'].get('ok'))
            for event in sources:
                # Only expand initial candidates, avoiding oscillation/edit chains.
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


def create_agent(checkpoint=None):
    config = {} if checkpoint is None else json.loads(Path(checkpoint).read_text(encoding='utf-8'))
    allowed = {'use_hints', 'local_repairs', 'projection_repairs', 'conservative_distinct', 'schema_repairs', 'fk', 'grouped', 'early', 'memo', 'count_repair', 'casefold', 'jointrim', 'groupkey', 'aggregate', 'boundary', 'toplimit', 'unlimit', 'sortwords', 'textmatch', 'keepjoin', 'frequency', 'rowcount', 'groupdrop', 'setdiff', 'groupunique'}
    if set(config) - allowed or any(type(value) is not bool for value in config.values()):
        raise ValueError('Checkpoint must contain only boolean controller switches')
    return QueryMendAgent(**config)
