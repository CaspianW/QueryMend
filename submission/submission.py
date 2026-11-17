"""QueryMend: deterministic, tool-feedback-driven SQLite repair.

Only observations enter the controller. No dataset, database, network, grading
reference or task-ID lookup is used. The optional checkpoint holds switches only.
"""
import json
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


class QueryMendAgent:
    def __init__(self, use_hints=True, local_repairs=True):
        self.use_hints = use_hints
        self.local_repairs = local_repairs

    def act(self, observation):
        original = observation['issue_sql']
        history = observation['history']
        if not history and observation['remaining']:
            return {'tool': 'check', 'sql': original}

        checked = [event for event in history if event['tool'] == 'check']
        seen = {identity(event['sql']) for event in checked}
        hints = next((event['observation'] for event in history
                      if event['tool'] == 'repair_hint'), None)
        if self.use_hints and hints is None and observation['remaining']:
            return {'tool': 'repair_hint'}

        suggestions = [sql for sql in (hints or []) if parse_query(sql) is not None]
        votes = Counter(identity(sql) for sql in suggestions)
        candidates = list(dict.fromkeys(suggestions))
        # Stable ordering: consensus first; preserve hint order for ties.
        candidates.sort(key=lambda sql: -votes[identity(sql)])
        if observation['remaining']:
            for sql in candidates:
                if identity(sql) not in seen:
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
                    if identity(sql) not in seen:
                        return {'tool': 'check', 'sql': sql}

        pool = passed or [event for event in checked if event['observation'].get('ok')]
        if pool:
            best = max(pool, key=lambda e: (votes[identity(e['sql'])], e['sql'] == original))
            return {'tool': 'submit', 'sql': best['sql']}
        return {'tool': 'submit', 'sql': original}


def create_agent(checkpoint=None):
    config = {} if checkpoint is None else json.loads(Path(checkpoint).read_text(encoding='utf-8'))
    allowed = {'use_hints', 'local_repairs'}
    if set(config) - allowed or any(type(value) is not bool for value in config.values()):
        raise ValueError('Checkpoint must contain only boolean controller switches')
    return QueryMendAgent(**config)
