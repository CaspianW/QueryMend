"""Validation-only offline analysis; never imported by the submitted agent.

Alternative checked candidates are assessed by the unchanged official scorer.
Their scores are retrospective diagnostics, not feedback available to the agent.
"""
import copy
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vendor/MP3_SQL_student_package'))
from mp3_sql.common import load_bank
from mp3_sql.score import load_cases, score_document


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay-candidates', action='store_true',
                        help='Expensive optional official replay of every checked candidate')
    args = parser.parse_args()
    prediction_path = ROOT / 'outputs/full/validation.json'
    score_path = ROOT / 'outputs/full/validation-score.json'
    document, score = read(prediction_path), read(score_path)
    if document['split'] != 'validation' or score['split'] != 'validation':
        raise ValueError('Diagnostics are restricted to validation')
    if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != score['predictions_sha256']:
        raise ValueError('Score does not match predictions')
    rows, manifest, folder = load_bank('validation')
    candidates = []
    for prediction in document['predictions']:
        candidates.append(list(dict.fromkeys(event['sql'] for event in prediction['trace']
                                             if event['tool'] == 'check')))

    # Retain every actual tool action/observation, only change the final choice.
    # No new SQL or privileged DB access is introduced by this diagnostic.
    outcomes = [{} for _ in rows]
    # Reuse only hash-matched official scores, not guesses from public examples.
    for variant in ['full', 'baseline', 'no-hints', 'no-local-repairs']:
        base = ROOT / 'outputs' / variant
        previous = read(base / 'validation.json')
        previous_score = read(base / 'validation-score.json')
        if hashlib.sha256((base / 'validation.json').read_bytes()).hexdigest() != previous_score['predictions_sha256']:
            raise ValueError(f'Stale score: {variant}')
        if previous['split'] != 'validation' or previous_score['split'] != 'validation':
            raise ValueError('Only validation artifacts are allowed')
        if (len(previous['predictions']) != len(rows)
                or len(previous_score['per_question']) != len(rows)
                or previous['bank_sha256'] != document['bank_sha256']
                or previous['manifest_sha256'] != document['manifest_sha256']):
            raise ValueError('Incompatible validation artifacts')
        for index, (row, pred, grade) in enumerate(zip(rows, previous['predictions'], previous_score['per_question'])):
            if not row['id'] == pred['id'] == grade['id']:
                raise ValueError('Task order mismatch')
            outcomes[index][pred['sql']] = grade['passed']
    cache = {}
    if args.replay_candidates:
        references, case_root = load_cases('validation', folder)
    for position in range(max(map(len, candidates)) if args.replay_candidates else 0):
        alternative = copy.deepcopy(document)
        for index, prediction in enumerate(alternative['predictions']):
            sql = candidates[index][min(position, len(candidates[index]) - 1)]
            prediction['sql'] = sql
            prediction['trace'][-1] = {'tool': 'submit', 'sql': sql}
        result = score_document(alternative, rows, manifest, folder, references, case_root,
                                workers=4, cache=cache)
        for index, item in enumerate(result['per_question']):
            sql = alternative['predictions'][index]['sql']
            outcomes[index][sql] = item['passed']
        print(f'Checked-candidate diagnostic pass {position + 1} complete', flush=True)

    counts = Counter()
    errors = Counter()
    details = []
    budget_histogram = Counter()
    for index, (row, prediction, graded) in enumerate(zip(rows, document['predictions'], score['per_question'])):
        if not row['id'] == prediction['id'] == graded['id']:
            raise ValueError('Task order mismatch')
        checks = [event for event in prediction['trace'] if event['tool'] == 'check']
        selected = next(event for event in checks if event['sql'] == prediction['sql'])
        public_pass = selected['observation'].get('matches_example', False)
        has_correct = any(outcomes[index].get(sql, False) for sql in candidates[index])
        unknown = [sql for sql in candidates[index] if sql not in outcomes[index]]
        counts['tasks'] += 1
        counts['correct'] += graded['passed']
        counts['checked_candidate_coverage_lower_bound'] += has_correct
        counts['checked_candidate_coverage_upper_bound'] += has_correct or bool(unknown)
        counts['tasks_with_unscored_candidates'] += bool(unknown)
        counts['selected_public_pass'] += public_pass
        counts['public_pass_but_failed'] += public_pass and not graded['passed']
        budget_histogram[prediction['tool_calls']] += 1
        if graded['passed']:
            continue
        category = ('confirmed_selection_miss' if has_correct else
                    'candidate_coverage_unresolved' if unknown else
                    'confirmed_no_correct_checked_candidate')
        counts[category] += 1
        counts['failed_with_budget_left'] += prediction['tool_calls'] < 8
        counts['failed_with_execution_error'] += not selected['observation'].get('ok')
        for event in checks:
            if event['observation'].get('error'):
                error = event['observation']['error']
                errors[error.get('type', 'unknown') if isinstance(error, dict) else str(error)] += 1
        details.append({'id': row['id'], 'question': row['question'], 'category': category,
                        'tool_calls': prediction['tool_calls'], 'remaining': 8 - prediction['tool_calls'],
                        'original_sql': row['issue_sql'], 'selected_sql': prediction['sql'],
                        'selected_feedback': selected['observation'],
                        'grading_cases': graded['cases'],
                        'checked_candidates': [dict(sql=event['sql'], feedback=event['observation'],
                                                     all_instances_passed=outcomes[index].get(event['sql']))
                                               for event in checks]})
    result = {'scope': 'validation-only, retrospective, not an achievable agent score',
              'predictions_sha256': score['predictions_sha256'], 'counts': dict(counts),
              'tool_calls_histogram': dict(sorted(budget_histogram.items())),
              'errors_in_failed_task_checks': dict(errors.most_common()), 'failures': details}
    output = ROOT / 'outputs/diagnostics/validation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'failures'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
