"""Run the unchanged official predictor/scorer from any working directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'vendor' / 'MP3_SQL_student_package'


def _available_variants():
    names = {'baseline', 'full'}
    configs_dir = ROOT / 'configs'
    if configs_dir.is_dir():
        for path in configs_dir.glob('*.json'):
            names.add(path.stem)
    return sorted(names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['train', 'validation', 'test'], default='validation')
    parser.add_argument('--variant', default='full',
                        help="Variant name ('baseline', 'full', or any configs/<name>.json).")
    parser.add_argument('--workers', type=int, choices=[1, 2, 4], default=4)
    args = parser.parse_args()

    valid = _available_variants()
    if args.variant not in valid:
        parser.error(f"Unknown variant {args.variant!r}. Available: {', '.join(valid)}")

    env = dict(os.environ, PYTHONUTF8='1', PYTHONPATH=str(PACKAGE))
    out = ROOT / 'outputs' / args.variant
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / f'{args.split}.json'
    score = out / f'{args.split}-score.json'
    command = [sys.executable, '-m', 'mp3_sql.predict', '--split', args.split,
               '--workers', str(args.workers), '--output', str(predictions)]
    if args.variant != 'baseline':
        config = ROOT / ('submission/config.json' if args.variant == 'full'
                         else f'configs/{args.variant}.json')
        command += ['--method', str(ROOT / 'submission/submission.py'), '--checkpoint', str(config)]
    started = time.perf_counter()
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, '-m', 'mp3_sql.score', '--split', args.split,
                    '--workers', str(args.workers), '--predictions', str(predictions), '--output', str(score)],
                   cwd=ROOT, env=env, check=True)
    result = json.loads(score.read_text(encoding='utf-8'))
    summary = {key: result[key] for key in ['split', 'n', 'correct', 'accuracy', 'mean_tool_calls']}
    summary.update(variant=args.variant, workers=args.workers, elapsed_seconds=time.perf_counter() - started,
                   platform=sys.platform, python=sys.version)
    (out / f'{args.split}-run.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
