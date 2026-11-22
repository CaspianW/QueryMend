"""Fast, exact in-process evaluator for QueryMend (STRICTLY train & validation ONLY).

Uses the official mp3_sql.environment protocol (rollout, Episode, Tools) with an
in-process read-only SQLite executor mirroring mp3_sql.sqlite_tool's exact authorizer,
limits, progress handler, and result_fingerprint checks.

ZERO TEST LEAKAGE: --split test (and audit) are explicitly rejected.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "vendor" / "MP3_SQL_student_package"
SUBMISSION_DIR = ROOT / "submission"

# Add ROOT and vendor package at import time. Avoid adding SUBMISSION_DIR before
# package imports when submission/__init__.py is absent (PEP 420: submission.py
# inside SUBMISSION_DIR would shadow the `submission` namespace package).
# SUBMISSION_DIR is added in load_factory() when loading submission modules.
for _entry in (str(ROOT), str(PACKAGE)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from mp3_sql.common import BUDGET, load_bank, result_fingerprint  # noqa: E402
from mp3_sql.environment import Tools, rollout  # noqa: E402
from mp3_sql.sqlite_tool import validate_sql  # noqa: E402

ALLOWED_SPLITS = ("train", "validation", "both")

ALLOWED_FUNCTIONS = set(
    "count sum avg total min max abs round coalesce ifnull nullif lower upper length "
    "trim ltrim rtrim substr substring replace instr like glob printf format date "
    "datetime time julianday strftime unixepoch typeof group_concat hex unicode "
    "char concat concat_ws iif sign ceil ceiling floor pow power sqrt log log10 ln "
    "json_extract json_array_length json_valid row_number rank dense_rank lag lead "
    "ntile first_value last_value nth_value cume_dist percent_rank".split()
)


class InProcessSQLiteExecutor:
    """Read-only in-process SQLite executor matching mp3_sql.sqlite_tool semantics."""

    def __init__(self, timeout_seconds: float = 0.6, max_steps: int = 5_000_000):
        self.timeout_seconds = timeout_seconds
        self.max_steps = max_steps
        self._conns: dict[str, sqlite3.Connection] = {}
        self.cache: dict[tuple[str, str], dict] = {}

    def _get_conn(self, db_path: Path) -> sqlite3.Connection:
        key = str(db_path.resolve())
        conn = self._conns.get(key)
        if conn is None:
            conn = sqlite3.connect(
                db_path.resolve().as_uri() + "?mode=ro&immutable=1",
                uri=True,
                check_same_thread=False,
            )
            conn.enable_load_extension(False)
            conn.execute("PRAGMA query_only=ON")
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
            conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 16_000)
            conn.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 100)
            conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 100)
            conn.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 20)
            conn.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP, 100_000)
            self._conns[key] = conn
        return conn

    def close(self) -> None:
        for conn in self._conns.values():
            try:
                conn.close()
            except sqlite3.Error:
                pass
        self._conns.clear()

    def execute(self, db_path: Path, db_sha256: str, sql: str, tables: list[str]) -> dict:
        cache_key = (db_sha256, sql)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            validate_sql(sql)
        except ValueError as error:
            res = {
                "ok": False,
                "columns": [],
                "rows": [],
                "error": {"type": "InvalidSQL", "message": str(error)},
            }
            self.cache[cache_key] = res
            return res

        db_path = Path(db_path)
        if not db_path.is_file():
            raise FileNotFoundError(f"Database missing: {db_path}")

        allowed_tables = {name.casefold() for name in tables}

        def authorize(action, arg1, arg2, database, source):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if (
                action == sqlite3.SQLITE_READ
                and (arg1 or "").casefold() in allowed_tables
                and database in ("main", None)
            ):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn = self._get_conn(db_path)
        deadline = time.monotonic() + self.timeout_seconds
        steps = 0

        def progress():
            nonlocal steps
            steps += 1000
            return steps > self.max_steps or time.monotonic() > deadline

        try:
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
        except (sqlite3.Error, ValueError, MemoryError) as error:
            result = {
                "ok": False,
                "columns": [],
                "rows": [],
                "error": {"type": type(error).__name__, "message": str(error)[:300]},
            }
        finally:
            conn.set_progress_handler(None, 0)
            conn.set_authorizer(None)

        encoded = json.dumps(result, ensure_ascii=True, allow_nan=False)
        if len(encoded) > 2_000_000:
            result = {
                "ok": False,
                "columns": [],
                "rows": [],
                "error": {"type": "OutputLimit", "message": "Result exceeds 2 MB"},
            }
        if len(self.cache) < 50_000:
            self.cache[cache_key] = result
        return result


class FastTools(Tools):
    """Official Tools subclass backed by InProcessSQLiteExecutor."""

    def __init__(self, folder: Path, manifest: dict, executor: InProcessSQLiteExecutor):
        super().__init__(folder, manifest, isolated=False, cache=None)
        self.executor = executor

    def query(self, row: dict, sql: str, check: bool) -> dict:
        metadata = self.manifest["databases"][row["db_id"]]
        tables = [table["name"] for table in metadata["schema"]]
        result = self.executor.execute(
            self.folder / metadata["public_path"],
            metadata["public_sha256"],
            sql,
            tables,
        )
        feedback = {
            "ok": result["ok"],
            "columns": result["columns"],
            "rows": result["rows"][:8],
            "row_count": len(result["rows"]),
            "truncated": len(result["rows"]) > 8,
            "error": result["error"],
        }
        if check:
            feedback["matches_example"] = bool(
                result["ok"]
                and result_fingerprint(result, row["ordered"]) == self.expected[row["id"]]
            )
        return feedback


def load_factory(path: Path):
    parent = str(Path(path).resolve().parent)
    if parent not in sys.path:
        sys.path.append(parent)
    spec = importlib.util.spec_from_file_location("sql_student_method", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load agent module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.create_agent


def resolve_target(variant: str | None, config: str | None, method_path: Path) -> tuple[str, Path, Path | None]:
    """Return (display_label, method_file, checkpoint_path_or_None)."""
    if config is not None:
        cfg_path = Path(config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        return cfg_path.stem, method_path, cfg_path

    assert variant is not None
    if variant == "baseline":
        return "baseline", PACKAGE / "mp3_sql" / "submission.py", None
    if variant == "full":
        cfg_path = ROOT / "submission" / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing full config: {cfg_path}")
        return "full", method_path, cfg_path

    # Accept either a bare variant name under configs/<name>.json or a direct JSON file path.
    direct = Path(variant)
    if direct.is_file():
        return direct.stem, method_path, direct
    cfg_path = ROOT / "configs" / f"{variant}.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"Unknown variant '{variant}': expected 'baseline', 'full', "
            f"configs/{variant}.json, or a path to a JSON config file."
        )
    return variant, method_path, cfg_path


def _grade_sql(
    row: dict,
    cases: list[dict],
    manifest: dict,
    folder: Path,
    executor: InProcessSQLiteExecutor,
    sql: str,
) -> tuple[list[bool], dict]:
    tables = [t["name"] for t in manifest["databases"][row["db_id"]]["schema"]]
    flags: list[bool] = []
    pub_res: dict | None = None
    for idx, case in enumerate(cases):
        res = executor.execute(folder / case["path"], case["database_sha256"], sql, tables)
        if idx == 0:
            pub_res = res
        flags.append(bool(res["ok"] and result_fingerprint(res, row["ordered"]) == case["expected"]))
    assert pub_res is not None
    return flags, pub_res


def _classify_failure(
    row: dict,
    flags: list[bool],
    pub_res: dict,
    gold_res: dict,
) -> str:
    if flags[0]:
        if len(row["example"]["rows"]) == 0:
            return "empty_pub_fp"
        return "nonempty_pub_fp"
    if not pub_res["ok"]:
        msg = (pub_res.get("error") or {}).get("message", "")
        if "no such column" in msg:
            return "pub_fail:no_such_column"
        if "ambiguous column" in msg:
            return "pub_fail:ambiguous_column"
        if "no such table" in msg:
            return "pub_fail:no_such_table"
        if "parse error" in msg or "syntax" in msg:
            return "pub_fail:syntax_parse"
        return "pub_fail:other_exec_error"
    if len(pub_res["columns"]) != len(gold_res["columns"]):
        return "pub_fail:wrong_col_count"
    if len(pub_res["rows"]) == 0 and len(gold_res["rows"]) > 0:
        return "pub_fail:empty_on_nonempty_gold"
    if (
        len(pub_res["rows"]) == len(gold_res["rows"])
        and len(pub_res["rows"]) > 0
        and len(pub_res["columns"]) > 1
        and {tuple(sorted(map(str, r))) for r in pub_res["rows"]}
        == {tuple(sorted(map(str, r))) for r in gold_res["rows"]}
    ):
        return "pub_fail:wrong_col_order"
    if (
        row["ordered"]
        and Counter(tuple(r) for r in pub_res["rows"]) == Counter(tuple(r) for r in gold_res["rows"])
    ):
        return "pub_fail:wrong_row_order"
    if len(pub_res["rows"]) == len(gold_res["rows"]):
        return "pub_fail:same_rc_wrong_values"
    return "pub_fail:wrong_row_count"


def evaluate_split(
    split: str,
    label: str,
    method_path: Path,
    checkpoint: Path | None,
    executor: InProcessSQLiteExecutor,
    data_dir: Path | None = None,
) -> dict:
    if split not in ("train", "validation"):
        raise ValueError(
            f"Refusing split '{split}': fast_eval.py is strictly restricted to 'train' and 'validation'."
        )
    started = time.perf_counter()
    rows, manifest, folder = load_bank(split, data_dir)
    references = json.loads((folder / f"{split}_references.json").read_text(encoding="utf-8"))
    tools = FastTools(folder, manifest, executor)
    factory = load_factory(method_path)

    per_item: list[dict] = []
    error_breakdown: Counter = Counter()
    budget_exhausted = 0
    selection_miss_hint_or_issue = 0
    total_calls = 0
    correct = 0

    for row in rows:
        tid = row["id"]
        pred = rollout(row, tools, factory(checkpoint), budget=BUDGET)
        cases = references["tasks"][tid]
        flags, pub_res = _grade_sql(row, cases, manifest, folder, executor, pred["sql"])
        passed = all(flags)
        total_calls += pred["tool_calls"]
        if passed:
            correct += 1
            category = "passed"
        else:
            gold_sql = references["gold_sql"][tid]
            _, gold_res = _grade_sql(row, cases[:1], manifest, folder, executor, gold_sql)
            category = _classify_failure(row, flags, pub_res, gold_res)
            error_breakdown[category] += 1
            if pred["tool_calls"] >= BUDGET:
                budget_exhausted += 1
            # Check if issue_sql or any cached repair_hint passed all 3 grading DBs
            hint_list = (tools.hints.get(tid) or {}).get("suggestions", [])
            oracle_hit = all(_grade_sql(row, cases, manifest, folder, executor, row["issue_sql"])[0])
            if not oracle_hit:
                for h_sql in hint_list:
                    if all(_grade_sql(row, cases, manifest, folder, executor, h_sql)[0]):
                        oracle_hit = True
                        break
            if oracle_hit:
                selection_miss_hint_or_issue += 1

        per_item.append(
            {
                "id": tid,
                "db_id": row["db_id"],
                "passed": passed,
                "cases": flags,
                "tool_calls": pred["tool_calls"],
                "category": category,
                "sql": pred["sql"],
            }
        )

    elapsed = time.perf_counter() - started
    n = len(rows)
    empty_pub_fp = error_breakdown["empty_pub_fp"]
    nonempty_pub_fp = error_breakdown["nonempty_pub_fp"]
    pub_fail_total = sum(v for k, v in error_breakdown.items() if k.startswith("pub_fail:"))

    return {
        "label": label,
        "split": split,
        "n": n,
        "correct": correct,
        "accuracy": 100.0 * correct / n,
        "mean_tool_calls": total_calls / n,
        "elapsed_seconds": elapsed,
        "empty_pub_fp": empty_pub_fp,
        "nonempty_pub_fp": nonempty_pub_fp,
        "pub_pass_hidden_fail": empty_pub_fp + nonempty_pub_fp,
        "pub_fail": pub_fail_total,
        "budget_exhausted_fails": budget_exhausted,
        "selection_miss_hint_or_issue": selection_miss_hint_or_issue,
        "error_breakdown": dict(sorted(error_breakdown.items())),
        "per_item": per_item,
    }


def _print_single(res: dict, dump_failures: bool = False) -> None:
    print(
        f"[{res['split'].upper():10s}] {res['label']:16s} | "
        f"{res['correct']:3d}/{res['n']:3d} ({res['accuracy']:6.2f}%) | "
        f"calls={res['mean_tool_calls']:.3f} | "
        f"pub_FP={res['pub_pass_hidden_fail']:2d} (empty={res['empty_pub_fp']:2d}, nonempty={res['nonempty_pub_fp']:2d}) | "
        f"pub_FAIL={res['pub_fail']:2d} | budget8={res['budget_exhausted_fails']:2d} | "
        f"sel_miss={res['selection_miss_hint_or_issue']:2d} | {res['elapsed_seconds']:.2f}s"
    )
    if res["error_breakdown"]:
        parts = ", ".join(f"{k}={v}" for k, v in res["error_breakdown"].items())
        print(f"    errors: {parts}")
    if dump_failures:
        for item in res["per_item"]:
            if not item["passed"]:
                c_str = "".join("1" if x else "0" for x in item["cases"])
                print(
                    f"    FAIL {item['id']} ({item['db_id']}) cases=[{c_str}] "
                    f"calls={item['tool_calls']} cat={item['category']} | "
                    f"{' '.join(item['sql'].split())[:110]}"
                )


def _print_compare(target: dict, base: dict) -> None:
    dc = target["correct"] - base["correct"]
    da = target["accuracy"] - base["accuracy"]
    dt = target["mean_tool_calls"] - base["mean_tool_calls"]
    dfp = target["empty_pub_fp"] - base["empty_pub_fp"]
    gained = [
        (t["id"], t["db_id"], b["category"])
        for t, b in zip(target["per_item"], base["per_item"])
        if t["passed"] and not b["passed"]
    ]
    lost = [
        (t["id"], t["db_id"], t["category"])
        for t, b in zip(target["per_item"], base["per_item"])
        if not t["passed"] and b["passed"]
    ]
    print(
        f"  DELTA ({target['label']} vs {base['label']}) on {target['split'].upper()}: "
        f"{dc:+d} ({da:+.2f}pp) [+{len(gained)} / -{len(lost)}] | "
        f"calls {dt:+.3f} | empty_pub_FP {dfp:+d}"
    )
    if gained:
        print("    GAINED:", ", ".join(f"{tid}({db}:{cat})" for tid, db, cat in gained))
    if lost:
        print("    LOST  :", ", ".join(f"{tid}({db}:{cat})" for tid, db, cat in lost))


def _verify_against_official(res: dict, official_path: Path) -> None:
    official = json.loads(official_path.read_text(encoding="utf-8"))
    if official.get("split") != res["split"]:
        raise ValueError(
            f"Official score split '{official.get('split')}' does not match '{res['split']}'"
        )
    if official.get("split") == "test":
        raise ValueError("Refusing to verify against a test score file.")
    pq = official["per_question"]
    if len(pq) != len(res["per_item"]):
        raise ValueError(f"Task count mismatch: {len(pq)} vs {len(res['per_item'])}")
    diffs = []
    for item, off in zip(res["per_item"], pq):
        if item["id"] != off["id"]:
            raise ValueError(f"Task ID order mismatch: {item['id']} vs {off['id']}")
        if bool(item["passed"]) != bool(off["passed"]):
            diffs.append((item["id"], item["passed"], off["passed"]))
    if diffs:
        raise AssertionError(f"Official verification FAILED with {len(diffs)} diffs: {diffs[:10]}")
    print(
        f"  VERIFIED vs {official_path.name}: 0/{len(pq)} per-question diffs "
        f"({res['correct']}/{res['n']} exact match)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fast in-process QueryMend evaluator (train & validation ONLY; test rejected)."
    )
    parser.add_argument(
        "--split",
        type=str,
        default="both",
        help="Split to evaluate: train, validation, or both (test is strictly rejected).",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="freqdiff",
        help="Variant name ('baseline', 'full', or configs/<name>.json) or direct JSON path.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Explicit JSON checkpoint path (overrides --variant).",
    )
    parser.add_argument(
        "--compare",
        type=str,
        default=None,
        help="Optional baseline variant name or config path to diff against.",
    )
    parser.add_argument(
        "--method",
        type=Path,
        default=ROOT / "submission" / "submission.py",
        help="Path to agent submission module (default: submission/submission.py).",
    )
    parser.add_argument(
        "--verify-official",
        type=Path,
        default=None,
        help="Optional official train/validation score JSON to assert 0 per-question diffs.",
    )
    parser.add_argument(
        "--dump-failures",
        action="store_true",
        help="Print one-line details for every failing task.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write summary JSON.",
    )
    args = parser.parse_args(argv)

    if args.split not in ALLOWED_SPLITS:
        sys.stderr.write(
            f"ERROR: Refusing --split '{args.split}'. fast_eval.py is strictly restricted to "
            f"train and validation (allowed: {', '.join(ALLOWED_SPLITS)}) to guarantee zero test leakage.\n"
        )
        return 2

    splits = ("train", "validation") if args.split == "both" else (args.split,)
    target_label, target_method, target_cfg = resolve_target(args.variant, args.config, args.method)
    compare_spec = (
        resolve_target(args.compare, None, args.method) if args.compare is not None else None
    )

    executor = InProcessSQLiteExecutor()
    all_outputs: dict[str, dict] = {}
    try:
        for split in splits:
            res = evaluate_split(split, target_label, target_method, target_cfg, executor)
            _print_single(res, dump_failures=args.dump_failures)
            all_outputs[split] = {k: v for k, v in res.items() if k != "per_item"}
            if args.verify_official is not None:
                _verify_against_official(res, args.verify_official)
            if compare_spec is not None:
                c_label, c_method, c_cfg = compare_spec
                base = evaluate_split(split, c_label, c_method, c_cfg, executor)
                _print_single(base, dump_failures=False)
                _print_compare(res, base)
                all_outputs[f"{split}_compare_{c_label}"] = {
                    k: v for k, v in base.items() if k != "per_item"
                }
    finally:
        executor.close()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_outputs, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
