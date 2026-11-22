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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "vendor" / "MP3_SQL_student_package" / "mp3_sql" / "data"
DEFAULT_OUT_DIR = ROOT / "outputs" / "lora_data"

# Ensure repo root is on sys.path (NEVER prepend submission/, which would shadow
# the PEP 420 `submission` namespace package via submission/submission.py).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from submission import llm_backend  # noqa: E402
except ImportError:
    import llm_backend  # type: ignore[no-redef]  # noqa: E402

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


def build_dataset(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUT_DIR,
    val_db_ratio: float = 0.10,
    seed: int = 42,
    verify_gold: bool = True,
    include_styles: Sequence[str] = (
        "direct_issue_repair",
        "failed_hint_feedback_repair",
        "no_hint_repair",
    ),
    max_retrieved: int = 2,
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

    sft_train_dbs, sft_val_dbs = split_train_databases(
        [row["db_id"] for row in train_rows],
        val_db_ratio=val_db_ratio,
        seed=seed,
    )
    retriever = TrainMemoryRetriever(memory_rows, db_by_id)
    exec_cache: dict[tuple[str, str], dict[str, Any]] = {}

    style_set = set(include_styles)
    all_samples: list[dict[str, Any]] = []
    sft_train_samples: list[dict[str, Any]] = []
    sft_val_samples: list[dict[str, Any]] = []

    gold_verified_count = 0
    gold_failed_ids: list[str] = []
    self_retrieval_hits = 0
    same_db_retrieval_hits = 0

    for row in train_rows:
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

        # Gather deduplicated repair hints and inspect failed hints.
        raw_hints = hints_map.get(task_id, {}).get("suggestions", [])
        unique_hints = _dedupe_hints(raw_hints)

        # Retrieve from train_memory.jsonl with LEAVE-ONE-DB-OUT filtering:
        # exclude self-ID, all tasks sharing `db_id` (since val/test have 0% DB
        # overlap, naive id-only exclusion leaks same-DB schema 81% of the time
        # on train), AND all sft_val DBs so sft_train/sft_val stay DB-disjoint.
        retrieved = retriever.retrieve(
            f"{question} {issue_sql}",
            exclude_task_id=task_id,
            excluded_db_ids=sft_val_dbs | {db_id},
            top_k=max_retrieved,
        )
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
            hint_candidates: Sequence[Any],
            failed_attempts: Sequence[Mapping[str, Any]] | None = None,
        ) -> None:
            messages = llm_backend.build_repair_messages(
                question=question,
                schema=schema,
                issue_sql=issue_sql,
                example=example,
                ordered=ordered,
                execution_feedback=issue_feedback,
                hint_candidates=hint_candidates,
                retrieved_examples=retrieved,
                failed_attempts=failed_attempts,
                task_id=task_id,
                max_retrieved=max_retrieved,
            )
            full_messages = [*messages, {"role": "assistant", "content": target_content}]
            prompt_text = llm_backend.render_fallback_prompt(messages)
            est_prompt_tokens = llm_backend.estimate_token_count(prompt_text)
            est_completion_tokens = llm_backend.estimate_token_count(target_content)
            record = {
                "sample_id": f"{task_id}__{style}",
                "task_id": task_id,
                "db_id": db_id,
                "split": sample_split,
                "source_split": "train",
                "sample_style": style,
                "ordered": ordered,
                "issue_passes_public": bool(issue_feedback["matches_example"]),
                "issue_passes_all3": bool(issue_passes_all3),
                "gold_verified_all3": bool(gold_ok),
                "retrieved_ids": retrieved_ids,
                "messages": full_messages,
                "gold_sql": gold_sql,
                "est_prompt_tokens": est_prompt_tokens,
                "est_completion_tokens": est_completion_tokens,
                "est_total_tokens": est_prompt_tokens + est_completion_tokens,
            }
            all_samples.append(record)
            if sample_split == "sft_val":
                sft_val_samples.append(record)
            else:
                sft_train_samples.append(record)

        # Style 1: direct issue -> gold repair (with multi-signal prompt + hints).
        if "direct_issue_repair" in style_set:
            emit_sample("direct_issue_repair", hint_candidates=unique_hints)

        # Style 2: no-hint schema+feedback repair (for buggy issue_sql tasks).
        if "no_hint_repair" in style_set and not issue_passes_all3:
            emit_sample("no_hint_repair", hint_candidates=[])

        # Style 3: failed-hint-feedback -> gold repair (simulates iterative repair loop).
        if "failed_hint_feedback_repair" in style_set and unique_hints:
            failed_attempts: list[dict[str, Any]] = []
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
                if not h_all3:
                    failed_attempts.append({"sql": hint_sql, "feedback": h_fb})
                if len(failed_attempts) >= 2:
                    break
            if failed_attempts:
                emit_sample(
                    "failed_hint_feedback_repair",
                    hint_candidates=unique_hints,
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
        "source_split": "train",
        "seed": seed,
        "val_db_ratio": val_db_ratio,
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
    parser.add_argument("--no-verify-gold", action="store_true")
    parser.add_argument("--max-retrieved", type=int, default=2)
    parser.add_argument("--limit-tasks", type=int, default=None)
    parser.add_argument(
        "--styles",
        nargs="+",
        default=["direct_issue_repair", "failed_hint_feedback_repair", "no_hint_repair"],
        choices=["direct_issue_repair", "failed_hint_feedback_repair", "no_hint_repair"],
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
        include_styles=args.styles,
        max_retrieved=args.max_retrieved,
        limit_tasks=args.limit_tasks,
    )
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
