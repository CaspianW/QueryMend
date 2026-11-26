"""Train the pure-Python pairwise Bradley-Terry reranker strictly on `train` (480 tasks).

ZERO VALIDATION / TEST LEAKAGE:
- Uses ONLY `train.jsonl`, `train_references.json`, `repair_hints.json`, and `train` DBs.
- NEVER opens `validation_references.json` or `test_references.json`.
- Tunes L2 regularization and pair weighting via 5-fold DB-disjoint CV across the 118 train DBs.
- Exports pure JSON weights (no pickle) to `submission/reranker_model.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "vendor" / "MP3_SQL_student_package"
SCRIPTS_DIR = ROOT / "scripts"

for _entry in (str(ROOT), str(PACKAGE), str(SCRIPTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import fast_eval as fe  # noqa: E402
from mp3_sql.common import BUDGET, digest, load_bank, read_jsonl  # noqa: E402
from mp3_sql.environment import rollout  # noqa: E402
from submission import (  # noqa: E402
    repairs_v2,
    reranker,
    schema_validator,
    sql_canon,
)


def assert_strict_train_isolation(data_dir: Path, train_rows: list[dict[str, Any]]) -> dict[str, int]:
    """Assert 0 task-ID and 0 DB-ID overlap with validation.jsonl and test.jsonl."""
    train_ids = {r["id"] for r in train_rows}
    train_dbs = {r["db_id"] for r in train_rows}
    stats = {"train_tasks": len(train_rows), "train_dbs": len(train_dbs)}
    for split in ("validation", "test"):
        split_path = data_dir / f"{split}.jsonl"
        if not split_path.is_file():
            continue
        other_rows = read_jsonl(split_path)
        other_ids = {r["id"] for r in other_rows}
        other_dbs = {r["db_id"] for r in other_rows}
        if train_ids & other_ids:
            raise AssertionError(f"Train/ {split} task-ID leakage detected!")
        if train_dbs & other_dbs:
            raise AssertionError(f"Train/ {split} DB-ID leakage detected!")
        stats[f"{split}_id_overlap"] = 0
        stats[f"{split}_db_overlap"] = 0
    return stats


def make_db_disjoint_folds(
    episodes: list[dict[str, Any]],
    n_folds: int = 5,
) -> list[int]:
    """Deterministically assign episodes to n_folds with strictly 0 DB overlap across folds."""
    db_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, ep in enumerate(episodes):
        db_to_indices[ep["db_id"]].append(idx)

    # Sort largest DBs first (tie-break by db_id) and assign greedily to smallest fold.
    sorted_dbs = sorted(db_to_indices.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_sizes = [0] * n_folds
    fold_assignments = [-1] * len(episodes)
    fold_dbs: list[set[str]] = [set() for _ in range(n_folds)]

    for db_id, indices in sorted_dbs:
        best_fold = min(range(n_folds), key=lambda f: (fold_sizes[f], f))
        fold_sizes[best_fold] += len(indices)
        fold_dbs[best_fold].add(db_id)
        for idx in indices:
            fold_assignments[idx] = best_fold

    # Verify strict disjointness.
    for i in range(n_folds):
        for j in range(i + 1, n_folds):
            assert fold_dbs[i].isdisjoint(fold_dbs[j]), "DB leaked across CV folds!"
    assert all(f >= 0 for f in fold_assignments)
    return fold_assignments


def build_train_candidate_pools(
    data_dir: Path,
    max_repairs_per_episode: int = 14,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build realistic train candidate pools and grade every candidate on all 3 train DBs."""
    t0 = time.perf_counter()
    rows, manifest, folder = load_bank("train", data_dir)
    isolation = assert_strict_train_isolation(folder, rows)
    references = json.loads((folder / "train_references.json").read_text(encoding="utf-8"))

    executor = fe.InProcessSQLiteExecutor()
    tools = fe.FastTools(folder, manifest, executor)

    catalogs: dict[str, schema_validator.SchemaCatalog] = {}
    episodes: list[dict[str, Any]] = []
    total_candidates = 0
    mixed_episodes = 0
    pub_tie_mixed_episodes = 0

    try:
        for row in rows:
            tid = row["id"]
            db_id = row["db_id"]
            question = row["question"]
            example = row["example"]
            ordered = bool(row["ordered"])
            issue_sql = row["issue_sql"]
            cases = references["tasks"][tid]

            if db_id not in catalogs:
                catalogs[db_id] = schema_validator.SchemaCatalog(
                    manifest["databases"][db_id]["schema"]
                )
            catalog = catalogs[db_id]
            raw_schema = manifest["databases"][db_id]["schema"]

            # 1. Collect original + canonicalized hints with vote counts.
            raw_hints = (tools.hints.get(tid) or {}).get("suggestions", [])
            valid_hints = [h for h in raw_hints if sql_canon.parse_query(h) is not None]
            total_hint_votes = max(1, len(valid_hints)) if valid_hints else 4
            hint_votes: Counter[str] = Counter(sql_canon.canonical_identity(h) for h in valid_hints)

            cand_map: dict[str, dict[str, Any]] = {}

            def _add_candidate(
                sql: str,
                *,
                is_original: bool = False,
                is_hint: bool = False,
                repair_hops: int = 0,
            ) -> None:
                if not sql or len(sql.encode("utf-8")) > 16000:
                    return
                cid = sql_canon.canonical_identity(sql)
                existing = cand_map.get(cid)
                if existing is not None:
                    existing["is_original"] = existing["is_original"] or is_original
                    existing["is_hint"] = existing["is_hint"] or is_hint
                    existing["repair_hops"] = min(existing["repair_hops"], repair_hops)
                    existing["canonical_votes"] = max(
                        existing["canonical_votes"], hint_votes.get(cid, 0)
                    )
                    return
                cand_map[cid] = {
                    "sql": sql,
                    "cid": cid,
                    "is_original": is_original,
                    "is_hint": is_hint,
                    "repair_hops": repair_hops,
                    "canonical_votes": hint_votes.get(cid, 0),
                }

            _add_candidate(issue_sql, is_original=True, repair_hops=0)
            for h_sql in valid_hints:
                _add_candidate(h_sql, is_hint=True, repair_hops=0)

            # Evaluate seeds (issue + hints) on public DB first to drive realistic v2 repairs.
            seed_items = list(cand_map.values())
            for item in seed_items:
                item["feedback"] = tools.query(row, item["sql"], check=True)

            # 2. Generate key v2 repairs ONLY when realistic for the v2 controller:
            #    - Never mutate a clean seed that already passes an informative public example!
            #    - Always repair failing seeds, OR uninformative (empty/zero) public passes,
            #      OR seeds with schema/join/column-order defects.
            ex_rows = example.get("rows") or []
            ex_rc = example.get("row_count", len(ex_rows))
            ex_uninformative = ex_rc == 0 or (
                ex_rc == 1 and len(ex_rows) == 1 and len(ex_rows[0]) == 1 and ex_rows[0][0] in (0, 0.0, None, "")
            )
            any_clean_informative_pass = any(
                item["feedback"].get("matches_example") and not ex_uninformative
                for item in seed_items
            )

            repair_cands: list[str] = []
            for item in seed_items:
                sql = item["sql"]
                fb = item["feedback"]
                if not fb.get("ok"):
                    if not any_clean_informative_pass:
                        err_obj = fb.get("error")
                        err_msg = err_obj.get("message", "") if isinstance(err_obj, dict) else str(err_obj or "")
                        repair_cands.extend(
                            schema_validator.repair_schema_error(
                                sql, err_msg, catalog, question=question, example=example, allow_fk=True
                            )[:3]
                        )
                    continue

                if fb.get("matches_example") and ex_rc == 0:
                    aligned = repairs_v2.align_empty_public_projection(sql, example)
                    if aligned:
                        repair_cands.append(aligned)

                # If we already have a clean informative public pass, do NOT generate noisy
                # destructive mutations (e.g. turning valid LEFT JOIN into INNER JOIN).
                if any_clean_informative_pass and fb.get("matches_example"):
                    continue

                if not fb.get("matches_example") or ex_uninformative:
                    repair_cands.extend(
                        repairs_v2.repair_projection_by_example(
                            sql, example, schema=catalog, grouped=True, feedback=fb
                        )[:3]
                    )
                    repair_cands.extend(
                        repairs_v2.repair_order_by(sql, ordered, feedback=fb, example=example, question=question)[:2]
                    )
                    repair_cands.extend(repairs_v2.repair_jointrim(sql, schema=catalog)[:2])
                    if not fb.get("matches_example"):
                        repair_cands.extend(repairs_v2.repair_left_to_inner_join(sql)[:1])
                        repair_cands.extend(repairs_v2.repair_setdiff(sql, question, schema=catalog)[:1])
                        repair_cands.extend(repairs_v2.repair_distinct_toggle(sql)[:1])
                        repair_cands.extend(repairs_v2.repair_frequency(sql, question)[:1])
                        repair_cands.extend(repairs_v2.repair_numeral_boundary(sql, question)[:1])
                        repair_cands.extend(repairs_v2.repair_count_distinct(sql, question)[:1])
                        repair_cands.extend(repairs_v2.casefold_repairs(sql)[:2])
                        probes = repairs_v2.build_value_probe_queries(sql, schema=catalog, max_probes=1, limit=12)
                        for probe in probes:
                            p_fb = tools.query(row, probe["sql"], check=False)
                            if p_fb.get("ok") and p_fb.get("rows"):
                                obs_vals = [r[0] for r in p_fb["rows"] if r]
                                repair_cands.extend(
                                    repairs_v2.rewrite_literals_from_probe(
                                        sql,
                                        probe["column"],
                                        obs_vals,
                                        target_table=probe.get("table"),
                                        target_literals=probe.get("literals"),
                                    )[:2]
                                )

            added_repairs = 0
            for r_sql in repair_cands:
                if added_repairs >= max_repairs_per_episode:
                    break
                cid = sql_canon.canonical_identity(r_sql)
                if cid not in cand_map and sql_canon.parse_query(r_sql) is not None:
                    _add_candidate(r_sql, is_original=False, is_hint=False, repair_hops=1)
                    added_repairs += 1

            # 3. Evaluate all candidates on public DB + grade on all 3 train DBs.
            candidates: list[dict[str, Any]] = list(cand_map.values())
            for item in candidates:
                if "feedback" not in item:
                    item["feedback"] = tools.query(row, item["sql"], check=True)
                flags, _ = fe._grade_sql(row, cases, manifest, folder, executor, item["sql"])
                item["passed_all3"] = all(flags)
                item["cases"] = flags
                ast_f = sql_canon.extract_ast_features(item["sql"])
                item["join_count"] = int(ast_f.get("join_count") or 0)

            passing_joins = [
                item["join_count"]
                for item in candidates
                if item["feedback"].get("matches_example")
            ]
            min_passing_joins = min(passing_joins) if passing_joins else None

            # 4. Extract reranker features for every candidate.
            for item in candidates:
                sim = reranker.compute_edit_similarity(item["sql"], issue_sql)
                item["features"] = reranker.extract_candidate_features(
                    item["sql"],
                    feedback=item["feedback"],
                    example=example,
                    question=question,
                    schema_catalog=catalog,
                    canonical_votes=item["canonical_votes"],
                    total_hint_votes=total_hint_votes,
                    is_original=item["is_original"],
                    is_hint=item["is_hint"],
                    repair_hops=item["repair_hops"],
                    edit_sim_to_issue=sim,
                    min_passing_joins=min_passing_joins,
                    ordered=ordered,
                )

            pos_cnt = sum(1 for c in candidates if c["passed_all3"])
            neg_cnt = len(candidates) - pos_cnt
            if pos_cnt > 0 and neg_cnt > 0:
                mixed_episodes += 1
            pub_pass = [c for c in candidates if c["feedback"].get("matches_example")]
            if any(c["passed_all3"] for c in pub_pass) and any(not c["passed_all3"] for c in pub_pass):
                pub_tie_mixed_episodes += 1

            total_candidates += len(candidates)
            episodes.append(
                {
                    "id": tid,
                    "db_id": db_id,
                    "ordered": ordered,
                    "example_empty": example.get("row_count", len(example.get("rows", []))) == 0,
                    "candidates": candidates,
                    "has_mixed": pos_cnt > 0 and neg_cnt > 0,
                    "has_pub_tie_mixed": (
                        any(c["passed_all3"] for c in pub_pass)
                        and any(not c["passed_all3"] for c in pub_pass)
                    ),
                }
            )
    finally:
        executor.close()

    meta = {
        **isolation,
        "train_bank_sha256": digest(folder / "train.jsonl"),
        "train_references_sha256": digest(folder / "train_references.json"),
        "total_candidates": total_candidates,
        "mean_candidates_per_episode": total_candidates / max(1, len(episodes)),
        "mixed_episodes": mixed_episodes,
        "pub_tie_mixed_episodes": pub_tie_mixed_episodes,
        "pool_build_seconds": round(time.perf_counter() - t0, 2),
    }
    return episodes, meta


def build_v2_trace_pools(
    data_dir: Path,
    v2_config_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Harvest ACTUAL live v2 agent traces on `train` (480 tasks ONLY, zero val/test leakage).

    Extracts exact checked candidates, tool observations, schema availability, canonical
    hint votes, and Stage-6 selection pools produced by the live v2 controller.
    """
    t0 = time.perf_counter()
    rows, manifest, folder = load_bank("train", data_dir)
    isolation = assert_strict_train_isolation(folder, rows)
    references = json.loads((folder / "train_references.json").read_text(encoding="utf-8"))

    executor = fe.InProcessSQLiteExecutor()
    tools = fe.FastTools(folder, manifest, executor)
    factory = fe.load_factory(ROOT / "submission" / "submission.py")

    episodes: list[dict[str, Any]] = []
    total_candidates = 0
    mixed_episodes = 0
    pub_tie_mixed_episodes = 0
    schema_called_episodes = 0

    try:
        for row in rows:
            tid = row["id"]
            db_id = row["db_id"]
            question = row["question"]
            example = row["example"]
            ordered = bool(row["ordered"])
            issue_sql = row["issue_sql"]
            cases = references["tasks"][tid]

            pred = rollout(row, tools, factory(v2_config_path), budget=BUDGET)
            trace = pred["trace"]
            checked = [ev for ev in trace if ev["tool"] == "check"]
            raw_hints = next((ev["observation"] for ev in trace if ev["tool"] == "repair_hint"), None) or []
            raw_schema = next((ev["observation"] for ev in trace if ev["tool"] == "schema"), None)
            catalog = schema_validator.SchemaCatalog(raw_schema) if raw_schema is not None else None
            if catalog is not None:
                schema_called_episodes += 1

            valid_hints = [h for h in raw_hints if sql_canon.parse_query(h) is not None]
            total_hint_votes = max(1, len(valid_hints)) if valid_hints else 4
            hint_votes: Counter[str] = Counter(sql_canon.canonical_identity(h) for h in valid_hints)
            hint_keys = set(hint_votes.keys())

            # Mirror v2 Stage-6 candidate pool: passed (matches_example) if any, else ok, else checked.
            passed_ev = [ev for ev in checked if ev["observation"].get("matches_example")]
            ok_ev = [ev for ev in checked if ev["observation"].get("ok")]
            stage6_ev = passed_ev or ok_ev or checked

            # Deduplicate checked events by canonical identity while keeping first occurrence.
            cand_map: dict[str, dict[str, Any]] = {}
            for ev in checked:
                sql = ev["sql"]
                cid = sql_canon.canonical_identity(sql)
                if cid in cand_map:
                    continue
                is_orig = sql == issue_sql
                is_hint = cid in hint_keys
                hops = 0 if (is_orig or is_hint) else 1
                flags, _ = fe._grade_sql(row, cases, manifest, folder, executor, sql)
                ast_f = sql_canon.extract_ast_features(sql)
                cand_map[cid] = {
                    "sql": sql,
                    "cid": cid,
                    "feedback": ev["observation"],
                    "is_original": is_orig,
                    "is_hint": is_hint,
                    "repair_hops": hops,
                    "canonical_votes": hint_votes.get(cid, 0),
                    "passed_all3": all(flags),
                    "cases": flags,
                    "join_count": int(ast_f.get("join_count") or 0),
                    "in_stage6_pool": ev in stage6_ev,
                }

            candidates = list(cand_map.values())
            passing_joins = [
                c["join_count"] for c in candidates if c["feedback"].get("matches_example")
            ]
            min_passing_joins = min(passing_joins) if passing_joins else None

            for item in candidates:
                sim = reranker.compute_edit_similarity(item["sql"], issue_sql)
                item["features"] = reranker.extract_candidate_features(
                    item["sql"],
                    feedback=item["feedback"],
                    example=example,
                    question=question,
                    schema_catalog=catalog,
                    canonical_votes=item["canonical_votes"],
                    total_hint_votes=total_hint_votes,
                    is_original=item["is_original"],
                    is_hint=item["is_hint"],
                    repair_hops=item["repair_hops"],
                    edit_sim_to_issue=sim,
                    min_passing_joins=min_passing_joins,
                    ordered=ordered,
                )

            pos_cnt = sum(1 for c in candidates if c["passed_all3"])
            neg_cnt = len(candidates) - pos_cnt
            if pos_cnt > 0 and neg_cnt > 0:
                mixed_episodes += 1
            pub_pass = [c for c in candidates if c["feedback"].get("matches_example")]
            has_pub_tie_mixed = (
                any(c["passed_all3"] for c in pub_pass)
                and any(not c["passed_all3"] for c in pub_pass)
            )
            if has_pub_tie_mixed:
                pub_tie_mixed_episodes += 1

            total_candidates += len(candidates)
            episodes.append(
                {
                    "id": tid,
                    "db_id": db_id,
                    "ordered": ordered,
                    "example_empty": example.get("row_count", len(example.get("rows", []))) == 0,
                    "candidates": candidates,
                    "has_mixed": pos_cnt > 0 and neg_cnt > 0,
                    "has_pub_tie_mixed": has_pub_tie_mixed,
                }
            )
    finally:
        executor.close()

    meta = {
        **isolation,
        "pool_source": f"live_v2_traces:{v2_config_path.name}",
        "train_bank_sha256": digest(folder / "train.jsonl"),
        "train_references_sha256": digest(folder / "train_references.json"),
        "total_candidates": total_candidates,
        "mean_candidates_per_episode": total_candidates / max(1, len(episodes)),
        "mixed_episodes": mixed_episodes,
        "pub_tie_mixed_episodes": pub_tie_mixed_episodes,
        "schema_called_episodes": schema_called_episodes,
        "pool_build_seconds": round(time.perf_counter() - t0, 2),
    }
    return episodes, meta


def _build_pairs(
    episodes: list[dict[str, Any]],
    feature_names: tuple[str, ...],
    pub_tie_boost: float = 1.0,
) -> list[tuple[list[float], float]]:
    """Build weighted feature-difference vectors (x_pos - x_neg, weight) per episode."""
    pairs: list[tuple[list[float], float]] = []
    for ep in episodes:
        pos = [c for c in ep["candidates"] if c["passed_all3"]]
        neg = [c for c in ep["candidates"] if not c["passed_all3"]]
        if not pos or not neg:
            continue
        raw_pairs: list[tuple[dict[str, float], dict[str, float], float]] = []
        total_w = 0.0
        for p in pos:
            p_pub = bool(p["feedback"].get("matches_example"))
            for n in neg:
                n_pub = bool(n["feedback"].get("matches_example"))
                w = pub_tie_boost if (p_pub and n_pub) else 1.0
                raw_pairs.append((p["features"], n["features"], w))
                total_w += w
        if not raw_pairs:
            continue
        # Normalize each episode by raw pair count so `pub_tie_boost` increases tie weight vs non-tie episodes.
        ep_scale = 1.0 / float(len(raw_pairs))
        for pf, nf, w in raw_pairs:
            diff = [pf.get(name, 0.0) - nf.get(name, 0.0) for name in feature_names]
            if any(abs(v) > 1e-12 for v in diff):
                pairs.append((diff, w * ep_scale))
    return pairs


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Pure-Python Gaussian elimination with partial pivoting for small D x D SPD systems."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-14:
            m[col][col] += 1e-8
            pivot = col
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
        piv_val = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= piv_val
        for r in range(col + 1, n):
            factor = m[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                m[r][j] -= factor * m[col][j]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n]
        for j in range(r + 1, n):
            s -= m[r][j] * x[j]
        x[r] = s
    return x


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _softplus_neg(z: float) -> float:
    # log(1 + exp(-z)) stably
    if z >= 0.0:
        return math.log1p(math.exp(-min(z, 60.0)))
    return -z + math.log1p(math.exp(max(z, -60.0)))


def fit_bradley_terry(
    pairs: list[tuple[list[float], float]],
    feature_names: tuple[str, ...],
    l2: float = 1.0,
    max_iter: int = 30,
    tol: float = 1e-7,
) -> dict[str, float]:
    """Fit L2-regularized pairwise logistic model via damped Newton-Raphson (pure Python)."""
    d = len(feature_names)
    w = [0.0] * d

    def _loss(weights: list[float]) -> float:
        total = 0.5 * l2 * sum(v * v for v in weights)
        for diff, pw in pairs:
            dot = sum(weights[j] * diff[j] for j in range(d))
            total += pw * _softplus_neg(dot)
        return total

    cur_loss = _loss(w)
    for _ in range(max_iter):
        grad = [l2 * w[j] for j in range(d)]
        hess = [[(l2 if i == j else 0.0) for j in range(d)] for i in range(d)]

        for diff, pw in pairs:
            dot = sum(w[j] * diff[j] for j in range(d))
            p = _sigmoid(dot)
            g_scale = -pw * (1.0 - p)
            h_scale = pw * p * (1.0 - p)
            nz = [j for j in range(d) if diff[j] != 0.0]
            for j in nz:
                dj = diff[j]
                grad[j] += g_scale * dj
            if h_scale > 1e-14:
                for a_idx in range(len(nz)):
                    i = nz[a_idx]
                    hi = h_scale * diff[i]
                    hess[i][i] += hi * diff[i]
                    for b_idx in range(a_idx + 1, len(nz)):
                        j = nz[b_idx]
                        val = hi * diff[j]
                        hess[i][j] += val
                        hess[j][i] += val

        grad_norm = math.sqrt(sum(g * g for g in grad))
        if grad_norm < tol:
            break

        neg_grad = [-g for g in grad]
        step = _solve_linear_system(hess, neg_grad)
        directional = sum(grad[j] * step[j] for j in range(d))
        if directional >= 0.0:
            # Fallback to steepest descent if numerical issue
            step = neg_grad
            directional = -grad_norm * grad_norm

        alpha = 1.0
        while alpha > 1e-6:
            cand_w = [w[j] + alpha * step[j] for j in range(d)]
            cand_loss = _loss(cand_w)
            if cand_loss <= cur_loss + 1e-4 * alpha * directional:
                w = cand_w
                cur_loss = cand_loss
                break
            alpha *= 0.5
        else:
            break

    return {name: round(w[j], 6) for j, name in enumerate(feature_names)}


def _zero_schema_features(features: dict[str, float]) -> dict[str, float]:
    out = dict(features)
    for key in (
        "schema_hard_error",
        "schema_tautology_join",
        "schema_type_incompat_nonfk",
        "schema_suspicious_nonfk",
        "schema_clean_joins",
    ):
        out[key] = 0.0
    return out


def evaluate_predictions(
    episodes: list[dict[str, Any]],
    models_per_episode: list[dict[str, Any]],
    *,
    zero_schema: bool = False,
) -> dict[str, Any]:
    """Evaluate top-1 episode accuracy, pub-tie accuracy, and pairwise accuracy."""
    total = len(episodes)
    top1_all = 0
    mixed_total = 0
    mixed_correct = 0
    pub_tie_total = 0
    pub_tie_correct = 0
    empty_pub_tie_total = 0
    empty_pub_tie_correct = 0
    pair_correct = 0.0
    pair_total = 0.0
    pair_logloss = 0.0

    for ep, model in zip(episodes, models_per_episode):
        cands = []
        for c in ep["candidates"]:
            feats = _zero_schema_features(c["features"]) if zero_schema else c["features"]
            cands.append({"sql": c["sql"], "features": feats, "_raw": c})
        chosen = reranker.select_best_candidate(cands, model=model)["_raw"]
        ok = bool(chosen["passed_all3"])
        top1_all += int(ok)
        if ep["has_mixed"]:
            mixed_total += 1
            mixed_correct += int(ok)
        if ep["has_pub_tie_mixed"]:
            pub_tie_total += 1
            # Evaluate selection strictly among public-passing candidates (mirrors controller pool)
            pub_cands = [c for c in cands if c["_raw"]["feedback"].get("matches_example")]
            chosen_pub = reranker.select_best_candidate(pub_cands, model=model)["_raw"]
            pub_ok = bool(chosen_pub["passed_all3"])
            pub_tie_correct += int(pub_ok)
            if ep["example_empty"]:
                empty_pub_tie_total += 1
                empty_pub_tie_correct += int(pub_ok)

        pos = [c for c in cands if c["_raw"]["passed_all3"]]
        neg = [c for c in cands if not c["_raw"]["passed_all3"]]
        if pos and neg:
            w = 1.0 / float(len(pos) * len(neg))
            for p in pos:
                sp = reranker.score_candidate(p["features"], model)
                for n in neg:
                    sn = reranker.score_candidate(n["features"], model)
                    diff = sp - sn
                    if diff > 1e-9:
                        pair_correct += w
                    elif abs(diff) <= 1e-9:
                        pair_correct += 0.5 * w
                    pair_logloss += w * _softplus_neg(diff)
                    pair_total += w

    return {
        "top1_all": top1_all,
        "total_episodes": total,
        "top1_all_pct": round(100.0 * top1_all / max(1, total), 2),
        "mixed_correct": mixed_correct,
        "mixed_total": mixed_total,
        "mixed_pct": round(100.0 * mixed_correct / max(1, mixed_total), 2),
        "pub_tie_correct": pub_tie_correct,
        "pub_tie_total": pub_tie_total,
        "pub_tie_pct": round(100.0 * pub_tie_correct / max(1, pub_tie_total), 2),
        "empty_pub_tie_correct": empty_pub_tie_correct,
        "empty_pub_tie_total": empty_pub_tie_total,
        "pairwise_acc_pct": round(100.0 * pair_correct / max(1e-9, pair_total), 2),
        "pairwise_logloss": round(pair_logloss / max(1e-9, pair_total), 4),
    }


def _freqdiff_baseline_model() -> dict[str, Any]:
    """Mimics freqdiff's selection rule: matches_example > exec_ok > vote_fraction > is_original."""
    return {
        "version": "freqdiff-baseline",
        "bias": 0.0,
        "weights": {
            "matches_example": 100.0,
            "exec_ok": 10.0,
            "vote_fraction": 1.0,
            "is_original": 0.1,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train QueryMend pairwise reranker strictly on train (5-fold DB-disjoint CV)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PACKAGE / "mp3_sql" / "data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "submission" / "reranker_model.json",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-repairs", type=int, default=14)
    parser.add_argument(
        "--from-v2-traces",
        action="store_true",
        help="Harvest actual live v2 controller traces on train instead of synthetic pools.",
    )
    parser.add_argument(
        "--v2-config",
        type=Path,
        default=ROOT / "configs" / "v2.json",
        help="Config used with --from-v2-traces (default: configs/v2.json).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run 5-fold DB-disjoint CV and print metrics without overwriting --output.",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=None,
        help="Optional fixed L2 regularization strength (default: CV grid search).",
    )
    parser.add_argument(
        "--pub-tie-boost",
        type=float,
        default=None,
        help="Optional fixed pub_tie_boost weight (default: CV grid search).",
    )
    args = parser.parse_args(argv)

    if args.from_v2_traces:
        episodes, pool_meta = build_v2_trace_pools(args.data_dir, args.v2_config)
    else:
        episodes, pool_meta = build_train_candidate_pools(
            args.data_dir, max_repairs_per_episode=args.max_repairs
        )
    folds = make_db_disjoint_folds(episodes, n_folds=args.folds)
    feature_names = reranker.FEATURE_NAMES

    print(
        f"Built TRAIN-ONLY candidate pools: {len(episodes)} episodes across "
        f"{pool_meta['train_dbs']} DBs, {pool_meta['total_candidates']} candidates "
        f"(mean={pool_meta['mean_candidates_per_episode']:.2f}/ep, "
        f"mixed={pool_meta['mixed_episodes']}, pub_tie_mixed={pool_meta['pub_tie_mixed_episodes']}) "
        f"in {pool_meta['pool_build_seconds']}s"
    )

    # Evaluate baselines on the exact same candidate pools.
    base_freqdiff = evaluate_predictions(episodes, [_freqdiff_baseline_model()] * len(episodes))
    base_heuristic = evaluate_predictions(
        episodes,
        [{"version": "fallback-heuristic", "bias": 0.0, "weights": dict(reranker.DEFAULT_WEIGHTS)}]
        * len(episodes),
    )
    print(
        f"  BASELINE freqdiff-rule   : top1={base_freqdiff['top1_all']}/{base_freqdiff['total_episodes']} "
        f"({base_freqdiff['top1_all_pct']:.2f}%) | mixed={base_freqdiff['mixed_correct']}/{base_freqdiff['mixed_total']} "
        f"({base_freqdiff['mixed_pct']:.2f}%) | pub_tie={base_freqdiff['pub_tie_correct']}/{base_freqdiff['pub_tie_total']} "
        f"({base_freqdiff['pub_tie_pct']:.2f}%) | pair_acc={base_freqdiff['pairwise_acc_pct']:.2f}%"
    )
    print(
        f"  BASELINE default-heurist : top1={base_heuristic['top1_all']}/{base_heuristic['total_episodes']} "
        f"({base_heuristic['top1_all_pct']:.2f}%) | mixed={base_heuristic['mixed_correct']}/{base_heuristic['mixed_total']} "
        f"({base_heuristic['mixed_pct']:.2f}%) | pub_tie={base_heuristic['pub_tie_correct']}/{base_heuristic['pub_tie_total']} "
        f"({base_heuristic['pub_tie_pct']:.2f}%) | pair_acc={base_heuristic['pairwise_acc_pct']:.2f}%"
    )

    # 5-fold DB-disjoint grid search over (l2, pub_tie_boost).
    grid_results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] | None = None
    best_key: tuple[float, ...] | None = None

    l2_grid = (float(args.l2),) if args.l2 is not None else (2.0, 5.0, 10.0, 15.0, 20.0)
    boost_grid = (float(args.pub_tie_boost),) if args.pub_tie_boost is not None else (1.0, 2.0, 4.0)
    for l2 in l2_grid:
        for boost in boost_grid:
            oof_models: list[dict[str, Any]] = [{} for _ in range(len(episodes))]
            for f in range(args.folds):
                tr_eps = [ep for ep, fl in zip(episodes, folds) if fl != f]
                pairs = _build_pairs(tr_eps, feature_names, pub_tie_boost=boost)
                w = fit_bradley_terry(pairs, feature_names, l2=l2)
                fold_model = {"version": "cv-fold", "bias": 0.0, "weights": w}
                for idx, fl in enumerate(folds):
                    if fl == f:
                        oof_models[idx] = fold_model

            cv_metrics = evaluate_predictions(episodes, oof_models, zero_schema=False)
            cv_noschema = evaluate_predictions(episodes, oof_models, zero_schema=True)
            row_res = {
                "l2": l2,
                "pub_tie_boost": boost,
                "cv": cv_metrics,
                "cv_no_schema": cv_noschema,
            }
            grid_results.append(row_res)
            print(
                f"  CV l2={l2:4.1f} boost={boost:3.1f}  : "
                f"top1={cv_metrics['top1_all']}/{cv_metrics['total_episodes']} ({cv_metrics['top1_all_pct']:.2f}%) | "
                f"mixed={cv_metrics['mixed_correct']}/{cv_metrics['mixed_total']} ({cv_metrics['mixed_pct']:.2f}%) | "
                f"pub_tie={cv_metrics['pub_tie_correct']}/{cv_metrics['pub_tie_total']} ({cv_metrics['pub_tie_pct']:.2f}%) | "
                f"no_schema={cv_noschema['top1_all']}/{cv_noschema['total_episodes']} | "
                f"logloss={cv_metrics['pairwise_logloss']:.4f}"
            )
            # Primary selection: OOF top1_all + OOF pub_tie + OOF no_schema + stronger L2 tie-break
            sel_key = (
                float(cv_metrics["top1_all"]),
                float(cv_metrics["pub_tie_correct"]),
                float(cv_noschema["top1_all"]),
                float(l2),
                -float(cv_metrics["pairwise_logloss"]),
            )
            if best_key is None or sel_key > best_key:
                best_key = sel_key
                best_cfg = row_res

    assert best_cfg is not None
    best_l2 = float(best_cfg["l2"])
    best_boost = float(best_cfg["pub_tie_boost"])
    print(
        f"\nSelected CV-optimal hyperparameters: l2={best_l2}, pub_tie_boost={best_boost} "
        f"(OOF top1={best_cfg['cv']['top1_all']}/{len(episodes)} [{best_cfg['cv']['top1_all_pct']}%], "
        f"pub_tie={best_cfg['cv']['pub_tie_correct']}/{best_cfg['cv']['pub_tie_total']}, "
        f"no_schema_top1={best_cfg['cv_no_schema']['top1_all']}/{len(episodes)})"
    )

    # Refit final model on ALL 480 train tasks with CV-optimal hyperparameters.
    all_pairs = _build_pairs(episodes, feature_names, pub_tie_boost=best_boost)
    final_weights = fit_bradley_terry(all_pairs, feature_names, l2=best_l2)

    sorted_w = sorted(final_weights.items(), key=lambda kv: -abs(kv[1]))
    print("\nTop learned feature weights (by |w|):")
    for name, val in sorted_w[:18]:
        print(f"  {name:42s}: {val:+.4f}")

    model_doc = {
        "version": "bradley-terry-v1",
        "trained_split": "train",
        "zero_val_test_leakage": True,
        "bias": 0.0,
        "weights": final_weights,
        "meta": {
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hyperparameters": {
                "l2": best_l2,
                "pub_tie_boost": best_boost,
                "n_folds": args.folds,
                "cv_scheme": "db_disjoint_5fold",
                "num_pairs_full_train": len(all_pairs),
            },
            "pool_stats": pool_meta,
            "baselines_on_train_pools": {
                "freqdiff_rule": base_freqdiff,
                "default_heuristic": base_heuristic,
            },
            "cv_oof_metrics": best_cfg["cv"],
            "cv_oof_no_schema_metrics": best_cfg["cv_no_schema"],
        },
    }
    if args.no_save:
        print("\n(--no-save set: skipped writing model file)")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote pure-JSON reranker model to {args.output} ({args.output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
