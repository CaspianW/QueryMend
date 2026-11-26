"""Official-rule compliance checker & ZIP packager for QueryMend submissions.

Enforces DASE7506 MP3 rules:
1. Source submission ZIP (<= 16 MiB):
   - Includes submission/, configs/, requirements.txt, README.md, optional
     scripts/tests/docs, plus final deliverables (report.pdf, outputs/test.json,
     outputs/test-score.json, training_records/*) when provided.
   - Explicitly rejects vendor/, .venv/, .git/, outputs/lora_data/, base model
     weights, .pkl/.pickle/.joblib checkpoints, SQLite DBs, and reference files.
   - Supports --check-only dry-run and --strict-final release verification.
2. LoRA Adapter ZIP (<= 512 MiB):
   - Strictly ONLY two files at ZIP root:
       adapter_model.safetensors
       adapter_config.json
   - Parses the binary safetensors header in pure Python (zero torch/safetensors
     dependency) to verify EVERY tensor key is a LoRA A/B projection weight and
     ZERO embed_tokens / lm_head / bias / norm / modules_to_save / DoRA keys exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Any, Mapping, Sequence
import zipfile

ROOT = Path(__file__).resolve().parents[1]

SOURCE_ZIP_MAX_BYTES = 16 * 1024 * 1024  # 16 MiB
ADAPTER_ZIP_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024

ADAPTER_REQUIRED_FILES = frozenset({"adapter_model.safetensors", "adapter_config.json"})

ALLOWED_LORA_TARGET_MODULES = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)

_LORA_AB_KEY_RE = re.compile(
    r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"\.lora_(A|B)(?:\.[A-Za-z0-9_-]+)?\.weight$"
)

FORBIDDEN_TENSOR_SUBSTRINGS = (
    "embed_tokens",
    "lm_head",
    "modules_to_save",
    "layernorm",
    ".norm.",
    "model.norm",
    "lora_embedding",
    "dora",
    "magnitude_vector",
    "base_layer",
    ".bias",
    "bias.",
)

FORBIDDEN_SOURCE_DIR_PARTS = frozenset(
    {
        "vendor",
        ".venv",
        "venv",
        ".git",
        "models",
        "adapters",
        "official",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)

FORBIDDEN_SOURCE_PREFIXES = (
    "outputs/lora_data/",
    "outputs/lora_runs/",
)

FORBIDDEN_SOURCE_EXTENSIONS = frozenset(
    {
        ".pkl",
        ".pickle",
        ".joblib",
        ".pt",
        ".pth",
        ".ckpt",
        ".bin",
        ".safetensors",
        ".gguf",
        ".onnx",
        ".h5",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".zip",
        ".tar",
        ".gz",
        ".7z",
        ".pyc",
        ".pyo",
    }
)

FORBIDDEN_SOURCE_FILENAMES = frozenset(
    {
        "test_references.json",
        "validation_references.json",
        "train_references.json",
        "starter.zip",
        ".env",
    }
)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Parse a HuggingFace .safetensors header in pure Python without external libs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors file not found: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (too small: {file_size} bytes): {path}")

    with path.open("rb") as handle:
        header_len_bytes = handle.read(8)
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header length: {header_len}")
        if 8 + header_len > file_size:
            raise ValueError(
                f"Safetensors header length ({header_len}) exceeds file size ({file_size})"
            )
        raw_header = handle.read(header_len)

    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Corrupt safetensors JSON header: {error}") from error

    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")

    data_bytes = file_size - 8 - header_len
    for key, meta in header.items():
        if key == "__metadata__":
            if not isinstance(meta, dict):
                raise ValueError("__metadata__ in safetensors header must be a dict")
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor entry for {key!r}")
        offsets = meta.get("data_offsets")
        shape = meta.get("shape")
        dtype = meta.get("dtype")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(v) is int for v in offsets)
        ):
            raise ValueError(f"Malformed metadata for tensor {key!r}")
        start, end = offsets
        if start < 0 or end < start or end > data_bytes:
            raise ValueError(
                f"Out-of-bounds data_offsets {offsets} for tensor {key!r} (data section {data_bytes} bytes)"
            )

    return header, file_size


def is_valid_lora_ab_tensor_key(
    key: str,
    allowed_modules: frozenset[str] = ALLOWED_LORA_TARGET_MODULES,
) -> tuple[bool, str]:
    """Verify a tensor key belongs strictly to a LoRA A/B projection matrix."""
    lower = key.casefold()
    for bad in FORBIDDEN_TENSOR_SUBSTRINGS:
        if bad in lower:
            return False, f"contains forbidden substring {bad!r}"
    if lower.endswith("bias"):
        return False, "ends with 'bias'"
    match = _LORA_AB_KEY_RE.search(key)
    if not match:
        return False, "does not match allowed <projection>.lora_(A|B).weight pattern"
    module_name = match.group(1)
    if module_name not in allowed_modules:
        return False, f"target module {module_name!r} is not in allowed set"
    return True, "ok"


def _normalize_model_token(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "", text.lower())


def validate_adapter_config(config_path: Path) -> tuple[dict[str, Any], list[str]]:
    """Validate adapter_config.json against official LoRA A/B-only Qwen3-0.6B rules."""
    errors: list[str] = []
    if not config_path.is_file():
        return {}, [f"Missing adapter_config.json: {config_path}"]
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        return {}, [f"Invalid JSON in adapter_config.json: {error}"]
    if not isinstance(config, dict):
        return {}, ["adapter_config.json must be a JSON object"]

    if config.get("peft_type") != "LORA":
        errors.append(f"peft_type must be 'LORA', got {config.get('peft_type')!r}")
    if config.get("bias") not in (None, "none"):
        errors.append(f"bias must be 'none', got {config.get('bias')!r}")
    modules_to_save = config.get("modules_to_save")
    if modules_to_save not in (None, []):
        errors.append(f"modules_to_save must be null/empty, got {modules_to_save!r}")
    if config.get("use_dora"):
        errors.append("use_dora must be False (LoRA A/B matrices only)")
    if config.get("lora_bias"):
        errors.append(
            f"lora_bias must be False/unset (LoRA A/B matrices only), got {config.get('lora_bias')!r}"
        )

    rank = config.get("r")
    if type(rank) is not int or rank <= 0:
        errors.append(f"LoRA rank 'r' must be a positive integer, got {rank!r}")

    target_modules = config.get("target_modules")
    if isinstance(target_modules, str):
        targets = [target_modules]
    elif isinstance(target_modules, list):
        targets = [str(m) for m in target_modules]
    else:
        targets = []
    if not targets:
        errors.append("target_modules must be a non-empty list of allowed projection modules")
    else:
        disallowed = sorted(set(targets) - set(ALLOWED_LORA_TARGET_MODULES))
        if disallowed:
            errors.append(f"Disallowed target_modules in adapter_config.json: {disallowed}")

    base_ref = config.get("base_model_name_or_path")
    if not isinstance(base_ref, str) or base_ref.strip() != "Qwen/Qwen3-0.6B":
        errors.append(
            f"base_model_name_or_path must be exact 'Qwen/Qwen3-0.6B', got {base_ref!r}"
        )

    return config, errors


def validate_adapter_dir(
    adapter_dir: Path,
    *,
    max_bytes: int = ADAPTER_ZIP_MAX_BYTES,
    strict_dir: bool = False,
) -> dict[str, Any]:
    """Validate an exported LoRA adapter directory in pure Python."""
    adapter_dir = Path(adapter_dir)
    errors: list[str] = []
    warnings: list[str] = []

    if not adapter_dir.is_dir():
        return {
            "ok": False,
            "adapter_dir": str(adapter_dir),
            "errors": [f"Adapter directory does not exist: {adapter_dir}"],
            "warnings": [],
        }

    weights_path = adapter_dir / "adapter_model.safetensors"
    config_path = adapter_dir / "adapter_config.json"

    existing_entries = sorted(
        (p.name + "/" if p.is_dir() else p.name) for p in adapter_dir.iterdir()
    )
    extra_entries = sorted(set(existing_entries) - set(ADAPTER_REQUIRED_FILES))
    if extra_entries:
        msg = f"Extra entries in adapter_dir (will NOT be placed in adapter ZIP): {extra_entries}"
        if strict_dir:
            errors.append(msg)
        else:
            warnings.append(msg)

    config, config_errors = validate_adapter_config(config_path)
    errors.extend(config_errors)
    expected_rank = config.get("r") if type(config.get("r")) is int and config.get("r") > 0 else None

    tensor_count = 0
    total_params = 0
    weights_size = 0
    bad_keys: list[dict[str, str]] = []

    if not weights_path.is_file():
        errors.append(f"Missing adapter_model.safetensors: {weights_path}")
    else:
        try:
            header, weights_size = parse_safetensors_header(weights_path)
            tensor_keys = [k for k in header.keys() if k != "__metadata__"]
            tensor_count = len(tensor_keys)
            if tensor_count == 0:
                errors.append("adapter_model.safetensors contains zero tensors")
            for key in tensor_keys:
                valid, reason = is_valid_lora_ab_tensor_key(key)
                shape = header[key]["shape"]
                if not valid:
                    bad_keys.append({"key": key, "reason": reason})
                elif len(shape) != 2:
                    bad_keys.append(
                        {"key": key, "reason": f"LoRA A/B tensor must be 2D, got shape {shape}"}
                    )
                elif expected_rank is not None and expected_rank not in shape:
                    bad_keys.append(
                        {
                            "key": key,
                            "reason": f"LoRA A/B tensor shape {shape} does not match config rank r={expected_rank}",
                        }
                    )
                prod = 1
                for dim in shape:
                    prod *= dim
                total_params += prod
            if bad_keys:
                sample = bad_keys[:10]
                errors.append(
                    f"Found {len(bad_keys)} forbidden non-LoRA-A/B tensor key(s) in safetensors: {sample}"
                )
        except ValueError as error:
            errors.append(str(error))

    config_size = config_path.stat().st_size if config_path.is_file() else 0
    total_bytes = weights_size + config_size
    if total_bytes > max_bytes:
        errors.append(
            f"Adapter files exceed size limit: {total_bytes} bytes > {max_bytes} bytes"
        )

    return {
        "ok": len(errors) == 0,
        "adapter_dir": str(adapter_dir),
        "tensor_count": tensor_count,
        "total_params": total_params,
        "weights_bytes": weights_size,
        "config_bytes": config_size,
        "total_bytes": total_bytes,
        "weights_sha256": sha256_file(weights_path) if weights_path.is_file() else None,
        "adapter_config_summary": {
            "peft_type": config.get("peft_type"),
            "r": config.get("r"),
            "lora_alpha": config.get("lora_alpha"),
            "bias": config.get("bias"),
            "modules_to_save": config.get("modules_to_save"),
            "target_modules": config.get("target_modules"),
            "base_model_name_or_path": config.get("base_model_name_or_path"),
        },
        "errors": errors,
        "warnings": warnings,
    }


def validate_adapter_zip(
    zip_path: Path,
    *,
    max_bytes: int = ADAPTER_ZIP_MAX_BYTES,
) -> dict[str, Any]:
    """Verify an adapter ZIP contains strictly ONLY the two official files and <= 512 MiB."""
    zip_path = Path(zip_path)
    errors: list[str] = []
    if not zip_path.is_file():
        return {"ok": False, "errors": [f"Adapter ZIP not found: {zip_path}"]}
    zip_size = zip_path.stat().st_size
    if zip_size > max_bytes:
        errors.append(f"Adapter ZIP exceeds size limit: {zip_size} > {max_bytes}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    if set(names) != set(ADAPTER_REQUIRED_FILES) or len(names) != 2:
        errors.append(
            f"Adapter ZIP must contain strictly {sorted(ADAPTER_REQUIRED_FILES)}, found {names}"
        )
    return {
        "ok": len(errors) == 0,
        "zip_path": str(zip_path),
        "zip_bytes": zip_size,
        "zip_sha256": sha256_file(zip_path),
        "entries": sorted(names),
        "errors": errors,
    }


def package_adapter_zip(
    adapter_dir: Path,
    out_zip: Path | None = None,
    *,
    check_only: bool = False,
    max_bytes: int = ADAPTER_ZIP_MAX_BYTES,
) -> dict[str, Any]:
    """Validate and optionally package a LoRA adapter into a compliant 2-file ZIP."""
    report = validate_adapter_dir(adapter_dir, max_bytes=max_bytes)
    if not report["ok"]:
        return report
    if check_only or out_zip is None:
        return report

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(ADAPTER_REQUIRED_FILES):
            zf.write(Path(adapter_dir) / name, arcname=name)

    zip_check = validate_adapter_zip(out_zip, max_bytes=max_bytes)
    report["zip"] = zip_check
    if not zip_check["ok"]:
        report["ok"] = False
        report["errors"].extend(zip_check["errors"])
    return report


def check_forbidden_source_relpath(relpath: str) -> str | None:
    """Return error message if a relative path inside the source package is forbidden."""
    norm = relpath.replace("\\", "/").lstrip("/")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return "Empty archive path"
    for part in parts[:-1]:
        if part in FORBIDDEN_SOURCE_DIR_PARTS:
            return f"Forbidden directory component {part!r} in {norm}"
    for prefix in FORBIDDEN_SOURCE_PREFIXES:
        if norm.startswith(prefix):
            return f"Forbidden path prefix {prefix!r} in {norm}"
    filename = parts[-1]
    if filename in FORBIDDEN_SOURCE_FILENAMES or filename.startswith(".env."):
        return f"Forbidden filename {filename!r} in {norm}"
    suffix = Path(filename).suffix.lower()
    if suffix in FORBIDDEN_SOURCE_EXTENSIONS:
        return f"Forbidden file extension {suffix!r} in {norm}"
    return None


def _validate_predictions_json(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"Cannot read predictions JSON {path}: {error}"]
    if doc.get("split") != "test":
        errors.append(f"predictions split must be 'test', got {doc.get('split')!r}")
    if doc.get("protocol") != "dase7506-sql-repair-v1":
        errors.append(f"predictions protocol mismatch: {doc.get('protocol')!r}")
    preds = doc.get("predictions")
    if not isinstance(preds, list) or len(preds) != 240:
        errors.append(f"predictions must contain 240 items, got {len(preds) if isinstance(preds, list) else type(preds).__name__}")
    return errors


def _validate_score_json(path: Path, predictions_path: Path | None = None) -> list[str]:
    errors: list[str] = []
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"Cannot read score JSON {path}: {error}"]
    if doc.get("split") != "test":
        errors.append(f"score split must be 'test', got {doc.get('split')!r}")
    if type(doc.get("n")) is not int or doc.get("n") != 240:
        errors.append(f"score n must be 240, got {doc.get('n')!r}")
    per_q = doc.get("per_question")
    if not isinstance(per_q, list) or len(per_q) != 240:
        errors.append("score JSON must include full 240-item per_question list")
    if (
        type(doc.get("correct")) is not int
        or isinstance(doc.get("accuracy"), bool)
        or not isinstance(doc.get("accuracy"), (int, float))
    ):
        errors.append("score JSON missing numeric correct/accuracy fields")
    if predictions_path is not None and predictions_path.is_file():
        recorded_sha = doc.get("predictions_sha256")
        actual_sha = sha256_file(predictions_path)
        if not isinstance(recorded_sha, str) or not recorded_sha.strip():
            errors.append(f"score JSON missing required predictions_sha256 for {predictions_path}")
        elif recorded_sha != actual_sha:
            errors.append(
                f"score predictions_sha256 ({recorded_sha}) does not match {predictions_path} ({actual_sha})"
            )
    return errors


def collect_source_entries(
    repo_root: Path,
    *,
    report_path: Path | None = None,
    predictions_path: Path | None = None,
    score_path: Path | None = None,
    training_records: Sequence[Path] | None = None,
    include_docs: bool = True,
    include_scripts: bool = True,
    include_tests: bool = True,
    strict_final: bool = False,
) -> tuple[list[tuple[Path, str]], list[str], list[str]]:
    """Collect and validate files eligible for the <= 16 MiB source submission ZIP."""
    repo_root = Path(repo_root)
    entries: list[tuple[Path, str]] = []
    seen_arcs: set[str] = set()
    errors: list[str] = []
    warnings: list[str] = []

    def add_file(src: Path, arcname: str) -> None:
        arc = arcname.replace("\\", "/").lstrip("/")
        if arc in seen_arcs:
            return
        reason = check_forbidden_source_relpath(arc)
        if reason:
            errors.append(reason)
            return
        if not src.is_file():
            errors.append(f"File does not exist: {src}")
            return
        seen_arcs.add(arc)
        entries.append((src, arc))

    def walk_tree(subdir: str, *, scan_for_forbidden: bool = False) -> None:
        base = repo_root / subdir
        if not base.is_dir():
            return
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(repo_root).as_posix()
            parts = rel.split("/")
            # Always skip ephemeral Python bytecode caches quietly.
            if "__pycache__" in parts or item.suffix.lower() in {".pyc", ".pyo"}:
                continue
            reason = check_forbidden_source_relpath(rel)
            if reason:
                if scan_for_forbidden:
                    errors.append(reason)
                continue
            add_file(item, rel)

    # Explicit --report override takes precedence over an existing submission/report.pdf.
    if report_path is not None:
        rp = Path(report_path)
        if not rp.is_file():
            errors.append(f"Specified report file not found: {rp}")
        else:
            add_file(rp, f"submission/{rp.name}" if rp.name == "report.pdf" else rp.name)

    # Core submission & config dirs: flag any forbidden file inside them as an error!
    walk_tree("submission", scan_for_forbidden=True)
    walk_tree("configs", scan_for_forbidden=True)

    if include_scripts:
        walk_tree("scripts", scan_for_forbidden=False)
    if include_tests:
        walk_tree("tests", scan_for_forbidden=False)
    if include_docs:
        walk_tree("docs", scan_for_forbidden=False)

    for top_file in ("requirements.txt", "requirements-model.txt", "README.md", "package.sha256"):
        candidate = repo_root / top_file
        if candidate.is_file():
            add_file(candidate, top_file)

    if report_path is None and not any(arc.endswith("report.pdf") for _, arc in entries):
        msg = "report.pdf not yet included (required for final course submission)"
        (errors if strict_final else warnings).append(msg)

    if predictions_path is not None:
        pp = Path(predictions_path)
        if not pp.is_file():
            errors.append(f"Specified predictions file not found: {pp}")
        else:
            errors.extend(_validate_predictions_json(pp))
            add_file(pp, "outputs/test.json")
    else:
        msg = "outputs/test.json not yet included (required for final course submission)"
        (errors if strict_final else warnings).append(msg)

    if score_path is not None:
        sp = Path(score_path)
        if not sp.is_file():
            errors.append(f"Specified score file not found: {sp}")
        else:
            errors.extend(
                _validate_score_json(sp, predictions_path=Path(predictions_path) if predictions_path is not None else None)
            )
            add_file(sp, "outputs/test-score.json")
    else:
        msg = "outputs/test-score.json not yet included (required for final course submission)"
        (errors if strict_final else warnings).append(msg)

    for rec in training_records or ():
        rec_path = Path(rec)
        if not rec_path.is_file():
            errors.append(f"Training record not found: {rec_path}")
        else:
            add_file(rec_path, f"training_records/{rec_path.name}")

    # Verify required core submission assets exist.
    arc_set = {arc for _, arc in entries}
    for required in ("submission/submission.py", "requirements.txt", "README.md"):
        if required not in arc_set:
            errors.append(f"Missing required core file: {required}")
    has_config = any(
        (arc.startswith("submission/") or arc.startswith("configs/")) and arc.endswith(".json")
        for arc in arc_set
    )
    if not has_config:
        errors.append("Missing configuration JSON under submission/ or configs/")

    entries.sort(key=lambda pair: pair[1])
    return entries, errors, warnings


def validate_and_package_source(
    repo_root: Path,
    out_zip: Path | None = None,
    *,
    check_only: bool = False,
    max_bytes: int = SOURCE_ZIP_MAX_BYTES,
    report_path: Path | None = None,
    predictions_path: Path | None = None,
    score_path: Path | None = None,
    training_records: Sequence[Path] | None = None,
    include_docs: bool = True,
    include_scripts: bool = True,
    include_tests: bool = True,
    strict_final: bool = False,
) -> dict[str, Any]:
    """Check source submission compliance and optionally build the <= 16 MiB ZIP."""
    entries, errors, warnings = collect_source_entries(
        repo_root,
        report_path=report_path,
        predictions_path=predictions_path,
        score_path=score_path,
        training_records=training_records,
        include_docs=include_docs,
        include_scripts=include_scripts,
        include_tests=include_tests,
        strict_final=strict_final,
    )

    total_uncompressed = sum(src.stat().st_size for src, _ in entries if src.is_file())
    if total_uncompressed > max_bytes:
        errors.append(
            f"Uncompressed source assets exceed cap: {total_uncompressed} bytes > {max_bytes} bytes"
        )

    report: dict[str, Any] = {
        "ok": len(errors) == 0,
        "repo_root": str(repo_root),
        "file_count": len(entries),
        "uncompressed_bytes": total_uncompressed,
        "max_bytes": max_bytes,
        "files": [arc for _, arc in entries],
        "errors": errors,
        "warnings": warnings,
    }

    if not report["ok"] or check_only or out_zip is None:
        return report

    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in entries:
            zf.write(src, arcname=arc)

    zip_bytes = out_zip.stat().st_size
    zip_errors: list[str] = []
    if zip_bytes > max_bytes:
        zip_errors.append(f"Source ZIP exceeds cap: {zip_bytes} bytes > {max_bytes} bytes")
    with zipfile.ZipFile(out_zip, "r") as zf:
        for name in zf.namelist():
            reason = check_forbidden_source_relpath(name)
            if reason:
                zip_errors.append(f"Forbidden entry in built ZIP: {reason}")

    report["zip"] = {
        "zip_path": str(out_zip),
        "zip_bytes": zip_bytes,
        "zip_sha256": sha256_file(out_zip),
        "ok": len(zip_errors) == 0,
        "errors": zip_errors,
    }
    if zip_errors:
        report["ok"] = False
        report["errors"].extend(zip_errors)
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check QueryMend submission compliance and package source/adapter ZIPs."
    )
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--check-only", action="store_true", help="Validate without writing ZIPs")
    parser.add_argument(
        "--strict-final",
        action="store_true",
        help="Require report.pdf, outputs/test.json, and outputs/test-score.json",
    )
    parser.add_argument("--source-out", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--score", type=Path, default=None)
    parser.add_argument("--training-record", type=Path, action="append", default=[])
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--adapter-out", type=Path, default=None)
    parser.add_argument("--no-docs", action="store_true")
    parser.add_argument("--no-scripts", action="store_true")
    parser.add_argument("--no-tests", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    source_report = validate_and_package_source(
        args.repo_root,
        out_zip=args.source_out,
        check_only=args.check_only,
        report_path=args.report,
        predictions_path=args.predictions,
        score_path=args.score,
        training_records=args.training_record,
        include_docs=not args.no_docs,
        include_scripts=not args.no_scripts,
        include_tests=not args.no_tests,
        strict_final=args.strict_final,
    )
    output: dict[str, Any] = {"source": source_report}
    overall_ok = source_report["ok"]

    if args.adapter_dir is not None:
        adapter_report = package_adapter_zip(
            args.adapter_dir,
            out_zip=args.adapter_out,
            check_only=args.check_only,
        )
        output["adapter"] = adapter_report
        overall_ok = overall_ok and adapter_report["ok"]

    output["ok"] = overall_ok
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
