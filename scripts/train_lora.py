"""Official-compliant LoRA A/B-only training script for Qwen/Qwen3-0.6B on RTX 5060 Ti 8GB.

Hard-enforced DASE7506 MP3 rules:
- Base model: Qwen/Qwen3-0.6B at immutable revision
  c1899de289a04d12100db370d81485cdf75e47ca.
- Trainable parameters: LoRA A/B matrices ONLY on linear projections
  (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj).
  bias="none", modules_to_save=None, use_dora=False.
  Explicitly asserts ZERO trainable params outside lora_A/lora_B.
- Training & early-stopping data: EXCLUSIVELY from `train` split
  (sft_train.jsonl / sft_val.jsonl partitioned by train DBs — NEVER validation.jsonl
  or test.jsonl, NEVER reading test_references.json).
- Clean adapter-only export: <output_dir>/adapter/ contains strictly
  adapter_model.safetensors + adapter_config.json (verified with pure-Python
  safetensors header inspection). Training provenance & logs are written outside
  the adapter directory for inclusion in the source submission / report.
- Pure PyTorch + transformers + peft (matches requirements-model.txt with zero
  extra libraries like trl or bitsandbytes).
- Supports --dry-run on CPU without requiring torch/transformers/peft installed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "vendor" / "MP3_SQL_student_package" / "mp3_sql" / "data"
DEFAULT_SFT_DIR = ROOT / "outputs" / "lora_data"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "lora_runs" / "qwen3_06b_lora"

# Ensure repo root is on sys.path (NEVER add submission/, which would shadow
# the PEP 420 `submission` namespace package via submission/submission.py).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from submission import llm_backend  # noqa: E402
except ImportError:
    import llm_backend  # type: ignore[no-redef]  # noqa: E402

try:
    from scripts import package_submission  # noqa: E402
except ImportError:
    import package_submission  # type: ignore[no-redef]  # noqa: E402

OFFICIAL_BASE_MODEL = llm_backend.OFFICIAL_BASE_MODEL
OFFICIAL_BASE_REVISION = llm_backend.OFFICIAL_BASE_REVISION

ALLOWED_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

_FORBIDDEN_PARAM_TOKENS = (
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

_TRAINABLE_LORA_AB_RE = re.compile(
    r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"\.lora_(A|B)(?:\.[A-Za-z0-9_-]+)?\.weight$"
)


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


@dataclass(frozen=True)
class TrainConfig:
    base_model: str = OFFICIAL_BASE_MODEL
    base_model_path: str | None = None
    revision: str = OFFICIAL_BASE_REVISION
    train_file: Path = DEFAULT_SFT_DIR / "sft_train.jsonl"
    val_file: Path = DEFAULT_SFT_DIR / "sft_val.jsonl"
    data_dir: Path = DEFAULT_DATA_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    target_modules: tuple[str, ...] = ALLOWED_TARGET_MODULES
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"
    modules_to_save: tuple[str, ...] | None = None
    use_dora: bool = False
    max_seq_len: int = 1536
    micro_batch_size: int = 1
    grad_accum_steps: int = 16
    epochs: int = 3
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    gradient_checkpointing: bool = True
    seed: int = 42
    local_files_only: bool = False
    eval_every_steps: int = 0  # 0 = end of each epoch
    max_steps: int | None = None
    full_train: bool = False
    dry_run: bool = False


def validate_training_config(cfg: TrainConfig) -> None:
    """Hard-enforce official DASE7506 MP3 LoRA training rules."""
    if cfg.base_model != OFFICIAL_BASE_MODEL:
        raise ValueError(
            f"Official rules require base_model={OFFICIAL_BASE_MODEL!r}, got {cfg.base_model!r}"
        )
    if cfg.revision != OFFICIAL_BASE_REVISION:
        raise ValueError(
            f"Official rules require revision={OFFICIAL_BASE_REVISION!r}, got {cfg.revision!r}"
        )
    if cfg.bias != "none":
        raise ValueError(f"Official rules forbid training bias (must be 'none'), got {cfg.bias!r}")
    if cfg.modules_to_save:
        raise ValueError(
            f"Official rules forbid modules_to_save (must be None), got {cfg.modules_to_save!r}"
        )
    if cfg.use_dora:
        raise ValueError("Official rules permit LoRA A/B matrices only (use_dora must be False)")
    if not cfg.target_modules:
        raise ValueError("target_modules must be non-empty")
    disallowed = sorted(set(cfg.target_modules) - set(ALLOWED_TARGET_MODULES))
    if disallowed:
        raise ValueError(
            f"Disallowed target_modules {disallowed}; allowed: {list(ALLOWED_TARGET_MODULES)}"
        )
    if type(cfg.lora_r) is not int or type(cfg.lora_alpha) is not int or cfg.lora_r <= 0 or cfg.lora_alpha <= 0:
        raise ValueError("lora_r and lora_alpha must be positive integers")
    if isinstance(cfg.lora_dropout, bool) or not 0.0 <= cfg.lora_dropout < 1.0:
        raise ValueError("lora_dropout must be in [0, 1)")
    if type(cfg.max_seq_len) is not int or cfg.max_seq_len < 256 or cfg.max_seq_len > 4096:
        raise ValueError(f"max_seq_len out of supported range [256, 4096]: {cfg.max_seq_len}")
    if (
        type(cfg.micro_batch_size) is not int
        or type(cfg.grad_accum_steps) is not int
        or cfg.micro_batch_size < 1
        or cfg.grad_accum_steps < 1
    ):
        raise ValueError("micro_batch_size and grad_accum_steps must be integers >= 1")
    if type(cfg.epochs) is not int or cfg.epochs < 1 or isinstance(cfg.learning_rate, bool) or cfg.learning_rate <= 0:
        raise ValueError("epochs must be an integer >= 1 and learning_rate > 0")
    if cfg.precision not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError(f"Unsupported precision: {cfg.precision!r}")
    if type(cfg.eval_every_steps) is not int or cfg.eval_every_steps < 0:
        raise ValueError(f"eval_every_steps must be an int >= 0, got {cfg.eval_every_steps!r}")
    if cfg.max_steps is not None and (type(cfg.max_steps) is not int or cfg.max_steps < 1):
        raise ValueError(f"max_steps must be None or an int >= 1, got {cfg.max_steps!r}")


def assert_lora_ab_only_trainable(
    named_parameters: Iterable[tuple[str, Any]],
    allowed_modules: Sequence[str] = ALLOWED_TARGET_MODULES,
) -> dict[str, Any]:
    """Assert EVERY trainable parameter is strictly a LoRA A/B linear weight."""
    allowed_set = set(allowed_modules)
    trainable_params = 0
    total_params = 0
    trainable_names: list[str] = []
    violations: list[str] = []

    for name, param in named_parameters:
        numel = int(param.numel()) if hasattr(param, "numel") else int(getattr(param, "size", 0))
        total_params += numel
        if not getattr(param, "requires_grad", False):
            continue
        trainable_params += numel
        trainable_names.append(name)

        lower = name.casefold()
        bad_token = next((tok for tok in _FORBIDDEN_PARAM_TOKENS if tok in lower), None)
        if bad_token is not None or lower.endswith("bias"):
            violations.append(f"{name} (forbidden token {bad_token or 'bias'!r})")
            continue
        match = _TRAINABLE_LORA_AB_RE.search(name)
        if not match:
            violations.append(f"{name} (not a LoRA A/B projection weight)")
            continue
        if match.group(1) not in allowed_set:
            violations.append(f"{name} (module {match.group(1)!r} not in allowed set)")

    if violations:
        raise ValueError(
            f"Forbidden trainable parameters detected ({len(violations)}): {violations[:10]}"
        )
    if trainable_params == 0:
        raise ValueError("No trainable LoRA A/B parameters found")

    pct = round(100.0 * trainable_params / max(1, total_params), 4)
    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": pct,
        "trainable_tensor_count": len(trainable_names),
    }


def validate_dataset_files(
    train_file: Path,
    val_file: Path | None,
    *,
    data_dir: Path | None = None,
    max_seq_len: int = 1536,
    allow_empty_val: bool = False,
) -> dict[str, Any]:
    """Validate SFT train/val JSONL files and assert strict split isolation."""
    train_file = Path(train_file)
    val_path = Path(val_file) if val_file is not None and str(val_file).strip() else None
    if not train_file.is_file():
        raise FileNotFoundError(f"Training dataset not found: {train_file}")
    if not allow_empty_val and (val_path is None or not val_path.is_file()):
        raise FileNotFoundError(f"Validation dataset not found: {val_file}")

    train_records = read_jsonl(train_file)
    val_records = read_jsonl(val_path) if (val_path is not None and val_path.is_file()) else []
    if not train_records:
        raise ValueError(f"Empty training dataset: {train_file}")
    if not allow_empty_val and not val_records:
        raise ValueError(f"Empty validation dataset: {val_path}")

    # Load validation/test IDs & DBs ONLY (never touch *_references.json!).
    forbidden_ids: set[str] = set()
    forbidden_dbs: set[str] = set()
    if data_dir is not None and Path(data_dir).is_dir():
        for split_name in ("validation", "test"):
            split_path = Path(data_dir) / f"{split_name}.jsonl"
            if split_path.is_file():
                for row in read_jsonl(split_path):
                    forbidden_ids.add(row["id"])
                    forbidden_dbs.add(row["db_id"])

    def inspect_split(records: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
        ids: set[str] = set()
        dbs: set[str] = set()
        styles: Counter[str] = Counter()
        lengths: list[int] = []
        for idx, rec in enumerate(records):
            if rec.get("source_split") != "train":
                raise ValueError(
                    f"{label}[{idx}] source_split must be 'train', got {rec.get('source_split')!r}"
                )
            task_id = str(rec.get("task_id", ""))
            db_id = str(rec.get("db_id", ""))
            if not task_id.startswith("train-"):
                raise ValueError(f"{label}[{idx}] task_id must belong to train, got {task_id!r}")
            if task_id in forbidden_ids:
                raise ValueError(f"Leakage detected: {label}[{idx}] task_id={task_id} in val/test")
            if db_id in forbidden_dbs:
                raise ValueError(f"Leakage detected: {label}[{idx}] db_id={db_id} in val/test")
            retrieved_ids = rec.get("retrieved_ids", [])
            if task_id in retrieved_ids:
                raise ValueError(f"Self-retrieval detected in {label}[{idx}] ({task_id})")
            if any(rid in forbidden_ids for rid in retrieved_ids):
                raise ValueError(f"Val/test leakage in retrieved_ids for {label}[{idx}]")
            messages = rec.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 3
                or [m.get("role") for m in messages] != ["system", "user", "assistant"]
                or not str(messages[2].get("content", "")).strip()
            ):
                raise ValueError(f"Malformed chat messages in {label}[{idx}]")
            ids.add(task_id)
            dbs.add(db_id)
            styles[str(rec.get("sample_style", "unknown"))] += 1
            est = rec.get("est_total_tokens")
            if est is None:
                est = sum(llm_backend.estimate_token_count(str(m["content"])) for m in messages)
            lengths.append(int(est))

        over_len = sum(1 for x in lengths if x > max_seq_len)
        return {
            "samples": len(records),
            "unique_tasks": len(ids),
            "unique_dbs": len(dbs),
            "dbs": dbs,
            "ids": ids,
            "by_style": dict(styles),
            "max_est_tokens": max(lengths),
            "pct_within_max_seq_len": round(100.0 * (len(lengths) - over_len) / len(lengths), 2),
            "truncated_samples_est": over_len,
        }

    train_info = inspect_split(train_records, "sft_train")
    val_info = inspect_split(val_records, "sft_val") if val_records else None

    if val_info is not None:
        db_overlap = sorted(train_info["dbs"] & val_info["dbs"])
        if db_overlap:
            raise ValueError(
                f"sft_train and sft_val share DBs (must be DB-disjoint train subset): {db_overlap}"
            )
        id_overlap = sorted(train_info["ids"] & val_info["ids"])
        if id_overlap:
            raise ValueError(f"sft_train and sft_val share task_ids: {id_overlap[:5]}")

    return {
        "train_file": str(train_file),
        "val_file": str(val_path) if val_path is not None else None,
        "train_sha256": sha256_file(train_file),
        "val_sha256": sha256_file(val_path) if (val_path is not None and val_path.is_file()) else None,
        "sft_train": {k: v for k, v in train_info.items() if k not in ("dbs", "ids")},
        "sft_val": (
            {k: v for k, v in val_info.items() if k not in ("dbs", "ids")}
            if val_info is not None
            else None
        ),
        "leakage_checks": {
            "val_test_checked": bool(forbidden_ids),
            "val_test_id_overlap": 0,
            "val_test_db_overlap": 0,
            "sft_train_val_db_overlap": 0,
            "sft_train_val_id_overlap": 0,
        },
    }


def estimate_rtx_5060ti_8gb_vram(cfg: TrainConfig) -> dict[str, Any]:
    """Analytic VRAM estimate for Qwen3-0.6B LoRA on RTX 5060 Ti 8GB."""
    # Qwen3-0.6B: 28 layers, hidden=1024, intermediate=3072, q=2048, kv=1024 (~596M params).
    num_layers = 28
    module_dims = {
        "q_proj": (1024, 2048),
        "k_proj": (1024, 1024),
        "v_proj": (1024, 1024),
        "o_proj": (2048, 1024),
        "gate_proj": (1024, 3072),
        "up_proj": (1024, 3072),
        "down_proj": (3072, 1024),
    }
    lora_params = sum(
        num_layers * cfg.lora_r * (in_d + out_d)
        for mod, (in_d, out_d) in module_dims.items()
        if mod in cfg.target_modules
    )
    base_weights_mb = 1192.0  # ~596M * 2 bytes (bf16/fp16)
    lora_and_optim_mb = (lora_params * (2 + 2 + 12)) / (1024**2)  # weight + grad + fp32 AdamW
    act_scale = 0.45 if cfg.gradient_checkpointing else 2.2
    activations_mb = cfg.micro_batch_size * cfg.max_seq_len * act_scale
    cuda_overhead_mb = 650.0
    est_total_mb = round(base_weights_mb + lora_and_optim_mb + activations_mb + cuda_overhead_mb, 1)
    return {
        "estimated_lora_params": lora_params,
        "estimated_adapter_safetensors_mb": round((lora_params * 2) / (1024**2), 2),
        "estimated_peak_vram_mb": est_total_mb,
        "fits_8gb_vram": est_total_mb < 7400.0,
    }


def run_dry_run(cfg: TrainConfig) -> dict[str, Any]:
    """Validate everything on CPU with zero torch/transformers/peft imports."""
    validate_training_config(cfg)
    dataset_report = validate_dataset_files(
        cfg.train_file,
        cfg.val_file,
        data_dir=cfg.data_dir,
        max_seq_len=cfg.max_seq_len,
        allow_empty_val=cfg.full_train,
    )
    has_val = bool(dataset_report.get("sft_val"))

    # Self-test the LoRA-only parameter assertion on a synthetic Qwen3 parameter list.
    class _FakeParam:
        def __init__(self, numel: int, requires_grad: bool) -> None:
            self._numel = numel
            self.requires_grad = requires_grad

        def numel(self) -> int:
            return self._numel

    synthetic_params = [
        ("base_model.model.model.embed_tokens.weight", _FakeParam(151936 * 1024, False)),
        ("base_model.model.lm_head.weight", _FakeParam(151936 * 1024, False)),
        ("base_model.model.model.layers.0.input_layernorm.weight", _FakeParam(1024, False)),
    ]
    for mod in cfg.target_modules:
        synthetic_params.append(
            (f"base_model.model.model.layers.0.self_attn.{mod}.lora_A.default.weight", _FakeParam(cfg.lora_r * 1024, True))
        )
        synthetic_params.append(
            (f"base_model.model.model.layers.0.self_attn.{mod}.lora_B.default.weight", _FakeParam(1024 * cfg.lora_r, True))
        )
    guard_check = assert_lora_ab_only_trainable(synthetic_params, cfg.target_modules)
    vram_est = estimate_rtx_5060ti_8gb_vram(cfg)

    steps_per_epoch = math.ceil(
        dataset_report["sft_train"]["samples"] / (cfg.micro_batch_size * cfg.grad_accum_steps)
    )
    total_opt_steps = steps_per_epoch * cfg.epochs

    return {
        "mode": "dry_run",
        "ok": True,
        "official_rules_verified": {
            "base_model": cfg.base_model,
            "revision": cfg.revision,
            "target_modules": list(cfg.target_modules),
            "bias": cfg.bias,
            "modules_to_save": cfg.modules_to_save,
            "use_dora": cfg.use_dora,
            "lora_ab_guard_selftest": guard_check,
        },
        "dataset": dataset_report,
        "schedule": {
            "micro_batch_size": cfg.micro_batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "effective_batch_size": cfg.micro_batch_size * cfg.grad_accum_steps,
            "epochs": cfg.epochs,
            "steps_per_epoch": steps_per_epoch,
            "total_optimizer_steps": total_opt_steps,
            "max_steps": cfg.max_steps,
            "effective_optimizer_steps": (
                min(total_opt_steps, cfg.max_steps) if cfg.max_steps is not None else total_opt_steps
            ),
            "warmup_steps": max(1, int(round(total_opt_steps * cfg.warmup_ratio))),
            "max_seq_len": cfg.max_seq_len,
            "precision": cfg.precision,
            "gradient_checkpointing": cfg.gradient_checkpointing,
        },
        "rtx_5060ti_8gb_estimate": vram_est,
    }


def _tokenize_sft_record(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Tokenize prompt + assistant target with assistant-only loss masking (-100)."""
    prompt_messages = list(messages[:2])
    assistant_text = str(messages[2]["content"]).strip()

    if hasattr(tokenizer, "apply_chat_template"):
        try:
            prompt_str = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    else:
        prompt_str = llm_backend.render_fallback_prompt(prompt_messages)

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    target_ids = tokenizer.encode(assistant_text, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not target_ids or target_ids[-1] != eos_id):
        target_ids = [*target_ids, int(eos_id)]

    # Reserve room for full assistant target SQL; trim prompt tail if needed.
    max_target = min(len(target_ids), max(64, max_seq_len - 256))
    target_ids = target_ids[:max_target]
    max_prompt = max_seq_len - len(target_ids)
    if len(prompt_ids) > max_prompt:
        # Keep system+question+schema head and end delimiter/instruction tail.
        head = max(128, int(max_prompt * 0.75))
        tail = max_prompt - head
        prompt_ids = prompt_ids[:head] + (prompt_ids[-tail:] if tail > 0 else [])

    input_ids = prompt_ids + target_ids
    labels = ([-100] * len(prompt_ids)) + target_ids
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def run_gpu_training(cfg: TrainConfig) -> dict[str, Any]:
    """Execute LoRA A/B-only SFT training using torch + transformers + peft."""
    validate_training_config(cfg)
    dataset_report = validate_dataset_files(
        cfg.train_file,
        cfg.val_file,
        data_dir=cfg.data_dir,
        max_seq_len=cfg.max_seq_len,
        allow_empty_val=cfg.full_train,
    )
    has_val = bool(dataset_report.get("sft_val"))

    # Lazy ML imports (installed on RTX 5060 Ti machine via requirements-model.txt).
    import peft
    from peft import LoraConfig, TaskType, get_peft_model
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    started = time.perf_counter()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.precision == "auto":
        if device.type == "cuda":
            resolved_precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            resolved_precision = "fp32"
    else:
        resolved_precision = cfg.precision

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    torch_dtype = dtype_map[resolved_precision]

    source_model = cfg.base_model_path or os.environ.get("MP3_BASE_MODEL") or cfg.base_model
    is_local_path = (
        cfg.base_model_path is not None
        or bool(os.environ.get("MP3_BASE_MODEL"))
        or source_model != OFFICIAL_BASE_MODEL
        or Path(source_model).exists()
    )
    if is_local_path:
        local_dir = Path(source_model)
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Local base model directory does not exist: {source_model}")
        local_cfg_path = local_dir / "config.json"
        if not local_cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in local base model: {local_cfg_path}")
        local_cfg = json.loads(local_cfg_path.read_text(encoding="utf-8"))
        if (
            local_cfg.get("model_type") != "qwen3"
            or local_cfg.get("hidden_size") != 1024
            or local_cfg.get("num_hidden_layers") != 28
        ):
            raise ValueError(
                "Local base model config does not match official Qwen/Qwen3-0.6B "
                f"(got model_type={local_cfg.get('model_type')!r}, "
                f"hidden_size={local_cfg.get('hidden_size')!r}, "
                f"num_hidden_layers={local_cfg.get('num_hidden_layers')!r})"
            )
    hf_kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "local_files_only": bool(cfg.local_files_only or is_local_path),
    }
    if not is_local_path:
        hf_kwargs["revision"] = cfg.revision

    tokenizer = AutoTokenizer.from_pretrained(source_model, **hf_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        source_model,
        torch_dtype=torch_dtype,
        use_safetensors=True,
        **hf_kwargs,
    )
    base_model.config.use_cache = False

    if cfg.gradient_checkpointing:
        try:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        modules_to_save=None,
        use_dora=False,
    )
    model = get_peft_model(base_model, lora_config)

    # Under fp16 autocast + GradScaler, PyTorch requires trainable parameters
    # to be fp32 master weights so GradScaler.unscale_() never raises on FP16 grads.
    if resolved_precision == "fp16":
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    # Hard runtime assertion: ZERO trainable params outside LoRA A/B projection matrices.
    param_audit = assert_lora_ab_only_trainable(
        model.named_parameters(),
        allowed_modules=cfg.target_modules,
    )
    model.to(device)

    train_records = read_jsonl(cfg.train_file)
    val_records = read_jsonl(cfg.val_file) if has_val else []
    train_examples = [
        _tokenize_sft_record(tokenizer, rec["messages"], cfg.max_seq_len)
        for rec in train_records
    ]
    val_examples = (
        [
            _tokenize_sft_record(tokenizer, rec["messages"], cfg.max_seq_len)
            for rec in val_records
        ]
        if has_val
        else []
    )

    class _SFTDataset(Dataset):
        def __init__(self, items: list[dict[str, list[int]]]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self.items[idx]

    pad_id = int(tokenizer.pad_token_id)

    def collate_fn(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = []
        attention_mask = []
        labels = []
        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_n)
            attention_mask.append(item["attention_mask"] + [0] * pad_n)
            labels.append(item["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    train_loader = DataLoader(
        _SFTDataset(train_examples),
        batch_size=cfg.micro_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            _SFTDataset(val_examples),
            batch_size=cfg.micro_batch_size,
            shuffle=False,
            collate_fn=collate_fn,
        )
        if has_val
        else None
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, int(round(total_steps * cfg.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_autocast = device.type == "cuda" and resolved_precision in ("bf16", "fp16")
    use_scaler = device.type == "cuda" and resolved_precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(cfg.output_dir)
    adapter_dir = out_dir / "adapter"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    def compute_sft_loss(batch: Mapping[str, Any]) -> Any:
        """Compute exact SFT causal-LM loss without materializing ignored prompt logits."""
        labels = batch["labels"]
        valid_mask = labels != -100
        if bool(valid_mask.any()):
            first_valid = int(valid_mask.nonzero(as_tuple=True)[1].min().item())
            if first_valid >= 1:
                keep_last = int(labels.shape[1] - (first_valid - 1))
                try:
                    outputs = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        logits_to_keep=keep_last,
                    )
                    shift_logits = outputs.logits[:, :-1, :].contiguous()
                    shift_labels = labels[:, first_valid:].contiguous()
                    return F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)).float(),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                except TypeError:
                    pass
        return model(**batch).loss

    def evaluate_val() -> dict[str, float]:
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                valid_tokens = int((batch["labels"] != -100).sum().item())
                if valid_tokens == 0:
                    continue
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch_dtype,
                    enabled=use_autocast,
                ):
                    batch_loss = compute_sft_loss(batch)
                total_loss += float(batch_loss.item()) * valid_tokens
                total_tokens += valid_tokens
        mean_loss = total_loss / max(1, total_tokens)
        return {
            "val_loss": round(mean_loss, 6),
            "val_ppl": round(math.exp(min(20.0, mean_loss)), 4),
            "val_supervised_tokens": total_tokens,
        }

    def save_clean_adapter() -> dict[str, Any]:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        # Ensure adapter_config.json records the canonical official base repo name.
        cfg_file = adapter_dir / "adapter_config.json"
        if cfg_file.is_file():
            ad_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            ad_cfg["base_model_name_or_path"] = OFFICIAL_BASE_MODEL
            cfg_file.write_text(json.dumps(ad_cfg, indent=2) + "\n", encoding="utf-8")
        # Remove any extra PEFT-generated files (e.g., README.md) so adapter_dir is strictly 2 files.
        for extra in list(adapter_dir.iterdir()):
            if extra.is_file() and extra.name not in package_submission.ADAPTER_REQUIRED_FILES:
                extra.unlink()
        check = package_submission.validate_adapter_dir(adapter_dir, strict_dir=True)
        if not check["ok"]:
            raise RuntimeError(f"Exported adapter failed compliance validation: {check['errors']}")
        return check

    best_val_loss = float("inf")
    best_epoch = 0
    best_step = 0
    best_adapter_check: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    global_step = 0
    stopped_at_max_steps = False

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        epoch_batches = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch_dtype,
                enabled=use_autocast,
            ):
                raw_loss = compute_sft_loss(batch)
                loss = raw_loss / cfg.grad_accum_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            epoch_loss_sum += float(raw_loss.item())
            epoch_batches += 1

            is_update = (step_idx % cfg.grad_accum_steps == 0) or (step_idx == len(train_loader))
            if is_update:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if has_val and cfg.eval_every_steps > 0 and global_step % cfg.eval_every_steps == 0:
                    val_metrics = evaluate_val()
                    entry = {
                        "event": "step_eval",
                        "epoch": epoch,
                        "global_step": global_step,
                        "lr": scheduler.get_last_lr()[0],
                        "train_loss_running": round(epoch_loss_sum / max(1, epoch_batches), 6),
                        **val_metrics,
                        "elapsed_seconds": round(time.perf_counter() - started, 2),
                    }
                    history.append(entry)
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(entry) + "\n")
                    print(json.dumps(entry), flush=True)
                    if val_metrics["val_loss"] < best_val_loss:
                        best_val_loss = val_metrics["val_loss"]
                        best_epoch = epoch
                        best_step = global_step
                        best_adapter_check = save_clean_adapter()
                    model.train()

                if cfg.max_steps is not None and global_step >= cfg.max_steps:
                    stopped_at_max_steps = True
                    if has_val:
                        already_evaluated = bool(
                            cfg.eval_every_steps > 0 and global_step % cfg.eval_every_steps == 0
                        )
                        if not already_evaluated:
                            val_metrics = evaluate_val()
                            entry = {
                                "event": "max_steps_eval",
                                "epoch": epoch,
                                "global_step": global_step,
                                "lr": scheduler.get_last_lr()[0],
                                "train_loss_running": round(epoch_loss_sum / max(1, epoch_batches), 6),
                                **val_metrics,
                                "elapsed_seconds": round(time.perf_counter() - started, 2),
                            }
                            history.append(entry)
                            with log_path.open("a", encoding="utf-8") as handle:
                                handle.write(json.dumps(entry) + "\n")
                            print(json.dumps(entry), flush=True)
                            if val_metrics["val_loss"] < best_val_loss:
                                best_val_loss = val_metrics["val_loss"]
                                best_epoch = epoch
                                best_step = global_step
                                best_adapter_check = save_clean_adapter()
                    else:
                        best_epoch = epoch
                        best_step = global_step
                        best_adapter_check = save_clean_adapter()
                    break

        if stopped_at_max_steps:
            break

        val_metrics = evaluate_val() if has_val else {}
        epoch_entry = {
            "event": "epoch_end",
            "epoch": epoch,
            "global_step": global_step,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": round(epoch_loss_sum / max(1, epoch_batches), 6),
            **val_metrics,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        history.append(epoch_entry)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_entry) + "\n")
        print(json.dumps(epoch_entry), flush=True)

        if has_val:
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                best_epoch = epoch
                best_step = global_step
                best_adapter_check = save_clean_adapter()
        else:
            best_epoch = epoch
            best_step = global_step
            best_adapter_check = save_clean_adapter()

    if not best_adapter_check:
        best_adapter_check = save_clean_adapter()

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else None
    )

    provenance = {
        "official_compliance": {
            "base_model": OFFICIAL_BASE_MODEL,
            "base_revision": OFFICIAL_BASE_REVISION,
            "lora_ab_only": True,
            "bias": "none",
            "modules_to_save": None,
            "use_dora": False,
            "target_modules": list(cfg.target_modules),
            "param_audit": param_audit,
            "adapter_validation": best_adapter_check,
        },
        "hyperparameters": {
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "max_seq_len": cfg.max_seq_len,
            "micro_batch_size": cfg.micro_batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "effective_batch_size": cfg.micro_batch_size * cfg.grad_accum_steps,
            "epochs": cfg.epochs,
            "max_steps": cfg.max_steps,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "warmup_ratio": cfg.warmup_ratio,
            "lr_scheduler": "cosine",
            "max_grad_norm": cfg.max_grad_norm,
            "precision": resolved_precision,
            "gradient_checkpointing": cfg.gradient_checkpointing,
            "seed": cfg.seed,
        },
        "dataset_provenance": dataset_report,
        "results": {
            "full_train": bool(cfg.full_train),
            "stopped_at_max_steps": stopped_at_max_steps,
            "best_epoch": best_epoch,
            "best_step": best_step,
            "best_val_loss": best_val_loss if has_val else None,
            "total_optimizer_steps": global_step,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "peak_vram_mb": peak_vram_mb,
            "history": history,
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "artifacts": {
            "adapter_dir": str(adapter_dir),
            "training_log": str(log_path),
            "provenance_file": str(out_dir / "training_provenance.json"),
        },
    }
    (out_dir / "training_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return provenance


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(
        description="Train official-compliant Qwen/Qwen3-0.6B LoRA A/B adapter (RTX 5060 Ti 8GB)."
    )
    parser.add_argument("--base-model", default=OFFICIAL_BASE_MODEL)
    parser.add_argument(
        "--base-model-path",
        default=None,
        help="Optional local snapshot path to Qwen/Qwen3-0.6B (or set MP3_BASE_MODEL)",
    )
    parser.add_argument("--revision", default=OFFICIAL_BASE_REVISION)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_SFT_DIR / "sft_train.jsonl")
    parser.add_argument("--val-file", type=Path, default=DEFAULT_SFT_DIR / "sft_val.jsonl")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--target-modules",
        nargs="+",
        default=list(ALLOWED_TARGET_MODULES),
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--bias", default="none")
    parser.add_argument("--modules-to-save", nargs="*", default=None)
    parser.add_argument("--use-dora", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--full-train", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate rules, dataset isolation, and memory plan on CPU without torch/peft",
    )
    args = parser.parse_args(argv)
    return TrainConfig(
        base_model=args.base_model,
        base_model_path=args.base_model_path,
        revision=args.revision,
        train_file=args.train_file,
        val_file=args.val_file,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        target_modules=tuple(args.target_modules),
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias=args.bias,
        modules_to_save=tuple(args.modules_to_save) if args.modules_to_save else None,
        use_dora=bool(args.use_dora),
        max_seq_len=args.max_seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        precision=args.precision,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        seed=args.seed,
        local_files_only=bool(args.local_files_only),
        eval_every_steps=args.eval_every_steps,
        max_steps=args.max_steps,
        full_train=bool(args.full_train),
        dry_run=bool(args.dry_run),
    )


def main(argv: Sequence[str] | None = None) -> int:
    cfg = parse_args(argv)
    if cfg.dry_run:
        report = run_dry_run(cfg)
    else:
        report = run_gpu_training(cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
