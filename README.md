# QueryMend

A small SQLite repair agent that checks its work with database feedback.

当前最佳提交方案是 **`hybrid_lora`（`configs/hybrid_lora.json`：`v7_HEAD` 确定性工具反馈控制器 + 离线 `Qwen/Qwen3-0.6B` LoRA `r=16` v1 微调修复模型）**。Agent 首先在真实沙盒中检查原始 draft 并读取共享修复提示，通过规范化 AST 去重与投票合并候选，依据执行反馈差异调度多阶段修复算子（列顺序/裁剪、Schema 与 1-hop/2-hop 外键连接修复、实库值探测 `execute`、大小写折叠、`LEFT→INNER`、数值边界、集合差、`ALL/ANY` 改写、词法列替换、字母序外键文本排序、`GROUP BY` PK 修正、幻觉过滤剥离、`NOT EXISTS→EXCEPT`、`both...AND EXISTS→INTERSECT`、`OR/AND` 优先级 `UNION` 改写等），结合纯 Python JSON Bradley-Terry 重排器（`submission/reranker_model.json`）完成选优；当确定性流程仍失败、命中无信息（空结果 / `[[0]]`）公开示例或命中高风险结构模式时，仅在本地离线唤醒微调后的 `Qwen/Qwen3-0.6B` LoRA A/B 模型（`float32`、`cpu_threads=4`、`enable_thinking=False`），配合提示词注入边界隔离、只读 SQL AST 门禁、静态 Schema 自动修复与真实执行反馈迭代最多 5 轮生成（公开通过回退最多 2 轮）。纯 CPU 路线（`configs/v7.json`、`configs/v5.json`、`configs/v3.json`）亦完整保留，运行时零 PyTorch/GPU 依赖。

## 演进与已核验成绩

> 公开示例通过不代表三个评分实例全部正确；所有官方评测均使用未修改的 `mp3_sql.predict` + `mp3_sql.score`，要求全部 3 个 SQLite 实例完全一致。历史配置 `submission/config.json`（v1 `full`）、`configs/freqdiff.json`、`configs/v2.json`、`configs/v3.json`、`configs/v4.json`、`configs/v5.json` 与纯 CPU 最优 `configs/v7.json` 均完整保留用于受控消融对照。

| 阶段 / Variant | 核心机制 | Train (480) | Validation (120) | Official Test (240) | 耗时 / 内存（Test） |
|---|---|---:|---:|---:|---|
| `baseline` | 未修改官方起点（直接提交 draft） | — | 46/120 (38.33%) | 88/240 (36.67%) | 0 tool calls |
| `full` (`v1`, `submission/config.json`) | 原始检查 + 共享提示 + 基础局部修复 | 357/480 (74.38%) | 83/120 (69.17%) | 162/240 (67.50%) | 48.33s (`--workers 4`) |
| `freqdiff` (`configs/freqdiff.json`) | 排序/分组/连接裁剪/文本匹配/频率/集合差 | 376/480 (78.33%) | 99/120 (82.50%) | 176/240 (73.33%) | 43.90s Linux (`--workers 4`) |
| `v2` (`configs/v2.json`) | AST 规范化投票 + 反馈差异调度 + DB 探测 + BT 重排器 | 405/480 (84.38%) | 105/120 (87.50%) | — | — |
| `v3` (`configs/v3.json`) | + P0 可疑非外键修复 + P1 探测优先 + P2 列失配查表 + P3 空库大小写精修 | 409/480 (85.21%) | 108/120 (90.00%) | 186/240 (77.50%) | 169.06s (`--workers 1`) |
| `v4` (`configs/v4.json`) | + `ALL/ANY` 改写 + `pub_FAIL` 专属 AST 修复 + 数值边界 + 空/零阻断解除 | 421/480 (87.71%) | 109/120 (90.83%) | 185/240 (77.08%) | 32.78s (`--workers 4`, 112.78 MB RSS) |
| `v5` (`configs/v5.json`) | + 词法相似列替换 + 字母序外键文本排序 | 421/480 (87.71%) | 111/120 (92.50%) | 185/240 (77.08%) | 33.25s (`--workers 4`, 114.68 MB RSS) |
| **`v7` (`configs/v7.json`)** *(Pure-CPU 最优)* | + `v6`/`v7` AST 与 Stage 6 规则 + 52 特征 `reranker_v6.json` | **438/480 (91.25%)** | **113/120 (94.17%)** | **189/240 (78.75%)** | **33.02s** (`15.88s` pred + `17.14s` score, `--workers 4`, **112.26 MB RSS**) |
| Stage D2 `hybrid_lora` | `v5` + `Qwen3-0.6B` LoRA `r=16` (`r16_v1`) | — | 113/120 (94.17%) | 191/240 (79.5833%) | 1031.14s / 4862.93 MB RSS (`--workers 1` CPU) |
| **`hybrid_lora` (`configs/hybrid_lora.json`)** *(最终冠军)* | **`v7_HEAD` + `Qwen3-0.6B` LoRA `r=16` (`r16_v1`) + `risky_v6` + `reranker_model.json`** | — *(strictly `train`-only SFT)* | **116/120 (96.67%)** | **196/240 (81.6667%)** | **862.00s (14.37m) / 4685.66 MB (4.58 GiB) RSS** (`--workers 1`, 离线 4 线程 CPU `float32`) |

- **关键哈希与身份验证（`hybrid_lora` Test `--workers 1`，`CUDA_VISIBLE_DEVICES=""`）**：
  - `mean_tool_calls = 4.1292`（`122` 次 LLM 调用覆盖 `83` 题，`rounds={1: 83, 2: 15, 3: 8, 4: 8, 5: 8}`，`prompt_tokens` 358–1699 [p50 `632`]，`completion_tokens` 11–110 [p50 `39`]，`total_completion_tokens=5073`，`2` nulls，`live_hf`）
  - 与 RTX 5060 Ti GPU `float32` 评测结果 **100% 准确率对齐**（均为 **`196/240 = 81.6667%`** 与 **`116/120 = 96.6667%`**）
  - `predictions_sha256`（Test CPU）：`d169bbbdf5e3624c908b926d1d6cc1d0d85c1200802ca923ad7bb9ffb74ec620`
  - `predictions_sha256`（Val CPU）：`0d7ebf9fd4f8696c7284738c3afad8acc6e998e22194edd2fc189dcfd7dda9eb`
  - `predictions_sha256`（`v7` Pure-CPU Test）：`f52c8cbc8362c5e90910806b7f606ae1decd4a4c08de12b0742589b9024c8d89`
  - `adapter_model.safetensors` SHA-256（`outputs/lora_runs/qwen3_06b_r16_v1/adapter`）：`15241f68e8a0099f5a1401faacc68d6fed81db65ef24189604fa2346d2c2aea0`
  - 基础模型与不可变 revision：`Qwen/Qwen3-0.6B` (`c1899de289a04d12100db370d81485cdf75e47ca`)
  - 单元测试与官方协议测试：**112/112 通过**（`unittest discover -s tests -q`）。

## 环境准备（Windows / Linux）

需要 Python 3.11 或 3.12。若使用纯 CPU 路线（`v7`/`v5`/`v3`），只需安装 `requirements.txt`（`sqlglot==27.29.0`）；若运行或复现 `hybrid_lora`，需安装根目录锁定的 `requirements-model.txt`（与官方 `requirements-model.txt` 一致）。

> **PyTorch 轮子说明**：本地 RTX 5060 Ti (Blackwell `sm_120`) 训练环境在 Windows 上使用了 `torch==2.7.1+cu128` CUDA 12.8 wheel（与 `requirements-model.txt` 语义版本完全一致）；而**离线 Linux CPU 复现**直接安装根目录锁定的 `requirements-model.txt`（`torch==2.7.1`、`transformers==4.53.2`、`peft==0.17.1`、`accelerate==1.10.1`、`safetensors==0.8.0`、`huggingface-hub==0.36.2`），并以 `CUDA_VISIBLE_DEVICES=""`、CPU `float32`、`cpu_threads=4` 运行。

### 1. 仓库初始化与数据校验

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# 若需运行 hybrid_lora（或 LoRA 训练），再安装模型依赖：
python -m pip install -r requirements-model.txt

# 恢复官方包（仅准备阶段联网；若已解压 vendor/MP3_SQL_student_package 可跳过）
python scripts/bootstrap.py

PYTHONUTF8=1 PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" python -m mp3_sql.check_data
PYTHONUTF8=1 PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" python -m unittest discover -s tests -v
```

Windows PowerShell 下将环境激活与变量替换为 `.\.venv\Scripts\python.exe`、`$env:PYTHONUTF8 = '1'`、`$env:PYTHONPATH = (Resolve-Path vendor/MP3_SQL_student_package).Path`。

## 离线 Linux CPU 完整复现命令（`hybrid_lora` & 纯 CPU `v7`/`v5`/`v3`）

### 方案 A：复现最终优胜 `hybrid_lora`（官方离线 4 线程 CPU 路线）

先在线准备一次声明的公开基础模型（不可变 revision `c1899de289a04d12100db370d81485cdf75e47ca`），随后全程断网复现：

```bash
# 1) 一次性下载固定 revision 的 Qwen/Qwen3-0.6B（不打包进提交 ZIP）
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='models/Qwen3-0.6B')"

# 2) 配置离线环境变量（指向本地基座目录与解压后的双文件 LoRA adapter 目录）
export PYTHONUTF8=1
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MP3_BASE_MODEL="$PWD/models/Qwen3-0.6B"
export MP3_ADAPTER_DIR="$PWD/adapters/qwen3_06b_r16_v1"   # 仓库内本地训练输出为 outputs/lora_runs/qwen3_06b_r16_v1/adapter
export PYTHONPATH="$PWD/vendor/MP3_SQL_student_package"    # 官方评审环境中使用官方包路径

# 3) 官方 predictor + scorer（必须显式指定 --method submission/submission.py --checkpoint configs/hybrid_lora.json 与 --workers 1）
python -m mp3_sql.predict \
  --split test \
  --workers 1 \
  --method submission/submission.py \
  --checkpoint configs/hybrid_lora.json \
  --output outputs/hybrid_lora/test.json

python -m mp3_sql.score \
  --split test \
  --workers 1 \
  --predictions outputs/hybrid_lora/test.json \
  --output outputs/hybrid_lora/test-score.json
```

> 若从提交源码 ZIP + Adapter ZIP 独立目录复现，只需将 Adapter ZIP 解压到 `"$MP3_ADAPTER_DIR"`（内含 `adapter_model.safetensors` 与 `adapter_config.json`），将 `PYTHONPATH` 指向官方 `MP3_SQL_student_package` 根目录即可直接运行上述 `mp3_sql.predict` 与 `mp3_sql.score` 命令（或用 `PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" python scripts/evaluate.py --variant hybrid_lora --split test --workers 1`）。

### 方案 B：复现纯 CPU 确定性路线（`v7` / `v5` / `v3`，无需 PyTorch 与基座模型）

```bash
export PYTHONUTF8=1
export PYTHONPATH="$PWD/vendor/MP3_SQL_student_package"

# v7（Pure-CPU 最优：Validation 113/120, Test 189/240, 33.02s @ 4 workers）
python -m mp3_sql.predict --split test --workers 4 \
  --method submission/submission.py --checkpoint configs/v7.json \
  --output outputs/v7/test.json
python -m mp3_sql.score --split test --workers 4 \
  --predictions outputs/v7/test.json --output outputs/v7/test-score.json

# v5（Validation 111/120, Test 185/240, 33.25s @ 4 workers）
python scripts/evaluate.py --variant v5 --split test --workers 4
```

`.github/workflows/linux.yml` 也提供了 Ubuntu 24.04 + `ulimit -v 2097152` + 4 CPU + 180 秒超时的纯 CPU 自动化复现工作流。

## 常用开发评测、消融、训练与打包命令

### 1. 官方评测与快速开发评测（`scripts/evaluate.py` & `scripts/fast_eval.py`）

```powershell
# 核心演进链 validation 消融
.\.venv\Scripts\python.exe scripts/evaluate.py --variant baseline --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant full --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant freqdiff --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v2 --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v3 --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v5 --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v7 --split validation --workers 4
.\.venv\Scripts\python.exe scripts/evaluate.py --variant hybrid_lora --split validation --workers 1

# fast_eval：快速开发评测 train (480) + validation (120)（严格拒绝 test）并校验与官方 score 0 差异
.\.venv\Scripts\python.exe scripts/fast_eval.py --config configs/v7.json --split both --compare v5
.\.venv\Scripts\python.exe scripts/fast_eval.py --config configs/v7.json --split validation --verify-official outputs/v7/validation-score.json
```

### 2. 重排器与 LoRA SFT 训练（严格 `train`-only）

完整 RTX 5060 Ti 8GB 训练与消融记录见 [`docs/GPU_HANDOFF.md`](docs/GPU_HANDOFF.md) 与 [`docs/experiments.md`](docs/experiments.md)：

```powershell
# 1) 5 折 DB 互斥重排器交叉验证检查（不覆盖模型）
.\.venv\Scripts\python.exe scripts/train_reranker.py --from-v2-traces --v2-config configs/v7.json --no-save

# 2) 构造严格 train-only SFT 数据（outputs/lora_data/：2,423 样本 = 2,167 sft_train [106 DB] + 256 sft_val [12 DB]）
.\.venv\Scripts\python.exe scripts/build_sft_data.py

# 3) CPU 干跑合规检查 & 离线训练获胜 LoRA A/B adapter（qwen3_06b_r16_v1）
.\.venv\Scripts\python.exe scripts/train_lora.py --dry-run
.\.venv\Scripts\python.exe scripts/train_lora.py --base-model-path models/Qwen3-0.6B --local-files-only --output-dir outputs/lora_runs/qwen3_06b_r16_v1
```

### 3. 合规预检与最终双 ZIP 打包（`scripts/package_submission.py`）

```powershell
# 预检源码树（<=16 MiB）与双文件 Adapter（<=512 MiB）
.\.venv\Scripts\python.exe scripts/package_submission.py `
  --check-only `
  --report report.pdf `
  --predictions outputs/hybrid_lora/test.json `
  --score outputs/hybrid_lora/test-score.json `
  --training-record outputs/lora_runs/qwen3_06b_r16_v1/training_provenance.json `
  --training-record outputs/lora_runs/qwen3_06b_r16_v1/training_log.jsonl `
  --training-record outputs/hybrid_lora/llm-trace.jsonl `
  --adapter-dir outputs/lora_runs/qwen3_06b_r16_v1/adapter

# 正式打包源码 ZIP 与独立 LoRA Adapter ZIP
.\.venv\Scripts\python.exe scripts/package_submission.py `
  --strict-final `
  --report report.pdf `
  --predictions outputs/hybrid_lora/test.json `
  --score outputs/hybrid_lora/test-score.json `
  --training-record outputs/lora_runs/qwen3_06b_r16_v1/training_provenance.json `
  --training-record outputs/lora_runs/qwen3_06b_r16_v1/training_log.jsonl `
  --training-record outputs/hybrid_lora/llm-trace.jsonl `
  --source-out outputs/QueryMend-source.zip `
  --adapter-dir outputs/lora_runs/qwen3_06b_r16_v1/adapter `
  --adapter-out outputs/QueryMend-adapter.zip
```

## 文件组织

- `submission/`：Agent 核心代码与轻量权重（正式提交核心源码）
  - `submission.py`：主控制器入口（`create_agent` / `QueryMendAgent`，Stages 1–6，兼容 v1、v2–v7 CPU 与 `hybrid_lora`）
  - `sql_canon.py`：SQL AST 规范化指纹、别名无关去重与结构辅助函数
  - `schema_validator.py`：Schema/外键目录解析、可疑 JOIN 诊断及 1-hop / 2-hop 外键连接修复
  - `repairs_v2.py`：v2–v7 修复算子集合（列顺序/裁剪、大小写折叠、LEFT→INNER、数值边界、`ALL/ANY` 改写、词法列替换、字母序外键文本排序、`v6`/`v7` AST 修复、实库探测 `execute` 等）
  - `reranker.py` 与 `reranker_model.json` / `reranker_v6.json`：仅在 `train` 上拟合的 Bradley-Terry 线性重排器（纯 Python JSON，无 `pickle`；`hybrid_lora` 使用 48 特征 `reranker_model.json`，纯 CPU `v7` 使用 52 特征 `reranker_v6.json`）
  - `llm_backend.py`：惰性加载的离线 HuggingFace/PEFT 推理后端（`<untrusted_data>` 注入防御、只读 SQL AST 校验、`_cuda_has_devices` CPU `float32` 安全回退、调用与 token 配额/JSONL 轨迹记录）
  - `config.json`：保留的 v1 `full` 基线配置（使用 `hybrid_lora` 或 `v7` 时请显式传入 `--checkpoint configs/hybrid_lora.json` 或 `configs/v7.json`）
- `configs/`：受控消融配置，含 `hybrid_lora.json`（最终优胜）、`v7.json`（纯 CPU 最优）、`v5.json`、`v4.json`、`v3.json`、`v3_p0.json`–`v3_p012.json`、`v2.json`、`v2_core.json`、`v2_probes.json`、`v2_lean.json`、`freqdiff.json` 及早期 v1 消融开关
- `scripts/`：`bootstrap.py`、`evaluate.py`、`fast_eval.py`、`diagnose.py`、`train_reranker.py`、`build_sft_data.py`、`train_lora.py`、`package_submission.py`
- `tests/`：112 项单元与官方协议重放测试（`test_agent.py`、`test_v2_modules.py`、`test_reranker.py`、`test_lora_scaffolding.py`）
- `docs/`：实验记录（`experiments.md`）、GPU 训练与复现指南（`GPU_HANDOFF.md`）、官方规格副本（`official-project.md`）与早期诊断/设计文档
- `report.pdf`（由 `outputs/diagnostics/report_build/generate_report.py` 渲染）：提交用完整学术技术报告
- `requirements.txt` 与 `requirements-model.txt`：基础与模型运行依赖清单
- `vendor/`、`outputs/`、`models/`、`adapters/`、`.venv/`：本地生成或外部依赖，全部 Git 忽略，不打进提交源码 ZIP

## 来源与外部辅助

- 基于 [DASE7506 SQL Repair Agent 官方项目](https://xudongwu-0.github.io/courses/dase7506/mp3/)。
- 官方包 SHA-256：`406d69507ccf955a53b35db1c1368bd7452565ebd928b47d0f6161fe35b99a61`；内部 `PACKAGE_MANIFEST.json` 与 `NOTICE` 随官方包完整保留，数据集基于 Spider（CC BY-SA 4.0）。
- 外部 AI 开发辅助披露：本项目代码实现、单元测试、消融实验分析与技术文档由用户在 **OpenAI Codex** 与 **Google Antigravity** 辅助下完成；**评估阶段零外部 LLM 网络调用**，亦未使用任何外部 LLM 直接生成测试集答案或训练标签。
