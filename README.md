# QueryMend

A small SQLite repair agent that checks its work with database feedback.

当前最佳版本（`configs/v3.json`）是纯 CPU、离线、确定性的工具反馈控制器，无需 API key、PyTorch 或 GPU，运行时仅依赖 Python 标准库与 `sqlglot`。Agent 会先检查原始 SQL，获取共享修复提示，通过规范化 AST 去重与投票合并候选，结合反馈差异调度有针对性的修复算子（列重排/裁剪、Schema 与外键多跳连接修复、实库值探测 `execute`、大小写/边界/聚合/集合差与两跳组合修复），再用仅在 `train` 上拟合的 Bradley-Terry 线性重排器（`submission/reranker_model.json`）与空结果假阳性防护完成最终选择。仓库同时提供面向 8GB 显卡（RTX 5060 Ti）的 `Qwen/Qwen3-0.6B` LoRA 离线混合推理脚手架与合规打包脚本。

当前已验证成绩（`configs/v3.json`）：
- **Train（480 题，`scripts/fast_eval.py`）**：**409/480（85.21%）**，平均调用 **3.656** 次。
- **Validation（120 题，官方 `--workers 1`）**：**108/120（90.00%）**，平均调用 **3.5583** 次，预测 + 评分 **80.15 秒**。
- **Official Test（240 题，官方 `--workers 1`）**：**186/240（77.50%）**，平均调用 **3.7292** 次，Windows 单 worker 预测 + 评分 **169.06 秒**（低于 180 秒上限；较此前 `freqdiff` 的 176/240 净增 **+10 题 / +4.17pp**）。
- **单元测试与协议测试**：**71/71 通过**。

> 公开示例通过不代表三个评分实例全部正确；`submission/config.json`（v1 `full`）与 `configs/freqdiff.json`、`configs/v2.json` 均原样保留用于受控消融对照。

## Windows 快速开始

需要 Python 3.11/3.12、Git 和 curl。在项目根目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe scripts/bootstrap.py
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path vendor/MP3_SQL_student_package).Path
.\.venv\Scripts\python.exe -m mp3_sql.check_data
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v3 --split validation --workers 1
```

若本机已解压官方包，可跳过 `bootstrap.py`（它会拒绝覆盖现有官方目录）。

## Linux / 另一台电脑

```bash
python3 -m venv .venv
.venv/bin/python scripts/bootstrap.py
.venv/bin/python -m pip install -r requirements.txt
PYTHONUTF8=1 PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" .venv/bin/python -m mp3_sql.check_data
PYTHONUTF8=1 PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" .venv/bin/python -m unittest discover -s tests -v
PYTHONUTF8=1 PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" .venv/bin/python scripts/evaluate.py --variant v3 --split validation --workers 4
```

官方包只在准备阶段下载；Agent 和评估运行全程不联网。`.github/workflows/linux.yml` 也提供了 Ubuntu 24.04 + `ulimit -v 2097152` + 4 CPU + 180 秒超时的自动化复现入口（默认 `variant=v3`）。

## 常用评测、消融、训练与打包命令

### 1. 官方评测与受控消融（`scripts/evaluate.py`）

`evaluate.py` 支持 `baseline`、`full` 以及任意 `configs/<variant>.json`，只调用未修改的官方 predictor 与 scorer，结果保存到被 Git 忽略的 `outputs/<variant>/`：

```powershell
# 核心演进链消融（validation）
.\.venv\Scripts\python.exe scripts/evaluate.py --variant baseline --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant full --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant freqdiff --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v2 --split validation --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v3 --split validation --workers 1

# 锁定配置后的官方测试集评测
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v3 --split test --workers 1
```

### 2. 快速开发评测与官方式一致校验（`scripts/fast_eval.py`，仅 `train`/`validation`）

```powershell
# 同时跑 train (480) 与 validation (120)，并与 freqdiff 对比（严格拒绝 test）
.\.venv\Scripts\python.exe scripts/fast_eval.py --variant v3 --split both --compare freqdiff

# 校验与官方 validation-score.json 逐题 0 差异
.\.venv\Scripts\python.exe scripts/fast_eval.py --variant v3 --split validation --verify-official outputs/v3/validation-score.json
```

### 3. 重排器训练（严格 `train`-only，5 折 DB 互斥交叉验证）

```powershell
# 仅跑 5 折交叉验证检查，不覆盖模型文件
.\.venv\Scripts\python.exe scripts/train_reranker.py --from-v2-traces --v2-config configs/v3.json --no-save

# 从 v3 实跑 train 轨迹重拟合 submission/reranker_model.json
.\.venv\Scripts\python.exe scripts/train_reranker.py --from-v2-traces --v2-config configs/v3.json
```

### 4. GPU / LoRA 脚手架（`Qwen/Qwen3-0.6B` 固定 revision，RTX 5060 Ti 8GB）

完整步骤与 PowerShell 复现命令见 [`docs/GPU_HANDOFF.md`](docs/GPU_HANDOFF.md)：

```powershell
# 1) 构造严格 train-only SFT 数据（outputs/lora_data/，954 条样本，DB 互斥 + leave-one-DB-out 检索）
.\.venv\Scripts\python.exe scripts/build_sft_data.py

# 2) CPU 干跑合规与显存预估检查
.\.venv\Scripts\python.exe scripts/train_lora.py --dry-run

# 3) 在 GPU 机器上离线训练 LoRA A/B（需先安装 requirements-model.txt 并下载固定 revision）
.\.venv\Scripts\python.exe scripts/train_lora.py --base-model-path models/Qwen3-0.6B --local-files-only

# 4) 离线混合验证（需先设置 MP3_BASE_MODEL、MP3_ADAPTER_DIR、HF_HUB_OFFLINE=1，强制 --workers 1）
.\.venv\Scripts\python.exe scripts/evaluate.py --variant hybrid_lora --split validation --workers 1
```

### 5. 合规预检与提交打包（`scripts/package_submission.py`）

```powershell
# 预检源码树、预测文件与评分 JSON 的 SHA-256 及体积上限（<=16 MiB）
.\.venv\Scripts\python.exe scripts/package_submission.py `
  --check-only `
  --predictions outputs/v3/test.json `
  --score outputs/v3/test-score.json

# 补齐 report.pdf 后正式生成提交 ZIP（若用 LoRA，另加 --adapter-dir 与 --adapter-out）
.\.venv\Scripts\python.exe scripts/package_submission.py `
  --strict-final `
  --report report.pdf `
  --predictions outputs/v3/test.json `
  --score outputs/v3/test-score.json `
  --source-out outputs/QueryMend-source.zip
```

## 文件组织

- `submission/`：Agent 核心代码与轻量权重（正式提交核心源码）
  - `submission.py`：主控制器入口（`create_agent` / `QueryMendAgent`，兼容 v1、v2/v3 CPU 及可选离线 `hybrid_lora`）
  - `sql_canon.py`：SQL AST 规范化指纹、别名无关去重与结构辅助函数
  - `schema_validator.py`：Schema/外键目录解析、可疑 JOIN 诊断及 1-hop / 2-hop 外键连接修复
  - `repairs_v2.py`：v2/v3 修复算子集合（列顺序/裁剪、大小写折叠、LEFT→INNER、数值边界、实库探测 `execute`、两跳组合等）
  - `reranker.py` 与 `reranker_model.json`：仅在 `train` 上拟合的 Bradley-Terry 线性重排器（纯 Python JSON，无 `pickle`）
  - `llm_backend.py`：惰性加载的离线 HuggingFace/PEFT 推理后端（严格提示词隔离、只读 SQL AST 校验、调用与 token 配额/日志控制）
  - `config.json`：保留的 v1 `full` 基线配置
- `configs/`：受控消融配置，含 `v3.json`（当前最佳 CPU）、`v3_p0.json` / `v3_p01.json` / `v3_p012.json`、`v2.json` / `v2_core.json` / `v2_probes.json` / `v2_lean.json`、`freqdiff.json`、`hybrid_lora.json` 及早期 v1 消融开关
- `scripts/`：官方包恢复（`bootstrap.py`）、官方评测（`evaluate.py`）、快速 train/val 评测（`fast_eval.py`）、验证集诊断（`diagnose.py`）、重排器训练（`train_reranker.py`）、SFT 数据构造（`build_sft_data.py`）、LoRA 训练（`train_lora.py`）与合规打包（`package_submission.py`）
- `tests/`：71 项单元与官方协议重放测试（`test_agent.py`、`test_v2_modules.py`、`test_reranker.py`、`test_lora_scaffolding.py`）
- `docs/`：实验记录（`experiments.md`）、GPU 交接指南（`GPU_HANDOFF.md`）、官方规格副本（`official-project.md`）与早期诊断/设计文档
- `.github/workflows/linux.yml`：Ubuntu 24.04 Linux 复现工作流（含单测与资源/超时限制）
- `vendor/`、`outputs/`、`models/`、`adapters/`、`.venv/`：本地生成或外部依赖，全部 Git 忽略，不提交仓库，也不打进提交 ZIP

## 来源与外部辅助

- 基于 [DASE7506 SQL Repair Agent 官方项目](https://xudongwu-0.github.io/courses/dase7506/mp3/)。
- 官方包 SHA-256：`406d69507ccf955a53b35db1c1368bd7452565ebd928b47d0f6161fe35b99a61`。下载恢复后保留原包中的 NOTICE、数据来源和授权文件；官方数据不随本仓库分发。
- 外部 AI 开发辅助披露：本项目代码、测试、实验分析与文档由用户在 **OpenAI Codex** 与 **Google Antigravity** 辅助下完成，未使用外部模型针对题目生成训练答案。CPU 评分运行时仅使用官方共享提示缓存，不调用任何外部模型或网络服务；可选 LoRA 路线仅在 `train` 集训练指定固定版本的 `Qwen/Qwen3-0.6B` LoRA A/B 权重并离线推理。
