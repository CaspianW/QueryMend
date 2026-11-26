# QueryMend GPU 训练与离线 CPU 复现交接指南

## 当前最终状态（`v7` + `hybrid_lora` 已锁定并完成代码精简）

- GitHub 私有仓库：<https://github.com/CaspianW/QueryMend>，分支 `main`。
- Agent 主入口为 `submission/submission.py`（配合 `sql_canon.py`、`schema_validator.py`、`repairs_v2.py`、`reranker.py`、`reranker_model.json`、`reranker_v6.json`、`llm_backend.py`）。`submission/config.json` 仍保留为 v1 `full` 基线；**最终提交与复现配置请显式使用 `--checkpoint configs/hybrid_lora.json`**。
- **最终获胜配置：`hybrid_lora`（`configs/hybrid_lora.json` = `v7_HEAD` 控制器 + `outputs/lora_runs/qwen3_06b_r16_v1/adapter` + `submission/reranker_model.json` + `llm_schema_autofix=true` + `fail_uninformative` + `llm_nonempty_risky_v6` + `llm_max_generations=5` + `llm_uninf_max_generations=2`）**：
  - **Validation（120 题，离线 4 线程 CPU `float32`，`--workers 1`）**：**116/120（96.6667%）**（与 RTX 5060 Ti GPU `float32` 完全对齐），`mean_tool_calls = 4.1083`，预测 `365.49s`（`6.09 min`）+ 评分 `8.64s`，**`peak_rss = 4,599.91 MB`**，`peak_vms = 6,682.80 MB`；`55` 次 LLM 调用覆盖 `45` 题（`max_gen=2`，`0` 空值）；`predictions_sha256`：`0d7ebf9fd4f8696c7284738c3afad8acc6e998e22194edd2fc189dcfd7dda9eb`。
  - **Official Locked Test（240 题，真离线 4 线程 CPU `float32`，`CUDA_VISIBLE_DEVICES=""`，`--workers 1`）**：**196/240（81.6667%）**（与 GPU `float32` `196/240` 完全一致；较 Stage D2 `191/240` **+5 题**，较纯 CPU `v7` `189/240` **+7 题**，较 `v5` `185/240` **+11 题**，较 `v3` `186/240` **+10 题**，较 `freqdiff` `176/240` **+20 题**，较 `full` `162/240` **+34 题**，较 `baseline` `88/240` **+108 题**），`mean_tool_calls = 4.1292`。
    - **实测 CPU 资源与耗时（`outputs/diagnostics/final_cpu_report.json`）**：预测 **`844.71s`（`14.08 min` ≪ `7,200s`）** + 评分 **`17.29s`（≪ `180s`）** = **`862.00s`（`14.37 min`）**；**`peak_rss = 4,685.66 MB`（`4.58 GiB` ≪ `16 GiB` 上限）**，`peak_vms = 6,684.76 MB`。
    - **LLM Trace（`outputs/hybrid_lora/llm-trace.jsonl`）**：`122` 次调用覆盖 `83` 题，轮次分布 `{1: 83, 2: 15, 3: 8, 4: 8, 5: 8}`（`max_gen=5 ≤ 6`），`28` 次采样重试，`2` 次提取空值，`prompt_tokens` `358–1699`（p50 `632`），`completion_tokens` `11–110`（p50 `39`，`total=5,073 ≤ 2,048/call`），`sum_generation_seconds = 804.65s`，`backend_modes=["live_hf"]`。
    - **`predictions_sha256`**：`d169bbbdf5e3624c908b926d1d6cc1d0d85c1200802ca923ad7bb9ffb74ec620`。
    - **Adapter（`outputs/lora_runs/qwen3_06b_r16_v1/adapter/`）**：严格仅含 `adapter_model.safetensors`（`40,422,168` B）与 `adapter_config.json`（`970` B），总计 `40,423,138` B（`38.55 MiB` ≤ `512 MiB`），**`adapter_sha256`**：`15241f68e8a0099f5a1401faacc68d6fed81db65ef24189604fa2346d2c2aea0`。
- **纯 CPU 确定性基线保留与对比**：
  - **`configs/v7.json`**（纯 CPU 最优，52 特征 `submission/reranker_v6.json`）：Train **438/480 (91.25%)**，Val **113/120 (94.1667%)**（`mean_calls=3.725`，`6.95s + 8.36s`，`110.02 MB RSS`），Test **189/240 (78.75%)**（`mean_calls=3.85`，`15.88s` pred + `17.14s` score = **`33.02s`**，`112.26 MB RSS`，`65.46 MB VMS`，`predictions_sha256 = f52c8cbc8362c5e90910806b7f606ae1decd4a4c08de12b0742589b9024c8d89`）。
  - `configs/v5.json`：Train **421/480 (87.71%)**，Val **111/120 (92.50%)**，Test **185/240 (77.0833%)**（`--workers 4` `33.25s`，`114.68 MB RSS`）。
  - `configs/v3.json`：Train **409/480 (85.21%)**，Val **108/120 (90.00%)**，Test **186/240 (77.50%)**。
  - 单元测试与合规预检：**112/112 全部通过**（`unittest discover -s tests -q`）。
- **版本与环境边界说明**：
  - 本地 RTX 5060 Ti 8GB（Blackwell `sm_120`）Windows 训练环境使用了 `torch==2.7.1+cu128` CUDA 12.8 wheel（搭配 `transformers==4.53.2`、`peft==0.17.1`、`accelerate==1.10.1`、`safetensors==0.8.0`、`huggingface-hub==0.36.2`）。
  - 仓库根目录 `requirements-model.txt`（已同步官方 `requirements-model.txt`）锁定 `torch==2.7.1` 等精确版本，用于**无 GPU 离线 Linux CPU 复现**（`CUDA_VISIBLE_DEVICES=""`、CPU `float32`、`cpu_threads=4`）。`submission/llm_backend.py` 已内建 `_cuda_has_devices` 检查，确保即使在装有 `+cu128` wheel 的机器上设置 `CUDA_VISIBLE_DEVICES=""`，也能安全回退到 CPU `float32` 而不会触发 PyTorch 2.7 `is_bf16_supported()` 设备号异常。

---

## 一、RTX 5060 Ti 8GB 训练与消融完整流程（Windows PowerShell）

### (a) 初始化与验证官方包 / CPU 基线

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe scripts/bootstrap.py
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path vendor/MP3_SQL_student_package).Path

.\.venv\Scripts\python.exe -m mp3_sql.check_data
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v7 --split validation --workers 4
```

### (b) 安装模型依赖并下载固定 revision 的 `Qwen/Qwen3-0.6B`

```powershell
# CPU 复现直接装根目录 requirements-model.txt；RTX 5060 Ti (sm_120) 训练需 CUDA 12.8 版 torch==2.7.1+cu128
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt

# 核对 GPU / CUDA 可用性
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 离线锁定下载官方唯一允许的 base revision
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='models/Qwen3-0.6B')"
```

- 参数量精确核算（必须同时写明 tied 与 untied）：
  - `config.json` 声明 `tie_word_embeddings: true` 时逻辑参数量为 **`596,049,920`**；`models/Qwen3-0.6B/model.safetensors` 文件实际分别存储 `model.embed_tokens.weight` 与 `lm_head.weight`（各 `155,582,464`），因此未共享权重总量为 **`751,632,384`**。
  - 叠加 `r=16` LoRA A/B（`10,092,544` 参数，392 张量，`1.665%`）后总参数量为 **`606,142,464`（tied）** / **`761,724,928`（untied）**，均远低于 `1,000,000,000` 上限。

### (c) 构建严格 `train`-only SFT 数据集

```powershell
# SFT v1（最终获胜 adapter 所用数据集：2,423 样本 = 2,167 sft_train [106 DB] + 256 sft_val [12 DB]）
.\.venv\Scripts\python.exe scripts/build_sft_data.py

# 可选 SFT v2（轨迹对齐消融对比：1,789 样本）
.\.venv\Scripts\python.exe scripts/build_sft_data.py --mode v2_matched --output-dir outputs/lora_data_v2
```

- 严格只读 `train`（480 题，118 DB），全部 480/480 gold SQL 均通过 3 实例校验；`train`/`validation`/`test` 零 ID 与零 DB 重叠；`max_retrieved=0`（leave-one-DB-out 检索防泄漏）。

### (d) 离线训练 LoRA A/B Adapter

```powershell
.\.venv\Scripts\python.exe scripts/train_lora.py --dry-run

$env:MP3_BASE_MODEL = (Resolve-Path models/Qwen3-0.6B).Path
.\.venv\Scripts\python.exe scripts/train_lora.py `
  --base-model-path $env:MP3_BASE_MODEL `
  --local-files-only `
  --output-dir outputs/lora_runs/qwen3_06b_r16_v1
```

已验证 LoRA 训练对比（RTX 5060 Ti，`bf16`，只对 `q/k/v/o/gate/up/down_proj` 训练 LoRA A/B，`bias="none"`，`modules_to_save=None`，`use_dora=False`）：
- **`qwen3_06b_r16_v1`**（`r=16, alpha=32, lr=2e-4, 3 ep`）：`10,092,544` params，**Best Epoch 1 (`val_loss=0.123756, val_ppl=1.1317`)**，`peak_vram=4493.58 MB`，耗时 `1623.08s`，`adapter_sha256=15241f68...` → **`v7_HEAD` Val 116/120, Test 196/240（最终选用）**。
- `qwen3_06b_r8_v1`（`r=8, alpha=16, lr=2e-4, 3 ep`）：`5,046,272` params，Ep1 `val_loss=0.125447` → `v7_HEAD` `158/169` (`44/49 sft_val + 114/120 val`)，淘汰。
- `qwen3_06b_r16_v1_ep1_lr28`（`r=16, 1 ep cosine, lr=2.8e-4`）：Ep1 `val_loss=0.123446` → `v7_HEAD` `160/169` (`45/49 + 115/120`)，淘汰。
- `qwen3_06b_r32_v1`（`r=32, alpha=64, lr=1.5e-4`）：`20,185,088` params，Ep1 `val_loss=0.148078 (ppl=1.1596)` → Stage B2 Val `109/120`，淘汰。
- `qwen3_06b_r16_full`（118 DB 1 epoch）：`train_loss=0.18767` → Stage C1 Val `110/120`，淘汰。
- `qwen3_06b_v2_r16_lr6e5`（SFT v2, 2 ep）：Ep2 `val_loss=0.137567 (ppl=1.1475)` → Stage D2 Val `112/120`、`sft_val` `44/49`，淘汰。

---

## 二、离线 Linux CPU 正式复现命令（评审与最终自检）

```bash
# 0) 准备干净环境并安装锁定的根目录依赖
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-model.txt

# 1) 在线预下载一次声明的官方 base model（不可变 revision，不得打入提交 ZIP）
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='models/Qwen3-0.6B')"

# 2) 设置纯离线 4 线程 CPU 环境（将 MP3_ADAPTER_DIR 指向解压后的 2-file adapter ZIP 目录）
export PYTHONUTF8=1
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MP3_BASE_MODEL="$PWD/models/Qwen3-0.6B"
export MP3_ADAPTER_DIR="$PWD/outputs/lora_runs/qwen3_06b_r16_v1/adapter"
export PYTHONPATH="$PWD/vendor/MP3_SQL_student_package"

# 3) 运行官方预测与评分（显式指定 --method submission/submission.py --checkpoint configs/hybrid_lora.json）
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

*(若仅复现纯 CPU 最优 `v7` 版本，不需要模型依赖与基座下载，运行 `python -m mp3_sql.predict --split test --workers 4 --method submission/submission.py --checkpoint configs/v7.json --output outputs/v7/test.json` 与对应 `mp3_sql.score` 即可。)*

---

## 三、最终提交打包（`scripts/package_submission.py`）

```powershell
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

## 最终提交核对清单

- **截止时间**：北京时间 **2026 年 11 月 30 日 23:59**（同伴评审：**12 月 1–7 日 23:59**）。需在课程项目页上传 `outputs/hybrid_lora/test-score.json`，填写源码 ZIP 与 Adapter ZIP 的不可变 HTTPS 链接，并创建 GitHub Issue。
- **`report.pdf` 全部 11 项资质核验**：由 `outputs/diagnostics/report_build/generate_report.py` 渲染至根目录 `report.pdf`，已覆盖闭环架构、上下文与检索、≥2 项受控消融（含正负对照）、120/240 验证与锁定测试结果、实测 4 线程 CPU 耗时/内存与参数量（tied/untied）、失败案例分析、提示词注入与只读 SQL 门禁、Spider/Qwen 数据溯源与 `NOTICE`、外部 AI 辅助披露（OpenAI Codex + Google Antigravity）、LoRA 训练记录汇总，以及完整离线 Linux CPU 复现命令。
