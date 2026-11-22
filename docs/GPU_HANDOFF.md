# QueryMend GPU 电脑交接

## 当前状态

- GitHub 私有仓库：<https://github.com/CaspianW/QueryMend>，分支 `main`（当前 `v3` CPU 升级与 GPU LoRA 脚手架已随本交接文档同步至 `origin/main`；此前上一版交接提交为 `fb2c124`）。
- CPU Agent 主入口在 `submission/submission.py`（配合同目录模块 `sql_canon.py`、`schema_validator.py`、`repairs_v2.py`、`reranker.py`、`reranker_model.json`、`llm_backend.py`），当前最佳 CPU 配置已升级为 **`configs/v3.json`**。
- **当前最佳 CPU 基线（`configs/v3.json`）已核验结果**：
  - **Train（480 题，`scripts/fast_eval.py`）**：**409/480（85.21%）**，`mean_tool_calls = 3.656`（较 `freqdiff` 376/480 净增 **+33 题 / +6.88pp**）。
  - **Validation（120 题，官方 `--workers 1`）**：**108/120（90.00%）**，`mean_tool_calls = 3.5583`，预测 + 评分耗时 **80.15 秒**（较 `freqdiff` 99/120 净增 **+9 题 / +7.50pp**；经 `fast_eval.py --verify-official` 核对 0/120 差异）。
  - **Official Test（240 题，锁定官方 `--workers 1`，仅聚合分）**：**186/240（77.50%）**，较此前 `freqdiff`（176/240，73.33%）净增 **+10 题 / +4.17pp**；`mean_tool_calls = 3.7292`；Windows 单 worker 预测 57.84 秒 + 评分 110.71 秒 = **169.06 秒**（低于 180 秒上限）；`predictions_sha256`：`6166c9319c6706bb83a080c88424d34073b1bea9eff0fb26b9c3f9201da8b1ac`。
  - **单元测试与合规预检**：`unittest discover -s tests -v` **71/71 通过**（约 1.05 秒）；`scripts/package_submission.py --check-only` 通过（69 文件，1.76 MiB / 16 MiB 上限，0 错误，仅待补 `report.pdf`）。
- 历史基线 `submission/config.json`（v1 `full`，测试 162/240）、`configs/freqdiff.json`（此前最佳，Linux 测试 176/240 / 43.90 秒，验证 99/120）与 `configs/v2.json`（验证 105/120）均原样保留用于消融对照。
- GPU 电脑上的 LoRA 是待评估的新实验，并非已验证的提升；需先在验证集超越 **108/120（90.00%）** 再评估测试集。
- `vendor/`、`outputs/`、`models/`、`adapters/` 被 Git 忽略。换电脑后需要恢复官方包、下载固定版本基础模型，并在目标机重新生成预测及评分文件。

## 在 RTX 5060 Ti 8GB 电脑上的完整操作流程（PowerShell）

### (a) 克隆 / 拉取仓库、恢复官方包并核对 CPU `v3` 基线

```powershell
# 首次克隆（若已有仓库则 cd QueryMend 后执行 git pull origin main）
git clone https://github.com/CaspianW/QueryMend.git
cd QueryMend

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe scripts/bootstrap.py
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path vendor/MP3_SQL_student_package).Path

.\.venv\Scripts\python.exe -m mp3_sql.check_data
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/evaluate.py --variant v3 --split validation --workers 1
```

核对标准：`check_data` 通过、71 项单元测试全部 OK、`v3` 验证集复现 **108/120（90.00%）**。`bootstrap.py` 会核验官方包 SHA-256 并解压到被 Git 忽略的 `vendor/`。

### (b) 安装模型依赖并下载固定 revision 的 `Qwen/Qwen3-0.6B`

```powershell
# 安装官方模型依赖（torch/transformers/peft/accelerate/safetensors/huggingface-hub）
.\.venv\Scripts\python.exe -m pip install -r vendor/MP3_SQL_student_package/requirements-model.txt

# 确认 CUDA 可用（若 RTX 5060 Ti 装到了 CPU 版 torch，请改装对应 CUDA 12.8 的 torch==2.7.1 wheel）
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 将固定 revision 下载到被 Git 忽略的 models/Qwen3-0.6B（离线加载用）
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', revision='c1899de289a04d12100db370d81485cdf75e47ca', local_dir='models/Qwen3-0.6B')"
```

### (c) 构建严格 `train`-only 的 SFT 数据集

```powershell
.\.venv\Scripts\python.exe scripts/build_sft_data.py
```

- 默认输出到被 Git 忽略的 `outputs/lora_data/`（`sft_train.jsonl` + `sft_val.jsonl`）。
- 严格只读 `train`（480 题，118 个 DB），自动校验与 `validation`/`test` 零 ID、零 DB 重叠；按 DB 互斥切分 **853 train（106 DB）/ 101 sft_val（12 DB）**，共 **954** 条样本（`direct_issue_repair` 480 + `no_hint_repair` 332 + `failed_hint_feedback_repair` 142），并采用 **leave-one-DB-out** 检索防泄漏；同时校验 480/480 条 gold SQL 在 3 个 `train` DB 实例上全部通过。

### (d) 在 RTX 5060 Ti 8GB 上训练 LoRA A/B Adapter

```powershell
# 先跑干跑校验（核验规则、数据隔离与显存估算）
.\.venv\Scripts\python.exe scripts/train_lora.py --dry-run

# 离线加载本地固定 revision 基础模型并训练
$env:MP3_BASE_MODEL = (Resolve-Path models/Qwen3-0.6B).Path
.\.venv\Scripts\python.exe scripts/train_lora.py `
  --base-model-path $env:MP3_BASE_MODEL `
  --local-files-only `
  --output-dir outputs/lora_runs/qwen3_06b_lora
```

- 默认配置面向 8GB 显存：`Qwen/Qwen3-0.6B` 固定 revision `c1899de289a04d12100db370d81485cdf75e47ca`；仅对 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 训练 LoRA A/B（`r=16, alpha=32, bias="none", modules_to_save=None, use_dora=False`）；`micro_batch_size=1`、`grad_accum_steps=16`、`max_seq_len=1536`、`epochs=3`、`bf16`/auto `fp16`、梯度检查点、仅对 assistant 回复计算 loss（`-100` 掩码）、在 `sft_val` 上早停。
- 预计可训练参数约 10.09M，峰值显存约 **~2.7 GiB**，产物 adapter 约 **~19.25 MiB**。
- 产物位置：
  - 纯净双文件 adapter：`outputs/lora_runs/qwen3_06b_lora/adapter/`（仅含 `adapter_model.safetensors` 与 `adapter_config.json`）。
  - 训练日志与溯源记录（位于 `adapter/` 之外）：`outputs/lora_runs/qwen3_06b_lora/training_provenance.json`、`training_log.jsonl`。

### (e) 离线混合评估（`configs/hybrid_lora.json`）——先跑验证集

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = (Resolve-Path vendor/MP3_SQL_student_package).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:MP3_BASE_MODEL = (Resolve-Path models/Qwen3-0.6B).Path
$env:MP3_ADAPTER_DIR = (Resolve-Path outputs/lora_runs/qwen3_06b_lora/adapter).Path

# 官方要求实时 LLM 方案使用 --workers 1
.\.venv\Scripts\python.exe scripts/evaluate.py --variant hybrid_lora --split validation --workers 1
```

- 可选零样本对照（不挂 LoRA adapter，测未微调 `Qwen3-0.6B` 的消融收益）：先 `Remove-Item Env:MP3_ADAPTER_DIR` 再执行上条验证命令。
- **决策门槛**：仅当 `hybrid_lora` 在验证集上**明确超过 CPU `v3`（108/120 = 90.00%）**、且能在离线 Linux CPU（4 线程、≤16 GiB RSS、≤2 小时预测 + 180 秒评分）下复现时，再运行 `--split test --workers 1`。`configs/hybrid_lora.json` 已继承全部 `v3` 规则并限定 `llm_max_generations=2`、`llm_max_new_tokens=512`，调用轨迹自动记录到 `outputs/hybrid_lora/llm-trace.jsonl`。

### (f) 合规校验与最终提交打包（`scripts/package_submission.py`）

```powershell
# 1) CPU-only (v3) 预检（不含 report.pdf 时仅提示 warning）
.\.venv\Scripts\python.exe scripts/package_submission.py `
  --check-only `
  --predictions outputs/v3/test.json `
  --score outputs/v3/test-score.json

# 2) CPU-only (v3) 正式打包（补齐 report.pdf 后使用 --strict-final）
.\.venv\Scripts\python.exe scripts/package_submission.py `
  --strict-final `
  --report report.pdf `
  --predictions outputs/v3/test.json `
  --score outputs/v3/test-score.json `
  --source-out outputs/QueryMend-source.zip

# 3) 若采用 Hybrid LoRA 提交，同时打包源码 ZIP（<=16 MiB）和独立 Adapter ZIP（<=512 MiB）
.\.venv\Scripts\python.exe scripts/package_submission.py `
  --strict-final `
  --report report.pdf `
  --predictions outputs/hybrid_lora/test.json `
  --score outputs/hybrid_lora/test-score.json `
  --training-record outputs/lora_runs/qwen3_06b_lora/training_provenance.json `
  --training-record outputs/lora_runs/qwen3_06b_lora/training_log.jsonl `
  --source-out outputs/QueryMend-source.zip `
  --adapter-dir outputs/lora_runs/qwen3_06b_lora/adapter `
  --adapter-out outputs/QueryMend-adapter.zip
```

`package_submission.py` 会用纯 Python 校验源码包上限（≤16 MiB，自动剔除 `vendor/`、`.venv/`、`models/`、`outputs/lora_data/`、`.pkl`、参考答案等），并逐键解析 `adapter_model.safetensors` 文件头，确保 Adapter ZIP 严格只含 `adapter_model.safetensors` 与 `adapter_config.json` 且无任何非 LoRA A/B 权重。

## GPU / LoRA 规则

- 显卡为 RTX 5060 Ti 8GB。官方允许在开发和训练时使用自己的 GPU，但最终方案必须能在**无 GPU 的离线 Linux CPU 环境**复现。
- 若训练语言模型，**只能对 `Qwen/Qwen3-0.6B` 使用 LoRA**，基础模型固定 revision 为 `c1899de289a04d12100db370d81485cdf75e47ca`。只能训练 LoRA A/B 矩阵，不能训练 embedding、`lm_head`、bias、`modules_to_save`、DoRA 或提交全量/合并权重。
- 训练数据**仅用 `train`**；用 `validation` 做模型与参数选择；严禁训练材料、Agent 或选择逻辑读取 `test` 参考答案、指纹或评分数据库。
- 接入实时模型时须遵守：`MP3_BASE_MODEL` / `MP3_ADAPTER_DIR` 离线加载（`local_files_only=True, trust_remote_code=False, use_safetensors=True, PeftModel.from_pretrained(..., is_trainable=False)`）、`--workers 1`、每题最多 6 次生成、每次最多 2,048 个新 token，记录提示词、生成内容、token 数和模型/adapter 身份。实时 LLM 路线的官方 Linux 复现限制为 4 CPU 线程、≤16 GiB 峰值 RSS、最多 2 小时预测 + 180 秒评分（纯 CPU 路线为 4 CPU 线程、2 GiB 虚拟内存、预测+评分共 180 秒，详见 `docs/official-project.md`）。

## 关键文件

- `submission/submission.py`：主 Agent 控制逻辑（支持 v1 兼容、v2/v3 CPU 架构及可选离线 `hybrid_lora` 接入）。
- `submission/{sql_canon,schema_validator,repairs_v2,reranker,llm_backend}.py` + `submission/reranker_model.json`：规范化去重、Schema/FK 校验与修复、v2/v3 修复算子、训练集 Bradley-Terry 重排器权重、离线 LLM 封装。
- `configs/v3.json`：当前最佳 CPU 配置（Train 409/480、Val 108/120、Test 186/240）。
- `configs/hybrid_lora.json`：基于 `v3` 的离线 LoRA 混合推理配置。
- `scripts/{bootstrap,evaluate,fast_eval,train_reranker,build_sft_data,train_lora,package_submission}.py`：官方包恢复、官方评测、train/val 快速评测、重排器训练、SFT 构造、LoRA 训练与提交打包工具。
- `docs/experiments.md`：完整 CPU v1/v2/v3 消融与官方测试记录。
- `docs/official-project.md`：完整作业规格副本。

## 最终提交核对清单

- **截止时间**：北京时间 **2026 年 11 月 30 日 23:59**（同伴评审：**12 月 1–7 日 23:59**）。仓库推送不等于已向课程排行榜提交，需在项目页生成并实际提交 GitHub Issue。
- **Linux 离线复现**：最终选定版本须在 Linux 离线环境复现（纯 CPU 可直接触发 `.github/workflows/linux.yml`，`variant=v3`, `split=test`，并核验多 worker 合计内存与总耗时 ≤180s）。
- **报告（`report.pdf`）必备内容**：Agent 工具反馈闭环、上下文/记忆/检索策略、**至少两组受控消融实验**（可直接使用 `docs/experiments.md` 中的 v1/v2/v3 消融及重排器/LoRA 对照）、验证与测试结果、耗时/工具调用/内存成本、失败案例分析、**提示词注入威胁模型与防护**、准确复现命令、数据来源/NOTICE 说明，以及**外部 AI 辅助开发披露（OpenAI Codex + Google Antigravity）**。
- **提交产物**：不可变 HTTPS 源码 ZIP（≤16 MiB，含 `report.pdf`、`outputs/test.json`、完整 `outputs/test-score.json`，不含 `vendor/`、`.venv/`、基础权重）+ 若使用 LoRA 则附独立 Adapter ZIP（≤512 MiB）。
