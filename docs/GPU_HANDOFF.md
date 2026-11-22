# QueryMend GPU 电脑交接

## 当前状态

- GitHub 私有仓库：<https://github.com/CaspianW/QueryMend>，分支 `main`。交接文档随提交 `e34fcdc` 推送。
- CPU Agent 在 `submission/submission.py`，当前最佳配置为 `configs/freqdiff.json`。
- 官方 Linux 测试结果：176/240（73.33%），预测和评分 43.90 秒。该配置在验证集为 99/120。
- `freqdiff` 在测试集上与前一配置 `jointext` 同为 176/240。GPU 电脑上的 LoRA 是待评估的新实验，并非已验证的提升。
- `vendor/` 和 `outputs/` 被 Git 忽略。换电脑后需要恢复官方包，预测及评分文件也需要在目标机重新生成。

## 在另一台电脑开始

先克隆私有仓库并恢复官方包。Windows PowerShell 示例：

```powershell
git clone https://github.com/CaspianW/QueryMend.git
cd QueryMend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe scripts/bootstrap.py
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8='1'
$env:PYTHONPATH=(Resolve-Path vendor/MP3_SQL_student_package).Path
.\.venv\Scripts\python.exe -m mp3_sql.check_data
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`bootstrap.py` 会核验官方包 SHA-256，然后解压到被 Git 忽略的 `vendor/`。先用当前 CPU 版本跑验证集作为目标机基线：

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --variant freqdiff --split validation
```

另一台机器如已有仓库，先执行 `git pull origin main`。实验代码提交后推送到该分支，即可在本机继续同步。

## GPU / LoRA 规则

显卡为 RTX 5060 Ti 8GB。官方允许在开发和训练时使用自己的 GPU。若训练语言模型，只能对 `Qwen/Qwen3-0.6B` 使用 LoRA，基础模型固定 revision 为 `c1899de289a04d12100db370d81485cdf75e47ca`。只能训练 LoRA A/B 矩阵，不能训练 embedding、`lm_head`、bias 或使用全量/合并权重。交作业时 adapter 单独打包，只含 `adapter_model.safetensors` 与 `adapter_config.json`。不要把基础模型权重放进仓库或提交包。

可选模型依赖列在官方包的 `requirements-model.txt`。训练数据仅用 `train`。用 `validation` 做模型与参数选择。不要让训练材料、Agent 或选择逻辑读取 test 参考答案、指纹或评分数据库。当前 Agent 不含 LoRA 训练脚本，也未确认 8GB 上的实际 batch size；在显卡机器上再安装模型依赖、下载固定版本模型并测显存。

若把模型接入 Agent，评分环境不能联网调用外部模型。需离线加载，声明模型及固定 revision，并限制每题最多 6 次生成、每次最多 2,048 个新 token。记录提示、生成内容、token 数和模型/adapter 身份。官方 Linux 复现对实时 LLM 方案给出最多 2 小时预测、另加 180 秒评分，CPU 线程和内存限制见 `docs/official-project.md`。GPU 训练结果仍需能在无 GPU 的离线 Linux 环境复现。

## 关键文件

- `submission/submission.py`：Agent 控制逻辑和可选修复策略。
- `configs/freqdiff.json`：当前最佳 CPU 配置。该基线已有 176/240 测试结果。
- `scripts/evaluate.py`：调用官方 predictor/scorer。输出保存在被忽略的 `outputs/`。
- `docs/experiments.md`：验证/测试实验与消融记录。
- `docs/official-project.md`：完整作业规格副本。涉及提交时限、限制或打包要求请以官方项目页为准。

交作业截止时间为北京时间 2026 年 11 月 30 日 23:59。最终提交还需要报告、复现命令、测试预测与完整 score JSON。仓库推送不等于已向课程排行榜提交。
