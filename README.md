# QueryMend

A small SQLite repair agent that checks its work with database feedback.

当前版本是纯 CPU、离线、确定性的工具控制器，无需 API key、PyTorch 或 GPU。
Agent 会检查原 SQL，读取固定提示，对候选去重并验证；若没有通过公开示例的候选，
尝试 DISTINCT 或排序方向的有限 AST 修改。最终依据检查结果和提示共识选择 SQL。
公开示例通过不代表三个评分实例全部正确；当前版本不承诺最优性能。

## Windows 开始使用

需要 Python 3.11/3.12、Git 和 curl。在项目根目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe scripts/bootstrap.py
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONUTF8='1'
$env:PYTHONPATH=(Resolve-Path vendor/MP3_SQL_student_package).Path
.\.venv\Scripts\python.exe -m mp3_sql.check_data
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/evaluate.py --variant full
```

本机已解压官方包，跳过 `bootstrap.py`；它会拒绝覆盖现有官方目录。

## Linux / 另一台电脑

```bash
python3 -m venv .venv
.venv/bin/python scripts/bootstrap.py
.venv/bin/python -m pip install -r requirements.txt
PYTHONUTF8=1 PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" .venv/bin/python -m mp3_sql.check_data
PYTHONUTF8=1 PYTHONPATH="$PWD/vendor/MP3_SQL_student_package" .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/evaluate.py --variant full
```

官方包只在准备阶段下载；Agent 和评估运行不联网。

## 对照实验

```bash
python scripts/evaluate.py --variant baseline
python scripts/evaluate.py --variant full
python scripts/evaluate.py --variant no-hints
python scripts/evaluate.py --variant no-local-repairs
```

默认评估 validation。固定方案后用 `--split test` 运行完整测试集。
结果保存到 `outputs/<variant>/`：预测、官方完整 score JSON、平台和耗时记录。
运行脚本只调用官方预测器和评分器，不修改其实现或评分逻辑。

验证集失败诊断：`python scripts/diagnose.py`，复用四组已有的官方结果并核对哈希。
详见 `docs/validation-diagnosis.md` 和 `docs/optimization-plan.md`。
`--replay-candidates` 可选地用官方 scorer 重放全部已检查候选；需要稳定的运行环境。

输出列重排/裁剪版本：`python scripts/evaluate.py --variant projection --workers 1`。
验证集达到 90/120（75%），比 v1 多对 7 题、无回退。但本机耗时超过官方限制，尚不可作为
通过复现要求的最终版本；`full` 保留 v1 基线。详情见 `docs/projection-experiment.md`。

## 文件组织

- `submission/`：自己的 Agent 入口和配置，后续正式提交的核心源码。
- `configs/`：两组受控消融的开关。
- `scripts/`：官方包恢复与实验运行脚本。
- `tests/`：用官方 Episode/replay 检查工具预算、反馈闭环、重复动作和不可信提示。
- `docs/`：实验记录、约束与后续计划。
- `vendor/`：原样解压的官方框架和数据，Git 忽略；跨电脑通过固定哈希恢复。
- `outputs/`、`.venv/`：本地生成，不提交 Git。

## 当前范围和后续工作

本轮只实现 CPU 版本。不训练模型、不连接另一台电脑、不自动提交课程成绩。
后续可在 8GB RTX 5060 Ti 上实验指定 Qwen3-0.6B LoRA；训练数据只能来自 train，
最终仍需完成离线 Linux CPU 复现。现阶段未实现 GPU 训练入口。

开发仓库不是最终课程提交包：提交前仍需报告、资源测量、正式测试结果和不可变下载包。
不得将完整 vendor、环境或模型基础权重打进提交包。

## 来源与外部辅助

基于 [DASE7506 SQL Repair Agent 官方项目](https://xudongwu-0.github.io/courses/dase7506/mp3/)。
官方包 SHA-256：`406d69507ccf955a53b35db1c1368bd7452565ebd928b47d0f6161fe35b99a61`。
下载恢复后保留原包中的 NOTICE、数据来源和授权文件；官方数据不随本仓库分发。
当前代码和文档由用户在 OpenAI Codex 辅助下开发，未使用外部模型生成题目专用训练材料。
运行时只使用官方共享提示缓存，不调用外部模型。
