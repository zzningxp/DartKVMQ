# 项目约定（每个会话自动加载；改约定请改这里）

## 文档与日志
- **实验日志**：`docs/internal/idea-read-pattern.md`（2026-12-07 从 `docs/idea-read-pattern.md` 移入）。巡检、实验归纳、内部讨论一律写到这里。
- **`docs/internal/`（已 gitignore）**：工作日志、阶段总结、proposal、文献笔记、与论文草稿的内部讨论。不入库。
- **`docs/` 根下是公开文档**（随 git 提交）：benchmark.md、experiments.md、glossary.md、skvq.md；新的公开文档也放这里。
- `papers/`（论文草稿）、`results/`、`logs/`、`configs/` 本地留存，不入库。

## 代码与脚本
- `scripts/` 只放常用工具（run_bench、gpu_watchdog、标定、分析、queue_cot.sh 等）；一次性脚本堆 `scripts/temp/`（已 gitignore），不入库。
- `src/dartkv/bench.py` 的温控代码（DARTKV_TMAX/TINTRA/COOLDOWN/DUTY）只在本地工作区，提交版本不含（91f21fb 起的约定）；提交前注意别把它带进去。

## 数据与模型
- 模型/数据只从 ModelScope 取；离线加载（`HF_HUB_OFFLINE=1`，本地路径，如 /mnt/new1t/models/）。
