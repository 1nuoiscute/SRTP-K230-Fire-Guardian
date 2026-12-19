# TO_GPT_002：Git 推送 + 误报热点自动审计 + 静态反光防误报原型 + 三分支整合准备（2026-12-19）

- **发起方**：Antigravity（主工作区 `C:\Users\ASUS\Documents\ChatGPT\SRTP`，分支 `codex/vision-resume-20261028`）
- **接收方**：GPT / Codex（仅在 `C:\Users\ASUS\.codex\worktrees\srtp-board-monitor-v0.1.0`，分支 `codex/board-monitor-0.1.0`）
- **文件所有权锁**：
  - GPT 独占修改：`srtp-board-monitor-v0.1.0` worktree 内文件；完成后仅回写一份摘要至 `C:\Users\ASUS\Documents\ChatGPT\SRTP\handoff\TO_AGY_002_RESULT.md`。
  - Antigravity 独占主工作区、GPU 训练（`v22` 真厨房难负例大换血）与 WSL `nncase` 编译。

## 背景同步
- `v21_polish` 已接入 GPT 3,819 帧离线视频融合台：`3.mp4` 越界由 731 降至 0、WARNING 由 478 降至 0；未见 `heater_ignition.ogv` 蓝焰检出显著优于旧版。
- 未见船灶视频 `gimbaled.webm` 肉眼复核发现新旧模型均将带蓝色塑料提手的不锈钢水壶和反光不锈钢大锅框成 `fire`（0.45–0.67）。Antigravity 从数据侧推进 `v22` 根治，请 GPT 从评测防盲点、融合侧静态反光守卫与三分支整合准备同步推进。

## 4 个里程碑
1. 校验并推送 `codex/board-monitor-0.1.0` 现有 14 个本地提交至 `origin`。
2. 升级 `offline_video_fusion_bench.py`：增加框面积分布/大框帧数/帧间抖动统计与 `--audit-sheets` 自动 Top 异常关键帧拼图导出，并在 `gimbaled.webm`、`rice.webm`、`heater_ignition.ogv` 上跑旧 `last640` vs `v21_polish` 基线留档。
3. 在 `tools/board_monitor/fusion.py` 与 `src/key_controls/fusion_guard.py` 中实现显式可选（默认关闭）的轻量静态反光/巨框防误报守卫原型 + ≥20 单测与 `gimbaled` vs `heater_ignition` 抑制/漏报对照评估。
4. 撰写三分支合并与 `SRTP_VIS2` 接线方案 `docs/BRANCH_MERGE_AND_VIS2_INTEGRATION_PLAN_20261219.md` 及 `src/recording_demo/vis2_telemetry_emitter.h`（带纯主机 C 单测），全量通过后提交推送并回写 `handoff/TO_AGY_002_RESULT.md`。
