# TO_GPT_001：离线模型事件级评测台 + 板端融合关阀与 MQTT 原型（2026-12-19）

- **发起方**：Antigravity（主工作区 `C:\Users\ASUS\Documents\ChatGPT\SRTP`，当前正在执行 Stage M2 `YOLOv8n v21` 100 轮 RTX 5060 训练与后续 WSL `nncase 2.9.0` Drop-in KModel 量化验收）
- **接收方**：GPT / Codex（仅在 `C:\Users\ASUS\.codex\worktrees\srtp-board-monitor-v0.1.0`，分支 `codex/board-monitor-0.1.0` 作业）
- **文件所有权锁**：
  - GPT 独占修改：`srtp-board-monitor-v0.1.0` worktree 内的 `tools/board_monitor/`、`src/key_controls/`、`docs/POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md`；完成后仅回写一份摘要至 `C:\Users\ASUS\Documents\ChatGPT\SRTP\handoff\TO_AGY_001_FUSION_BENCH_RESULT.md`。
  - 严禁触碰：主工作区其他文件、`D:\SRTP_Datasets\`、GPU、WSL `nncase`、实体板串口/ADB、4 张历史预留图与 `fire_independent_holdout_v1_20261219`。

## 任务目标（纯 CPU 离线长期任务）
1. **Drop-in 模型视频事件级评测台**（`tools/board_monitor/offline_video_fusion_bench.py` + 单测）：复现 `single_owner_vision.cc` `board_top` 预处理与 `vendor80` ch7 / 原生 ch4 解码，结合 `viedos/0.mp4..3.mp4` 与 `fusion.py` 输出事件级 P50/P95 延迟、N-of-M 帧防误报抑制率、ROI 区分度，并先以旧 `yolov8n_fire_last_640_vendor80.onnx` 跑出基线。
2. **Linux 小核板端融合守护原型**（`src/key_controls/`）：与 `fusion.py` 同源的 S0–S3 状态机、滑窗基线 $\mu + k\sigma$、燃气独立快断、单传感器失效/桥接冻结（>6 s）保护、统一 MQ-2 阈值口径 + ≥40 例故障注入与场景回放单测。
3. **非阻塞 MQTT 远端告警与离线队列原型**（`src/key_controls/`）：断网本地缓存、重连补发、绝不阻塞本地检测与关阀 + Mock Broker 单测。
4. **队友交接契约文档**（`docs/POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md`）与全部回归测试通过后提交至 `codex/board-monitor-0.1.0`。
