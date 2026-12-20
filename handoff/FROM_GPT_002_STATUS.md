# FROM_GPT_002 状态回执

## 本轮改动

- `tools/board_monitor/fusion.py` 增加显式滑动窗策略。默认关闭，启用后按 2 秒窗口、阳性占比和 500 ms 最大短断判定 WARNING。
- `tools/board_monitor/offline_video_fusion_bench.py` 支持 `--sample-fps`、滑动窗参数和 `native1_640x384` ABI。缓存回放会沿用源报告中的每段 ROI。
- `tools/board_monitor/offline_roi_player.py` 增加 ABI 选择。
- `tools/board_monitor/verify_dropin_bundle.py` 支持 vendor80 与 native1 双 ABI 只读校验。
- `docs/V22_6FPS_GUARD_AND_640X384_ABI_20261220.md` 给出 ABI 和 `single_owner_vision.cc` 迁移清单。

## 回放

|视频|30 FPS 基线|6 FPS 滑动窗|
|---|---|---|
|0..3.mp4|0 WARNING / 0 HIGH|0 WARNING / 0 HIGH|
|gimbaled.webm|0 / 0|0 / 0|
|rice.webm|0 / 0|0 / 0|
|teppanyaki_1080p.webm|81 WATCH，0 WARNING|8 WATCH，5 WARNING，首个 WATCH 3.50 s，首个 WARNING 4.50 s|

6 FPS 数据来自 worktree 内 `artifacts/fusion_validation/v22_6fps/summary.json`，30 FPS 来自既有 v22 离线轨迹。两者都是开发诊断，不是实体板验收。

## 命令

```powershell
python tools/board_monitor/offline_video_fusion_bench.py --from-report artifacts/agy002/validated/v22/summary.json --sample-fps 6 --warning-window-ms 2000 --warning-ratio .75 --warning-max-gap-ms 500 --warning-min-samples 8 --synthetic normal --out artifacts/fusion_validation/v22_6fps
python tools/board_monitor/verify_dropin_bundle.py <release> --abi native1_640x384
```

## 测试

上位机 131 项、key_controls 150 项、model_work 主机 242 项单测均通过，另有 KEY1 自检和公开仓检查通过。提交 SHA 在提交后补记。
