# GPT 006 · M7 烟雾抗误报实验

**技术联调通过，暂不晋升为 v25 的离线双模型候选**。火焰文件未改。烟雾 KModel 只用于开发，包内 `last640.kmodel` 是校验别名，不能覆盖火焰槽位。未上实体板。

- [报告](../model_work/docs/M7_SMOKE_V2_HARDNEG_20261221.md)及[可读指标](../model_work/docs/M7_SMOKE_V2_METRICS_20261221.json)。封存 AP50 0.4907，F1 0.5560，误报 5/157。wok 和 rice 改善，0/1 仍全帧误报，angyalfold 第 72 帧之后完全漏检。门控默认关闭。
- 本地包 `model_work/deploy/release_20261221_yolo11n_smoke_v2_native1_640x384/`。KModel SHA-256 `8173716e6e64f9f80d339cc25e59bcc20b00be682fa4ee3dab7c3458e3f629d8`。原版校验器 `--abi native1_640x384` 通过 13 个文件。340 项 Python 单测、KEY1 检查与 C 测试、阀门 19 例、温升 5 例通过。
- 从根目录运行 `model_work/src/` 下的脚本。依赖 M6 本地产物、两份 COCO 压缩包、原视频和 v23/v25 发布包。在新输出目录依次执行 `smoke_v2_paths.py`、`smoke_v2_commons.py restore`、`smoke_v2_mine.py`、`smoke_v2_build.py`、`smoke_v2_audit.py`、`smoke_v2_train.py`。restore 按固定来源恢复入选图片，不根据动态分类顺序重新编号。
- 冻结后执行 `smoke_v2_eval.py export`、`holdout`、`videos`，WSL 用 `/mnt/d/SRTP_Deploy_20261120/run_env.sh` 运行 `smoke_sim.py --v2` 的绝对路径，再执行 `smoke_v2_eval.py release`。逐帧框在 `model_work/runs/smoke_yolo11n_v2_20261221/*_frames.json`。
- 下一轮需独立采集灶台上方窄条金属墙与低对比度远景烟柱，同步约束两者。继续隔离现有 8 段视频和 310 图，不能用其挑权或调阈值。
