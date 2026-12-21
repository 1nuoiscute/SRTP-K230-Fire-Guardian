# GPT 005 · 独立烟雾模型交接

**仅供离线联调，厨房误报未通过**。保持 v25 火焰模型独立，烟雾包中的 `last640.kmodel` 仅为校验别名，不可覆盖火焰模型。没有部署到实体板。

- [实验与复现](../model_work/docs/M6_SMOKE_YOLO11N_20261221.md)及[实测数据](../model_work/docs/M6_SMOKE_METRICS_20261221.json)。310 图 AP50 0.5143、F1 0.5390，19/157 无烟图误报。
- 本地发布目录为 `model_work/deploy/release_20261221_yolo11n_smoke_native1_640x384/`。KModel SHA-256 为 `7a27d68fab3f7de79c86c1730a8dd1098c6f87ae7a3911604d3734aa3dc17dcf`。监控分支 `verify_dropin_bundle.py --abi native1_640x384` 通过。
- [双模型入口](../model_work/src/dual_native_smoke.py)按 ONNX 类名分流，分别解码通道 4。开发样本已实测同帧分别出框、反接拒绝。两段 MP4 和逐图仿真记录在发布包中。
- `wok_sunsep` 465/469 帧误报，0、1 两段全部误报。下一轮优先从独立机位补充金属背板、明暗过渡及沸腾锅面负例，保持这七段视频隔离。不要用封存集挑阈值。
