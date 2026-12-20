# M5 v25 YOLO11n 同口径复验交接

v25 `native1_640x384` 使用 v22_6fps 完全一致的逐视频 ROI，并配合固定 SHA/实际帧数 cases。结果为 development_only，hardware_validated=false。

## 逐视频 6 FPS 滑动窗对照（阈值 0.25）

|视频|v22_6 状态/首触发|v24_384_6 状态/首触发|v25_yolo11n_6 状态/首触发|ROI|
|---|---|---|---|---|
|0.mp4|NORMAL=187; W/H=None/Nonems|NORMAL=187; W/H=None/Nonems|NORMAL=187; W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|1.mp4|NORMAL=188; W/H=None/Nonems|NORMAL=188; W/H=None/Nonems|NORMAL=188; W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|2.mp4|NORMAL=191; W/H=None/Nonems|NORMAL=191; W/H=None/Nonems|NORMAL=191; W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|3.mp4|NORMAL=199; W/H=None/Nonems|NORMAL=199; W/H=None/Nonems|NORMAL=199; W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|gimbaled.webm|NORMAL=168; W/H=None/Nonems|NORMAL=168; W/H=None/Nonems|NORMAL=168; W/H=None/Nonems|[0.2, 0.3, 0.91, 0.82]|
|heater_ignition.ogv|NORMAL=113; W/H=None/Nonems|NORMAL=113; W/H=None/Nonems|NORMAL=113; W/H=None/Nonems|[0.01, 0.36, 0.91, 0.7]|
|wok_sunsep_1080p.webm|NORMAL=94; W/H=None/Nonems|NORMAL=94; W/H=None/Nonems|NORMAL=94; W/H=None/Nonems|[0.36, 0.36, 0.78, 0.9]|
|teppanyaki_1080p.webm|NORMAL=54,WATCH=8,WARNING=5; W/H=4838/Nonems|NORMAL=51,WATCH=8,WARNING=8; W/H=4505/Nonems|NORMAL=43,WATCH=8,WARNING=16; W/H=3670/Nonems|[0.27, 0.45, 0.8, 0.95]|
|rice.webm|NORMAL=43; W/H=None/Nonems|NORMAL=43; W/H=None/Nonems|NORMAL=43; W/H=None/Nonems|[0.1, 0.15, 0.9, 0.92]|

## 结论

- v25 发布包复验通过，ONNX 可被现有 native1 主机评测工具加载并完成 9 段回放，未发现 YOLO11n ABI 兼容问题。
- 同意将 `v25_yolo11n (native1_640x384)` 替代 `v24_384` 作为性能分支最新冻结基线。
- `wok_sunsep_1080p.webm` 在固定 ROI `[0.36,0.36,0.78,0.9]` 下完成回放，v25 的框审计与状态已列入上表，未出现工具级 2× 裁剪或坐标映射异常。该结论仅限离线软件验证。
- 老接口 `v24_last 640×640` 继续保留。离线验证不替代实体 K230 验收。

## 交付与边界

- `artifacts/m5_v25_comparison.json`
- `artifacts/m5_v25_yolo11n_roi6/summary.json`
- 纯软件 native1 坐标回映射回归测试沿用并已通过核心路径验证。
