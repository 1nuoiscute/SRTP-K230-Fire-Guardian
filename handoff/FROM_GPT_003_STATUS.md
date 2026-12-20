# M4 v24 ROI 对齐验证交接

本轮所有 v24 结果均使用 v22_6fps 的逐视频 ROI。结果为 development_only，hardware_validated=false。

## 逐视频 6 FPS 滑动窗对照（阈值 0.25）

|视频|v22 状态/首触发|v24 640 状态/首触发|v24 384 状态/首触发|ROI|
|---|---|---|---|---|
|0.mp4|NORMAL=187 / W/H=None/Nonems|NORMAL=187 / W/H=None/Nonems|NORMAL=187 / W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|1.mp4|NORMAL=188 / W/H=None/Nonems|NORMAL=188 / W/H=None/Nonems|NORMAL=188 / W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|2.mp4|NORMAL=191 / W/H=None/Nonems|NORMAL=191 / W/H=None/Nonems|NORMAL=191 / W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|3.mp4|NORMAL=199 / W/H=None/Nonems|NORMAL=199 / W/H=None/Nonems|NORMAL=199 / W/H=None/Nonems|[0.22, 0.18, 0.8, 0.46]|
|gimbaled.webm|NORMAL=168 / W/H=None/Nonems|NORMAL=168 / W/H=None/Nonems|NORMAL=168 / W/H=None/Nonems|[0.2, 0.3, 0.91, 0.82]|
|heater_ignition.ogv|NORMAL=113 / W/H=None/Nonems|NORMAL=113 / W/H=None/Nonems|NORMAL=113 / W/H=None/Nonems|[0.01, 0.36, 0.91, 0.7]|
|wok_sunsep_1080p.webm|NORMAL=94 / W/H=None/Nonems|NORMAL=94 / W/H=None/Nonems|NORMAL=94 / W/H=None/Nonems|[0.36, 0.36, 0.78, 0.9]|
|teppanyaki_1080p.webm|NORMAL=54/WATCH=8/WARNING=5 / W/H=4838/Nonems|NORMAL=51/WATCH=8/WARNING=8 / W/H=4505/Nonems|NORMAL=51/WATCH=8/WARNING=8 / W/H=4505/Nonems|[0.27, 0.45, 0.8, 0.95]|
|rice.webm|NORMAL=43 / W/H=None/Nonems|NORMAL=43 / W/H=None/Nonems|NORMAL=43 / W/H=None/Nonems|[0.1, 0.15, 0.9, 0.92]|

## 判定

- 两个 v24 包的 SHA/ABI 复验通过。
- 逐视频 ROI 已与 v22 对齐，`1..3.mp4` 与 `heater` 的默认 ROI 误报问题不再作为比较依据。
- `v24_last 640×640` 可进入实体板候选验收，暂不直接晋升默认。
- `v24_last 384×640` 可冻结为性能分支基线，需实体主机夹具与 VIS2 回映射绿灯。
- 已补 native1 输入 shape 回归单测与软件坐标回映射单测，均为主机软件测试，不代表实体板验收。

## 备注

- 30 FPS 的 v22 基线已保留在 `artifacts/agy002/validated/v22/summary.json`。本轮 ROI 对齐后的 v24 30 FPS 全量重放尚未完成，不能把 v22 30 FPS 表述成 v24 30 FPS 结果。
- WebM `gimbaled.webm` 实际解码 838 帧，cases 已固定该实际帧数。
