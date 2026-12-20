# M4 v24 离线验证交接

生成于 2026-12-20。所有结果 development_only，hardware_validated=false。30 FPS 基线取既有 v22 validated 报告，v24 两 ABI 以同一视频清单完成 6 FPS 滑动窗复跑。

## 结论

- 两个 v24 Drop-in 包已通过 `verify_dropin_bundle.py`，SHA、大小和 ABI 均匹配。
- `native1_640x384` 上位机输入维度校验发现并修复了工具 bug，ONNX 合法 shape `[1,3,384,640]` 现在正确接受。
- native1 9 个视频均完成离线推理。离线报告未提供实体 VI1 尺寸/坐标回映射绿灯证据，因此该项保持未验收，不将字段缺失当作失败。
- 建议 `v24_last 640×640` 进入实体板候选验收，暂不直接晋升默认。建议 `v24_last 384×640` 冻结为性能分支基线，前提是主机夹具与 VIS2 回映射实测绿灯。离线结果不能替代实体板验收。

## 运行产物

- `artifacts/m4_v24_comparison.json` 汇总 30 FPS v22 与 6 FPS v22/v24 的每视频状态、首触发延迟和框审计。
- `artifacts/m4_v24_vendor80_6fpsc/summary.json`
- `artifacts/m4_v24_native1_6fps/summary.json`

## 已知问题

- WebM `gimbaled.webm` 的容器名义帧数为 837，实际 OpenCV 解码为 838。使用 `artifacts/v24_cases.json` 固定 SHA 与实际帧数。
- `audit-sheets`/`audit-pixels` 对该额外帧会报 `extra frames during audit`，因此本轮框审计采用 summary 中的 NMS/面积统计，未宣称像素审计通过。
- 本工作树没有实体 K230/VIS2 设备连接证据，主机夹具测试与 VIS2 坐标回映射无法标记为绿灯。`wok_sunsep_1080p.webm` 在 6 FPS、阈值 0.25 下 vendor80/native1 分别有 46/49 个检测帧，未观察到离线 2× 裁剪异常，但这不能替代夹具实测。
