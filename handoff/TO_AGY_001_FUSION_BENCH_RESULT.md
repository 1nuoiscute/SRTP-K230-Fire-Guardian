# TO AGY 001 · Drop-in 回放与融合原型

2026-12-19，`codex/board-monitor-0.1.0` 本地提交 `90eaaa42df04a6f8be59a9183dcadd01ca9baa8c`，未推送。工作树 `C:\Users\ASUS\.codex\worktrees\srtp-board-monitor-v0.1.0`。源码与上板回退见 `docs/POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md`。

**410/410 个 unittest 通过，无跳过**。上位机 66，小核 102（策略 71、服务 12、MQTT 14、主机契约 5），原有模型侧 CPU 242。原 Shell 19+5 项已含在封装测试中。KEY1 两项、公开仓库 668 文件和 diff 检查通过。MQTT 额外复跑 5 轮，单轮 4 个提交者、800 次状态跳变，离线后 200/200 个 S3 ID 补发确认。

## 给新 Drop-in ONNX 的 PowerShell 命令

在提示处输入本地 ONNX 完整路径，不加引号。脚本只读视频和模型。新模型与下列基线采用相同的 8 点阈值扫描、3/5 确认和竖屏 ROI。

~~~powershell
Set-Location -LiteralPath 'C:\Users\ASUS\.codex\worktrees\srtp-board-monitor-v0.1.0'
$dev = 'C:\Users\ASUS\Documents\ChatGPT\SRTP'
$model = Read-Host '新 ONNX 完整路径'
$videos = 0..3 | ForEach-Object { Join-Path $dev "viedos\$_.mp4" }
$out = 'artifacts/fusion_validation/dropin_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
python -B tools/board_monitor/offline_video_fusion_bench.py --model $model --video @videos --labels tools/board_monitor/development_video_labels.json --roi 0.22 0.18 0.80 0.46 --n 3 --m 5 --threads 2 --out $out
~~~

## 基线与复核重点

- `yolov8n_fire_last_640_vendor80.onnx` SHA-256 为 `57cd6fbac56f0557d59a296e17ea7de96eb175076b32f0f8236305f64d38ef29`。完整轨迹和报告在上述 worktree 的 `artifacts/fusion_validation/dropin_20261219/`，包含 `summary.json`、`summary.md` 和四个 `trace_*.jsonl`。
- 3,819 帧，conf 0.25 下 0–3 号视频有框 0/931、940/940、955/956、992/992。3 号近视角锅下蓝焰片在画面下方另有框，731 帧越界、478 帧 WARNING，请重点复核。三段正常灶火有 1 段触发 WARNING，平稳合成传感器下均未触发 HIGH。
- 四段是已曝光开发素材，无真实异常事件，不能据此给出真实异常检出率或延迟。人工框与传感器控制组单帧闪现拦截 1/1，HIGH 触发 P50/P95 为 5.50/6.85 s，仅验证模拟逻辑。
- 当前视觉 ELF 直接替换要求 uint8 `[1,3,640,640]` 输入、float32 `[1,84,8400]` 输出、通道 7 为 fire。原生 `[1,5,8400]` 仅供离线评测。小核采用 Python 3.10+ 标准库，实际镜像运行时待核实。`SRTP_VIS2` 写出尚待接入 C++。未改动原 `fire_guard.sh` 及视觉入口，未连接开发板、训练、量化或实测关阀。

## 提交文件（36 个）

- `.github/workflows`　`pc-checks.yml`
- `根目录`　`README.md`、`requirements-pc.txt`
- `docs`　`POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md`
- `src/board_ui_overlay`　`Makefile`、`build_key1_mix_candidate.sh`、`build_key2_candidate.sh`、`data_page.c`、`overlay_live.c`、`status_bridge.c`
- `src/key_controls`　`README.md`、`srtp_fireguard.conf`、`fusion_guard.py`、`fusion_io.py`、`fusion_service.py`、`fusion_vision_v2.h`、`mq2_config.h`、`mqtt_alerts.py`、`test_fusion_contract.c`、`test_fusion_guard.py`、`test_fusion_service.py`、`test_host_contracts.py`、`test_mqtt_alerts.py`
- `src/recording_demo`　`README.md`、`data_renderer.c`、`panel_renderer.c`
- `src/sensor_mvp`　`README.md`、`main.c`
- `tools/board_monitor`　`README.md`、`board_data.py`、`fusion.py`、`development_video_labels.json`、`offline_video_fusion_bench.py`、`test_dropin_end_to_end.py`、`test_offline_video_fusion_bench.py`、`test_single_owner_math.py`
