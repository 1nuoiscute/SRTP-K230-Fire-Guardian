# K230 视觉融合试跑与验收

## 2026-11-27 验收记录

本轮完成独立的 SHT31、MQ-2 采样身份、软件融合与离线回放。Windows 未枚举 K230 ADB，相关 COM5/COM6 也未出现。60 秒原版基线、60 秒候选和 5 分钟试判均未上板执行。当前机位的原图与同条件正常环境记录缺失，机位配置继续保留未标定。

旧的视觉边界记录所用模型与当前 KModel 不同，可用于检查几何实现，不能提供当前实板的 ROI 或环境基线。[旧版记录](visual_fusion_boundary_results_20260930.json)

| 本地候选 | SHA-256 |
| --- | --- |
| RT-Smart single_owner_vision.elf | 6a8f06df0263eb9de705b5ccadaf64eb2977a11d72fe9cfba07098fcd969eb79 |
| Linux sensor_mvp_fusion_linux_candidate（11-30 重建） | a136eace18d662627f9b4fa7b2cd119ed582c4c067e001ed920fab1f9a749589 |

产物位于原工作目录的 artifacts/recording_demo_fusion_20261127。采样候选沿用现有传感器源码构建，实板替换前须核实在用采样程序的身份和运行参数。原显示、阀门状态文件格式及部署未改动。

本地离线验收的 9 个事件按事件分为开发 4 个、验证 5 个。均达到预期等级，模拟事件范围内误报、漏报各 0 个。单路预警触发延迟 2.0 秒，两个多源高风险事件触发延迟 4.0 秒。后者包含取得新样本并满足时间重叠的等待时间；规则仍为 3 秒重叠。这些数字只描述生成的模拟事件，实板误报率和异常检出率未验证。

## 2026-11-30 初次在线复核

K230 的 ADB、COM5 和 COM6 恢复枚举。先只读确认了现用 NV12 演示标记、模型摘要及联锁的缺数据关阀状态。整轮未上传候选、发送试跑控制命令或改写板端。

- 在一次观察中，开机号 4fa8e418 到达 READY。串口确认 KPU 200 MHz 档位，预览成功提交首帧，并记录了推理 30 帧和预览提交 150 帧。随后 ADB 掉线并出现 OpenSBI，下一次 ADB 读回的开机号为 d9ed61b1，确认发生整板重启。根因待查。
- 初次原版基线预检未完成。一次正逢启动切换，另一次是 Windows ADB 回传 CRCRLF 导致模型记录出现空行。修正解析后读到了 KModel 摘要 e9e529c7cff080eeb11f37983ea4ac5ce49a0a91a7e3f6807ee6321b50e12b96。
- 修正后在 d9ed61b1 采集了 14.728 秒原版会话。故障前推理约 6.16 帧/秒、预览提交约 29.99 帧/秒。两路 VICAP 随后报告取帧失败，返回 -1609203696，预览以 status=1 退出，工具立即中止。后续 ADB 读回的 Linux 开机号未变。未得出 LCD 实屏结论。
- 本次未通过 60 秒原版基线，后续恢复和采样结果见下一节。

以下文件位于原工作目录 artifacts/recording_demo_fusion_20261127。

| 证据 | SHA-256 |
| --- | --- |
| board-observation-20261130/observation.jsonl | 7824dc98dc8f48ce3c8b90e9ca38a4019ed5ae42c79aca9777d0d06de19530d7 |
| board-baseline-20261130-normalized/session.jsonl | 40973d812686d1e43d2dabcc05cbb63a567aacbab4f86fd9ce13cfd2fa6bea23 |
| board-baseline-20261130-normalized/acceptance.json | 2fc96656bd46f218f26eb7c6857281f7be80d78c5c2889c90aebe0784faf201e |

## 2026-11-30 原版恢复与采样对照

- 留存相机断流后状态，经一次正常 ADB 重启恢复原版视觉。开机号为 88f3e094-ab5a-4802-abfe-add8cf5c9313，演示版本为 hardware-preview-last640-200-nv12-20261125。60.01 秒原版对照通过，推理 6.11 帧/秒，预览提交 29.99 帧/秒。送显计数只验证软件链路，LCD 实屏观感未测。
- 经摘要核对后在 Linux RAM 中独立运行采样候选 c8487ff4，未产生融合记录。两次启动均由 Linux 内核记录 SIGSEGV。该 ELF 使用 SDK 的 RT-Smart 大核工具链构建，不能用于小核试跑。小核候选应通过仓库 src/sensor_mvp/build.sh 使用玄铁 Linux glibc 工具链构建。
- 同次开机对照运行原板载采样器，OLED 响应于 0x3C，SHT31 读到 36.15 ℃、29.19 %RH 且 CRC 校验通过，BMP280 读到 33.33 ℃、956.77 hPa。MQ-2 和火焰模拟量均报读取失败。两路模拟量共享 ADS1115，现场故障根因待确认。一次温度读数只能证明该次采样有效。
- 两个采样程序顺序运行，日志留在独立 RAM 目录。对照命令回传超时后，经同一开机号、PID 和可执行文件核对，恢复了暂停的原控制器。复核 PID 915 为睡眠态且没有子进程，联锁报告 closed/no-data。板端原启动文件和联锁链路未修改。
- 用仓库构建脚本和玄铁 Linux glibc V2.6.0 重建了小核候选。ADB 单次大文件传输出现 EOF，随后通过压缩分块传入独立 RAM 并校验解压后的 ELF 摘要。12 秒试跑取得 9 个独立有效温度样本，范围 37.04 至 37.18 ℃。12 次轮询包含 3 次重复样本。实板记录经上位机解析，温度序号为 1 至 9，重复轮询保持原序号，MQ-2 始终无效且序号维持为 1。
- 对同一 GPIO I²C 总线做了三轮地址应答探测，每轮 0x3C、0x44、0x76 均有应答，ADS1115 对应的 0x48 至 0x4B 均未获应答。探测仅发送地址，不写器件寄存器。该证据将检查范围缩小到 ADC 所在支路，供电、连接或器件本身仍待确认。[ADS1115 数据手册](https://www.ti.com/lit/ds/symlink/ads1115.pdf)
- 重建候选正常退出，板端融合临时记录移入独立 RAM 目录，原控制器已恢复，联锁仍报告 closed/no-data。探测后只读串口确认同一开机的原版视觉推理帧从 7640 增至 7680，预览提交从 37200 增至 37350。
- 机位缺少原图和两路有效的正常环境会话，仍未标定。MQ-2 缺数，暂未切换视觉候选。完整三路候选 60 秒遥测、5 分钟试判和实板异常检出率仍待验收。

| 证据（相对本地验收目录） | SHA-256 |
| --- | --- |
| board-baseline-20261130-recovery/session.jsonl | 655794bda559b1a47d58e915619e878c620323d100865157762d2ed3ccf92353 |
| board-baseline-20261130-recovery/acceptance.json | 8613dd0c9f0b6888ebb004bc368855a3e0350054bf3327fe889411998827d7e5 |
| board-sensor-probe-20261130/diagnostics.txt | 72cdac824568357d02631d260964da98d66667beaed2b09772bdef578202e592 |
| board-sensor-probe-20261130/linux-results.txt | e7cd52e477e0c7eab37f64cb95a734ba91e6fc7907a5b6f01cf762968e84841e |
| board-sensor-probe-20261130/address-probe.txt | e9aacf5bf65aa8852e20b912b91f6e9eb2fa66f934eedba6127c74663b022ced |
| board-sensor-probe-20261130/original-vision-after-probe.jsonl | 225ac2f0b8fcc4b73683f04cd6e5fd5526db0835cf9fbebfbd77040512a4a2f5 |

实板温度复测另存为上位机可直接打开的 `board-sensor-probe-20261130/temperature-probe-session.jsonl`，SHA-256 为 4e7094075d548eac5f456fe4dd0e674a27dbc825ed44a1cad16956e56fe04acd。会话保留 12 次轮询和 9 个独立温度样本，相对时间来自板端 uptime，墙钟由原日志保存时刻估算。该会话不含视觉框和有效 MQ-2。已在上位机验证开头显示 37.08 ℃ 和 MQ-2 样本无效，末尾显示 37.12 ℃ 和 MQ-2 采样已过期。综合状态始终为证据不足。

## 2026-11-30 原图导出候选

现用串口截图命令保存的是 OSD 图层。新的视觉候选额外支持在视觉进程直接接收终端输入时按 `r`，导出当前一帧未经旋转的 VI1 输入。程序写出 1280 × 720 的 8 位 RGB 平面数据，R、G、B 各占 921600 字节。文件位于独立 RAM 目录 `/tmp/srtp_demo_last640_20261124/fusion_trial/frame_vi1.rgbp`。先在 Linux 小核创建该目录，再在视觉候选上触发导出。仅将日志 `SINGLE_VI1_SNAPSHOT ... ok=1` 且长度为 2764800 字节的文件用于后续核对。可按 RGB24 分量交错转换为无损 PNG，坐标顺序不变。

- 新版视觉 ELF 已用现有 RT-Smart SDK 构建，SHA-256 为 bb7566ef3716fa9d450c0936a8cccce72235867846594ebd4e01eb79a0044ce5。
- 同一开机号下，已核对原视觉、控制器、KPU 包装器和 KModel 摘要。上传在第 20 个压缩分片超时，前 19 个分片得到上传确认。候选没有完成板端校验或启动。上传记录 `vi1-export-candidate/stage.txt` 的 SHA-256 为 3dcb436067fef750fbff95bb97910b50ec9f51946d9e583d0fe044cde9ab1e42。
- 电脑端 ADB 重连后无设备，Windows 仍枚举出 RTT_K230_ADB USB 设备。COM5 未返回已登录命令提示符，Windows 设备重启命令因权限不足退出。此后只读监听 COM6 仍收到原版推理与预览进度，推理帧从 10600 增至 10630，预览提交从 51600 增至 51750。原版视觉没有切换，ADC 故障与现场标定仍待处理。

## 会话、事件与标定

使用对应工作树的上位机打开离线输出的 session.jsonl，或使用以下命令。输出目录应是新目录。

    python -B tools/board_monitor/fusion_trial.py fixture --out <新目录>
    python -B tools/board_monitor/monitor.py --replay <会话路径>
    python -B tools/board_monitor/fusion_trial.py replay --session <会话路径> --events <事件清单> --out <新目录>

事件清单为 JSON 数组，每项有唯一 id、split（development 或 validation）、start_s、end_s、target（UNKNOWN、NORMAL、WATCH、WARNING 或 HIGH）。使用时间轴秒数标注互不重叠的完整事件区间，延迟从已标注的事件开始算起。保存原始会话与配置，工具重新打开后逐次核对判断转移。固件历史中的框计数只能用来检查运行速率。

实际标定要同时取得同一固定机位的未经旋转原图、当前 KModel 摘要，以及传感器位置与工况一致的正常会话。保存原图和正常会话的摘要及事件范围。依据正常灶火标注确认 ROI，用稳定工况评估温升、绝对温度和 MQ-2 电压分布。先在开发事件上调整，再将候选阈值冻结用于独立完整事件验证。已标定配置须填 revision 和 model_sha256。缺少任一现场证据时继续用未标定示例。

## 恢复在线后的有限试跑

采集工具本身只读。它打开既有串口并读取 ADB，不发送板端控制命令，输出原始会话、速率、样本数、断档与通过条件。以下步骤在设备可以由电脑控制并具备回退路径时执行。

1. 核对 ADB、COM5、COM6、boot_id、READY、现用视觉 / 采样程序及模型摘要。保存原启动和恢复命令，确认原显示和联锁正在工作。通过只读工具留一份同一次开机的 60 秒原版速率基线。
2. 仅把候选以独立名称放到 RAM。核对板上 SHA-256 后再试跑。先定位已知的正常停止与原命令恢复路径，再切换运行实例。传感器采集始终保持单实例，避免同一 I²C 总线出现第二个采样进程。视觉和采样候选分别切换并验证。保留原 ELF、模型、配置和启动文件。
3. 在板端遥测已稳定输出后开始候选采集。采集端在设备身份变化、环境采样进程更换、源时钟或序号倒退、持续断流或速度低于原版 90% 时中止并保存已收集日志。源时间断档同时由原始会话复核，重复帧和重复样本未计作新数据。启动候选的操作者负责同时执行已核对的回退，确认原程序进度日志和采样恢复。短测通过后才进行 5 分钟试判。
4. 采集通过要求有同次开机、同一模型的原版对照，视觉上报间隔不超过 1.6 秒，两路新物理样本间隔不超过 5 秒，两个速率都达到原版 90%。5 分钟试判还需要同设备会话的通过短测和已标定机位配置。短测可先在未标定时验证数据链路。试判使用的配置和模型摘要随输出保存。有已标定机位、原始会话可复算、完整事件结果和原程序恢复证据后再登记实板融合结论。LCD 实屏观感另记。

只读采集的命令顺序：

    python -B tools/board_monitor/fusion_trial.py capture --baseline-only --seconds 60 --out <原版基线目录>
    python -B tools/board_monitor/fusion_trial.py capture --seconds 60 --baseline <原版验收JSON> --out <短测目录>
    python -B tools/board_monitor/fusion_trial.py capture --seconds 300 --baseline <原版验收JSON> --short-acceptance <短测验收JSON> --profile <实际机位配置> --out <试判目录>

没有机位标定时可以采集并做技术短测。采集工具的 telemetry_pass 只表示采集与性能门槛通过。真实机位判断仍需单独验收。
