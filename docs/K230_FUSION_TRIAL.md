# K230 视觉融合试跑与验收

## 2026-11-27 验收记录

本轮完成独立的 SHT31、MQ-2 采样身份、软件融合与离线回放。Windows 未枚举 K230 ADB，相关 COM5/COM6 也未出现。60 秒原版基线、60 秒候选和 5 分钟试判均未上板执行。当前机位的原图与同条件正常环境记录缺失，机位配置继续保留未标定。

旧的视觉边界记录所用模型与当前 KModel 不同，可用于检查几何实现，不能提供当前实板的 ROI 或环境基线。[旧版记录](visual_fusion_boundary_results_20260930.json)

| 本地候选 | SHA-256 |
| --- | --- |
| RT-Smart single_owner_vision.elf | 6a8f06df0263eb9de705b5ccadaf64eb2977a11d72fe9cfba07098fcd969eb79 |
| Linux sensor_mvp_fusion_candidate | c8487ff4fa7f862a0402b9d36ad73525aab56d9aaffd495b2ce474bb352a3c7b |

产物位于原工作目录的 artifacts/recording_demo_fusion_20261127。采样候选沿用现有传感器源码构建，实板替换前须核实在用采样程序的身份和运行参数。原显示、阀门状态文件格式及部署未改动。

本地离线验收的 9 个事件按事件分为开发 4 个、验证 5 个。均达到预期等级，模拟事件范围内误报、漏报各 0 个。单路预警触发延迟 2.0 秒，两个多源高风险事件触发延迟 4.0 秒。后者包含取得新样本并满足时间重叠的等待时间；规则仍为 3 秒重叠。这些数字只描述生成的模拟事件，实板误报率和异常检出率未验证。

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
3. 在板端遥测已稳定输出后开始候选采集。采集端在设备身份变化、持续断流或速度低于原版 90% 时中止并保存已收集日志。启动候选的操作者负责同时执行已核对的回退，确认原程序进度日志和采样恢复。短测通过后才进行 5 分钟试判。
4. 采集通过要求有同次开机、同一模型的原版对照，视觉上报间隔不超过 1.6 秒，两路新物理样本间隔不超过 5 秒，两个速率都达到原版 90%。5 分钟试判还需要同设备会话的通过短测。有已标定机位、原始会话可复算、完整事件结果和原程序恢复证据后再登记实板融合结论。LCD 实屏观感另记。

只读采集的命令顺序：

    python -B tools/board_monitor/fusion_trial.py capture --baseline-only --seconds 60 --out <原版基线目录>
    python -B tools/board_monitor/fusion_trial.py capture --seconds 60 --baseline <原版验收JSON> --out <短测目录>
    python -B tools/board_monitor/fusion_trial.py capture --seconds 300 --baseline <原版验收JSON> --short-acceptance <短测验收JSON> --profile <实际机位配置> --out <试判目录>

没有机位标定时可以采集并做技术短测。采集工具的 telemetry_pass 只表示采集与性能门槛通过。真实机位判断仍需单独验收。
