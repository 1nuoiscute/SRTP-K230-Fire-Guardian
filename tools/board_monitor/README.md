# K230 调试台

Windows 桌面上位机，用于记录 K230 的传感器、阀门守护和视觉诊断。使用 Python 3.10+ 自带的 Tkinter，串口监听复用 Windows PowerShell，无需安装 Python 第三方包。USB 联机需要 Windows ADB 平台工具和相应的板卡驱动。

## M9 全链路与 ROI

从本分支源码启动 `python tools/board_monitor/monitor.py`，选择「全链路与 ROI」。截图、视频需要 OpenCV。旧版便携 ZIP 不含本次功能。

- 现场读 ADB 的 VIS2、状态文件和 JSONL 事件。桩检查期间读取独立采集目录。M9 的状态行在原有字段后输出命中数、样本数和温升，空故障用短横线占位。监控页显示板端窗口，USB 快照可能跳帧，不能代替板端采数。离开此页恢复常规轮询。
- 答辩时打开 `artifacts/m9/native1_640x384_7/vision.v2`，点「双 ABI 对比」自动找同编号 vendor80 文件，再选原始铁板烧视频作背景。青色为第一组，橙色为第二组。拖到 4004 ms 看两者关阀差异。两路按相同时间轴比较，手动配对时须确认视频和机位一致。视频按相对时间定位，外录素材需先同步起点。
- 支持同目录 `vision.v2`（逐行）和 `fire_guard.log`，现场采样另有 Linux uptime 文件 `clock`。没有时钟映射时只适用同一时间基准。M8 原始 JSON 由记录重建线格式，离线播放器新生成的 `--timeline` 直接携带 VIS2，旧版仅事件摘要无法恢复逐帧框。没有守护日志时只显示预览。离线预览采用默认阈值，不模拟传感器抢占。
- 左键拖选 ROI，右键可画粉色假设框检查越界比例。截图单独标定时先按「实时 / 监控录像」清空会话。导出的 roi.conf 仅含两行，交给[部署脚本](../board_deploy/GUIDE.md)校验合入，切勿拿它覆盖全套阈值。

## 运行

从 [GitHub Releases](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/releases) 下载 Windows x64 便携 ZIP 后完整解压，再双击其中的 EXE。连接板子需另备 [Android Platform-Tools](https://developer.android.com/tools/releases/platform-tools) 和板卡 USB 驱动。可把 `platform-tools` 目录放在 EXE 同一位置，或通过界面「选择 ADB」指定 `adb.exe`。

从源码运行时，在仓库根目录执行：

```powershell
python -B tools/board_monitor/monitor.py
```

- 主窗口每约 2 秒从 ADB 读取一次小核快照。默认设备序号为 `RTT_K230_ADB`。ADB 先从 PATH 查找，其次尝试现有项目的 D 盘工具路径。若实际路径或设备不同，可以传入 `--adb "实际路径"` 和 `--serial 设备序号`。
- 点「连接视觉串口」接收大核日志，也可在启动时加 `--listen` 自动连接。默认 COM6，115200、8N1，可在连接前改为实际端口。若端口被其他终端占用，释放端口后再连接。
- 趋势可切换温度、湿度、气压、MQ-2 和火焰模块读数。状态序号停止变化约 6 秒，会标记采样过期。MQ-2 和火焰模块以 mV 显示。守护记录显示脚本最近写出的决策与原因，物理阀位需要独立的位置反馈。
- 运行总览的速率根据相邻两条板端进度日志计算。预览提交指程序向显示层送出帧，LCD 实际画面需现场观察。「设备调试」默认显示实时输出，包含视觉串口原文、连接变化和操作回执。可暂停跟随、选择并复制日志。
- 发现异常时点「标记故障」，或在「现场现象」输入现象后按回车。时间轴、故障标记和 RT 串口日志使用电脑接收时钟。板端日志保留其原始时间与内容。
- 点顶栏「保存会话」导出从本次启动到当前的 JSONL。点「打开会话」，拖动时间轴或双击右侧标记即可回看。现场会话保存在内存，关闭调试台前请保存需要保留的记录。

无板时可用模拟数据试用，或直接打开已保存的会话：

```powershell
python -B tools/board_monitor/monitor.py --demo
python -B tools/board_monitor/monitor.py --replay '实际会话.jsonl'
```

## 设备调试

USB 与视觉串口连接后，可以启停摄像头和识别程序、显隐摄像头页上的传感器参数面板，以及切换板载 LCD 的摄像头页与全屏传感器数据页。按钮根据串口已知状态显示下一步动作，对应副板 K1、底板 KEY1 和 KEY2。显示操作需要视觉运行。

调试台只向已验证的 NV12 中期演示控制器发送命令。点击后在板端 RAM 写入对应的带序号命令，通过串口核对接收回执和动作结果。调试台在收到串口动作回执后，会用后续 USB 快照核对启动号。检测到重启时，清除上一次开机的视觉状态和待确认操作。缺少回执时界面会显示未确认，检查当前状态再决定是否重新操作。此入口也保留原板载按键。

阀门栏显示守护程序最近发出的指令。上位机的控制按钮仅作用于视觉和板载显示。演示与离线回放不连接设备控制接口。


## 离线视频事件评测

[offline_video_fusion_bench.py](offline_video_fusion_bench.py) 仅用 CPU，支持 640 方形 vendor80 和原生单类 ONNX。视频回放依赖 NumPy、OpenCV、ONNX Runtime，单元测试另需 ONNX 和主机 G++。从仓库根目录运行，模型和视频路径换成本机文件，输出目录需为新目录。

~~~sh
python -B tools/board_monitor/offline_video_fusion_bench.py --model candidate.onnx --video clip.mp4 --n 3 --m 5 --out artifacts/clip_eval
~~~

未标注的文件只统计时序和框，默认使用合成平稳环境。四段开发视频的事件标签、传感器 CSV、竖屏 ROI、缓存复算和实跑结果见[中期后交接](../../docs/POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md)。未连接设备，不能据此声称实板关断性能。

## 综合判断

- 视觉候选每约 0.5 秒从 VI1 推理后处理发送原图框。上位机用原图坐标计算火焰框在灶头 ROI 之外的面积比例。有效空帧、低置信度、截断和过期分别提示。截断帧只保留已收到的越界证据。
- 环境判断读取 Linux 采样端独立发布的融合快照，其中 SHT31 与 MQ-2 各有样本序号、启动代次、有效性和源时钟。采样年龄以板端 uptime 换算并与接收时间对齐。桥接状态 v2 仍供总览和原联锁读取；旧会话可以打开，缺少独立样本身份的环境通道显示证据不足。
- 孤立异常先显示关注，持续 2 秒触发预警。视觉异常和温度或 MQ-2 的有效异常时段重叠满 3 秒，显示多源高风险。重复样本不会延长持续时段，视觉约 1.6 秒、环境约 5 秒无更新即失效。结果和依据可随原始会话与配置重算，阀门仍由独立联锁控制。
- 在综合判断页导入机位配置，或用 --fusion-profile 启动。随仓[配置示例](fusion.profile.example.json)保持未标定。实板启用已标定配置前，必须有当前机位原图及相同条件下的正常环境记录，并填写配置版本和 KModel SHA-256。机位、摄像头方向、原图尺寸或模型改变后重新标定。

[实板短测与离线验收](../../docs/K230_FUSION_TRIAL.md)记录采集命令与回退要求。

## 硬件监测

- Linux 小核内存从 `/proc/meminfo` 读取 `MemTotal` 与 `MemAvailable`。两者的差值用来估算占用，RT-Smart 独立内存不包含在内。
- 文件系统显示 `/`、`/tmp` 和 `/sharefs` 各自的实际挂载来源、容量和可用空间。 尚未挂载的目录不会显示容量。同一个 tmpfs 通过绑定挂载出现在多个路径时，表格分别报告各路径，容量不能相加。SD 与 eMMC 的设备容量来自 Linux 块设备接口。
- 「读取芯片结温」使用板端 `canaan_thermal_zone` 读取一次片上温度。该驱动返回原始码，界面使用 [嘉楠小核驱动参考](https://www.kendryte.com/k230/en/v1.7/01_software/board/osdrv/K230_Little_Core_Linux_Driver_API_Reference.html) 的换算公式得到结温，并保留采样时间与原始码。环境温度来自 SHT31。
## 构建 Windows 便携版

在 Windows x64 上使用附带 Tkinter 的 Python 3.10+ 和 PyInstaller 6.22.3。在仓库根目录运行 `powershell -File tools/board_monitor/build-windows.ps1`，产物为 `artifacts/board_monitor` 下的 ZIP 和 SHA-256 校验文件。便携版随目录提供运行库，启动时无需解包到 Windows 临时目录。Android Platform-Tools 独立提供。

## 无板本地视频回放

这个入口直接读取本地文件。在源码树运行，需要 NumPy、Pillow、ONNX Runtime 和带 GUI 的 OpenCV。原桌面监控入口的依赖不变。回放器没有设备连接、MQTT 或阀门接口。先在[离线评测记录](../../docs/V22_STOVE_CROP_AND_FUSION_AUDIT_20261220.md)设定 `$model`、`$wok`、`$rel`，也可传入同 ABI 的本地模型与视频。

```powershell
python -B tools/board_monitor/offline_roi_player.py --model $model --video $wok --roi 0.36 0.36 0.78 0.90 --paused
python -B tools/board_monitor/verify_dropin_bundle.py $rel
```

- 拖动视频内的矩形选灶台。空格暂停或恢复，N 前进一帧，R 恢复初始 ROI，+/- 改分数阈值，Q 或 Esc 退出。拖动只改变判定区域。`--stove-crop x1 y1 x2 y2` 另设固定模型输入视野，均使用原图归一化 xyxy。视野外无法检测。
- 1 正常，2 温升，3 模拟燃气快断，4 无人在场。环境每秒一个独立样本。`--mode normal|rise|gas|unattended` 可设置初始场景，`--onset` 控制升温或燃气开始秒数。无人信号由场景显式给出，未使用人物识别。
- 状态栏显示 SAFE、STOVE_ON、WATCH、WARNING、HIGH 和最近 6 条事件。SAFE 只表示当前仿真输入下无进一步提示。HIGH 在本次回放锁存，拖动和调阈值不会清除。仅重新开始一次独立仿真会建立新状态。合成温度、MQ-2、桥接均不会写入设备。按媒体时钟逐帧推理，处理速度受 CPU 影响。
- `--headless --frames 65 --timeline demo.json --snapshot demo.jpg` 可无窗口运行、导出事件及最后一帧。输出必须使用新文件。`--threshold` 最低 0.25，默认 3/5。交互演示将 `--stove-long-ms` 缩短至 10000。该数字仅供观察状态切换。
- 发布校验器核对清单内所有文件、ABI、别名、体积和 KModel 哈希，可用 `--expected-kmodel-sha256` 与 `--expected-onnx-sha256` 交叉核对另行获得的可信值。清单自洽不能证明来源，文件校验无法确认运行时已经加载。屏幕上的传输命令不会自动执行。
