# K230 eMMC 恢复版与实板排障记录

## 已部署的改动

- Linux 仍从 eMMC 启动。此次将 `/sharefs` 改为优先挂载 eMMC 应用分区 `/dev/mmcblk0p4`。eMMC 应用分区挂载失败时，继续尝试已有白名单 SD 卡。准备脚本把模型、程序和运行数据放到 RAM。实板在 Linux 未枚举出 microSD 时完成了自启。
- VI0 预览和 VI1 推理把缺少物理地址的帧按采集失败重试，避免把空帧交给显示或归还接口。启动阶段每帧抽样 NV12 亮度，在首帧送显前最多跳过 15 帧采样峰值低于 16 的画面。运行时每 30 个提交帧抽样一次，模型仍为 `last@640`，KPU 为 200 MHz。

[板端 rcS 补丁](../patches/k230-dongshanpi-emmc-first-20261203.patch)针对本板当时的 `/etc/init.d/rcS`。核对基线摘要后，可以在本地镜像目录用 `git apply --unidiff-zero` 应用补丁。板上的原脚本备份为 `/etc/init.d/rcS.before_recovery` 和 `/usr/bin/srtp_recording_prepare.before_recovery`。需要回滚时，用备份分别恢复这两个路径，通过正常重启验证。原 NV12 包仍保存在 `/usr/share/srtp_recording_nv12_20261125`。

| 部署项 | 值 |
| --- | --- |
| READY | `hardware-preview-last640-200-nv12-recovery` |
| 压缩包位置 | `/usr/share/srtp_recording_nv12_recovery/single_owner_vision.elf.xz` |
| 解压后视觉 ELF SHA-256 | `68815420cb570f5ce611221a8dda8b4b1259d2802cbfe85b8542a2d4c8f5dde6` |
| 板上准备脚本 SHA-256 | `f4e5ed2b5c95ddaf983364b005f11a0ea30ce68174f3dfad1bf9dd89cc8e32ec` |
| rcS 基线 SHA-256 | `2f18eec5f5729f9eb594f79ba81c305fcea1bb9f89386895399a7cf298289ef5` |
| 板上新版 rcS SHA-256 | `2578051bdb25fa9f6f8c1e3cf33bfaaa453393a035610a9a5d6a818116dd4f73` |

## 实板证据

下列原始文件保存在开发电脑的 `artifacts/board_diagnosis_20261202/`。

| 项目 | 观察结果 | 日志 |
| --- | --- | --- |
| SD 读链路 | Linux 重读同一故障扇区再次报 I/O 错误。独立重探测 MMC1 时，读取 SD 状态仍超时。U-Boot 也在读取状态寄存器时超时。故障涉及 SD 通信链路，尚缺正常卡对照来定位原卡、卡槽或板端信号。 | `sd_read_error.log`、`sd_reprobe.txt`、`uboot_sd_COM5.log` |
| 自启和页面 | 新版自启时实际跳过 6 个全零亮度帧。3 分钟内累计送显 5,400 帧、推理 1,130 次，启动号一致。经串口模拟，底板 KEY1 显隐和 KEY2 双向切页通过。后续同一启动也有约 8 分钟的持续视觉运行记录。 | `recovery_boot_COM6.log`、`recovery_after_boot.txt`、`recovery_after_run.txt`、`uboot_sd_COM6.log` |
| 间歇黑屏 | RT-Smart 的 10 次显示控制器采样为 58.6 Hz，DSI 错误字段均为 0。临时逐帧诊断版在首帧之后采样 1,950 帧，未见低于黑位阈值的帧。采样覆盖当前场景，LCD 实屏的闪色和背光仍待现场确认。 | `rt_display_monitor_COM6.log`、`preview_dense_COM6.log`、`preview_dense_linux.txt` |
| 整板复位 | 旧配置下安装过程中有一次非计划整板复位，早期触发点和根因待查。eMMC 恢复版有一次超过 18 分钟的同一启动观测。并行解压 6 次固件包时仍在送显，未复现复位。 | `display_stress_linux.txt`、`rt_display_monitor_linux.txt` |
| ADB 失联和退出卡住 | 约 7 MB ELF 的 RAM 上传两次触发 ADB EOF。Linux 内核在故障当时仍能回报状态，RT-Smart 仍有进度。第二次故障中，正常退出只到 `PREVIEW_END`，前台进程没有返回命令行。约 1.6 MB 的 xz 压缩上传加 SHA-256 校验有成功记录。 | `adb_loss_tasks.log`、`adb_bulk_recovery_host.txt`、`adb_bulk_tasks.log`、`adb_bulk_clean_restart_COM6.log` |
| 最终现场 | 为恢复已失联的板子发送 `SysRq b`，在本固件上触发 `mm/vmalloc.c:2064` 和内核 panic，未观察到新启动。最后检查 ADB 仍离线、两路串口无启动日志。当前仍待实体复位后验证默认版能否恢复。 | `adb_emergency_reboot_COM5.log` |

续测时先确认新启动号、`READY` 和预览进度。大文件传输采用已验证的压缩包并校验摘要。该固件的串口 `SysRq b` 已实测触发 panic，恢复走正常重启或实体复位。确认演示恢复后再做实屏观察、已知正常的 microSD 对照和带载供电测量。

## 重新连接后的无人值守启动复测

板子重新上电后，继续使用同一枚 eMMC 视觉包和 200 MHz 配置。对应用分区做 `fsck.vfat -n` 发现未正常卸载标志及 `/APP/.` 的目录元数据异常。本轮以只读方式挂载 `/dev/mmcblk0p4`。若挂载失败，在 `/sharefs` 创建 tmpfs，准备程序仍从 eMMC 根文件系统校验并复制已有发布包。Wi-Fi 应用原有流程在后台完成。

- [rcS 补丁](../patches/k230-dongshanpi-sharefs-ro-20261203.patch)基于本记录上方的新版 rcS。使用相同的摘要验证及 `git apply --unidiff-zero` 做本地回放。启动等待脚本对应 [boot_wait.sh](../src/recording_demo/boot_wait.sh)。本轮原脚本备份为 `/etc/init.d/rcS.before_ro` 和 `/usr/bin/srtp_recording_boot.before_ro`。
- 只读 eMMC 路径两轮完成实际开机自启。最终脚本首次检查约在 Linux uptime 38 秒，前一版检查约在 71 秒。一轮专门绕过 eMMC 应用分区，确认 RAM 回退出入口可启动原视觉包和联锁，测试前预置的正式 rcS 在进入回退前恢复。随后正常重启确认 eMMC 只读挂载。正常版的 190 秒串口记录到达 5,700 次送显、1,180 次推理，启动号一致，eMMC 应用分区未发生写入。
- 重新上电后，microSD 被识别，三个 4 KiB 块共九次直接读取成功；MMC1 仍报过一次超时。旧版非计划复位的原因仍待确认。连续运行记录不能判定负载瞬态供电。
- 现场已确认摄像头页、全屏数据页、固定色块均有轻微闪烁。随后无人值守读取 10 次 RT-Smart VO 状态，均为 58.6 Hz，DSI 错误字段均为零。Linux 的背光类为空，PWM 控制器没有导出的通道。该轮无法从这些数据判定 LCD 光学表现，也未变更 DSI 或背光参数。

新增日志保存在本地 `artifacts/board_diagnosis_20261202/reconnected_152710/` 和 `artifacts/board_diagnosis_20261202/unattended_20261203/`。早期“最终现场”表项记录的是上一轮停在 panic 时的历史状态。

## 手动重启验收与相机退出恢复

手动重启后，默认演示从 eMMC 系统分区自启，应用分区保持只读。启动日志有 EXT4 日志回放记录，固件未保留可判定上一轮复位原因的状态。

摄像头和 40 秒固定色块对照中，DSI 分辨率、时序、像素格式和 lane 数一致。各模式 64 组采样显示 GPIO25 背光开关持续为高，未启用 PWM 复用，DSI PHY 一直锁定。固定色块两次 VO 采样均为 58.6 Hz，DSI 错误字段全零。背光电压和实屏闪烁未验证。

固定色块退出后，原摄像头演示跑约 19 秒，两路采集先后超时，视觉清理后返回 4。Linux 仍在同一启动轮次。RT-Smart 的 `waitpid` 提供原始退出值，旧启动器将 4 映射为 8。现在启动器识别该返回值，并在控制通道空闲时于 200 MHz 自动重开视觉一次。退出时恢复原 KPU 档位。实板注入退出值 4，确认恰好重开一次。通过 ADB 文件指令可正常停止。随后恢复原视觉 ELF 并验证摄像头。

准备脚本从 `/usr/share/srtp_recording_kpu_retry` 校验并加载新版 `low200.elf`，替换发生在 RAM。新增包缺失或校验失败时继续使用原启动器。回滚脚本为 `/usr/bin/srtp_recording_prepare.before_kpu_retry`。受控重启已核对新版启动器、原视觉与控制器、只读 eMMC 和缺数据关阀状态。

启动器 ELF SHA-256 为 `2d1f56b52f92795f5478ac9135d9a9a1b8a18e41e7e265b6a7ab3b1fca7467f9`。原始日志位于开发电脑的 `artifacts/board_diagnosis_20261202/manual_reboot_20261203/`。实际相机断流根因和实屏亮度变化尚未确认。

## 200、400、800 MHz 实板纯推理对照

12 月 3 日在 K230 实板上加载 RAM 中的 YOLOv8n `last@640`。诊断程序给 KPU 送入同一张确定性合成输入，抽样校验模型输出。测试路径未启用摄像头、LCD 送显、面板或画框，也未验证实景识别效果。

| KPU 档位 | 完成次数 | 结果 |
| --- | --- | --- |
| 200 MHz | 256/256 | 正常退出 |
| 400 MHz | 256/256 | 正常退出 |
| 800 MHz | 256/256 | 正常退出 |

三档抽样输出摘要均为 `6ccf4a675a6482c6`，测试前后 Linux 启动号一致。800 MHz 只测试了一轮。结束后恢复正常视觉入口，KPU 回到 200 MHz。默认包和启动配置未改动。

以往旧模型在 800 MHz 的纯推理试验中确实出现过整机复位。本次通过限定在当前模型、输入及 256 次推理，800 MHz 下带摄像头、LCD、面板的完整链路及长时稳定性仍待验证。试验源码、构建脚本和原始日志保存在开发电脑的 `artifacts/board_diagnosis_20261202/kpu_frequency_20261203/`，其中 `frequency_COM6.log` 对应 200/400 MHz，`800_COM6.log` 对应 800 MHz。

## 800 MHz 摄像头、LCD 和状态面板复测

12 月 3 日，完整视觉链路在 KPU 800 MHz 启动并送帧，随后复现整机重启。测试使用当前 `last640` 和同一套摄像头预览、识别、LCD 与 OSD 代码。临时程序仅驻留 RAM，入口校验 KPU 档位 0，ELF SHA-256 为 `866a9dcdddd7b01b062f0bb740ad403cf2b891e114c1375b79ec0da1d730be23`。

首次尝试后发现 Linux 启动号由 `2974ddb8-2f54-44ec-8e52-443ebad52c88` 变为 `588b52b7-8438-497d-b77e-66be7298d84b`。原脚本把暂存和校验放在串口采集前，没有留下前置状态和 800 MHz 启动记录，因此这一次不能判定复位发生在哪条命令。第二次保持默认 200 MHz 运行，提前采集双串口，把压缩文件按 64 KiB 分段暂存。ELF 校验通过，暂存前后启动号一致。

默认 200 MHz 视觉在 1,511 次推理后正常退出，启动器核对原档位 0 已恢复。临时程序串口随后确认 `TRIAL_KPU800 readback=profile0` 和 `PREVIEW_FIRST_SUBMIT`。18:41:26.938 确认摄像头、推理和 OSD 均已刷新，18:41:32.155 监测到重启，间隔 5.217 秒。最后的进度日志至少确认 150 帧预览送显、40 次推理和 10 次叠加层提交。正常停止命令尚未发送。COM5 和 COM6 分别捕获 U-Boot SPL 和 OpenSBI，Linux 启动号变为 `0a8a1877-6474-4c2e-9a46-b21391148a61`。重启前日志没有捕获可判定复位根因的信息。

重启日志显示 microSD 初始化报 `mmc1 -110`，Linux 从 eMMC 的 `mmcblk0p3` 启动，共享分区 `mmcblk0p4` 保持只读。18:42:16.366 默认视觉自动恢复，RT-Smart 启动日志确认 `profile=2`。随后同一启动轮次再次采样，预览至少达到 900 帧、推理 190 次，面板叠加持续更新。ADB 恢复可达，默认包与启动配置未改动。

本轮确认当前模型在 800 MHz 的纯推理和完整视觉负载结果不同。完整负载的复位根因和短窗口内的实屏闪烁幅度仍未验证。原始双串口、启动号及时间戳保存在开发电脑的 `artifacts/board_diagnosis_20261202/kpu_camera_800_20261203/`。

## 复位原因复核

官方 SDK 给 KPU 的 800、400、200、100 MHz 档均列 0.8 V；前三档使用同一个 PLL3/2 时钟源，改变的是 AI 时钟分频。KPU 稳压器接口在参考实现中未绑定，档位表和读回均不能测量实板电压。11 月旧模型无摄像头和 LCD 的 800 MHz 纯推理也出现过整机复位，两只看门狗在复位前已完成的采样中均未启用。历史留存的 RT 固件反汇编显示 GNNE 完成事件可无限等待，因此丢失完成事件可以解释卡住，尚无证据表明它能解释这次双核复位。未完成当前固件分区哈希，历史反汇编结论限定于历史镜像。[KPU PM 实现](https://github.com/kendryte/k230_sdk/blob/main/src/big/mpp/kernel/pm/src/pm_domain_kpu.c)

按官方 Linux TS 公式换算，11 月那次已确认的 800 MHz 纯推理复位前，片上结温采样估算为 61.7–65.6 ℃。当前 200 MHz 摄像头与面板运行时两次读到原始值 7269 和 7270，估算为 70.1–70.4 ℃。两次核对 WDT0 和 WDT1 的控制寄存器均为 0x0c，启用位为零。历史温度与低频实测使持续片上过热和常驻看门狗超时的解释优先级下降。12 月 3 日的 800 MHz 复位瞬间没有温度或看门狗采样，局部温升也未测量。[官方 TS 换算](https://github.com/kendryte/k230_docs/blob/main/en/01_software/board/osdrv/K230_Little_Core_Linux_Driver_API_Reference.md)

复核期间发生另一次非计划重启。默认 200 MHz 视觉已在同一启动轮次连续运行，Linux uptime 到 433.99 秒时，在 ADB shell 执行板内只读 `sha256sum /dev/mmcblk0p1`，校验值返回前 ADB 断开。命令只读 20 MiB 分区并在板上计算摘要，没有向主机发送分区数据。重连后 ADB transport 12 变为 13，Linux 启动号由 `0a8a1877-6474-4c2e-9a46-b21391148a61` 变为 `0bd0f13b-8bf0-41eb-9a89-22068a83c920`。恢复阶段抓到 Linux 启动日志和 RT-Smart 的 `K1SESSION_CHILD pid=3 profile=2`，eMMC 启动正常，应用区仍只读，缺数据时关阀。未捕获复位发生前的串口，不能确认触发源究竟是 eMMC 读取、计算负载、共有资源还是恰好同时发生的其他事件。板上 PMU 设备树项为 disabled，Linux 没有 pstore 或 WDT bootstatus，未取得可判定复位源的记录。

当前最先区分核心板输入或 KPU 0.8 V 供电瞬态，与电压正常情况下的 KPU/共享总线或底层驱动问题。出现 200 MHz 复位后，降频只能降低已知高频触发的风险。KPU 单独复位历史也说明相机、面板与显示链路并非必要条件。实屏闪烁有独立的固定色块复现，尚无电源瞬态把它与重启联系起来。下一次判别性对照需要同一软件和连接下测核心板 VIN、已确认测试点的 KPU 0.8 V 电源轨与 RSTN 的先后关系，或使用同型号正常核心板对照。暂不重复执行整分区校验或相同高频负载。

## 12 月 4 日连接及 LCD 电路复核

09:41:34–09:44:05 被动等待 USB 重新枚举。Windows 始终只显示蓝牙 COM3/COM4，CH342 的 COM5/COM6 留在断开设备列表，ADB 和 ADB mDNS 均无板端记录。没有取得板上启动号、运行时长或当前部署身份。这组证据仅说明电脑失去诊断通道。底板原理图第 5 页显示 CH342 调试 USB 与 K230 OTG 数据路径分开。采集日志为 `artifacts/board_diagnosis_20261202/reconnect_20261204/094134-host.txt`。

复核底板原理图第 2、7 页，核心板 M1 的 GPIO25（109 脚）经 `LCD_PWM` 连到 LCD 插座 J10 的 18 脚。J10 的 19–21 脚接底板 `VDD_5V`，23–25 脚接 `VDD_3V3`，17 脚是独立的 `LCD_RESET`。原理图第 6 页还显示 CSI0/CSI1 插座连接同一底板 `VDD_5V` 网络。上次 GPIO25 持续高只覆盖背光控制信号。固定色块也闪，下一次有效对照应把 LCD 插座的电源、复位与亮度波形对齐，电源及复位稳定时再查 DSI、排线和面板。电脑只枚举到内置摄像头，未建立对准 LCD 的光学采集。原理图局部留在同一诊断目录，无板端操作和实屏验收。

## 12 月 12 日实板复测与无线隔离

### 两次非计划重启

- 10:20 前后，Linux 启动号前缀由 `02351325` 变成 `e5139108`。前一轮在 uptime 40 秒附近反复出现 RTL8188FU 离开省电及请求固件的记录。串口从下一轮 Linux 启动中途才开始采集，缺首次复位前的末段。
- 10:22:40.567，COM6 仍打印 200 MHz 视觉进度 640 帧，运行 103.849 秒。该轮 wlan0 为 DOWN，原自启未关联。在 Linux uptime 139.84 秒读数后用既有配置启动 wpa_supplicant，未等到第 4 秒检查，10:22:40.796 COM5 已出现 U-Boot SPL，COM6 随后出现 OpenSBI。启动号变为 `e22cf876`。串口没有捕获 panic。229 ms 是最后一条视觉进度与 SPL 的主机接收时间差，不能当作无线启动至复位的精确时延。
- 正常停视觉后，单独启动无线两次，驱动均无法置 wlan0 UP。只对 RTL8188FU 解绑重绑后仍失败，三次均未复位。因初始化未成功，无线负载并不等价。没有升频、重读整分区或反复触发复位。结合使用时过热的现场报告，优先隔离 U5，仍缺电压和温度实测来确定故障来源。

### 已部署的可撤销隔离

只在这块板的 eMMC 根文件系统新增可执行文件 `/etc/init.d/S09srtp_wifi_isolate`，来自 [同名脚本](../src/key_controls/S09srtp_wifi_isolate)。启动时在 S10mdev 前对路径 `2-1.1` 且 VID:PID 为 `0bda:f179` 的设备取消授权并允许自动挂起。保留原 S95、网络配置、模型和分区。S95 在后台等不到 wlan0 会退出，日志中的 `wlan0 never appeared` 在隔离期间符合预期。其他板不默认安装。硬件检查完成后，将此文件移出 init.d 再正常重启即可恢复原启动行为。

- 先在运行中取消授权并确认设备与上游 Hub 均为 suspended。视觉正常退出后执行一次计划内重启，COM5 有 `reboot: Restarting system`，随后隔离日志先于 `Starting mdev`。
- 新启动号 `bea0d2b4`，网卡 authorized=0、网卡及 Hub 均挂起，未加载 rtl8188fu，无 wlan0，ADB 保持可用。应用区只读，NV12 恢复包和 low200 校验通过。板端临时目录模拟 VID 不符、PID 不符、stop 和匹配 start 均通过。
- 底板图第 3 页 U5（BL-M8188FU1）1 脚直接接 VDD_3V3，CH334F 的 PWREN# 悬空。USB 挂起无法物理断电，板上片温也不能代表 U5 温度。

### 亮暗闪动与供电定位

用户在运行时隔离无线后仍观察到整屏亮暗波动，画面持续更新。当时仍为 `e22cf876`。隔离启动后未再次肉眼验收。重启前 160 次和重启后 200 次采样中 GPIO25 均读高，DSI PHY 锁定位均为 1。采样之间仍可能有短脉冲。

- 底板图第 2、7 页标出 GPIO22 经 R57 到 J10.17，GPIO25 接 J10.18。按 K230 TRM v0.3.1 §12.5、§12.9，重启后 uptime 119.16–131.19 秒的 200 组数据中，GPIO0 DR/DDR/EXT 为 `03600000/13600000/EB8FDE00`，PAD22/25 为 `0000018F/8000018F`，另读 CTL=0。GPIO22 输出锁存为高，输入回读低。GPIO21（CAM2_RST）也有同样差异，两路图像功能仍运行。12 月 3 日固定色块记录也有 GPIO22 差异。不能仅据寄存器判定 J10.17 电平或认为发生过复位，未改引脚驱动。
- 按图第 1、3、7 页，VIN_5V 经 U2 到 VDD_5V（T5），再经 U1、R9 至 VDD_3V3（T1，R10 标为不装）。J10 的 19–21 与 23–25 脚分别接这两路。U5 和 LCD 共享 T1 所在网络，核心板输入另看 VIN_5V。需按实板版本核对。
- 最有区分度的实测是同步记录 VIN_5V、T5、T1 与亮度。VIN 稳而 T5 下跌查 U2 和负载，T5 稳而 T1 下跌查 U1 和 3.3 V 负载，结合 U5 局部温升对照。若两轨稳定，再核对 J10 端供电及 17、18 脚和背光板。整板复位需同步看 RSTN。现有 USB 通路无法测这些波形。

本地原始记录在 `artifacts/board_diagnosis_20261202/dec12/`，包括 COM5/6、test_COM5/6、display.txt、reset_pins.txt。未上传原始串口或网络配置。

## 12 月 12 日无线隔离后的 KPU 对照

启动号 `bea0d2b4` 下，默认 200 MHz 视觉跑过 300 秒，预览达到 9000 帧，推理共 1933 帧后主动停止，退出值 0。初始化打印过一次 `[vi] wait stop timeout`，后续帧继续增加。随后测试在 RAM 内进行，未替换默认启动器、视觉程序或模型。

| KPU | 无相机、无 VO，固定输入 256 次 | 同一测试版相机 + 预览 + 推理 + OSD |
| --- | --- | --- |
| 200 MHz | 通过，29.33 秒 | 192 帧推理，933 帧预览，主动停止，返回 0 |
| 400 MHz | 通过，23.81 秒 | 221 帧推理，933 帧预览，主动停止，返回 0 |
| 800 MHz | 通过，21.09 秒 | 就绪后约 4.56 秒整板复位，最后记录推理 30 帧、预览 121 帧 |

纯推理复用 12 月 3 日探针，零额外间隔，三档共 768 个抽样指纹均为 `6ccf4a675a6482c6`。表中用时包含进程启动、模型加载、输出取样与串口打印。组合负载按 200、400、800 顺序运行，每档计划在命令发出 34 秒后发 q。前两档最后完整进度为 190 帧 / 30.869 秒和 220 帧 / 30.961 秒。不能据此保证 400 MHz 长稳。

**两种退出可明确区分**。

1. 用 RAM 测试启动器设置并读回 profile 1，再调用原版视觉，得到 `SINGLE_EXCEPTION requires verified KPU200 wrapper`、`SINGLE_END status=2 frames=0`，启动号不变。[原版检查](../src/recording_demo/single_owner_vision.cc#L174)只接受 profile 2，直接更改启动器不能测试高频。该检查也会拒绝 profile 0，不能解释已在运行中发生的复位。
2. RAM 测试启动器基于 kpu_session.c，按参数选择 2/1/0 并去掉自动重试，保留档位表校验、读回和退出恢复。测试视觉相对原版只改一行，接受三档并打印读回值。启动器及视觉均确认 profile 0。10:44:00.521 打印 SINGLE_READY，10:44:04.494 仍有进度，10:44:05.081 COM5 进入 U-Boot SPL，未捕获 panic 或视觉退出。Linux 启动号变为 `9d50e88f`。与 12 月 3 日同类复位相符。本轮未再加压。

800 MHz 在无线驱动未加载时仍可整板复位，无线活动不是必要条件。U5 仍带电。纯推理短测通过，组合负载失败，优先对照 VIN、KPU 0.8 V 与 RSTN 的瞬态，以及供电稳定时的共享内存、总线和驱动。档位表的 800000 µV 只是请求值。没有电压波形，不能定性为供电故障，也不能据此把亮暗波动和重启归为同因。

复位后 S09 仍生效，默认 200 MHz 包校验通过、预览自启，127 帧后由主机按 K1 流程正常停到待机。原版视觉 SHA-256 仍为 `68815420cb570f5ce611221a8dda8b4b1259d2802cbfe85b8542a2d4c8f5dde6`。本机 dec12 目录留存 kpu_COM5.log、kpu_COM6.log、测试源码与 ELF。测试视觉 SHA-256 为 `575527887fadf1cb455a092905e4ade517c9d17f28410fe2a9e4063d19ef7f61`，测试启动器为 `c84ead4940aea40aaf122127e2eef640ba03dddb126155993daa8d0d0d43e900`。
