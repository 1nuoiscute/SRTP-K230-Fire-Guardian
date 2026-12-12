# K230 硬件隔离与单轮验收

## 当前状态

2026-12-12 以 36e0dcb 为基线。交叉编译通过，链接器对四个 ELF 均报告 LOAD 段 RWX。沿用 RT-Smart 原链接脚本。未替换板端程序。主机模拟通过，历史日志回放能识别三组各 256 次纯推理、400 MHz 原版拒绝和 800 MHz 整板复位。新的定时视觉、无显示通路、串口采集脚本和压缩包尚待现场上板验证。历史通过记录不计入新版本验收。

## 先做硬件对照

- 无人时保持待机。有人在场后先断开所有供电，包括两个 USB，确认断电后检查副板及排针、LCD 排线和电源插座。若有明显损伤或持续异常温升，停测并断电。副板 D2 与继电器共线，试验不驱动它。底板 S09 隔离不影响副板 RW007 供电。
- A 使用已有原配置记录。B 拆副板，保留原供电、LCD、相机。C 在 B 上仅更换已确认规格及接法的供电与线材。D 在 C 上断电拆 LCD。E 在 D 上断电拆相机。禁止带电插拔或未经核对并联电源。拔副板后不能依赖 K1，使用串口控制。D 和 E 之前必须先确认启动固件不依赖缺失外设，无法确认则不启动该组。
- B、C 用相同的 200 MHz 负载对照，记录整屏亮暗、画面连续性、启动 ID 和异常温升。D 只跑无显示和纯推理，E 只跑纯推理。软件 camera-only 不初始化 VO、OSD 和预览，但不能切断 LCD 供电，也不撤销启动固件已做的面板初始化。比较 C 和 D 时都用 camera-only。
- 按实板核对 VIN、T5、T1、RSTN 测点，由现场人员同步记录电压波形与实屏变化。另核实 KPU 0.8 V 实际测试点后再测。记录对应串口主机时间、测量设置、供电及线材。判据见[诊断记录](../../docs/K230_BOARD_RECOVERY_20261203.md)。没有波形不能宣称供电故障已定位。
- 仅在供电和温升正常后进入 400 MHz，800 MHz 等故障处理或能捕获故障瞬态时再试。任一复位、异常温升或持续闪屏均停止升档。不要自动循环复位。

## 构建与临时加载

使用已有 WSL 工具链及诊断缓存，以下路径相对本分支仓库根。在独立输出目录编译，避免覆盖历史产物。

```bash
d=src/recording_demo
out="$PWD/artifacts/k230_trial"
bash "$d/tests/test_session.sh"
python3 -B "$d/tests/test_verify_run.py"
BUILD_PROBE=1 bash "$d/build.sh" "$out"
bash "$d/package_trial.sh" "$out"
```

确认目标板 ADB 序列号为 RTT_K230_ADB，已完成 READY 且演示目录位于 tmpfs。使用本次构建的 trial 目录。以下命令仅在现场执行，重启后 RAM 文件失效。

```bash
adb -s RTT_K230_ADB push "$out/trial/." /tmp/k230_trial/
adb -s RTT_K230_ADB shell 'set -e
cd /tmp/srtp_demo_last640_20261124
test -f READY
for f in qa_session.elf qa_vision.elf qa_probe.elf; do
  xzcat "/tmp/k230_trial/$f.xz" > "$f"
done
sha256sum -c /tmp/k230_trial/qa.sha256
sha256sum last640.kmodel
chmod 755 qa_session.elf qa_vision.elf qa_probe.elf'
```

固定输入验收使用模型 SHA-256 `e9e529c7cff080eeb11f37983ea4ac5ce49a0a91a7e3f6807ee6321b50e12b96`。在 COM6 115200 确认是原控制器后发 q 正常退出，确认 DEMO_CONTROLLER_END 和 msh 提示符，进入 `cd /sharefs/srtp_clean/demo_last640_20261124`。关闭占用两个串口的终端。不要在控制器仍运行时启动第二个视觉进程。

## 每次只测一组

PowerShell 示例默认只输出命令。确认硬件条件后附加 `-Run`，必要时通过 `-Adb` 指定程序完整路径。每轮用不同的新目录，采集期间独占 COM5、COM6。

```powershell
./src/recording_demo/capture_run.ps1 -Mode camera-only -MHz 200 -OutputDirectory ./artifacts/B-camera-200-01
```

| Mode | 工作量 | 判据 |
| --- | --- | --- |
| inference | 固定输入 256 次 | 每次抽样指纹 6ccf4a675a6482c6 |
| camera-only | 600 秒 | VI1 RGB 推理持续推进，无 VO 提交 |
| control | 1800 秒 | 推理、预览和 OSD 均有进度 |
| soak | 7200 秒 | 仅最终选定档位，完整链路 |

每个待验档位按表顺序单独运行前三项。主机记录启动 ID、uptime 和片温原始码（不是摄氏度），并调用 verify_run.py 校验单组日志。串口或 ADB 失联时先保留现场，检查是否仍在运行。主机退出不会强制停止板端进程。启动号变化或 SPL/OpenSBI 是复位证据，单纯 ADB 失联不能证明复位。日志通过还需人工确认画面、温升和波形。

退出后确认 msh 已返回，执行 `./single_owner_controller.elf` 恢复原控制器，注意它会自动启动视觉。硬件正常后将 /etc/init.d/S09srtp_wifi_isolate 移出 init.d 并正常重启，复测联网。最终用正式候选包验收五轮视觉开关、五次系统启动及两小时连续运行。未通过前不更改默认频率或 eMMC 发布包。
