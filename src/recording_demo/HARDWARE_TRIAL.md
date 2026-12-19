# K230 硬件隔离与单轮验收

## 固定灰屏实验

按下文流程编译、退出自启演示、仅加载 qa_probe.elf。完整包用 BUILD_PROBE=1。若只构建探针，使用 BUILD_PROBE=only，随后用 `xz --lzma2=dict=128KiB -c frequency_probe.elf > qa_probe.elf.xz`，上板解压后与主机原 ELF 对比 SHA-256。确认启动 ID 和双串口后运行一组，例如

```powershell
./src/recording_demo/capture_run.ps1 -Mode gray -MHz 200 -OutputDirectory ./artifacts/gray200 -Run
```

仅支持 200 和 400 MHz。灰屏亮起后保持同一个不透明灰色 OSD 缓冲，关闭相机采集路径。每轮频率档位不变，模型和输入全程驻留，依次停止推理 20 秒、反复运行固定输入和检查输出约 30 秒、停止推理 20 秒。观察者分别记录三个阶段的亮暗波动，退出时熄屏不计。每次换线、换电源后先确认相同模式、画面和时长再作比较。日志校验覆盖启动 ID、时长、提交记录、指纹、释放及档位恢复，实屏结论单独记录。

## 当前状态

2026-12-18 实板通过 200 MHz 旧测试版 camera-only 600 秒和两版 panel-check 各 60 秒。静态 OSD 提交由 93 次减至 1 次。尚未现场复核亮度，未替换自启版。加载时曾因内存压力失联，已恢复待机。见[当日记录](../../docs/K230_BOARD_RECOVERY_20261203.md)。

## 历史准备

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

固定输入验收使用模型 SHA-256 `e9e529c7cff080eeb11f37983ea4ac5ce49a0a91a7e3f6807ee6321b50e12b96`。在 COM6 115200 确认是原控制器后发 q 正常退出，确认 DEMO_CONTROLLER_END 和 msh 提示符，进入 `cd /sharefs/srtp_clean/demo_last640_20261124`。确认目标板序列号为 RTT_K230_ADB，READY 已就绪且演示目录位于 tmpfs。以下命令在主机 Bash 中执行。先退出旧进程，每次只放一组临时 ELF。切换版本前确认 msh 已返回，删除本次放入的 qa_*.elf（仅限下列明确文件名），保留自启原件。若空闲内存不足，先停止加载。本板曾在存放第二份测试视觉时卡在内存回收。确认设备空闲后可在板端执行一次 `sync && echo 1 > /proc/sys/vm/drop_caches` 释放干净页缓存，再查 MemFree。这里的 30000 KiB 是针对本板约 18 MiB 高水位和本次包大小预留的加载预算。

```bash
set -e
board() { adb -s RTT_K230_ADB "$@"; }
files="qa_session.elf qa_vision.elf"  # 纯推理时仅用 qa_probe.elf
for f in $files; do
  hash=$(awk -v name="$f" '$2==name {print $1}' "$out/trial/qa.sha256")
  test "${#hash}" = 64
  board shell "cd /tmp/srtp_demo_last640_20261124 && test -f READY && test ! -e $f && grep -E '^MemFree: +[3-9][0-9]{4} ' /proc/meminfo"
  board push "$out/trial/$f.xz" "/tmp/$f.xz"
  board shell "set -e; cd /tmp/srtp_demo_last640_20261124; test -f READY; test ! -e $f; xzcat /tmp/$f.xz > $f; sha256sum $f | grep ^$hash; chmod 755 $f; rm /tmp/$f.xz"
done
board shell 'sha256sum /tmp/srtp_demo_last640_20261124/last640.kmodel'
```

关闭占用两个串口的终端。不要在控制器仍运行时启动第二个视觉进程。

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

另有独立的 `panel-check` 模式。保持同一场景和面板显示值，运行 60 秒，记录推理、预览和 OSD 提交总数。出现检测框或切页时该组不适合比较。提交字节数仅计画布复制到 VO 的数据量，不能代替屏幕亮度、供电或总线带宽测量。该短测不计入 30 分钟验收。

在 src/recording_demo 目录可用主机 GCC 和真实面板素材验证显示值变化与过期逻辑。

```bash
gcc -Wall -Wextra -Werror -std=c11 -Wl,--wrap=clock_gettime -o /tmp/test_panel tests/test_panel_update.c panel_renderer.c
/tmp/test_panel /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/artifacts/recording_demo_20261124/release/demo/live
```

每个待验档位按表顺序单独运行前三项。主机记录启动 ID、uptime 和片温原始码（不是摄氏度），并调用 verify_run.py 校验单组日志。串口或 ADB 失联时先保留现场，检查是否仍在运行。主机退出不会强制停止板端进程。启动号变化或 SPL/OpenSBI 是复位证据，单纯 ADB 失联不能证明复位。日志通过还需人工确认画面、温升和波形。

退出后确认 msh 已返回，执行 `./single_owner_controller.elf` 恢复原控制器，注意它会自动启动视觉。硬件正常后将 /etc/init.d/S09srtp_wifi_isolate 移出 init.d 并正常重启，复测联网。最终用正式候选包验收五轮视觉开关、五次系统启动及两小时连续运行。未通过前不更改默认频率或 eMMC 发布包。

## 仅 OTG 连接电脑时复测 400 / 800 MHz

仅供带 parent_control.txt 轮询的历史控制器 25214830 使用。当前仓库控制器无该文件入口。保持 eMMC 原件不动。先按上文准备 qa_session.elf 和 qa_vision.elf，另用 build.sh 内的 T、flags、link 和静态运行库编译适配器。

```bash
"$T-gcc" "${flags[@]}" "${link[@]}" -o "$O/qa400.elf" "$S/adb_trial.c" deps/runtime/librtthread.a -lpthread -lm
"$T-strip" "$O/qa400.elf"
```

- 以上为 400 MHz 构建。800 MHz 曾引起整板复位，禁止自动重试。复核此次构建时使用 -DTRIAL_800，将适配器和日志名中的 400 替换为 800。下述流程按 400 MHz 描述。
- 通过 ADB 确认启动 ID、控制器和启动器哈希，当前视觉运行，/tmp 为 tmpfs。全程核对同一启动 ID。向演示目录 parent_control.txt 原子写入递增序号和 k，仅在状态确认后执行下一次切换。
- 关闭原预览后确认显示层已停，检查内存并加载以上三个文件。仅在该临时目录中，为原 low200.elf 创建 low200.saved 硬链接，再把 qa400.elf 原子改名为 low200.elf。qa400.log 必须不存在。
- 用下一次 k 启动，确认启动后尽快把 low200.saved 改回 low200.elf 并核对原哈希。适配器继承控制管道，子进程固定执行 qa_session.elf qa_vision.elf control 400 60。日志只写入 RAM。若连接中断，先核对是否重启和原入口是否恢复，禁止盲发切换命令。
- 等待 ADB_TRIAL_DONE、子进程状态 0、档位恢复和显示关闭，发 k 收回适配器，确认 ADB_TRIAL_OFF，再发 k 启动原预览。拉取日志供复核。日志通过不等于亮度稳定。
