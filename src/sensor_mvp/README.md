> **2026-10-27 最新：** 增加 **ADS1115 气体/火焰采集**（`ads1115.c/.h`，地址 0x49，单端模式）。OLED 由 4 行扩为 6 行：`SHT T/SHT H/BMP/MQ2/FLAME/STATUS`。两处修正：① 字库原先**只有大写字母**，小写 `m` 渲染成空白，导致 `"1536mV"` 显示成 `"1536 V"` —— 已补标准 5×7 小写字母表；② **OLED 刷新失败不再让程序退出**（原先 `break` 会终止整个采样循环，进而让 `fire_guard` 判为无数据并关阀）。见 [仓库整合记录与验证边界](../../docs/GAS_VALVE_WIFI_INTEGRATION_20261027.md)。
# SensorFusion 副板传感器与 OLED MVP

目标：K230 上以普通字号循环显示 SHT31 温度、SHT31 湿度、BMP280 温度、BMP280 气压，并预留一行 `WIFI --`。AHT20 芯片已掉落，不参与读取。火焰视觉程序与本程序相互独立。

## 硬件接法

- 底板 Arduino `SCL/SDA` 对应 K230 `GPIO44/GPIO45`。
- 副板最右下角两只黄色跳线帽：**上排 `2.2–SDA`，下排 `SCL–4.7`**。两排同时跳到 `4.7` 或同时跳到 `2.2` 会把 SCL、SDA 接到同一节点。
- SHT31 七位地址 `0x44`；BMP280 为 `0x76`，芯片 ID `0x58`；SSD1306 OLED 检测 `0x3C/0x3D`，实机为 `0x3C`。
- 所有移动副板、跳线帽的操作均在两根 USB 拔掉后进行。

## 模块

| 文件 | 职责 |
| --- | --- |
| `gpio_i2c.c/.h` | Linux 小核经 `/dev/mem` 用 GPIO44/45 模拟开漏 I²C，退出时恢复寄存器 |
| `sht31.c/.h` | 单次测量，温湿度转换与双 CRC 校验 |
| `bmp280.c/.h` | ID、校准参数、连续采样与温度/气压补偿 |
| `ssd1306.c/.h` | 128×64 OLED 初始化、普通字号绘制、仅发送变化页 |
| `main.c` | 采样、错误状态与五行显示；Wi-Fi 状态入口在此处 |

当前程序跑在 Linux 小核，使用 GPIO 模拟 I²C；RT-Smart 的硬件 I²C3 曾独立读到 BMP280 ID `0x58` 和约 27.5°C。本目录独立手动运行入口不修改固件或启动项，断电后需重新启动。已安装的 K2 方案另由 `/etc/init.d/S90srtp_sensor_key` 自启控制器，采样默认关闭，按副板 K2 启动 `/sharefs/srtp_clean/key_controls/sensor_mvp_oled_keys`；见 [按键控制](../key_controls/README.md) 和 [当前交接](../../docs/BOARD_HANDOFF_20260930.md)。不要把手动入口和 K2 方案同时启动。

## 构建和运行

在 WSL `K230-Ubuntu` 中执行：

```sh
sh /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/src/sensor_mvp/build.sh \
  /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/artifacts/sensor_validation/sensor_mvp_oled
```

Windows 端使用 `D:\platform-tools-latest-windows\platform-tools\adb.exe` 推送编译产物到板端 Linux，例如：

```text
adb push C:\Users\ASUS\Documents\ChatGPT\SRTP\artifacts\sensor_validation\sensor_mvp_oled /sharefs/srtp_clean/sensor_mvp/sensor_mvp_oled
adb shell chmod 755 /sharefs/srtp_clean/sensor_mvp/sensor_mvp_oled
adb shell /sharefs/srtp_clean/sensor_mvp/sensor_mvp_oled
```

若要在退出 ADB 后继续运行，进入**交互式** `adb shell`，再执行：

```sh
sh /sharefs/srtp_clean/sensor_mvp/start_on_board.sh
pidof sensor_mvp_oled
tail -n 4 /tmp/sensor_mvp.log
```

2026-09-25 实机验证：退出交互 shell 后进程仍持续采样；一次性 `adb shell "sh ..."` 启动后台程序未能留下进程，不作为可靠启动方式。启动脚本将逐次读数日志写到 `/tmp/sensor_mvp.log`，避免持续写入 `/sharefs`。程序每轮打印 SHT31（含 CRC 状态）和 BMP280 数值。若读数失败，OLED 对应行显示 `ERR`。前台运行可用 `Ctrl+C` 退出，后台运行可用 `kill -TERM <pid>` 退出并释放 GPIO。启动前确保 `GPIO44/45` 为默认 GPIO 输入复用（IOMUX 低位 `0x1CF`），且同一总线上没有第二个控制进程。此独立 OLED 入口的 Wi-Fi 行仅预留；后续大屏桥接按 wlan0 IPv4 显示状态，不能据此声称网络/MQTT 闭环通过。

## 手册依据

- 本机底板原理图：`D:\111\01_学习手册\K230-底板.pdf`，Arduino SCL/SDA 对应 GPIO44/45。
- 本机副板原理图：`D:\111\01_学习手册\k230-副板.pdf`，P2 跳线网络、SSD1306 128×64。
- 用户提供 BMP280 手册：`D:\C83291_F39E84AB7DFC569A4C7554F8659640A1.pdf`；仅查通信和数据处理有关页面。
- [Bosch BMP280 数据手册](https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmp280-ds001.pdf)：校准参数表、`0xF7–0xFC` 连续读取、附录 8.1 的温度和气压补偿公式。


## 融合采样候选

每次完成 SHT31 和 MQ-2 读取后，采样进程原子发布小核 RAM 文件：

    /tmp/srtp_fusion_env.v1
    v1 producer_ns temp_seq temp_boottime_ms temp_valid temp_c mq2_seq mq2_boottime_ms mq2_valid mq2_mv

两路序号各自对应物理采样尝试，失败的样本标无效。时间戳来自 Linux CLOCK_BOOTTIME，与 /proc/uptime 同域。采样进程重新启动后，producer_ns 改变。原有日志和 status v2 接口继续供显示与联锁使用。[实板验收说明](../../docs/K230_FUSION_TRIAL.md)


## 2026-12-19 统一 MQ-2 配置候选

新 OLED 程序和 Linux 状态桥接在启动时读取 [/etc/srtp_fireguard.conf 对应模板](../key_controls/srtp_fireguard.conf)。报警 650 mV、恢复 490 mV。LCD 用 250 mV 到报警值作相对刻度。缺配置时 OLED 报配置错误，显示候选的相对值不可用。请成套更新配置与二进制，已出厂或旧版程序不会自动改变。详见[软件交接与测试结果](../../docs/POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md)。
