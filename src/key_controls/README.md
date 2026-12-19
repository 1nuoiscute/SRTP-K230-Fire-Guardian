# Linux 融合与告警候选 · 2026-12-19

[fusion_service.py](fusion_service.py) 以 Python 3.10+ 标准库直接复用上位机 `fusion.py`。默认模拟关断，支持独立采样、视觉框、桥接冻结、S3 锁存和本地人工复位。`mqtt_alerts.py` 仅在显式指定隔离测试 Broker 时启用。原 Shell 和自启项保持原路径，禁止两个程序同时驱动同一执行器。运行时是否可用以及实板执行效果仍待核验。

[交接与协议](../../docs/POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md)给出接线之外的软件接口、替换、回退与故障注入方法。从仓库根目录执行 `python -B -m unittest discover -s src/key_controls -p 'test_*.py' -v`，主机需有 GCC、G++ 和 sh。网络测试只绑定本地回环地址。

## 原有按键和联锁记录

> **2026-10-27 最新：** 新增**执行器与联网**脚本。① `relay_gpio.sh` 驱动副板 `D2`（实测 = **pad 63** = `GPIO1_DIR` bit31）；② `valve_ctl.sh` 控制常闭电动阀（约 12 s 全开，断电自动关）；③ `fire_guard.sh` 火灾联动守护，气体/火焰/温度三路判据 + **迟滞**（开阀与关阀用不同阈值，消除阀门反复开合）+ 无数据策略（当前仅三路全部无效时关阀，独立影子原型的单路降级和桥接保护见上文）；④ `S95srtp_wifi` / `S96srtp_fire_guard` 开机自启；⑤ `wifi_probe.sh` / `wifi_scan.sh` / `wifi_connect.sh` WiFi 工具。**注意 `relay_gpio.sh` 必须按位 read-modify-write**：`GPIO1_DIR` 同时被 `gpio_i2c`（pad 44/45）使用，整寄存器写入会破坏传感器总线。见 [仓库整合记录与验证边界](../../docs/GAS_VALVE_WIFI_INTEGRATION_20261027.md)。
> **2026-09-30 最新：** KEY2 新 connector 页和矩阵切换已获用户实屏确认；新启动镜像已写入并实际重启，启动与读回一致；用户确认重启后两轮实体切换正常。历史 v4b 回退与旧失败候选继续保留。见 [修复与部署记录](../../model_work/docs/KEY2_CONNECTOR_CANDIDATE_20260930.md) 和 [版本身份](../../docs/key2_release_identity_20260930.json)。以下旧“未验收”段落保留为历史边界。

> 2026-09-30 版本保护：当前 vision_key.c 已含未验收数据页候选，不能重建为“已验收 v4b”。通用 build.sh 要求显式 --data-candidate，并只输出候选文件名；已验收二进制身份见 ../../docs/BOARD_BASELINE.md。

# 副板 K1/K2 程序开关

截至 2026-09-30：正式启动组合仍是历史验收 v4b，其 ELF/p1 已在本机重新校验并冻结。在阶段提交 9fa6172 时，vision_key.c 和 vision_key_data_candidate.c 内容相同；现在当前源码继续开发 connector 修复候选，旧命名候选源码保留；旧数据页实机曾乱码，当前候选亦不能当成 v4b 源码重新部署。副板 K1、K2 与底板矩阵 KEY1、KEY2 不同。见 [板端交接](../../docs/BOARD_HANDOFF_20260930.md)。

## 2026-09-25 至 28 历史过程

2026-09-28 已验收的 v4b K1 控制器会在原视觉进程启动约 4 秒后启动实时 OSD0 面板，关闭时先退面板，再走视觉 q 退出路径。两轮 selftest、p1 写入/读回和现场 K1 关闭/恢复已完成。此处描述历史二进制行为，不表示当前候选源码已通过相同验收。

本目录是 2026-09-25 的按键控制源码。完整开发过程见项目根目录 `2026-09-23_RT-Thread_Smart_AI套件实机验证记录.md` 第 20、21、23、24 节。

硬件：断电时在副板 J1 装 `K1–D9`、`K2–D10` 两只跳帽；分别对应 GPIO43、GPIO14，按下低电平。SDA/SCL 跳帽维持现有接法。两键按压引起的高低电平变化已实测。

`key_input.c/.h` 只读 IOMUX 电平，不改引脚配置；每 20 ms 采样，连续稳定约 60 ms 才触发。`vision_key.c` 在 RT-Smart 大核运行，K1 切换视觉进程：启动时 fork/exec 已有 ELF，关闭时向子进程 stdin 写 `q`，走原程序摄像头释放流程。RT-Smart 的 `waitpid` 忽略 `WNOHANG`，因此主轮询不能对运行中的视觉子进程调用它；只在发送 `q` 后等待回收。`sensor_key.c` 在 Linux 小核运行，K2 切换新版 SHT31/BMP280/OLED 程序，关闭时发 SIGTERM 让 OLED 清屏并释放 GPIO。控制器启动时两个功能默认关闭。

在 WSL `K230-Ubuntu` 构建当前**未验收数据页候选**（不部署、不覆盖 v4b；通用脚本也会重建传感器本地产物，回退快照先保留）：

```sh
sh /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/src/key_controls/build.sh --data-candidate
sh /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/src/sensor_mvp/build.sh \
  /mnt/c/Users/ASUS/Documents/ChatGPT/SRTP/artifacts/sensor_validation/sensor_mvp_oled
```

候选视觉产物名仅为 `vision_key_data_candidate.elf`；不能用它覆盖已验收 `vision_key.elf` 或启动分区。以下为历史部署路径。

产物在 `C:\Users\ASUS\Documents\ChatGPT\SRTP\artifacts\sensor_validation\key_controls\`。板端实际使用动态小核产物 `sensor_key_dynamic`、`sensor_mvp_oled_dynamic`（推送后分别命名为 `/sharefs/srtp_clean/key_controls/sensor_key`、`sensor_mvp_oled_keys`），以及大核 `/sharefs/srtp_clean/key_controls/vision_key_v3.elf`。K2 的小核启动脚本为 `/etc/init.d/S90srtp_sensor_key`。大核 p1 采用 `patch_stock_romfs.py` 仅在原厂 ROMFS 的 `fastboot_app.elf` 槽位放入 v3 控制器，原厂备份、v2 和 v3 镜像均在 `artifacts/board_backup_2026-09-25_autostart/`。

`probe` 和两轮 `selftest` 已通过，用户已验证实体 K2 开/关。v2 曾在**拔掉两根 USB 再上电**的方式下通过 K1 开/关/再开，但在 USB 始终插着、只拨右上角 ON/OFF 开关时出现共享区就绪前的过早启动，旧 PID 使 K1 失效。v3 在普通模式等到视觉 ELF 与 KModel 可访问后才初始化 K1，并在子进程已退出时清理旧状态。v3 已刷入 p1，SHA-256 `fc010c3b6e9de506bff25e26ce021a24f2fa8bb7637713360660256d9a0ab1e8`；首次日常 ON/OFF 启动后，COM6 证实先等待再运行，用户确认 K1 能打开视觉。用户再次自行拨 ON/OFF 后反馈“应该可以了”，今晚结束调试；关闭和重开细节未逐项回报。K2 控制代码未加入重启功能。旧版视觉 ELF、KModel、传感器程序均保留。

2026-09-26，用户再次自行通过右上角 ON/OFF 开机并测试，反馈“K1 2都能用”。此为两键在日常开机方式下的隔日现场确认；无新增串口日志。

最新独立 KEY2 候选由 `src/board_ui_overlay/build_key2_candidate.sh NEW_OUTPUT_DIRECTORY` 构建，DATA_APP 指向新隔离目录；构建不部署、不改 p1。当前进度见 [修复记录](../../model_work/docs/KEY2_CONNECTOR_CANDIDATE_20260930.md)。

## 可选视觉策略与双类回放

保留 `Guard(profile, limits, restored=...)` 原行为。显式传 `policy=VisualPolicy(...)` 或给 `fusion_service.py` 增加 `--visual-policy src/key_controls/visual_policy.example.json` 启用实验配置。示例是 3/5 确认、12% 面积标记、长时与烟雾规则关闭。Linux 侧只使用标准库。

|配置 / 输入|行为|
|---|---|
|`n, m`|默认 1/1。只在新视觉样本推进窗口，当前阳性且最近 m 个样本至少 n 个阳性才确认越界。待确认的单帧可为 S1，不给 S2/S3 计持续时长。|
|`require_adjacent_seq`|默认 false，兼容低频采样递增帧号。逐帧连续源可置 true。会话更换、坏输入和源时间超时均断开证据。|
|`stove_long_ms`|0 停用。仅新鲜、完整、灶内且无越界的有效帧累计，时长取源和接收两个时钟增量的较小者。超过或达到指定时长为 S1 STOVE_ON_LONG。叠加明确无人、有效温升或绝对超温给 DRY_BOIL_RISK，至少 S2。超温硬通道仍为 S3。|
|`present`|`Guard.step` 和离线 JSONL 可送 true / false / null，缺省为未知。只消费本次值。当前无硬件在场采集器。|
|`max_box_area_ratio`|归一化原画面积比，严格大于阈值标记 LARGE_BOX。默认 0.12，保留框。|
|`reflection`|off / flag 不删框。area / static / combined 为离线对照，服务只在 `--replay` 下允许删除。被删框不作为复位所需的有效阴性。`require_pixels=true` 时需要额外提供亮度网格，VIS2 没有像素，缺失时不能认定亮度稳定。|
|`smoke_rise, smoke_score`|默认 false 和 0.50。可选 VIS3 烟框独立投票，只有叠加真实有效的温升样本才给 SMOKE_WITH_RISE 和 DRY_BOIL_RISK。烟框不充当灶外火焰。|

启用策略后，`record()["visual"]` 提供 inside、outside、confirmed、stove_ms、smoke、large、still、filtered。`advisory` 是共享 Fusion 的判定，最终依据为 `level`、`reasons`、`faults` 和 `latched`。新策略不改变燃气、极温、火焰电压、桥接冻结与人工复位的独立检查。事件格式、单写者和 C++ 投递点参见 [VIS2 接入草案](../../docs/BRANCH_MERGE_AND_VIS2_INTEGRATION_PLAN_20261219.md)。行为和局限参见[开发回放记录](../../docs/V22_STOVE_CROP_AND_FUSION_AUDIT_20261220.md)。
