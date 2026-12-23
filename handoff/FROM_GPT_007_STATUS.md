# K230 Linux fire_guard 闭环回执

仅 WSL Ubuntu 22.04 / BusyBox 主机仿真，阀门为记录命令的桩。未通电、未验证 GPIO 或阀位、未连接真实 broker。大核仍需部署能以约 6 FPS 原子替换 vision.v2 的 VIS2 生产者，串口 VIS1 不会自动转换。

## 复验

在仓库根目录运行以下命令。第二条依赖本地未入库的 M5 产物。

```sh
python3 -B src/key_controls/test_board_guard.py -v
python3 -B src/key_controls/test_board_guard.py artifacts/m5_v25_yolo11n_roi6
```

v25 YOLO11n ONNX（57a2d8ecb9d7f56b…）逐帧 audit 原始检测框按原画幅归一到百万分之一，使用各视频原 ROI，按 PTS 重建 VIS2 并交给同一个 fire_guard.awk。trace 仅用于逐帧对照。传感器模拟 420/800 mV、26℃，桥接每 500 ms 更新。未重跑推理，前缀用于仿真，不代表板上 KModel。

- 0、1、2、3.mp4 分别 187、188、191、199 帧全 NORMAL，无运行期关阀。
- teppanyaki 共 67 帧，NORMAL 43、WATCH 8、WARNING 16、HIGH 0。以下为事件日志摘录，时间单位 ms。退出时统一执行的 close 不计入判据。
- HIGH 由合成持续越界与 650 mV 重叠触发。Linux 新增 9 例通过，含真实节拍原子文件、掉线、冻结、离线重试和阻塞钩子。旧阀门 19 例及温升 5 例通过。

```text
   0 NORMAL  open
2002 WATCH   open
2336 NORMAL  open
2503 WATCH   open
2669 NORMAL  open
2836 WATCH   open
3670 WARNING closed
5839 NORMAL  closed visual-hold
6006 WARNING closed
6507 NORMAL  closed visual-hold
8509 NORMAL  open
```

## 部署要点

保留 S96 → launcher → fire_guard.sh run，同目录部署 fire_guard.awk、valve_ctl.sh 和 relay_gpio.sh。需要 BusyBox awk、支持小数的 sleep、mv，启用推送另需 timeout。once 仍是旧单次传感器诊断。勿并行运行另一套阀门写入服务。

- /etc/srtp_fireguard.conf 默认关闭视觉。启用时将 VIS_ENABLE 的默认值改为 1，并把 VIS_ROI 默认值填成现场标定的左、上、右、下归一化小数，以逗号分隔。VIS_FILE 默认 /sharefs/srtp_clean/ui_overlay/status_ram/vision.v2。初始缺文件按传感器运行。收到后按 Linux uptime 计龄，同会话序号及时间戳都须前进，超过 500 ms 断窗，超过 1600 ms 报 VIS_STALE。过期本身不关阀，不能解除已有视觉关断。
- 置信度 ≥ 0.25、越界面积 ≥ 35%，最近 5 帧中至少 3 帧且当前命中才 WATCH。2 s 内至少 8 帧且确认率 ≥ 75% 才 WARNING。连续确认与传感器硬报警重叠 3 s 为 HIGH。两级均关阀。视觉触发后额外要求连续 2 s 新鲜无越界才允许恢复，防止短断开阀。
- 硬门限独立关阀。单路无效报 FAULT，保留其余保护，禁止从关闭恢复。全失效默认关。status.txt v2 序号停更超过 6 s 报 BRIDGE_FREEZE 并关阀，恢复新鲜安全数据后按回差恢复。序号只能证明桥在更新，不能识别上游重复发布的旧值。
- /tmp/fire_guard.log 为 JSONL。level 是视觉融合等级，另查 fault、vision、reason、valve。EVENT_QUEUE 每次迁移一个 JSON。独立 worker 将文件路径作为唯一参数交给 MQTT_HOOK 可执行文件，退出 0 删除，非零或默认 3 s 超时留队，2 s 后重试。可用脚本执行 `exec mosquitto_pub -h "$BROKER" -t srtp/fire -q 1 -f "$1"`，自行配置连接和认证。默认 /tmp 队列重启丢失，未设容量上限，长期断网需监测空间。
