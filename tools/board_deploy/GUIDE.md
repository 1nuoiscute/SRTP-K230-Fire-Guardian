# K230 10 分钟上板与实拍采数指南

限已修复、已完成 prepare.sh 的维护台，先隔离气源、断开继电器负载，确认原守护已停、K1 已停止视觉子进程且串口确认 DEMO_CONTROLLER_OFF。保留 sensor_key、status_bridge、low200 和控制器。确认 /sharefs 是当前 RAM 绑定目录、根文件系统可写、备份空间足够。先在监控台对原始 VI1 截图框选灶台，保存为 roi.conf。

1. 主机执行 adb push artifacts/m9_k230_field_bundle /tmp/m9 和 adb push roi.conf /tmp/roi.conf。板上 cd /tmp/m9 ，用 sha256sum SHA256SUMS.txt 与主机打包输出核对，清单本身不提供签名。
2. 执行 sh k230_stage_and_rollback.sh 或 sh k230_stage_and_rollback.sh --dry-run v24。脚本备份并替换当前运行文件，写入桩配置。失败时检查提示，已有备份时先 rollback。保持供电，禁止重跑 prepare.sh 覆盖 RAM。
3. 按 K1 由现有 RT 控制器重新启动视觉并确认 SINGLE_MODEL_READY 对应所选 ABI。执行 sh k230_stage_and_rollback.sh check。约 10 秒采集，要求 1280×720、观测 ≥4 FPS、无超过 500 ms 的间断且全程 NORMAL/open，无故障。输出到 /tmp/m9-field/latest 对应备份目录的 capture 子目录。用 adb pull 拉取该目录，另存同机位视频、机位尺寸、ROI、模型、光照、时间基准和人工事件标注。先拍空灶、反光、正常烹饪。检查 FPS、框、状态、误关和传感器更新。日志为阀命令，不能证明阀位。
4. 仅在受控无气台架、人工确认接线与现场标定后才执行 sh k230_stage_and_rollback.sh live CONFIRM。重新跑桩检查后前台运行真实驱动，可能开阀，Ctrl+C 退出。禁止无人值守。未验证板端掉电恢复。停止 RT 视觉和守护后执行 sh k230_stage_and_rollback.sh rollback，核对 RESTORED 后按原流程重启服务。备份在 /tmp，重启前先拉回主机。此套件不更新固件，重启将重建 RAM 目录，重启前务必回滚根文件系统。
5. MQTT 默认关闭。独立 worker 以 MQTT_TIMEOUT=3 限时调用 mqtt_hook.sh，需 mosquitto_pub、MQTT_HOST 和已授权测试 broker。失败保留 EVENT_QUEUE 中的 JSON，每 2 秒重试，可能重复。默认 /tmp 断电丢失，需持久化时另配可写目录并监测容量。桩测试不向外发送。
