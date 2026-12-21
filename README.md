# SRTP K230 Fire Guardian｜边缘视觉火情检测与多传感器融合

本项目基于 **K230、RT-Thread Smart 和 Linux**，研究如何在厨房中区分正常用火与异常火情。摄像头负责定位火焰，环境传感器采集温湿度、气压和气体信号。板端原型可显示读数并按传感器阈值控制常闭阀门，视觉报警与关阀联动仍待联合验收。

## 项目进展（2026-12-20）

- **视觉模型**。性能分支选用 v25 YOLO11n，已完成 KModel 编译、25 张图的量化仿真和发布包校验。沿用旧版视觉程序时，优先测试 v24_last。
- **报警逻辑**。监控分支已加入视觉事件过滤和可选的低帧率预警窗口。9 段视频的离线回放已完成，实机帧率、报警延迟和误报率仍待测量。
- **硬件稳定性**。12 月 19 日更换供电线后，SW2 表显保持在 4.9 V 以上，800 MHz 运行视觉程序仍发生整板复位。400 MHz 也有闪屏及历史复位记录，故障根因尚未确认。详见[实机排查记录](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/blob/codex/k230-recording-demo-20261125/docs/K230_BOARD_RECOVERY_20261203.md)。

下一步先恢复板端稳定运行，再测量 v25 的持续推理帧率和端到端延迟，最后用真实厨房场景验证传感器、视觉报警和阀门联动。

## 模型选型与离线结果

下表按宽 × 高标注输入尺寸。各版本使用同一套 310 张独立测试图，F1 和误报图数按置信度阈值 0.25 统计。误报列只统计 180 张无火或纯烟图片中出现火焰误检的图片数。

| 模型 | 输入尺寸 | AP50 | F1@0.25 | 误报图数 | 用途 |
|---|---|---:|---:|---:|---|
| [v25 YOLO11n](model_work/docs/M5_V25_RECT384_V8N_VS_YOLO11N_REPORT_20261220.md) | 640×384 | **0.4652** | **0.5390** | **12/180** | 性能分支首选，KModel 3.06 MB |
| [v24_last](model_work/docs/M4_V24_WEAK_FLAME_AND_384X640_REPORT_20261220.md) | 640×640 | 0.4419 | 0.4887 | 25/180 | 旧接口兼容候选，KModel 6.04 MB |
| v24_last 矩形版 | 640×384 | 0.4355 | 0.5033 | 23/180 | 上一版性能对照 |
| [v22_last](model_work/docs/M2_V22_KITCHEN_HARDNEG_REPORT_20261220.md) | 640×640 | 0.4048 | 0.4856 | 25/180 | 旧接口回滚基线 |

**部署前先核对模型接口**。v25 使用 `native1_640x384`，输出形状为 `[1,5,5040]`，需要配套的预处理和解码逻辑。旧版视觉程序使用 `vendor80`，不能直接用 v25 替换原有的 `last640.kmodel`。参见[接口与低帧率预警说明](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/blob/codex/board-monitor-0.1.0/docs/V22_6FPS_GUARD_AND_640X384_ABI_20261220.md)。

v25 在锅底蓝焰视频中检出火焰的帧数从 v24 矩形版的 189/469 提升到 340/469，暗灶内微弱的紫焰仍会漏检。当前主模型只检测火焰。[v23 火焰与烟雾双类原型](model_work/docs/M3_V23_DUAL_PROTOTYPE_REPORT_20261220.md) 在反光场景中误报较多，仅供联调参考。

### 视频报警回放

监控分支在主机上运行 ONNX 模型，对每段视频固定灶台区域（ROI），按 6 FPS 采样，置信度阈值为 0.25。三个版本在其余 8 段视频中均未触发 `WARNING`，铁板烧视频的结果如下。

| 指标 | v22 | v24 矩形版 | v25 YOLO11n |
|---|---:|---:|---:|
| 从视频开始到首次 WARNING | 4.838 s | 4.505 s | 3.670 s |
| 处于 WARNING 的采样帧数 | 5 | 8 | 16 |

6 FPS 是回放采样率。首次预警时间从视频开头计算，不能据此推算实体 K230 的推理速度或从起火到告警的延迟。逐视频结果见监控分支本地提交 `08ed026` 的 `handoff/FROM_GPT_004_STATUS.md`。

## 板端原型与验证状态

| 能力 | 当前实现 | 验证范围 |
|---|---|---|
| 摄像头火焰检测 | 历史视觉 ELF 搭配早期 640×640 KModel，摄像头画面可叠加检测框 | 仅旧版有实屏记录，v25 尚未完成实机验收 |
| 环境采集 | SHT31 温湿度、BMP280 温度/气压、SSD1306 OLED | 已有实机记录；OLED 刷新故障不再直接终止采样循环 |
| 气体与火焰输入 | ADS1115 `0x49`，AIN2 接 MQ-2、AIN1 接火焰模块；输出 mV | 队友报告 MQ-2 实测响应；火焰模块尚无可用火焰响应 |
| 实时面板与数据页 | KEY1 面板、KEY2 数据页读取 v1/v2 状态；桥接每 0.5 s 刷新，历史保留约 20 分钟 | 旧 KEY2 有重启及切换确认；新增显示见队友 PR 记录，未在此次整合中复验 |
| 阀门联动 | 气体、火焰、温度阈值及温升判断；迟滞；D2/pad 63 继电器控制 | 队友报告约 12 s 阀门行程、断电自关和温度联动；未完成系统故障验收 |
| WiFi | 2.4 GHz 连接、扫描、诊断与开机启动 | 队友报告可 ping 公网；MQTT 与远程告警尚未实现闭环 |

历史板端功能与数据来源见 [气体、阀门与联网整合记录](docs/GAS_VALVE_WIFI_INTEGRATION_20261027.md)。历史结果按记录日期理解，不代表当前设备已重新验收。

## 数据与控制链

下图对应当前分支的板端程序。监控分支另有 [VIS2 视觉事件与融合接入方案](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/blob/codex/board-monitor-0.1.0/docs/BRANCH_MERGE_AND_VIS2_INTEGRATION_PLAN_20261219.md)，两条路径尚未完成联合验收。

```text
MQ-2 / 火焰模块 → ADS1115 ┐
SHT31 / BMP280 ──────────┴→ Linux 采样日志 → status_bridge（v2）
                                            ├→ RT-Smart KEY1 面板 / KEY2 数据页
                                            └→ fire_guard → 继电器 → 常闭阀门
摄像头 → KModel / 视觉 ELF → 检测框显示（尚未接入上述关阀判断）
```

阀门默认气体关断门限为 **650 mV**、恢复门限为 **490 mV**；温度达到 **60℃** 或约 **30 s 升高 8℃** 也触发关断。读数满足恢复条件后会自动重新开阀。配置见 [srtp_fireguard.conf](src/key_controls/srtp_fireguard.conf)，实际判断见 [fire_guard.sh](src/key_controls/fire_guard.sh)。这些是当前原型参数，尚无标准气体浓度标定。

## 从这里开始

```sh
git clone https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian.git
cd SRTP-K230-Fire-Guardian
git switch codex/vision-resume-20261028
```

上面的命令进入视觉开发分支。已有克隆可先执行 `git fetch origin`，再按任务选择分支。12 月的工作分布在三个开发分支中，尚未全部合入 `main`。

| 任务 | 分支 | 入口 |
|---|---|---|
| 训练与评估 | `codex/vision-resume-20261028` | [v25 数据构建](model_work/src/build_fire_dataset_v25_20261220.py)、[双架构训练](model_work/src/train_v25_rect384_race_20261220.py) |
| Windows 调试台与融合报警 | `codex/board-monitor-0.1.0` | [调试台说明](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/blob/codex/board-monitor-0.1.0/tools/board_monitor/README.md)、[融合判断代码](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/blob/codex/board-monitor-0.1.0/src/key_controls/fusion_guard.py) |
| 摄像头与硬件故障排查 | `codex/k230-recording-demo-20261125` | [K230 调试日志](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/blob/codex/k230-recording-demo-20261125/docs/K230_BOARD_RECOVERY_20261203.md) |

### 文档导航

| 内容 | 入口 |
|---|---|
| 板端基础功能整合、阈值与已知问题 | [2026-10-27 整合记录](docs/GAS_VALVE_WIFI_INTEGRATION_20261027.md) |
| 传感器接法及构建 | [sensor_mvp](src/sensor_mvp/README.md) |
| 按键、阀门、WiFi 与自启脚本 | [key_controls](src/key_controls/README.md) |
| 面板与数据页 | [board_ui_overlay](src/board_ui_overlay/README.md) |
| Windows 大核构建 | [Zig + LLD 构建说明](tools/rt_smart/README.md)；脚本仍需配置本机 SDK 路径 |
| 历史板端基线与完整哈希 | [板端基线](docs/BOARD_BASELINE.md)、[9 月交接](docs/BOARD_HANDOFF_20260930.md) |
| KEY2 修复与永久启动 | [实机记录](model_work/docs/KEY2_CONNECTOR_CANDIDATE_20260930.md) |
| 模型进展与可运行入口 | [项目状态](docs/STATUS.md)、[电脑端复现](docs/REPRODUCE_PC.md) |
| 融合方案与项目路线 | [事件融合计划](docs/BOARD_EVENT_FUSION_PLAN_20261001.md)、[路线](docs/ROADMAP.md) |
| 数据、训练、失败实验 | [模型总报告](model_work/docs/MODEL_TEST_AND_TRAINING_REPORT_20260927.md)、[完整阶段状态](docs/STATUS.md) |
| 第三方资料与许可 | [参考资料](references/README.md)、[第三方说明](THIRD_PARTY_NOTICES.md) |

<details>
<summary>早期模型实验与数据来源</summary>

- [12 月 19 日 · M0 板端预处理与量化基线](model_work/docs/M0_BOARD_PARITY_AND_PTQ_BASELINE_20261219.md)
- [12 月 19 日 · M1 训练集与独立测试集划分](model_work/docs/M1_DATASET_V21_AND_HOLDOUT_REPORT_20261219.md)
- [12 月 19 日 · M2 YOLOv8n v21 旧接口模型](model_work/docs/M2_YOLOV8N_V21_DROPIN_REPORT_20261219.md)
- [11 月 18 日 · GC Kitchen 上游数据审查](model_work/docs/GC_KITCHEN_UPSTREAM_AUDIT_20261118.md)
- [11 月 18 日 · 厨房图片来源复核（第六批）](model_work/docs/KITCHEN_CONTEXT_QUEUE6_RESULTS_20261118.md)
- [11 月 17 日 · 厨房图片来源复核（第五批）](model_work/docs/KITCHEN_CONTEXT_QUEUE5_RESULTS_20261117.md)
- [11 月 17 日 · v30 分类梯度投影实验](model_work/docs/FIRE_CLASSIFICATION_PROJECTION_V30_RESULTS_20261117.md)
- [11 月 17 日 · v29 梯度分析](model_work/docs/FIRE_RETENTION_GRADIENT_V29_RESULTS_20261117.md)
- [11 月 17 日 · v29 正例保持诊断](model_work/docs/FIRE_RETENTION_MASS_DIAGNOSTIC_V29_RESULTS_20261117.md)
- [11 月 17 日 · v29 教师模型训练样本核对](model_work/docs/FIRE_TEACHER_MEMBERSHIP_V29_RESULTS_20261117.md)
- [11 月 17 日 · v26 原生分辨率实验](model_work/docs/FIRE_NATIVE_V26_RESULTS_20261117.md)
- [10 月 28 日 · 视觉模型交接](model_work/docs/VISION_HANDOFF_20261028.md)

</details>

## 已知限制

- 阀门判断尚未使用摄像头检测框，正常灶火与异常火情的完整事件融合未验收。
- 火焰模块已接入 ADC，但当前配置注明其对火焰尚无可用响应；通道有电压不等于探火成功。
- 当前守护仅在气体、火焰、温度三路全部无效时执行无数据策略；单路失效和状态桥接停止更新尚无完整保护。
- MQ-2 大屏的 0～100% 为 250～500 mV 的相对刻度，OLED 报警门限为 500 mV，与阀门 650 mV 门限尚未统一；不是 ppm 或 %LEL。
- 离线回放使用逐视频预设的 ROI，换厨房或移动摄像头后的区域适配和报警可靠性仍需验证。
- KEY1 检测框覆盖面板的问题没有新的关闭证据；长时稳定性、执行器位置反馈、MQTT 闭环仍待补测。

## 源码与运行产物

`src/` 保存板端代码；`model_work/src/` 保存电脑端数据处理、训练、诊断与回放脚本；`model_work/docs/` 和 `docs/` 保存实验与交接记录；`tools/` 保存检查及构建工具。

**仓库不包含权重、KModel、ELF、固件备份和原视频**。 新克隆需按对应记录准备产物。历史视觉 ELF 缺少同源源码，`src/kitchen_fire_yolov8/` 不是已经复现摄像兼容性的正式视觉源码；编译成功不等于可直接替换已验收程序。接手设备先读回现有产物并核对哈希，历史身份见板端基线。

## 验证

```sh
python -B tools/check_public_repo.py
python -B tools/check_key1_draw_path.py --self-test
python -B -m unittest discover -s model_work/src -p 'test_*.py' -v
```

阀门逻辑另附 [19 例判据测试](src/key_controls/test_fire_guard.sh) 和 [5 例温升计算测试](src/key_controls/test_temp_rise.sh)。两者使用模拟输入，不能替代实机验收；测试脚本的路径适配方法见整合记录。

## Contributors

| 贡献者 | 工作 |
|---|---|
| [@1nuoiscute](https://github.com/1nuoiscute) | 项目维护、视觉模型实验、板端整合与研究记录 |
| [@rqw1425](https://github.com/rqw1425) | [PR #2](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/pull/2)：ADS1115 气体/火焰采集、阀门联动、WiFi、自启与 Windows RT-Smart 构建工具 |

完整提交贡献见 [GitHub Contributors](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/graphs/contributors)。
