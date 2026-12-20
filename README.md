# SRTP K230 Fire Guardian｜边缘视觉火情检测与多传感器融合

**2026-12-20 视觉模型 `v25` 原生 `384×640` 训练与 `YOLOv8n vs YOLO11n` 架构赛马（`YOLO11n` 完胜）：**在死守 `v22` 466 张厨房难负例基础上，新增逐图网格核验锅底/大锅蓝焰（7）、暗灶弱紫焰合成（44）、远景锅底小蓝焰合成（36）、电磁炉红光/蓝灯蒸汽壶/未点火灶/发光烤箱难负例（33），并下调商用空锅负例权重，构建零泄漏原生 `640×384` 数据集 `fire_kitchen_v25_20261220`（2,053 唯一图，`ALL_ZERO` 泄漏）。两阶段原生 `384×640`（Stage 1 马赛克 + Stage 2 `rect=True`）同台实测，**`v25_yolo11n`（`C3k2+C2PSA` 注意力，2.58M 参数，KModel 仅 `3.06 MB`，SHA `baf99b06...`）全面击败同数据 `v25_yolov8n` 并创全项新纪录**：310 图封存独立集 **`AP50 = 0.4652`**（较旧版 **+120.1%**）、**`F1@0.25 = 0.5390`**、无火+纯烟误报**减半至 `12/180`**；未见 `wok_sunsep` 远景蓝焰从 `v24_384` 的 `189` 暴涨至 **`340/469`**（+72 帧反超 `v22`）、`heater` 微弱蓝火芯 **`417/445`**（历史最高）、`gimbaled` 仅 `2/838`、`rice` `0/212`；GPT `wok` 2× 裁剪 `tongue` 升至 **`6/18` (@0.25) / `7/18` (@0.15)**；3,819 帧融合台（30/6 FPS 全 8 档）`0` 越界/`0` WARNING，`teppanyaki` 6 FPS 稳触发 `WARNING=16`；25 图 WSL `nncase.Simulator` 对齐 `blue5` `0.8000 / 0.8889` 零掉点、`val_clean10` `AP50=0.7982 / bestF1=0.8000 / eFP=0/4`，单图耗时 `18.78 s`（仅比 `YOLOv8n 384` 慢 3.5%，比 `640` 快 **1.36×**），发布包已通过 GPT `verify_dropin_bundle.py --abi native1_640x384` 校验 `PASS`。推荐以 **`v25_yolo11n 384×640`** 升级为性能分支首选模型，老接口零代码 `640×640 Drop-in` 保持 `v24_last`。详见 [v25 双架构赛马报告](model_work/docs/M5_V25_RECT384_V8N_VS_YOLO11N_REPORT_20261220.md)。

**2026-12-20 视觉模型 `v24_last` 弱火补强与 `384×640` 双 ABI KModel 交付：**死守 `v22` 全部 466 张人工审核厨房难负例，新增逐图核验的家用燃气灶蓝紫焰（19）、贴锅火舌（17）、暗灶弱紫焰合成（44）与商用锅无火负例（20），构建零泄漏 `fire_kitchen_v24_20261220`（1,991 唯一图 / 3,793 条目，`ALL_ZERO` 泄漏）。冻结单类 **`v24_last`（Epoch 39）** 并同步产出双 ABI KModel：① **`640×640 vendor80` Drop-in**（`last640.kmodel`, `6.04 MB`, SHA `04b9ba7a...`，零代码替换现有板端 ELF，79 零通道 `0.0`）；② **`384×640 native1 [1,5,5040]` Fast ABI**（`3.33 MB`, **-44.8%**, SHA `e9a3cf96...`，针对 200/400 MHz 降频板消除 256 行灰边卷积 `-40% FLOPs` 且输出张量 `2.82 MB → 0.10 MB/帧` `-96.4%`）。核心验收：310 图封存独立集 `board_top` `AP50` 跃升至 **`0.4419`**（较 `v22` `+0.0371`、较旧版 **`+109.0%`**），`384×640` 首个在 0.25 阈值突破 **`F1=0.5033`**（`eFP=23/180`）；未见 `gimbaled.webm` 误框压至 **`0/838`**（绝对零误报），`heater_ignition.ogv` 微弱蓝色火芯大涨至 **`416/445`（+94 帧）**，`wok_sunsep` 首次打破暗灶膛弱紫焰 `0/30` 零蛋（`1/30@0.25`, `2/30@0.15`，同时诚实记录远景后灶蓝焰帧数 `268 → 178/189` 权衡）；GPT 3,819 帧融合台全 8 阈值 `0` 越界/`0` WARNING；25 图 WSL `nncase.Simulator` 对齐全部无火 `0/11` 零误报，均值分差 `0.0068–0.0149`，且 `384×640` 仿真提速 **1.53×**。详见 [v24 双 ABI 交付报告](model_work/docs/M4_V24_WEAK_FLAME_AND_384X640_REPORT_20261220.md)。

**2026-12-20 视觉模型 `v23_dual` 双类原型与门控复盘：**完整打通 `vendor80` 双类（`ch7=fire, ch8=smoke`，78 零通道 `0.0`）→ WSL `nncase 2.9.0` 量化编译 → Simulator 对齐全链路（`blue5` 仿真 `AP50=0.8000/F1=0.8889` 零掉点，310 图封存独立集首次获得 `SMOKE AP50=0.2931/F1@0.25=0.3986`）；但未见视频肉眼复核发现双任务容量竞争与商用灶图复权致 `fire` 退化（`gimbaled` 误报反弹至 `332/838`、`wok_sunsep` 蓝焰由 `268` 降至 `27/469` 且背墙反光误报 `smoke`）。按严格门控**不晋升默认版**，`v23_dual` 仅作双类原型供联调参考。详见 [v23 双类原型复盘](model_work/docs/M3_V23_DUAL_PROTOTYPE_REPORT_20261220.md)。

**2026-12-20 视觉模型 `v22` 真实厨房难负例强化与默认 Drop-in 交付：**针对 `v21_polish` 在未见船载灶台视频 `gimbaled.webm` 上误框不锈钢水壶/蓝塑料把手/大锅反光的问题，从官方 COCO 2017 `val2017` 与本地无火视频挖掘并人工逐页审核 466 张真实厨房负例，重组零泄漏 `fire_kitchen_v22_20261219`（`object_pan` 200→15、删 9 张全图粗框、负例 46.5%），完成 80 轮 RTX 5060 训练与 WSL `nncase 2.9.0` 分层 200 图 `NoClip` 量化编译（`last640.kmodel` SHA `ea58a3f3...`，40 图 Simulator 均值分差 `0.0065–0.0089`，79 零通道 `0.0`）。逐帧肉眼核验：`gimbaled.webm` 误框从 `660/838` 压降至 **`1/838`（-99.85%）**（同时诚实保留锅底 ~10px 遮挡蓝焰窄缝两版均未检出的边界）；未见 `heater_ignition.ogv` 真实蓝焰命中反升至 **`322/445`（+17 帧，F380 成功锁定极小蓝色长明火芯）**；310 图封存独立集 `board_top` `AP50` 升至 **`0.4048`**（+91.5% vs 旧版）、`F1@0.25` 升至 **`0.4856`**、无火+纯烟误报再降至 **`25/180`**；GPT 3,819 帧融合台 `0.15..0.50` 全 8 阈值 `0` 越界/`0` WARNING。详见 [v22 验收报告](model_work/docs/M2_V22_KITCHEN_HARDNEG_REPORT_20261220.md)。

**2026-12-19 视觉模型 M0/M1/M2 与 Drop-in 基线：**定位到 K230 实板 `board_top` 顶部对齐 `114` 填充前处理域差（旧 `last640` 在 `ks_flame` 上 F1 从 `0.852` 骤降至 `0.525`）与旧 PTQ 拉伸校准失配；重构零泄漏 `v21` 训练集与 310 图 `PublicDataset` 封存独立测试集，完成 `YOLOv8n v21_polish` 训练与 WSL `nncase 2.9.0` 分层 200 图 `NoClip` 量化编译（40 图仿真平均分差 `0.0040–0.0079`，79 零通道 `0.0`）。详见 [M0 报告](model_work/docs/M0_BOARD_PARITY_AND_PTQ_BASELINE_20261219.md)、[M1 报告](model_work/docs/M1_DATASET_V21_AND_HOLDOUT_REPORT_20261219.md)、[M2 交付报告](model_work/docs/M2_YOLOV8N_V21_DROPIN_REPORT_20261219.md)。

2026-11-18 上游增量线索：gc_kitchen主页面已列2006图片/6版本，v6导出5346增强图；尚未取得导出，不将数量差当新厨房。已冻结旧v2全部1848图/标签和划分，下一步优先比对实际增量。[审查与接续协议](model_work/docs/GC_KITCHEN_UPSTREAM_AUDIT_20261118.md)。

2026-11-18 替代来源：已获取并审核2张tOrange原照，鱼汤无明确可见火焰、露营锅炉头细节不确定，同作者组整体暂缓。1445 TRAIN无精确重复；本轮0标签/0预测/0训练，弱蓝焰缺口继续保留。[来源与实际审核](model_work/docs/KITCHEN_CONTEXT_QUEUE6_RESULTS_20261118.md)。

2026-11-18 数据与新来源：完成TRAIN1445图盘点、固定121图/21页无预测审核；文件无精确重复但存在相关场景集中。新来源筛查10条，取得并审核2图，开发人工标签1橙焰/1无可见火焰；四份权重8次诊断均出现生菜区域误检，大锅油图均0框。4张额外候选图片服务持续HTTP429，尚未查看。弱蓝焰缺口未补齐，无新训练或默认模型替换；296项测试通过。[本轮证据](model_work/docs/KITCHEN_CONTEXT_QUEUE5_RESULTS_20261117.md)。

2026-11-17 V30完成：分类梯度投影正式6轮/1812更新、5220新预测、27配置计数审计和18页实际复核全部完成。1191次投影生效，但蓝焰仍3/5、紧框F1=.7143，背景组有框图由V29的7增至10/11，视频7无框49→52/53；仅保留研究对照，默认v16/v18不变。285项测试通过。[完整结果](model_work/docs/FIRE_CLASSIFICATION_PROJECTION_V30_RESULTS_20261117.md)。

2026-11-17 梯度定位：v29首轮302批增强输入精确重建，固定9批/65次图像使用完成在线终态诊断。8个有保持目标批次中5个总梯度、7个几何梯度有方向冲突；两批蓝焰均有教师框支持。仅是局部研究证据，无优化器更新或新模型收益声明，默认v16/v18保持。277项测试通过。[完整诊断](model_work/docs/FIRE_RETENTION_GRADIENT_V29_RESULTS_20261117.md)。

2026-11-17 接续推进：v29按教师实际训练身份补齐75张保持正例，恢复重放完成6轮/1812次更新、5220次新预测及14页实际复核。两次正式尝试共3624次调用，失败现场保留。640紧框F1=.7143、蓝焰3/5，室内有框图由v28的9降至6/7，但丢失部分可见蓝焰框，保留研究对照；默认v16演示/v18定位开发。后续固定12图归一化诊断完成，无训练；不支持蓝焰保持被普遍压低的猜想，暂不据此启动新训练。271项测试通过。[诊断结果](model_work/docs/FIRE_RETENTION_MASS_DIAGNOSTIC_V29_RESULTS_20261117.md)。 [完整结果](model_work/docs/FIRE_TEACHER_MEMBERSHIP_V29_RESULTS_20261117.md)。

**2026-11-17 模型推进：**v26原生960训练完成6轮/1812次更新，best/last在640/960对1305输入完成5220次新预测、26页实际复核及独立审计。best@640旧室内背景有框图15→5、视频7无框帧63→45，但蓝焰定位4/5→3/5且有两张橙焰漏检；减少的背景响应多为相关场景。v26仅作研究对照，保留v16演示/v18定位开发。253项本机测试通过，无新独立厨房或上板验收。 [完整结果](model_work/docs/FIRE_NATIVE_V26_RESULTS_20261117.md)。

**2026-10-28 模型推进：**完成火焰 v21（12 轮）及烟雾扩充 v5、后段特征 v6（各 40 轮）的训练与固定对照。v21 紧框收益伴随误检代价，保留 v16 演示/v18 开发；新增 v6 last 独立烟雾网络开发候选，旧双头仍保留 v4。均为已曝光开发反馈，未完成独立测试或上板。[本轮记录](docs/VISION_RESUME_20261028.md)｜[交接](model_work/docs/VISION_HANDOFF_20261028.md)。

基于 **K230 + RT-Thread Smart / Linux** 的厨房火情检测研究原型，结合摄像头火焰检测、环境传感器、板端显示与阀门联动。项目公开源码、实验记录和已知问题。

**2026-10-27 更新：** 整合 [PR #2](https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian/pull/2) 的 ADS1115 气体/火焰采集、OLED 与大屏显示、阀门联锁、WiFi 及开机启动脚本。电脑端模型记录与本次板端代码统一收录到 `main`，接手时从默认分支开始。

## 当前能力与验证状态

| 能力 | 当前实现 | 验证范围 |
|---|---|---|
| 摄像头火焰检测 | 早期四类映射 640 KModel + 历史视觉 ELF，板端摄像头画框 | 已有历史实屏证据；跨厨房可靠性仍未验收 |
| 环境采集 | SHT31 温湿度、BMP280 温度/气压、SSD1306 OLED | 已有实机记录；OLED 刷新故障不再直接终止采样循环 |
| 气体与火焰输入 | ADS1115 `0x49`，AIN2 接 MQ-2、AIN1 接火焰模块；输出 mV | 队友报告 MQ-2 实测响应；火焰模块尚无可用火焰响应 |
| 实时面板与数据页 | KEY1 面板、KEY2 数据页读取 v1/v2 状态；桥接每 0.5 s 刷新，历史保留约 20 分钟 | 旧 KEY2 有重启及切换确认；新增显示见队友 PR 记录，未在此次整合中复验 |
| 阀门联动 | 气体、火焰、温度阈值及温升判断；迟滞；D2/pad 63 继电器控制 | 队友报告约 12 s 阀门行程、断电自关和温度联动；未完成系统故障验收 |
| WiFi | 2.4 GHz 连接、扫描、诊断与开机启动 | 队友报告可 ping 公网；MQTT 与远程告警尚未实现闭环 |
| 电脑端模型 | v16 best 演示、v18 last 定位开发；v21 正式对照完成；烟雾新增 v6 last 独立网络开发候选 | 2026-10-28 恢复推进；均为开发反馈，新权重尚未上板 |

本次进展与数据来源见 [气体、阀门与联网整合记录](docs/GAS_VALVE_WIFI_INTEGRATION_20261027.md)。历史结果按记录日期理解，不代表当前设备已重新验收。

## 数据与控制链

```text
MQ-2 / 火焰模块 → ADS1115 ┐
SHT31 / BMP280 ──────────┴→ Linux 采样日志 → status_bridge（v2）
                                            ├→ RT-Smart KEY1 面板 / KEY2 数据页
                                            └→ fire_guard → 继电器 → 常闭阀门
摄像头 → KModel / 视觉 ELF → 检测框显示（尚未接入上述关阀判断）
```

阀门默认气体关断门限为 **650 mV**、恢复门限为 **490 mV**；温度达到 **60℃** 或约 **30 s 升高 8℃**也触发关断。读数满足恢复条件后会自动重新开阀。配置见 [srtp_fireguard.conf](src/key_controls/srtp_fireguard.conf)，实际判断见 [fire_guard.sh](src/key_controls/fire_guard.sh)。这些是当前原型参数，尚无标准气体浓度标定。

## 从这里开始

```sh
git clone https://github.com/1nuoiscute/SRTP-K230-Fire-Guardian.git
cd SRTP-K230-Fire-Guardian
git switch main
```

已有克隆可执行 `git fetch origin`，确认工作区改动后使用 `git switch main`、`git pull --ff-only origin main`。`codex/pc-model-20261002` 保留为开发分支。

| 内容 | 入口 |
|---|---|
| 最新板端整合、阈值与已知问题 | [2026-10-27 整合记录](docs/GAS_VALVE_WIFI_INTEGRATION_20261027.md) |
| 传感器接法及构建 | [sensor_mvp](src/sensor_mvp/README.md) |
| 按键、阀门、WiFi 与自启脚本 | [key_controls](src/key_controls/README.md) |
| 面板与数据页 | [board_ui_overlay](src/board_ui_overlay/README.md) |
| Windows 上位机 | K230 调试台（见分支 `codex/board-monitor-0.1.0` 下 `tools/board_monitor/`），USB 状态监测、视觉调试与会话回放 |
| Windows 大核构建 | [Zig + LLD 构建说明](tools/rt_smart/README.md)；脚本仍需配置本机 SDK 路径 |
| 历史板端基线与完整哈希 | [板端基线](docs/BOARD_BASELINE.md)、[9 月交接](docs/BOARD_HANDOFF_20260930.md) |
| KEY2 修复与永久启动 | [实机记录](model_work/docs/KEY2_CONNECTOR_CANDIDATE_20260930.md) |
| 模型进展与可运行入口 | [项目状态](docs/STATUS.md)、[电脑端复现](docs/REPRODUCE_PC.md) |
| 当前电脑端候选 | [v16 演示](model_work/docs/SCRATCH_SEMANTIC_V16_20261003.md)、[v18 定位开发](model_work/docs/FROZEN_FLAME_HEAD_V18_20261003.md)、[v21 正式结果](model_work/docs/KITCHEN_PARTIAL_FEATURES_V21_RESULTS_20261028.md)、[烟雾 v5/v6](model_work/docs/SMOKE_EXTENSION_V5_V6_RESULTS_20261028.md) |
| 融合方案与项目路线 | [事件融合计划](docs/BOARD_EVENT_FUSION_PLAN_20261001.md)、[路线](docs/ROADMAP.md) |
| 数据、训练、失败实验 | [模型总报告](model_work/docs/MODEL_TEST_AND_TRAINING_REPORT_20260927.md)、[完整阶段状态](docs/STATUS.md) |
| 第三方资料与许可 | [参考资料](references/README.md)、[第三方说明](THIRD_PARTY_NOTICES.md) |

## 已知限制

- 阀门判断尚未使用摄像头检测框，正常灶火与异常火情的完整事件融合未验收。
- 火焰模块已接入 ADC，但当前配置注明其对火焰尚无可用响应；通道有电压不等于探火成功。
- 当前守护仅在气体、火焰、温度三路全部无效时执行无数据策略；单路失效和状态桥接停止更新尚无完整保护。
- MQ-2 大屏的 0～100% 为 250～500 mV 的相对刻度，OLED 报警门限为 500 mV，与阀门 650 mV 门限尚未统一；不是 ppm 或 %LEL。
- 电脑端候选仍有蓝焰漏检、锅体大框和非火对象误检；未通过独立跨厨房、完整事件或新权重上板验收。板端 ROI 选区尚未实现。
- KEY1 检测框覆盖面板的问题没有新的关闭证据；长时稳定性、执行器位置反馈、MQTT 闭环仍待补测。

## 源码与运行产物

`src/` 保存板端代码；`model_work/src/` 保存电脑端数据处理、训练、诊断与回放脚本；`model_work/docs/` 和 `docs/` 保存实验与交接记录；`tools/` 保存检查及构建工具。

**仓库不包含权重、KModel、ELF、固件备份和原视频。** 新克隆需按对应记录准备产物。历史视觉 ELF 缺少同源源码，`src/kitchen_fire_yolov8/` 不是已经复现摄像兼容性的正式视觉源码；编译成功不等于可直接替换已验收程序。接手设备先读回现有产物并核对哈希，历史身份见板端基线。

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
