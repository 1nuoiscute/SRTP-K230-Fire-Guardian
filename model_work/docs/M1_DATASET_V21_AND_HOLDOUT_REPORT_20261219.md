# Stage M1 报告：本地数据重构（v21 + 板端对齐视图）与封存独立测试集 v1（2026-12-19）

> 所有操作严格只读源数据集，未修改历史 `v20`、`legacy`、`D-Fire` 原件，未解码或触碰 4 张历史预留图（仅按原始字节校验 SHA-256）。

---

## 1. 本地全量资产审计摘要

审计脚本：[audit_local_fire_sources_20261219.py](../src/audit_local_fire_sources_20261219.py)  
机读汇总：`model_work/out/m1_local_audit_20261219/audit_summary.json`

对本地 `D:/SRTP_Datasets/dfire_kaggle_v1_20261002/raw/data` 共 **21,527** 张图片完成全量标签与序列前缀审计（耗时 36.1 s）：

- **类别契约确认**：D-Fire 原标签为 `0 = smoke, 1 = fire`（与本项目单类 `0 = fire` 相反；构建 v21 与独立集时已显式只提取原 class 1 映射为本项目 class 0，原 class 0 烟雾框不混入火焰正例）。
- **合法条目**：21,278 张标签合法；249 张存在坐标越界或非法边界，全部剔除。
- **三大天然隔离来源家族**：

| D-Fire 来源前缀 | `fire_only` | `fire_and_smoke` | `smoke_only` | `empty` | 异常标签 | 在 M1 中的角色 |
|---|---:|---:|---:|---:|---:|---|
| `WEB` | 512 | 3,518 | 2,888 | 4,658 | 231 | 开发池（按 dHash 隔离切分入 `v21 train` 与 `val_clean`） |
| `AoF` | 520 | 800 | 2,035 | 5,014 | 15 | 开发池（按 dHash 隔离切分入 `v21 train` 与 `val_clean`） |
| `PublicDataset` | 121 | 147 | 899 | 166 | 3 | **独占用于封存独立测试集 `fire_independent_holdout_v1`**（永不进入训练或验证） |

---

## 2. 针对历史 v20 四大缺陷的数据治理升级

构建脚本：[build_fire_dataset_v21_20261219.py](../src/build_fire_dataset_v21_20261219.py)（4 项单测通过）  
板端视图脚本：[build_board_top_train_view_20261219.py](../src/build_board_top_train_view_20261219.py)（2 项单测通过）  
独立复核脚本：[verify_m1_datasets_20261219.py](../src/verify_m1_datasets_20261219.py)（**PASS**）

| 历史 v20 缺陷 | v21（2026-12-19）治理措施 | 实际结果 |
|---|---|---|
| 户外大火 `generic_fire` 占比 55%（795/1445）淹没厨房场景 | 通过 64-bit dHash 贪心多样性降采样（帧间汉明距离 ≥ 9） | 降至 **250** 张多样性场景（占比降至 14.8%） |
| 10–24 张蓝焰/厨房图暴力 8×–12× 过采样导致 YOLOv8n 死记硬背 | 严格设置权重上限 **`≤ 3×`**（核心厨房/蓝焰 2–3×，其余 1×） | 权重分布 `{1: 1424, 2: 228, 3: 34}`，最大权重严格 = 3 |
| 缺少多源中小尺度火焰与干净无火难负例 | 从 D-Fire `AoF` + `WEB` 中按中小火焰框（面积 ≤ 35%、最小边 ≥ 10 px）与 dHash 去重补强 | 新增 **501** 张多样火焰 + **285** 张无火负例；总负例占比 **39.5%**（666/1686） |
| 板端 `single_owner_vision.cc` 顶部对齐 `114` 填充与居中训练失配（M0 实测 `ks_flame` F1 暴跌 0.327） | 为全部 1,181 张非方形训练图确定性生成 `640×640` 顶部对齐 `114` 填充视图并解析变换 YOLO 框 | 形成 `train_board_aligned.txt`（**2,947** 混合条目），使模型在 `close_mosaic` 阶段直面真实 K230 摄像头构图 |

---

## 3. 生成的数据集规模与独立磁盘复核结果

产物根目录：
- 开发训练与干净验证集：`D:/SRTP_Datasets/fire_kitchen_v21_20261219`
- 封存独立测试集：`D:/SRTP_Datasets/fire_independent_holdout_v1_20261219`

### 3.1 规模统计

| 数据集 / 划分 | 唯一图片 | 加权条目 | 正例图 | 负例图 | 火焰框总数 | 用途边界 |
|---|---:|---:|---:|---:|---:|---|
| `v21 / train`（原图） | 1,686 | 1,982 | 1,020 | 666 | 2,329 | 训练集原图基础 |
| `v21 / train_board_top`（板端对齐视图） | 1,181 | — | — | — | 1,644 | 仅由 `train` 非方形图派生，混合后 `train_board_aligned.txt` 共 **2,947** 条 |
| `v21 / val_clean` | 200 | — | 110 | 90 | 292 | 开发期早停与检查点选择（与 `train` 严格零泄漏） |
| **`fire_independent_holdout_v1`（SEALED）** | **310** | — | **130** | **180**（100 空背景 + 80 仅烟无火） | **238** | **封存独立测试集：仅在 M2 冻结最终模型后做一次性客观验收** |

### 3.2 训练来源组成（`v21 / train` 1,686 唯一图）

- **真实厨房/灶台与审核源（650 图）**：`ks_flame` 184、`kitchen_stove_fire` 44、`reviewed_old_video` 24、`commons_reviewed` 10、`teammate_review` 10、`context_queue3` 7、`context_queue4` 7、`nofire_real_indoor` 153、`object_pan` 200、`sticker_hard_negative_crop` 10、`food_hard_negative_crop` 1。
- **降采样通用火源（250 图）**：`generic_fire` 250（去重自 795）。
- **本地 D-Fire 精选补强（786 图）**：`dfire_web_fire_and_smoke` 397、`dfire_web_fire_only` 53、`dfire_aof_fire_and_smoke` 38、`dfire_aof_fire_only` 13、`dfire_web_empty` 150、`dfire_aof_empty` 135。

### 3.3 独立零泄漏复核（`independent_verification.json`）

| 交叉核验对 | Exact SHA 重叠 | dHash ≤ 10 近重复 | 结果 |
|---|---:|---:|---|
| `train` vs `val_clean` | 0 | 0 | **PASS** |
| `train` vs `sealed_holdout` | 0 | 0 | **PASS** |
| `val_clean` vs `sealed_holdout` | 0 | 0 | **PASS** |
| `legacy (val+test 529)` vs `sealed_holdout` | 0 | 0 | **PASS** |
| `legacy (val+test 529)` vs `val_clean` | 0 | 0 | **PASS** |
| 4 张历史预留图命中数 | 0 | — | **PASS** |
