# YOLOv8n 数据审计报告（2026-11-20）

**审计对象**：`D:/SRTP_Datasets/fire_kitchen_source_v20_20261003`（已批准单类 fire 训练集）与 `D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927` 的 val（243 图）/ legacy test（286 图）。

**审计性质**：只读。脚本不修改任何原始数据、标签或划分；四张历史预留图仅按字节计算 SHA-256，未用 PIL 解码、未预测、未训练、未调参。

**脚本**：`model_work/src/audit_yolov8n_data_20261120.py`  
**输出**：`model_work/out/yolov8n_data_audit_20261120/audit.json`（完整机读结果）、本报告。

## 0. 结论摘要

| 项目 | 结果 |
|---|---|
| build_manifest.json SHA-256 | `15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa` — **PASS**（期望 `15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa`） |
| manifest 逐文件图片/标签哈希 | 全部通过（lineage 1445 + validation 243） |
| train.txt 加权条目 | 2409 行 / 1445 唯一图；Counter={1: 1297, 2: 2, 3: 24, 4: 8, 8: 91, 12: 23}；weight 不一致 0 |
| data.yaml | nc=1 names={'0': 'fire'} — PASS |
| train/val/test exact SHA 重复对 | train-val **0**，train-test **0**，val-test **0** |
| dHash<=8 跨 split 近重复对 | train-val **45**，train-test **76**，val-test **45** |
| kitchen_stove_fire DSC ±20/±50/±100 | val **[15, 20, 22]** / 27；test **[10, 14, 14]** / 14 |
| nofire_real_indoor 编号 ±20 内 | val 120/120；test 100/100 |
| 四张历史预留图 SHA 命中 train/val/test | **0 / 4**（全部未命中） |

**核心判定**：

- **val 是否独立于 train：否**。与 train 有 45 个 dHash<=8 近重复对；kitchen_stove_fire 有 15/27 张 val 图在 train DSC 编号 ±20 内；nofire_real_indoor 有 120/120 张 val 图在 train 编号 ±20 内。
- **test 是否独立于 train：否**。与 train 有 76 个 dHash<=8 近重复对；kitchen_stove_fire 有 10/14 张 test 图在 train DSC 编号 ±20 内；nofire_real_indoor 有 100/100 张 test 图在 train 编号 ±20 内。
- **开发角色**：val = 开发期验证集（模型选择/阈值/早停/误差分析）；legacy test = 历史回归 benchmark。
- **能否称独立测试集：不能。** 两者均来自与训练集相同的旧版随机划分/相同拍摄序列，不能支撑“独立测试集”结论；最终泛化声明需要未见拍摄场次/未见视频源的新测试集。

## 1. 输入文件哈希

| 角色 | 路径 | 大小 (bytes) | SHA-256 |
|---|---|---:|---|
| v20 build_manifest.json | `D:\SRTP_Datasets\fire_kitchen_source_v20_20261003\build_manifest.json` | 1509193 | `15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa` |
| v20 train.txt | `D:\SRTP_Datasets\fire_kitchen_source_v20_20261003\train.txt` | 287339 | `148b3fd6c97c815399f2c813ccb33d1322c796b61cb4937a8cd0740d2a35c59d` |
| v20 data.yaml | `D:\SRTP_Datasets\fire_kitchen_source_v20_20261003\data.yaml` | 214 | `183d69e62f9651de158ad07d9c4fe8d9546c25eae4f2747b0c8e226ca7aab079` |
| v20 扩展计划（manifest.plan） | `C:\Users\ASUS\Documents\ChatGPT\SRTP\docs\kitchen_source_extension_v20_plan_20261003.json` | 2857 | `ea09fd68fb3db53fb50114705afb35bfa8d977579bb0ae5d1023e21cb691f86f` |
| legacy data.yaml | `D:\SRTP_Datasets\kitchen_fire_binary_codex_20260927\data.yaml` | 142 | `7b375582c01414ee2803190e5aac78753b7cf7aaadc48eeee2e7d747f7fb8b28` |
| legacy build_report.json | `D:\SRTP_Datasets\kitchen_fire_binary_codex_20260927\build_report.json` | 622 | `6c093793aa4fde9d47820290ac7097d68c9a6bb48bb566168eebff6f01a705c5` |
| legacy manifest.csv | `D:\SRTP_Datasets\kitchen_fire_binary_codex_20260927\manifest.csv` | 566152 | `00df0d72e3b967592dcd6b2f0d17dadd862a4bff6e9b56e4491ac07c1e99fd8f` |

说明：上表为审计直接读取的元数据/清单文件；所有图片与标签的逐文件 SHA-256 已写入 `audit.json` 的 `inventory_files`。

## 2. 训练集清单核验

### 2.1 build_manifest.json

- SHA-256：`15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa`，期望值 `15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa` → **一致**。
- role=`v20_reviewed_source_development_extension`；unique_paths 字段=1445；train_entries 字段=2409；independent_kitchen=False。
- plan_sha256 字段与 `docs/kitchen_source_extension_v20_plan_20261003.json` 实际 SHA：一致。
- lineage 条目 1445（唯一文件名 1445），validation 条目 243，excluded_lineage 条目 1001。

逐文件哈希核验：

| 清单 | 条目 | 图片缺失 | 图片哈希不符 | 标签缺失 | 标签哈希不符 |
|---|---:|---:|---:|---:|---:|
| lineage（train） | 1445 | 0 | 0 | 0 | 0 |
| validation（val） | 243 | 0 | 0 | 0 | 0 |

- lineage 文件名集合 == `images/train` 实际集合：**True**
- validation 文件名集合 == `images/val` 实际集合：**True**
- lineage origin 声明 legacy_train=1376；v20 train SHA 命中 legacy train manifest 的图片数=1376；excluded lineage 全部在 legacy train manifest 中=True。

### 2.2 train.txt 加权条目

- 行数：2409（期望 2409）；唯一路径：1445（期望 1445）；空行：0。
- 每图重复次数 Counter：`{1: 1297, 2: 2, 3: 24, 4: 8, 8: 91, 12: 23}`；总条目：2409。
- 缺失文件：0；与 manifest weight 不一致：0；不在 manifest 中的文件名：0。
- manifest 内 weight Counter：`{1: 1297, 2: 2, 3: 24, 4: 8, 8: 91, 12: 23}`，权重合计 2409。

### 2.3 data.yaml

- nc=1（要求 1）；names=`{'0': 'fire'}`（要求 {0: fire}）→ **PASS**。
- train=`D:\SRTP_Datasets\fire_kitchen_source_v20_20261003\train.txt`；val=`D:\SRTP_Datasets\kitchen_fire_binary_codex_20260927\images\val`。

### 2.4 标签统计

| split | 标签文件 | 缺失 | 空标签 | 框数 | 类别分布 | 非法行 | 坐标越界 |
|---|---:|---:|---:|---:|---|---:|---:|
| train | 1445 | 0 | 381 | 1949 | {0: 1949} | 0 | 0 |
| val | 243 | 0 | 153 | 115 | {0: 115} | 0 | 0 |
| test | 286 | 0 | 215 | 77 | {0: 77} | 0 | 0 |

### 2.5 目录规模

| split | 图片数 | 总字节 | 来源分布 |
|---|---:|---:|---|
| train | 1445 | 112981552 | {'commons_reviewed': 10, 'context_queue3': 7, 'context_queue4': 7, 'generic_fire': 795, 'hard_negative': 11, 'kitchen_stove_fire': 44, 'ks_flame': 184, 'nofire_real_indoor': 153, 'object_pan': 200, 'old_reviewed': 24, 'teammate_review': 10} |
| val | 243 | 38175796 | {'kitchen_stove_fire': 27, 'ks_flame': 63, 'nofire_real_indoor': 120, 'object_pan': 33} |
| test | 286 | 28037258 | {'kitchen_stove_fire': 14, 'ks_flame': 57, 'ks_nofire_confirmed': 75, 'nofire_real_indoor': 100, 'object_pan': 40} |

## 3. exact SHA 重复

| split 对 | 重复文件对 | 不同 SHA 数 |
|---|---:|---:|
| train-val | 0 | 0 |
| train-test | 0 | 0 |
| val-test | 0 | 0 |

同 split 内部 exact 重复（仅供参考）：

| split | 重复对 | 不同 SHA 数 |
|---|---:|---:|
| train | 0 | 0 |
| val | 0 | 0 |
| test | 0 | 0 |

→ **train/val/test 间未发现 exact SHA 完全相同的文件**。

## 4. 64-bit dHash 近重复

方法：PIL 灰度 → resize(9,8) LANCZOS → 8×8 相邻像素比较，64-bit dHash；距离为汉明距离。阈值越小越严格（0=位完全相同）。

### 4.1 跨 split 阈值分布（文件对数量）

| split 对 | ≤4 | ≤8 | ≤10 | ≤12 |
|---|---:|---:|---:|---:|
| train-val | 0 | 45 | 84 | 229 |
| train-test | 0 | 76 | 153 | 249 |
| val-test | 0 | 45 | 75 | 105 |
| **合计** | **0** | **166** | **312** | **583** |

### 4.2 有匹配的 eval 图数量

| split 对 | ≤4 | ≤8 | ≤10 | ≤12 | eval 图总数 | 最近距离中位数 |
|---|---:|---:|---:|---:|---:|---:|
| train-val | 0 | 32 | 53 | 102 | 243 | 19 |
| train-test | 0 | 40 | 65 | 103 | 286 | 19 |
| val-test | 0 | 25 | 31 | 44 | 243 | 18 |

dHash ≤8 对的来源组合（用于区分真同源与低纹理误配）：

| 来源 A | 来源 B | 对数 |
|---|---|---:|
| object_pan | object_pan | 83 |
| nofire_real_indoor | nofire_real_indoor | 65 |
| generic_fire | nofire_real_indoor | 10 |
| kitchen_stove_fire | kitchen_stove_fire | 8 |

同 split 内部 dHash 重复（仅供参考）：

| split | ≤4 | ≤8 | ≤10 | ≤12 |
|---|---:|---:|---:|---:|
| train | 1480 | 2750 | 3519 | 4574 |
| val | 219 | 367 | 393 | 416 |
| test | 1544 | 2750 | 3252 | 3576 |

### 4.3 dHash ≤8 全部对（共 166 对）

| # | 距离 | A split | A 文件 | B split | B 文件 |
|---:|---:|---|---|---|---|
| 1 | 5 | train | `nofire_real_indoor__val_221.jpg` | test | `nofire_real_indoor__val_335.jpg` |
| 2 | 5 | train | `nofire_real_indoor__val_555.jpg` | val | `nofire_real_indoor__val_1168.jpg` |
| 3 | 5 | train | `nofire_real_indoor__val_60.jpg` | val | `nofire_real_indoor__val_237.jpg` |
| 4 | 5 | val | `nofire_real_indoor__val_7.jpg` | test | `nofire_real_indoor__val_470.jpg` |
| 5 | 5 | train | `nofire_real_indoor__val_767.jpg` | val | `nofire_real_indoor__val_755.jpg` |
| 6 | 5 | train | `nofire_real_indoor__val_807.jpg` | test | `nofire_real_indoor__val_277.jpg` |
| 7 | 5 | val | `nofire_real_indoor__val_845.jpg` | test | `nofire_real_indoor__val_470.jpg` |
| 8 | 5 | train | `nofire_real_indoor__val_948.jpg` | test | `nofire_real_indoor__val_281.jpg` |
| 9 | 5 | train | `nofire_real_indoor__val_976.jpg` | val | `nofire_real_indoor__val_755.jpg` |
| 10 | 5 | train | `object_pan__1-10-_jpg.rf.847d3273d45b796b9aca9c9363faa070.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 11 | 5 | train | `object_pan__1-10-_jpg.rf.847d3273d45b796b9aca9c9363faa070.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 12 | 5 | train | `object_pan__1-57-_jpg.rf.9d4f9bad61cbb087fb85b115434b00d8.jpg` | test | `object_pan__1-56-_jpg.rf.26779e05e2da73b6db11d13258ea2699.jpg` |
| 13 | 5 | train | `object_pan__2-18-_jpg.rf.0a4ae16cb3a8202bdf5878a3e4afe1ef.jpg` | val | `object_pan__2-17-_jpg.rf.a98a688ca40ee1fb1cfe68ea81180cb5.jpg` |
| 14 | 5 | val | `object_pan__2-4-_jpg.rf.6b39096c9f14210c84c49b1341a19c1a.jpg` | test | `object_pan__2-3-_jpg.rf.a136dfebdd3b05be077606e14dc6b438.jpg` |
| 15 | 5 | val | `object_pan__2-5-_jpg.rf.a6f6136eea5495f90d5fff9691a729a1.jpg` | test | `object_pan__2-3-_jpg.rf.a136dfebdd3b05be077606e14dc6b438.jpg` |
| 16 | 5 | train | `object_pan__3-17-_jpg.rf.0e87e8dd2c2692c17cdae402f0489bb5.jpg` | test | `object_pan__3-27-_jpg.rf.f3a7a5126ad3b384f046919ddf802411.jpg` |
| 17 | 5 | train | `object_pan__3-18-_jpg.rf.0cbc947314b65bbf020254852d64a4c4.jpg` | test | `object_pan__3-27-_jpg.rf.f3a7a5126ad3b384f046919ddf802411.jpg` |
| 18 | 5 | train | `object_pan__4-23-_jpg.rf.0bfa3cb61d13e5bbed559892a87ab97b.jpg` | val | `object_pan__4-22-_jpg.rf.c9a9a4000b38d1646f0c57a2b1881534.jpg` |
| 19 | 6 | train | `kitchen_stove_fire__DSC_5347_JPG_JPG.rf.510d447abf9b1c20edb8648c0b2ac656.jpg` | val | `kitchen_stove_fire__DSC_5348_JPG_JPG.rf.e749b7e6ad154e06bbade72161006447.jpg` |
| 20 | 6 | train | `nofire_real_indoor__val_1031.jpg` | val | `nofire_real_indoor__val_755.jpg` |
| 21 | 6 | train | `nofire_real_indoor__val_1139.jpg` | test | `nofire_real_indoor__val_281.jpg` |
| 22 | 6 | train | `nofire_real_indoor__val_1258.jpg` | test | `nofire_real_indoor__val_281.jpg` |
| 23 | 6 | train | `nofire_real_indoor__val_410.jpg` | test | `nofire_real_indoor__val_411.jpg` |
| 24 | 6 | train | `nofire_real_indoor__val_425.jpg` | val | `nofire_real_indoor__val_89.jpg` |
| 25 | 6 | train | `nofire_real_indoor__val_439.jpg` | test | `nofire_real_indoor__val_57.jpg` |
| 26 | 6 | train | `nofire_real_indoor__val_616.jpg` | val | `nofire_real_indoor__val_755.jpg` |
| 27 | 6 | val | `nofire_real_indoor__val_627.jpg` | test | `nofire_real_indoor__val_1155.jpg` |
| 28 | 6 | val | `nofire_real_indoor__val_7.jpg` | test | `nofire_real_indoor__val_323.jpg` |
| 29 | 6 | val | `nofire_real_indoor__val_7.jpg` | test | `nofire_real_indoor__val_682.jpg` |
| 30 | 6 | val | `nofire_real_indoor__val_7.jpg` | test | `nofire_real_indoor__val_712.jpg` |
| 31 | 6 | train | `nofire_real_indoor__val_784.jpg` | val | `nofire_real_indoor__val_10.jpg` |
| 32 | 6 | train | `nofire_real_indoor__val_791.jpg` | test | `nofire_real_indoor__val_281.jpg` |
| 33 | 6 | val | `nofire_real_indoor__val_845.jpg` | test | `nofire_real_indoor__val_323.jpg` |
| 34 | 6 | val | `nofire_real_indoor__val_845.jpg` | test | `nofire_real_indoor__val_682.jpg` |
| 35 | 6 | val | `nofire_real_indoor__val_845.jpg` | test | `nofire_real_indoor__val_712.jpg` |
| 36 | 6 | val | `nofire_real_indoor__val_912.jpg` | test | `nofire_real_indoor__val_518.jpg` |
| 37 | 6 | val | `nofire_real_indoor__val_915.jpg` | test | `nofire_real_indoor__val_686.jpg` |
| 38 | 6 | train | `nofire_real_indoor__val_957.jpg` | test | `nofire_real_indoor__val_281.jpg` |
| 39 | 6 | train | `object_pan__1-10-_jpg.rf.847d3273d45b796b9aca9c9363faa070.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 40 | 6 | train | `object_pan__1-11-_jpg.rf.aade76c23be95190402be10ccce432ba.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 41 | 6 | train | `object_pan__1-11-_jpg.rf.aade76c23be95190402be10ccce432ba.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 42 | 6 | train | `object_pan__1-12-_jpg.rf.78996b8d3f82cb9b7cdd1241385333e6.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 43 | 6 | train | `object_pan__1-12-_jpg.rf.78996b8d3f82cb9b7cdd1241385333e6.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 44 | 6 | train | `object_pan__1-27-_jpg.rf.1376d5e6117b986fb4f190376f542c4e.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 45 | 6 | train | `object_pan__1-28-_jpg.rf.3881876dc32a43a77cff53c7f4170d58.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 46 | 6 | train | `object_pan__1-29-_jpg.rf.8be28afc261441d79ddba2a6a54d0fd8.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 47 | 6 | train | `object_pan__2-19-_jpg.rf.3e562663dacd19fab63f1ab7caaa3a78.jpg` | val | `object_pan__2-17-_jpg.rf.a98a688ca40ee1fb1cfe68ea81180cb5.jpg` |
| 48 | 6 | train | `object_pan__3-15-_jpg.rf.0b74b06f1b6ad4c1d681f899c4493df8.jpg` | test | `object_pan__3-27-_jpg.rf.f3a7a5126ad3b384f046919ddf802411.jpg` |
| 49 | 6 | train | `object_pan__3-16-_jpg.rf.660d2e80fac37a9410cb35ce278dbda9.jpg` | test | `object_pan__3-27-_jpg.rf.f3a7a5126ad3b384f046919ddf802411.jpg` |
| 50 | 6 | train | `object_pan__3-17-_jpg.rf.0e87e8dd2c2692c17cdae402f0489bb5.jpg` | test | `object_pan__3-28-_jpg.rf.b7043bc6a59bafdff7d86b7d0bae0d15.jpg` |
| 51 | 6 | train | `object_pan__3-18-_jpg.rf.0cbc947314b65bbf020254852d64a4c4.jpg` | test | `object_pan__3-28-_jpg.rf.b7043bc6a59bafdff7d86b7d0bae0d15.jpg` |
| 52 | 6 | train | `object_pan__5-52-_jpg.rf.ced68dbd51d6a63f042ac4a5258d7ddb.jpg` | test | `object_pan__5-53-_jpg.rf.66f3b19ecb414c25f68064d1cca7bd64.jpg` |
| 53 | 6 | val | `object_pan__5-54-_jpg.rf.683d41f55a5b5b540b78bb368fe1160e.jpg` | test | `object_pan__5-53-_jpg.rf.66f3b19ecb414c25f68064d1cca7bd64.jpg` |
| 54 | 7 | train | `generic_fire__ezgif-frame-064_jpg.rf.a22aa962c4190c07c432853d009fca40.jpg` | val | `nofire_real_indoor__val_882.jpg` |
| 55 | 7 | train | `generic_fire__ezgif-frame-068_jpg.rf.f22f4e865f5bff513a60c525a86ffec4.jpg` | val | `nofire_real_indoor__val_882.jpg` |
| 56 | 7 | train | `generic_fire__ezgif-frame-072_jpg.rf.b7a10ef6a815316d42556d6c1059e5ee.jpg` | val | `nofire_real_indoor__val_882.jpg` |
| 57 | 7 | train | `generic_fire__ezgif-frame-076_jpg.rf.2763cef1cd3390cfceee925a9cb6a4f8.jpg` | val | `nofire_real_indoor__val_882.jpg` |
| 58 | 7 | train | `generic_fire__frame_012_jpg.rf.81c445e96676f031e30f49a3098c88aa.jpg` | val | `nofire_real_indoor__val_1175.jpg` |
| 59 | 7 | val | `kitchen_stove_fire__DSC_5571_JPG_JPG.rf.9906d5853db85a203cff94cb91cd1666.jpg` | test | `kitchen_stove_fire__DSC_5570_JPG_JPG.rf.d1f5c8fca3415bad91fcd232ce7cf230.jpg` |
| 60 | 7 | train | `nofire_real_indoor__val_104.jpg` | test | `nofire_real_indoor__val_725.jpg` |
| 61 | 7 | val | `nofire_real_indoor__val_114.jpg` | test | `nofire_real_indoor__val_754.jpg` |
| 62 | 7 | val | `nofire_real_indoor__val_1168.jpg` | test | `nofire_real_indoor__val_943.jpg` |
| 63 | 7 | val | `nofire_real_indoor__val_1187.jpg` | test | `nofire_real_indoor__val_710.jpg` |
| 64 | 7 | val | `nofire_real_indoor__val_1223.jpg` | test | `nofire_real_indoor__val_1177.jpg` |
| 65 | 7 | val | `nofire_real_indoor__val_1287.jpg` | test | `nofire_real_indoor__val_518.jpg` |
| 66 | 7 | train | `nofire_real_indoor__val_165.jpg` | val | `nofire_real_indoor__val_755.jpg` |
| 67 | 7 | train | `nofire_real_indoor__val_410.jpg` | test | `nofire_real_indoor__val_377.jpg` |
| 68 | 7 | val | `nofire_real_indoor__val_7.jpg` | test | `nofire_real_indoor__val_1190.jpg` |
| 69 | 7 | val | `nofire_real_indoor__val_7.jpg` | test | `nofire_real_indoor__val_953.jpg` |
| 70 | 7 | train | `nofire_real_indoor__val_767.jpg` | val | `nofire_real_indoor__val_986.jpg` |
| 71 | 7 | val | `nofire_real_indoor__val_811.jpg` | test | `nofire_real_indoor__val_1177.jpg` |
| 72 | 7 | val | `nofire_real_indoor__val_845.jpg` | test | `nofire_real_indoor__val_1190.jpg` |
| 73 | 7 | val | `nofire_real_indoor__val_845.jpg` | test | `nofire_real_indoor__val_953.jpg` |
| 74 | 7 | val | `nofire_real_indoor__val_915.jpg` | test | `nofire_real_indoor__val_440.jpg` |
| 75 | 7 | train | `nofire_real_indoor__val_976.jpg` | val | `nofire_real_indoor__val_986.jpg` |
| 76 | 7 | train | `object_pan__1-10-_jpg.rf.847d3273d45b796b9aca9c9363faa070.jpg` | test | `object_pan__1-42-_jpg.rf.4586c93675ae5ea5b074a98e6a314495.jpg` |
| 77 | 7 | train | `object_pan__1-11-_jpg.rf.aade76c23be95190402be10ccce432ba.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 78 | 7 | train | `object_pan__1-12-_jpg.rf.78996b8d3f82cb9b7cdd1241385333e6.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 79 | 7 | train | `object_pan__1-26-_jpg.rf.15e06eb611a3a6f777918c7d5e891f53.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 80 | 7 | train | `object_pan__1-27-_jpg.rf.1376d5e6117b986fb4f190376f542c4e.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 81 | 7 | train | `object_pan__1-28-_jpg.rf.3881876dc32a43a77cff53c7f4170d58.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 82 | 7 | train | `object_pan__1-29-_jpg.rf.8be28afc261441d79ddba2a6a54d0fd8.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 83 | 7 | train | `object_pan__1-58-_jpg.rf.2572ecd2b16e8f96bdd67265f1578355.jpg` | test | `object_pan__1-56-_jpg.rf.26779e05e2da73b6db11d13258ea2699.jpg` |
| 84 | 7 | train | `object_pan__1-74-_jpg.rf.868b6dbc819e645a71a669ae16b6d3b1.jpg` | val | `object_pan__1-75-_jpg.rf.bf5b8f5e7a7c43cc4e84e0c200ace003.jpg` |
| 85 | 7 | train | `object_pan__1-9-_jpg.rf.439ce08e4fbd707f6e68f40f81e3d2ed.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 86 | 7 | train | `object_pan__1-9-_jpg.rf.439ce08e4fbd707f6e68f40f81e3d2ed.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 87 | 7 | train | `object_pan__2-146-_jpg.rf.09f6b8bfa1a6af01af461a30f32ad4c8.jpg` | val | `object_pan__2-148-_jpg.rf.c6699e8a35e4e99a6d916164f7992926.jpg` |
| 88 | 7 | val | `object_pan__2-4-_jpg.rf.6b39096c9f14210c84c49b1341a19c1a.jpg` | test | `object_pan__2-1-_jpg.rf.a1b6709ad9ceea8c23d91febb5d26714.jpg` |
| 89 | 7 | val | `object_pan__2-4-_jpg.rf.6b39096c9f14210c84c49b1341a19c1a.jpg` | test | `object_pan__2-2-_jpg.rf.64fbbe212ebe86c50a6a840ed851f841.jpg` |
| 90 | 7 | train | `object_pan__2-40-_jpg.rf.a1bec3e214a84a6649b0c4bec9a947a7.jpg` | val | `object_pan__2-49-_jpg.rf.e2d3521b84843fae72b650d115deec7d.jpg` |
| 91 | 7 | val | `object_pan__2-5-_jpg.rf.a6f6136eea5495f90d5fff9691a729a1.jpg` | test | `object_pan__2-1-_jpg.rf.a1b6709ad9ceea8c23d91febb5d26714.jpg` |
| 92 | 7 | val | `object_pan__2-5-_jpg.rf.a6f6136eea5495f90d5fff9691a729a1.jpg` | test | `object_pan__2-2-_jpg.rf.64fbbe212ebe86c50a6a840ed851f841.jpg` |
| 93 | 7 | train | `object_pan__2-52-_jpg.rf.6deb14f698aa46a3eadbff8ac065ba6f.jpg` | val | `object_pan__2-50-_jpg.rf.e05b179de02735e0a4d4706ed4255cb7.jpg` |
| 94 | 7 | train | `object_pan__2-52-_jpg.rf.6deb14f698aa46a3eadbff8ac065ba6f.jpg` | val | `object_pan__2-51-_jpg.rf.e7eaea0146cf27b71d21a34b36f341ef.jpg` |
| 95 | 7 | train | `object_pan__3-14-_jpg.rf.77f68e02948f9b63f3c02f1cc8514084.jpg` | test | `object_pan__3-27-_jpg.rf.f3a7a5126ad3b384f046919ddf802411.jpg` |
| 96 | 7 | train | `object_pan__3-15-_jpg.rf.0b74b06f1b6ad4c1d681f899c4493df8.jpg` | test | `object_pan__3-28-_jpg.rf.b7043bc6a59bafdff7d86b7d0bae0d15.jpg` |
| 97 | 7 | train | `object_pan__3-16-_jpg.rf.660d2e80fac37a9410cb35ce278dbda9.jpg` | test | `object_pan__3-28-_jpg.rf.b7043bc6a59bafdff7d86b7d0bae0d15.jpg` |
| 98 | 7 | train | `object_pan__4-23-_jpg.rf.0bfa3cb61d13e5bbed559892a87ab97b.jpg` | val | `object_pan__4-21-_jpg.rf.afb52075f198b751422c79f665696b2e.jpg` |
| 99 | 7 | train | `object_pan__4-26-_jpg.rf.f29c5dbebf3d0d2b2b98042bcbdaa013.jpg` | test | `object_pan__4-28-_jpg.rf.4d69aeb9c4b34bc71fac0ab205b5b365.jpg` |
| 100 | 7 | train | `object_pan__4-58-_jpg.rf.c984a032b0f5ae8fe5d78a356c89609a.jpg` | test | `object_pan__4-133-_jpg.rf.b1f10daaddb5c8429fae65632eb32a3d.jpg` |
| 101 | 7 | train | `object_pan__5-150-_jpg.rf.c9cbf3a33ff059212aa405e21580e99e.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 102 | 7 | train | `object_pan__5-150-_jpg.rf.c9cbf3a33ff059212aa405e21580e99e.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 103 | 7 | train | `object_pan__5-82-_jpg.rf.870169139d833da13059da2c57bf9740.jpg` | val | `object_pan__5-83-_jpg.rf.368e54f86a69965790e5f40cbab695b3.jpg` |
| 104 | 8 | train | `generic_fire__596_jpg.rf.8e3c6ffbe018f3a41edcad2dbc89b1d0.jpg` | test | `nofire_real_indoor__val_281.jpg` |
| 105 | 8 | train | `generic_fire__ezgif-frame-064_jpg.rf.a22aa962c4190c07c432853d009fca40.jpg` | val | `nofire_real_indoor__val_29.jpg` |
| 106 | 8 | train | `generic_fire__ezgif-frame-068_jpg.rf.f22f4e865f5bff513a60c525a86ffec4.jpg` | val | `nofire_real_indoor__val_29.jpg` |
| 107 | 8 | train | `generic_fire__ezgif-frame-072_jpg.rf.b7a10ef6a815316d42556d6c1059e5ee.jpg` | val | `nofire_real_indoor__val_29.jpg` |
| 108 | 8 | train | `generic_fire__ezgif-frame-076_jpg.rf.2763cef1cd3390cfceee925a9cb6a4f8.jpg` | val | `nofire_real_indoor__val_29.jpg` |
| 109 | 8 | train | `kitchen_stove_fire__DSC_5540_JPG_JPG.rf.f49b733dc6a81bf56c42e1e0c77fcb67.jpg` | test | `kitchen_stove_fire__DSC_5537_JPG_JPG.rf.3dfe9c83801df725878f13270f3ae6af.jpg` |
| 110 | 8 | val | `kitchen_stove_fire__DSC_5571_JPG_JPG.rf.9906d5853db85a203cff94cb91cd1666.jpg` | test | `kitchen_stove_fire__DSC_5598_JPG_JPG.rf.f47ce04a1ff3b269dbf55d7ee0df5d92.jpg` |
| 111 | 8 | train | `kitchen_stove_fire__DSC_5629_JPG_JPG.rf.c6ed700ac6cb5de74b098364f8d7a798.jpg` | val | `kitchen_stove_fire__DSC_5628_JPG_JPG.rf.00b413d0253106fc1d930884e42db4ea.jpg` |
| 112 | 8 | train | `kitchen_stove_fire__DSC_5633_JPG_JPG.rf.5bb6a559c3dec89275ab2375a154fe1d.jpg` | val | `kitchen_stove_fire__DSC_5632_JPG_JPG.rf.72282be7724a7f03e63b4a0b33792f12.jpg` |
| 113 | 8 | train | `kitchen_stove_fire__DSC_5633_JPG_JPG.rf.5bb6a559c3dec89275ab2375a154fe1d.jpg` | val | `kitchen_stove_fire__DSC_5653_JPG_JPG.rf.1e5da701bb471922eccb838e2558430f.jpg` |
| 114 | 8 | train | `kitchen_stove_fire__DSC_6515_JPG.rf.baeb970dd8ee28c643606e4c4dbf1e47.jpg` | val | `kitchen_stove_fire__DSC_6504_JPG.rf.86eb2a4c849ce7d9826693ab25920797.jpg` |
| 115 | 8 | val | `nofire_real_indoor__val_10.jpg` | test | `nofire_real_indoor__val_222.jpg` |
| 116 | 8 | train | `nofire_real_indoor__val_1007.jpg` | test | `nofire_real_indoor__val_121.jpg` |
| 117 | 8 | train | `nofire_real_indoor__val_1031.jpg` | val | `nofire_real_indoor__val_986.jpg` |
| 118 | 8 | train | `nofire_real_indoor__val_106.jpg` | val | `nofire_real_indoor__val_89.jpg` |
| 119 | 8 | val | `nofire_real_indoor__val_1098.jpg` | test | `nofire_real_indoor__val_277.jpg` |
| 120 | 8 | train | `nofire_real_indoor__val_1115.jpg` | val | `nofire_real_indoor__val_755.jpg` |
| 121 | 8 | val | `nofire_real_indoor__val_1187.jpg` | test | `nofire_real_indoor__val_281.jpg` |
| 122 | 8 | val | `nofire_real_indoor__val_1187.jpg` | test | `nofire_real_indoor__val_399.jpg` |
| 123 | 8 | train | `nofire_real_indoor__val_1212.jpg` | val | `nofire_real_indoor__val_1092.jpg` |
| 124 | 8 | val | `nofire_real_indoor__val_132.jpg` | test | `nofire_real_indoor__val_399.jpg` |
| 125 | 8 | train | `nofire_real_indoor__val_204.jpg` | test | `nofire_real_indoor__val_725.jpg` |
| 126 | 8 | val | `nofire_real_indoor__val_355.jpg` | test | `nofire_real_indoor__val_949.jpg` |
| 127 | 8 | val | `nofire_real_indoor__val_53.jpg` | test | `nofire_real_indoor__val_470.jpg` |
| 128 | 8 | train | `nofire_real_indoor__val_555.jpg` | val | `nofire_real_indoor__val_1108.jpg` |
| 129 | 8 | train | `nofire_real_indoor__val_555.jpg` | test | `nofire_real_indoor__val_943.jpg` |
| 130 | 8 | train | `nofire_real_indoor__val_616.jpg` | val | `nofire_real_indoor__val_986.jpg` |
| 131 | 8 | val | `nofire_real_indoor__val_7.jpg` | test | `nofire_real_indoor__val_839.jpg` |
| 132 | 8 | val | `nofire_real_indoor__val_845.jpg` | test | `nofire_real_indoor__val_839.jpg` |
| 133 | 8 | val | `nofire_real_indoor__val_887.jpg` | test | `nofire_real_indoor__val_470.jpg` |
| 134 | 8 | train | `nofire_real_indoor__val_948.jpg` | test | `nofire_real_indoor__val_710.jpg` |
| 135 | 8 | val | `nofire_real_indoor__val_961.jpg` | test | `nofire_real_indoor__val_55.jpg` |
| 136 | 8 | train | `object_pan__1-10-_jpg.rf.847d3273d45b796b9aca9c9363faa070.jpg` | test | `object_pan__1-43-_jpg.rf.69c9214b2989b50afba227ec971935ae.jpg` |
| 137 | 8 | train | `object_pan__1-11-_jpg.rf.aade76c23be95190402be10ccce432ba.jpg` | test | `object_pan__1-42-_jpg.rf.4586c93675ae5ea5b074a98e6a314495.jpg` |
| 138 | 8 | train | `object_pan__1-12-_jpg.rf.78996b8d3f82cb9b7cdd1241385333e6.jpg` | test | `object_pan__1-42-_jpg.rf.4586c93675ae5ea5b074a98e6a314495.jpg` |
| 139 | 8 | train | `object_pan__1-26-_jpg.rf.15e06eb611a3a6f777918c7d5e891f53.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 140 | 8 | train | `object_pan__1-27-_jpg.rf.1376d5e6117b986fb4f190376f542c4e.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 141 | 8 | train | `object_pan__1-27-_jpg.rf.1376d5e6117b986fb4f190376f542c4e.jpg` | test | `object_pan__1-42-_jpg.rf.4586c93675ae5ea5b074a98e6a314495.jpg` |
| 142 | 8 | train | `object_pan__1-28-_jpg.rf.3881876dc32a43a77cff53c7f4170d58.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 143 | 8 | train | `object_pan__1-28-_jpg.rf.3881876dc32a43a77cff53c7f4170d58.jpg` | test | `object_pan__1-42-_jpg.rf.4586c93675ae5ea5b074a98e6a314495.jpg` |
| 144 | 8 | train | `object_pan__1-29-_jpg.rf.8be28afc261441d79ddba2a6a54d0fd8.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 145 | 8 | train | `object_pan__1-29-_jpg.rf.8be28afc261441d79ddba2a6a54d0fd8.jpg` | test | `object_pan__1-42-_jpg.rf.4586c93675ae5ea5b074a98e6a314495.jpg` |
| 146 | 8 | train | `object_pan__1-61-_jpg.rf.a7c4db167f884a5767c3174318a5c2f3.jpg` | val | `object_pan__1-62-_jpg.rf.83b7ba8a554493efa323a74d3b0f412d.jpg` |
| 147 | 8 | train | `object_pan__1-73-_jpg.rf.7e3a515a8efeff6acbb57d02799f3861.jpg` | val | `object_pan__1-71-_jpg.rf.644cca8696347422fec8802addaeac79.jpg` |
| 148 | 8 | train | `object_pan__1-9-_jpg.rf.439ce08e4fbd707f6e68f40f81e3d2ed.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 149 | 8 | train | `object_pan__2-19-_jpg.rf.3e562663dacd19fab63f1ab7caaa3a78.jpg` | val | `object_pan__2-22-_jpg.rf.c585af9b996b037977f34144c2e6d6c8.jpg` |
| 150 | 8 | val | `object_pan__2-6-_jpg.rf.a80fc3349646622e08f13453128b7537.jpg` | test | `object_pan__2-3-_jpg.rf.a136dfebdd3b05be077606e14dc6b438.jpg` |
| 151 | 8 | train | `object_pan__3-127-_jpg.rf.64c99fbe64213c9699b878c043baaca9.jpg` | test | `object_pan__3-125-_jpg.rf.f9fa3d5310a4fe4e2918af034a9003c5.jpg` |
| 152 | 8 | train | `object_pan__3-13-_jpg.rf.2f1ea15075a41d03d30e733d207c7fa7.jpg` | test | `object_pan__3-27-_jpg.rf.f3a7a5126ad3b384f046919ddf802411.jpg` |
| 153 | 8 | train | `object_pan__3-14-_jpg.rf.77f68e02948f9b63f3c02f1cc8514084.jpg` | test | `object_pan__3-28-_jpg.rf.b7043bc6a59bafdff7d86b7d0bae0d15.jpg` |
| 154 | 8 | train | `object_pan__3-17-_jpg.rf.0e87e8dd2c2692c17cdae402f0489bb5.jpg` | test | `object_pan__3-29-_jpg.rf.a438b5cee238b99b8076e1da2e5c3612.jpg` |
| 155 | 8 | train | `object_pan__3-18-_jpg.rf.0cbc947314b65bbf020254852d64a4c4.jpg` | test | `object_pan__3-29-_jpg.rf.a438b5cee238b99b8076e1da2e5c3612.jpg` |
| 156 | 8 | val | `object_pan__4-140-_jpg.rf.cd8c268fae202f03a7fd7eeef03e4569.jpg` | test | `object_pan__4-133-_jpg.rf.b1f10daaddb5c8429fae65632eb32a3d.jpg` |
| 157 | 8 | train | `object_pan__4-25-_jpg.rf.36d1ecc030738678e1105a80500981f4.jpg` | test | `object_pan__4-27-_jpg.rf.1a2dcd0bdbe6c87c859259cd515ce75c.jpg` |
| 158 | 8 | train | `object_pan__4-25-_jpg.rf.36d1ecc030738678e1105a80500981f4.jpg` | test | `object_pan__4-28-_jpg.rf.4d69aeb9c4b34bc71fac0ab205b5b365.jpg` |
| 159 | 8 | train | `object_pan__4-58-_jpg.rf.c984a032b0f5ae8fe5d78a356c89609a.jpg` | test | `object_pan__4-134-_jpg.rf.ac5203d7b6205aa743ee2669435ba7ca.jpg` |
| 160 | 8 | train | `object_pan__4-59-_jpg.rf.08fff6a2e91da292be59e0cde0706e74.jpg` | test | `object_pan__4-133-_jpg.rf.b1f10daaddb5c8429fae65632eb32a3d.jpg` |
| 161 | 8 | train | `object_pan__5-149-_jpg.rf.bd7401e321ead9d23bd1d207ca0df64d.jpg` | test | `object_pan__1-39-_jpg.rf.b2ffe2e208887c246d923ec72edce176.jpg` |
| 162 | 8 | train | `object_pan__5-149-_jpg.rf.bd7401e321ead9d23bd1d207ca0df64d.jpg` | test | `object_pan__1-41-_jpg.rf.c9ea35c03a1ba57ff3f74b3e47e10b47.jpg` |
| 163 | 8 | train | `object_pan__5-150-_jpg.rf.c9cbf3a33ff059212aa405e21580e99e.jpg` | test | `object_pan__1-40-_jpg.rf.a9089d38f3c9c3d082065c4de28d4bb2.jpg` |
| 164 | 8 | train | `object_pan__5-35-_jpg.rf.5eb7ccbd88f64c431dcfe88cd336d399.jpg` | test | `object_pan__5-36-_jpg.rf.4b02cbb321c33e1d4f2debd92dafb26c.jpg` |
| 165 | 8 | val | `object_pan__5-84-_jpg.rf.a2fa875264fe3f6d48e2d47b2b22258c.jpg` | test | `object_pan__5-85-_jpg.rf.44cf9085390b77d6aa0312b6948ee317.jpg` |
| 166 | 8 | train | `object_pan__5-98-_jpg.rf.425bc7fd4ed3e96a9a4ad89764f1c019.jpg` | val | `object_pan__5-97-_jpg.rf.285ec3ef3600da94bb5aef312f11843c.jpg` |

## 5. kitchen_stove_fire：DSC 编号相邻性

DSC 编号按文件名 `DSC_xxxx` 提取；编号相邻通常意味着同一组连拍/同一场景序列，即使字节不同也属于同源。

| split | kitchen_stove_fire 图数 | DSC 最小 | DSC 最大 |
|---|---:|---:|---:|
| train | 44 | 4813 | 6550 |
| val | 27 | 5174 | 6504 |
| test | 14 | 5350 | 6415 |

与 **v20 train** 的最近 DSC 距离：

| eval split | eval 图数 | 最近距离 min / median / max | ≤±20 | ≤±50 | ≤±100 |
|---|---:|---|---:|---:|---:|
| val | 27 | 1 / 15 / 117 | 15 | 20 | 22 |
| test | 14 | 1 / 4.0 / 32 | 10 | 14 | 14 |

- v20 train 仅保留 44 张 DSC 图；build_manifest.excluded_lineage 中排除 1001 张 DSC 图；legacy train 原始 kitchen_stove_fire=1045。

DSC 编号跨 split 的**全部图片对**计数（任意 train 图 × 任意 eval 图，非仅最近邻）：

| split 对 | ≤±20 的对 | ≤±50 的对 | ≤±100 的对 |
|---|---:|---:|---:|
| train-val | 44 | 93 | 162 |
| train-test | 28 | 60 | 88 |
| val-test | 36 | 74 | 107 |

±100 内最近的 eval→train 配对（前 30 条，完整见 audit.json）：

| eval split | eval 文件 | eval DSC | train 文件 | train DSC | Δ |
|---|---|---:|---|---:|---:|
| test | `kitchen_stove_fire__DSC_5359_JPG_JPG.rf.2556a2ce886741a67e25a039a0305e57.jpg` | 5359 | `kitchen_stove_fire__DSC_5358_JPG_JPG.rf.811f2724b50d354d85cf54567c4c2d4e.jpg` | 5358 | 1 |
| test | `kitchen_stove_fire__DSC_5570_JPG_JPG.rf.d1f5c8fca3415bad91fcd232ce7cf230.jpg` | 5570 | `kitchen_stove_fire__DSC_5569_JPG_JPG.rf.3be5db4649c20d54ac6ad8846b009374.jpg` | 5569 | 1 |
| val | `kitchen_stove_fire__DSC_5348_JPG_JPG.rf.e749b7e6ad154e06bbade72161006447.jpg` | 5348 | `kitchen_stove_fire__DSC_5347_JPG_JPG.rf.510d447abf9b1c20edb8648c0b2ac656.jpg` | 5347 | 1 |
| val | `kitchen_stove_fire__DSC_5628_JPG_JPG.rf.00b413d0253106fc1d930884e42db4ea.jpg` | 5628 | `kitchen_stove_fire__DSC_5629_JPG_JPG.rf.c6ed700ac6cb5de74b098364f8d7a798.jpg` | 5629 | 1 |
| val | `kitchen_stove_fire__DSC_5632_JPG_JPG.rf.72282be7724a7f03e63b4a0b33792f12.jpg` | 5632 | `kitchen_stove_fire__DSC_5633_JPG_JPG.rf.5bb6a559c3dec89275ab2375a154fe1d.jpg` | 5633 | 1 |
| test | `kitchen_stove_fire__DSC_5355_JPG_JPG.rf.951f0023954cb58f0e02303045a8ccca.jpg` | 5355 | `kitchen_stove_fire__DSC_5357_JPG_JPG.rf.b501899d21f24c11c57c052b9cdcbaa1.jpg` | 5357 | 2 |
| val | `kitchen_stove_fire__DSC_5538_JPG_JPG.rf.e54ef6b2d867f84355b4cdfc8cd9242a.jpg` | 5538 | `kitchen_stove_fire__DSC_5540_JPG_JPG.rf.f49b733dc6a81bf56c42e1e0c77fcb67.jpg` | 5540 | 2 |
| val | `kitchen_stove_fire__DSC_5571_JPG_JPG.rf.9906d5853db85a203cff94cb91cd1666.jpg` | 5571 | `kitchen_stove_fire__DSC_5569_JPG_JPG.rf.3be5db4649c20d54ac6ad8846b009374.jpg` | 5569 | 2 |
| test | `kitchen_stove_fire__DSC_5350_JPG_JPG.rf.e053ff5c164ae938d05961147c59d6e7.jpg` | 5350 | `kitchen_stove_fire__DSC_5347_JPG_JPG.rf.510d447abf9b1c20edb8648c0b2ac656.jpg` | 5347 | 3 |
| test | `kitchen_stove_fire__DSC_5537_JPG_JPG.rf.3dfe9c83801df725878f13270f3ae6af.jpg` | 5537 | `kitchen_stove_fire__DSC_5540_JPG_JPG.rf.f49b733dc6a81bf56c42e1e0c77fcb67.jpg` | 5540 | 3 |
| test | `kitchen_stove_fire__DSC_5598_JPG_JPG.rf.f47ce04a1ff3b269dbf55d7ee0df5d92.jpg` | 5598 | `kitchen_stove_fire__DSC_5601_JPG_JPG.rf.9c0eb306f5682a67d3e2dd9c35188d48.jpg` | 5601 | 3 |
| test | `kitchen_stove_fire__DSC_5351_JPG_JPG.rf.12f3e1637ee2fd81039766e6950de766.jpg` | 5351 | `kitchen_stove_fire__DSC_5347_JPG_JPG.rf.510d447abf9b1c20edb8648c0b2ac656.jpg` | 5347 | 4 |
| test | `kitchen_stove_fire__DSC_5353_JPG_JPG.rf.f2a894c0f637ce5c48768de0966b1e7f.jpg` | 5353 | `kitchen_stove_fire__DSC_5357_JPG_JPG.rf.b501899d21f24c11c57c052b9cdcbaa1.jpg` | 5357 | 4 |
| test | `kitchen_stove_fire__DSC_6415_JPG.rf.3ab5d535db1ea4f4266a77e5d01f6e2d.jpg` | 6415 | `kitchen_stove_fire__DSC_6411_JPG.rf.2f1bbf73bdf47143491ae765fa1792be.jpg` | 6411 | 4 |
| val | `kitchen_stove_fire__DSC_5339_JPG_JPG.rf.8d1bac2f860f7b2d7c22e02d18ab1891.jpg` | 5339 | `kitchen_stove_fire__DSC_5343_JPG_JPG.rf.7e11d393c272e5502510b77e97b48f16.jpg` | 5343 | 4 |
| val | `kitchen_stove_fire__DSC_5338_JPG_JPG.rf.8ce2877b33233bc53654855e3704fe87.jpg` | 5338 | `kitchen_stove_fire__DSC_5343_JPG_JPG.rf.7e11d393c272e5502510b77e97b48f16.jpg` | 5343 | 5 |
| val | `kitchen_stove_fire__DSC_6385_JPG.rf.46b4b2873777f061937c2202f6c12936.jpg` | 6385 | `kitchen_stove_fire__DSC_6380_JPG.rf.94c1385129b4c2627c793f4b442daf2b.jpg` | 6380 | 5 |
| val | `kitchen_stove_fire__DSC_5575_JPG_JPG.rf.615881c5b3b973fc358458f46b9e0fd9.jpg` | 5575 | `kitchen_stove_fire__DSC_5569_JPG_JPG.rf.3be5db4649c20d54ac6ad8846b009374.jpg` | 5569 | 6 |
| test | `kitchen_stove_fire__DSC_5481_JPG_JPG.rf.df8fce6003548f71055817e47ff8fac6.jpg` | 5481 | `kitchen_stove_fire__DSC_5473_JPG_JPG.rf.03c13b2ec1c072ae979a27752297fe31.jpg` | 5473 | 8 |
| val | `kitchen_stove_fire__DSC_5367_JPG_JPG.rf.9af8f8b0716786364eeafa40f2733c50.jpg` | 5367 | `kitchen_stove_fire__DSC_5358_JPG_JPG.rf.811f2724b50d354d85cf54567c4c2d4e.jpg` | 5358 | 9 |
| val | `kitchen_stove_fire__DSC_5653_JPG_JPG.rf.1e5da701bb471922eccb838e2558430f.jpg` | 5653 | `kitchen_stove_fire__DSC_5662_JPG_JPG.rf.3e092130920720f74e097a5aa893300b.jpg` | 5662 | 9 |
| val | `kitchen_stove_fire__DSC_6504_JPG.rf.86eb2a4c849ce7d9826693ab25920797.jpg` | 6504 | `kitchen_stove_fire__DSC_6515_JPG.rf.baeb970dd8ee28c643606e4c4dbf1e47.jpg` | 6515 | 11 |
| val | `kitchen_stove_fire__DSC_6393_JPG.rf.eda875337ed8bed5ca188193e3b02708.jpg` | 6393 | `kitchen_stove_fire__DSC_6380_JPG.rf.94c1385129b4c2627c793f4b442daf2b.jpg` | 6380 | 13 |
| val | `kitchen_stove_fire__DSC_5584_JPG_JPG.rf.f9429cf01c29e2f84ee3ff13b15f7cf2.jpg` | 5584 | `kitchen_stove_fire__DSC_5569_JPG_JPG.rf.3be5db4649c20d54ac6ad8846b009374.jpg` | 5569 | 15 |
| val | `kitchen_stove_fire__DSC_5585_JPG_JPG.rf.ee7977ccbc04ed4cb8decb20e32572ba.jpg` | 5585 | `kitchen_stove_fire__DSC_5569_JPG_JPG.rf.3be5db4649c20d54ac6ad8846b009374.jpg` | 5569 | 16 |
| test | `kitchen_stove_fire__DSC_5383_JPG_JPG.rf.537d494a6624e0810ac5fc319af9c48e.jpg` | 5383 | `kitchen_stove_fire__DSC_5358_JPG_JPG.rf.811f2724b50d354d85cf54567c4c2d4e.jpg` | 5358 | 25 |
| val | `kitchen_stove_fire__DSC_5448_JPG_JPG.rf.99d893af6234b6af8af6d054df964872.jpg` | 5448 | `kitchen_stove_fire__DSC_5473_JPG_JPG.rf.03c13b2ec1c072ae979a27752297fe31.jpg` | 5473 | 25 |
| val | `kitchen_stove_fire__DSC_5384_JPG_JPG.rf.fb4e80c2feccd49c2e08eddd4e8812df.jpg` | 5384 | `kitchen_stove_fire__DSC_5358_JPG_JPG.rf.811f2724b50d354d85cf54567c4c2d4e.jpg` | 5358 | 26 |
| test | `kitchen_stove_fire__DSC_5385_JPG_JPG.rf.3d1333a932c351ef1ffe898ecdcb7be8.jpg` | 5385 | `kitchen_stove_fire__DSC_5358_JPG_JPG.rf.811f2724b50d354d85cf54567c4c2d4e.jpg` | 5358 | 27 |
| val | `kitchen_stove_fire__DSC_6475_JPG.rf.fe17f80d6c316d46e3c5a3173624cc08.jpg` | 6475 | `kitchen_stove_fire__DSC_6445_JPG.rf.c487c8c2ca50f69e3814b2ae5f438eb7.jpg` | 6445 | 30 |

> 共 36 条 ≤100 配对，完整列表见 `audit.json`。

- val 与 test 之间 DSC 编号 ≤20/≤50/≤100 的 val 图数：11/17/20。

## 6. ks_flame：拍摄日期/时间聚集

从文件名解析 `PXL_YYYYMMDD_HHMMSS...` 或 `YYYYMMDD_HHMMSS...`；`snapshot-*` 无时间信息。

| split | ks_flame 图数 | 可解析时间 | 不可解析 | 日期分布 |
|---|---:|---:|---:|---|
| train | 184 | 129 | 55 | {'2024-09-02': 129} |
| val | 63 | 63 | 0 | {'2024-09-06': 63} |
| test | 57 | 57 | 0 | {'2024-09-15': 57} |

各日期拍摄时段：

| split | 日期 | 图数 | 首张 | 末张 | 时长（秒） |
|---|---|---:|---|---|---:|
| train | 2024-09-02 | 129 | 2024-09-02T15:45:16.054000 | 2024-09-02T21:43:22 | 21485.946 |
| val | 2024-09-06 | 63 | 2024-09-06T12:16:20.187000 | 2024-09-06T12:21:16.168000 | 295.981 |
| test | 2024-09-15 | 57 | 2024-09-15T09:36:28.710000 | 2024-09-15T09:36:28.710000 | 0.000 |

- 跨 split 共享日期：train-val=[]，train-test=[]，val-test=[]。

→ **ks_flame 三个 split 的拍摄日期完全错开**（train 2024-09-02 / val 2024-09-06 / test 2024-09-15），该来源在时间维度上是干净的；但 train 有 55 张 snapshot 无时间戳，无法排除与 val/test 的未知时间关系。

## 7. nofire_real_indoor 与 object_pan：编号段重叠

### 7.1 nofire_real_indoor（`val_<编号>`）

| split | 图数 | 编号最小 | 编号最大 | 唯一编号数 |
|---|---:|---:|---:|---:|
| train | 153 | 4 | 1290 | 153 |
| val | 120 | 7 | 1289 | 120 |
| test | 100 | 15 | 1292 | 100 |

- val：编号区间与 train 重叠 [7, 1289]（长度 1282）；eval 编号落在 train 编号范围内 120/120；到最近 train 编号 min/median/max=1/3.0/16；≤1/≤5/≤20/≤50 = 31/90/120/120。
- test：编号区间与 train 重叠 [15, 1290]（长度 1275）；eval 编号落在 train 编号范围内 99/100；到最近 train 编号 min/median/max=1/3.0/18；≤1/≤5/≤20/≤50 = 25/76/100/100。

- 跨 split 完全相同编号：train-val=0，train-test=0，val-test=0。

### 7.2 object_pan（`<cluster>-<frame>-jpg`）

| split | 图数 | cluster 分布（帧范围） |
|---|---:|---|
| train | 200 | 1:63帧[9-238]; 2:34帧[18-146]; 3:38帧[1-145]; 4:35帧[23-149]; 5:30帧[4-150] |
| val | 33 | 1:5帧[62-78]; 2:19帧[4-150]; 3:2帧[123-146]; 4:3帧[21-140]; 5:4帧[54-97] |
| test | 40 | 1:9帧[39-56]; 2:4帧[1-134]; 3:10帧[27-130]; 4:11帧[5-134]; 5:6帧[36-86] |

**train-val 每个 cluster 的帧区间重叠：**

| cluster | train 帧数/范围 | eval 帧数/范围 | 区间重叠长度 | 最近帧差 min / median |
|---|---|---|---:|---|
| 1 | 63 [9-238] | 5 [62-78] | 16 | 1 / 2 |
| 2 | 34 [18-146] | 19 [4-150] | 128 | 1 / 4 |
| 3 | 38 [1-145] | 2 [123-146] | 22 | 1 / 2.5 |
| 4 | 35 [23-149] | 3 [21-140] | 117 | 1 / 2 |
| 5 | 30 [4-150] | 4 [54-97] | 43 | 1 / 1.5 |

**train-test 每个 cluster 的帧区间重叠：**

| cluster | train 帧数/范围 | eval 帧数/范围 | 区间重叠长度 | 最近帧差 min / median |
|---|---|---|---:|---|
| 1 | 63 [9-238] | 9 [39-56] | 17 | 1 / 12 |
| 2 | 34 [18-146] | 4 [1-134] | 116 | 2 / 15.5 |
| 3 | 38 [1-145] | 10 [27-130] | 103 | 2 / 10.0 |
| 4 | 35 [23-149] | 11 [5-134] | 111 | 1 / 12 |
| 5 | 30 [4-150] | 6 [36-86] | 50 | 1 / 2.5 |

- 跨 split 完全相同的 object_pan group id: train-val=0，train-test=0，val-test=0。
- nofire `val_N` 编号范围与 object_pan 帧号范围的纯数值区间重叠：[4, 238]。两者文件名空间不同（val_N vs <cluster>-<frame>-jpg）；数值区间重叠本身不等于像素重复，仅提示都来自连续帧编号池。

## 8. 四张历史预留图

| 文件 | 大小 | SHA-256 | train | val | test | legacy train manifest |
|---|---:|---|---:|---:|---:|---:|
| `context3_02.jpg` | 519869 | `d58f285d1144b78e97cfe054c7f5d8acabc498f396ccc1315e90163dada2b9c4` | no | no | no | no |
| `context3_03.jpg` | 600948 | `e597dce9b8d3162ff61852632765829a3e49c394d2f9ca669f12de29824794cc` | no | no | no | no |
| `context4_01.jpg` | 791966 | `5449c5c9ec812aea348fed2e6b9d3040d7f0b42c622eed4eb465c1824f828ce3` | no | no | no | no |
| `context4_10.jpg` | 74132 | `642bc4f27e8b0f0b317bcf430cc71bc89ced5a7c245ed290d934b8443c491e3c` | no | no | no | no |

**命中 train/val/test 的数量：0 / 4** → 四张预留图均未泄漏到 train/val/test。

## 9. val/test 独立性结论

### 9.1 证据

1. **exact SHA**：train-val 0 对，train-test 0 对，val-test 0 对。
2. **dHash≤8**：train-val 45 对，train-test 76 对，val-test 45 对；来源构成为 object_pan↔object_pan 83 对、nofire_real_indoor↔nofire_real_indoor 65 对、generic_fire↔nofire_real_indoor 10 对、kitchen_stove_fire↔kitchen_stove_fire 8 对（其中 generic_fire↔nofire 等跨来源对可能包含低纹理误配，需人工抽检；object_pan/nofire/kitchen 同来源对是明确的帧级同源）。
3. **kitchen_stove_fire DSC**：val 有 15/27 张、test 有 10/14 张在 train DSC ±20 内；±50 为 20/14。
4. **nofire_real_indoor**：编号与 train 连续池重叠，val/test 到最近 train 编号中位数分别为 3.0/3.0，≤20 内 120/120 与 100/100。
5. **object_pan**：5/5 个 cluster 在 train-val 存在帧区间重叠；test 为 5/5。
6. **ks_flame**：日期集合 train/val/test 是否相交：{'train_val': [], 'train_test': [], 'val_test': []}（该来源时间上干净，但不能抵消其他来源的泄漏）。

### 9.2 结论

- **val 独立？否**。原因：与 train 有 45 个 dHash<=8 近重复对；kitchen_stove_fire 有 15/27 张 val 图在 train DSC 编号 ±20 内；nofire_real_indoor 有 120/120 张 val 图在 train 编号 ±20 内
- **test 独立？否**。原因：与 train 有 76 个 dHash<=8 近重复对；kitchen_stove_fire 有 10/14 张 test 图在 train DSC 编号 ±20 内；nofire_real_indoor 有 100/100 张 test 图在 train 编号 ±20 内
- **属于什么开发角色**：val（243 图）= 开发期验证集（模型选择/超参/阈值/早停/误差分析）；legacy test（286 图）= 历史版本回归 benchmark（仅用于和历史指标对齐）。
- **能否称独立测试集：不能。** 二者与训练集共享大量同源拍摄序列/编号段；即使 exact SHA 无重复，也不能被视为独立测试集。任何“泛化性能”结论必须换成未见拍摄场次/未见视频源的新测试集，或在报告中明确标注为 development/legacy 评估。

补充依据：`build_manifest.json` 自报 `independent_kitchen=False`；`docs/kitchen_source_extension_v20_plan_20261003.json` 规则原文：“New development images become training-exposed; do not call post-training results independent generalization.”（新增开发图会进入训练暴露，训练后结果不得称为独立泛化。）

### 9.3 可执行建议

1. 训练/模型选择期间只使用 val 做验证，不使用 legacy test 做任何选择；legacy test 仅在最终冻结后跑一次历史对照。
2. 在论文/汇报中把 val/test 标注为 `development split` / `legacy benchmark`，不要写 `independent test set`。
3. 若需独立测试结论：按拍摄日期/视频源/场景分组新建 holdout（本审计已证明 DSC 连拍、ks_flame 日期、nofire/object_pan 帧段都不能随机拆）。

## 10. 异常与限制

| 级别 | 代码 | 说明 |
|---|---|---|
| notice | `v20_train_kitchen_stove_fire_reduced` | v20 train 的 kitchen_stove_fire 仅 44/1445（3.0%），legacy train 原始 kitchen_stove_fire=1045 张，excluded_lineage 1001 张全部为 DSC 灶火图。说明 v20 训练集不是 legacy train 的全量继承，灶火类训练覆盖有限。 |
| notice | `high_empty_label_ratio` | 空标签比例：train 381/1445、val 153/243、test 215/286。单类 fire 数据含大量无火负样本，评估必须同时报告负样本误检指标，不能只看有框图或 mAP。 |
| notice | `ks_flame_snapshot_unknown_time` | train ks_flame 有 55 张 snapshot-* 无文件名时间戳，无法参与日期/时间聚类；其余 train ks_flame 129 张均为 2024-09-02。 |
| info | `v20_data_yaml_has_no_test` | v20 data.yaml 只有 train/val 字段，没有 test 字段；val 指向外部 legacy 目录，286 图 test 仅由 legacy 数据集提供。 |
| warning | `within_split_dhash_repetition` | 同 split 内部 dHash<=8 对：train 2750、val 367、test 2750。说明大量图片来自同视频连续帧，文件数不等于独立样本数；split 内超高内部重复会放大指标方差。 |
| info | `exact_zero_does_not_mean_independent` | exact SHA 跨 split 为 0，但 dHash/DSC/编号段检查显示同源；exact 哈希只排除字节级复制，不能排除同视频相邻帧或重编码/缩放派生图。 |

---

## 附录 A：方法与复现

- 脚本：`model_work/src/audit_yolov8n_data_20261120.py`，无训练/评估代码，不访问 GPU。
- dHash：PIL `convert('L').resize((9,8), LANCZOS)`，8×8 相邻像素比较生成 64 bit；距离为汉明距离。
- exact SHA：对完整文件流式计算 SHA-256。
- 四张预留图：只调用 `sha256_file()`（二进制读取），从未调用 `Image.open()`；`audit.json` 中 `decoded: false`。
- 所有原始数据/标签/划分文件均以只读方式打开。

## 附录 B：审计输入文件哈希

见 §1 表格；`audit.json` 的 `inputs.files` 为机器可读版本。
