# YOLOv8n 单类火焰训练与 YOLO11s 对照结果（2026-11-20）

> 电脑端训练、开发集评估与离线部署包准备。未连接或操作开发板，不刷固件，不覆盖板上模型。

## 1. 训练结果

- 正式目录：`model_work/runs/fire-yolov8n-baseline-r2-20261120`
- 完成轮数：**61**；best epoch：**54**；best fitness(mAP50-95)：**0.0467**
- best.pt：`model_work\runs\fire-yolov8n-baseline-r2-20261120\native\weights\best.pt`，SHA-256 `7969db8f8aa8813d18e5a0edffa58367089a6d07943c01d9fa1e3814d828fa53`，12330495 bytes
- last.pt：`model_work\runs\fire-yolov8n-baseline-r2-20261120\native\weights\last.pt`，SHA-256 `db5a913cc31446a4b9098bacbdbb0357bb8ed2db85d4531e11ffb5060886efd0`，12331391 bytes
- results.csv SHA-256：`c9568ead34234f83e1e4d31cbecedd12ecd2290741a3d595120a283baa43daf8`

## 2. AP 指标（原始 243 图开发 val 与 286 图 legacy benchmark）

| 权重/输入 | val P | val R | val mAP50 | val mAP50-95 | legacy P | legacy R | legacy mAP50 | legacy mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| yolov8n_best@320 | 0.3283 | 0.2870 | 0.1472 | 0.0325 | 0.3728 | 0.3247 | 0.1495 | 0.0409 |
| yolov8n_best@480 | 0.3923 | 0.4348 | 0.2366 | 0.0491 | 0.2358 | 0.1948 | 0.0883 | 0.0180 |
| yolov8n_best@640 | 0.3217 | 0.4435 | 0.1842 | 0.0475 | 0.5100 | 0.4935 | 0.3216 | 0.0421 |
| yolov8n_last@320 | 0.2029 | 0.2783 | 0.1239 | 0.0244 | 0.4441 | 0.3896 | 0.1879 | 0.0325 |
| yolov8n_last@480 | 0.2972 | 0.3913 | 0.1682 | 0.0356 | 0.2373 | 0.4729 | 0.1425 | 0.0394 |
| yolov8n_last@640 | 0.2939 | 0.4087 | 0.1861 | 0.0373 | 0.5653 | 0.6081 | 0.3886 | 0.0689 |
| yolo11s_v16_best@640 | 0.5841 | 0.6783 | 0.4863 | 0.1239 | 0.6976 | 0.7662 | 0.6529 | 0.1411 |
| yolo11s_v18_last@640 | 0.4594 | 0.6435 | 0.4413 | 0.1016 | 0.6646 | 0.5584 | 0.5357 | 0.1046 |

完整机读表：[YOLOV8N_FIRE_20261120_COMPARISON.csv](YOLOV8N_FIRE_20261120_COMPARISON.csv)。

## 3. 固定 conf=0.25 / NMS IoU=0.6 的 legacy 回归与视频指标

| 权重/输入 | legacy TP/FP/FN | P | R | F1 | 紧框 F1@.5 | 蓝焰定位/5 | 视频7无框帧 |
|---|---:|---:|---:|---:|---:|---:|---:|
| yolov8n_best@320 | 5/35/72 | 0.1250 | 0.0649 | 0.0855 | 1.0000 | 4/5 | 27/734 |
| yolov8n_best@480 | 15/47/62 | 0.2419 | 0.1948 | 0.2158 | 0.9677 | 4/5 | 27/734 |
| yolov8n_best@640 | 44/107/33 | 0.2914 | 0.5714 | 0.3860 | 0.9677 | 3/5 | 26/734 |
| yolov8n_last@320 | 1/29/76 | 0.0333 | 0.0130 | 0.0187 | 1.0000 | 4/5 | 27/734 |
| yolov8n_last@480 | 2/37/75 | 0.0513 | 0.0260 | 0.0345 | 1.0000 | 3/5 | 27/734 |
| yolov8n_last@640 | 45/40/32 | 0.5294 | 0.5844 | 0.5556 | 1.0000 | 3/5 | 46/734 |
| yolo11s_v16_best@640 | 60/38/17 | 0.6122 | 0.7792 | 0.6857 | 0.3750 | 4/5 | 41/734 |
| yolo11s_v18_last@640 | 48/45/29 | 0.5161 | 0.6234 | 0.5647 | 0.6667 | 4/5 | 63/734 |

## 4. 分阶段耗时（电脑 GPU，batch=1）

| 权重/输入 | 预处理中位数 ms | 推理中位数 ms | 后处理中位数 ms | 完整 wall 中位数 ms | wall p95 ms |
|---|---:|---:|---:|---:|---:|
| yolov8n_best@320 | 2.29 | 43.22 | 6.27 | 52.47 | 63.07 |
| yolov8n_best@480 | 3.47 | 42.68 | 6.30 | 53.14 | 64.03 |
| yolov8n_best@640 | 3.71 | 42.77 | 6.38 | 53.75 | 66.35 |
| yolov8n_last@320 | 2.12 | 42.90 | 6.20 | 51.82 | 62.43 |
| yolov8n_last@480 | 3.48 | 42.68 | 6.28 | 53.09 | 63.78 |
| yolov8n_last@640 | 3.70 | 42.76 | 6.31 | 53.56 | 64.15 |
| yolo11s_v16_best@640 | 3.67 | 52.24 | 6.39 | 63.14 | 75.55 |
| yolo11s_v18_last@640 | 3.67 | 52.26 | 6.86 | 63.65 | 75.55 |

> 以上是 RTX 5060 Laptop GPU 上 batch=1、FP32、rect=True 的电脑端测量；不是 K230 板端耗时，不能换算板端 FPS。

## 5. 代表性画框结果

| 序号 | 案例 | 类型 | GT | YOLO11s v18@640 框 | YOLOv8n best@640 框 | YOLOv8n best@320 框 |
|---:|---|---|---:|---:|---:|---:|
| 1 | `blue/blue_cardoner` | blue/— | 0 | 0 | 0 | 0 |
| 2 | `blue/blue_bogtar` | blue/— | 0 | 3 | 1 | 1 |
| 3 | `blue/blue_stovetop` | blue/— | 0 | 1 | 1 | 1 |
| 4 | `blue/blue_ka23` | blue/— | 0 | 1 | 1 | 1 |
| 5 | `blue/blue_oven` | blue/— | 0 | 1 | 1 | 1 |
| 6 | `video/7/560` | video/— | 0 | 0 | 1 | 1 |
| 7 | `video/7/714` | video/— | 0 | 0 | 1 | 1 |
| 8 | `legacy/ks_flame__PXL_20240915_093628710_0213_png.rf.1c6188d5c1837ce8cc5bb4b996fc83e8.jpg` | legacy/ks_flame | 1 | 1 | 0 | 1 |
| 9 | `legacy/ks_flame__PXL_20240915_093628710_0121_png.rf.3d79a1d5cf4ce454c8a9b83e6a412cb4.jpg` | legacy/ks_flame | 1 | 2 | 0 | 0 |
| 10 | `legacy/ks_flame__PXL_20240915_093628710_0117_png.rf.75e6b2d82f14c9ad7502d8bb25d8eb03.jpg` | legacy/ks_flame | 1 | 1 | 0 | 0 |
| 11 | `legacy/nofire_real_indoor__val_907.jpg` | legacy/nofire_real_indoor | 0 | 2 | 1 | 0 |
| 12 | `legacy/nofire_real_indoor__val_72.jpg` | legacy/nofire_real_indoor | 0 | 1 | 1 | 1 |
| 13 | `legacy/nofire_real_indoor__val_659.jpg` | legacy/nofire_real_indoor | 0 | 0 | 1 | 0 |
| 14 | `legacy/nofire_real_indoor__val_625.jpg` | legacy/nofire_real_indoor | 0 | 1 | 1 | 0 |

图片目录：`model_work/out/yolov8n_comparison_20261120/representative/`。

## 6. ONNX 导出与一致性

| 权重 | 尺寸 | ONNX SHA-256 | 原始输出最大差 | 框数一致 | 最大框坐标差 px | 最大置信度差 |
|---|---:|---|---:|---|---:|---:|
| best | 320 | `926822603504003cfd283d2b9189b76fa7b64fbde354043c03add769ecb8c5ba` | 0.00032 | True | 0.0000 | 0.000000 |
| best | 480 | `3f8a93bef8c1524cd5cf8db972b496a0170e0d169658233bfb8a3b20a37b8cad` | 0.0018 | True | 0.0000 | 0.000001 |
| best | 640 | `4529717e6a75cfc33cee7353ad52bc5039f95cbd8e82a6a2cc0e5a0328ab2c7f` | 0.000702 | True | 0.0001 | 0.000001 |
| last | 320 | `02fc5f0113734e768848c86f0902030a7a1a40c0d5168b31969a9359439d12cb` | 0.000412 | True | 0.0000 | 0.000000 |
| last | 480 | `d9b6812fca556d4179d4f4b61da9bed4fddc6fcca651ebb0ff61294018f1e2bf` | 0.000458 | True | 0.0000 | 0.000000 |
| last | 640 | `d188ea059bfafac1c75d52a01ce2249f1ab0d5b1f8345714440057cefc231a07` | 0.000458 | True | 0.0000 | 0.000001 |

**全部 parity 通过：True**。ONNX 为单类原始头 `[1,5,N]`；厂商 80 类适配另见 `YOLOV8N_DEPLOY_COMPAT_20261120.md`。

## 7. 部署结论

- 已在既有 WSL `Ubuntu-22.04` / nncase 2.9.0 环境离线生成 **320/480/640 三个 best KModel**（`model_work/deploy/yolov8n_fire_20261120/kmodel/`，fire=channel 7，输出 `[1,84,N]`）；**未上板验证**，未用旧文件名伪装新模型。历史 `YOLOV8N_DEPLOY_COMPAT_20261120.md` 中“无 nncase”段落为 2026-11-20 状态，已被 2026-11-21 更新行覆盖。
- 旧厂商 ELF 是 80 类 `[1,84,N]` 接口；若沿用必须使用单类 fire→slot 3 的适配 ONNX，额外 84N vs 5N 输出约 16.8 倍、后处理元素操作约 27.3 倍。适配文件位于 `model_work/deploy/yolov8n_fire_20261120/vendor80/`。
- 推荐输入尺寸：**准确率优先以 640 为准（尤其 legacy 回归，last@640 mAP50≈0.389、固定阈值 F1≈0.556）；480 在 val 的 mAP50 虽然更高，但 legacy mAP50 明显更低，当前数据不足以支持它作为折中；320 仅作为接受明显精度损失后的速度候选。** 本次电脑 GPU batch=1 的推理耗时受低功耗/固定开销影响，320/480/640 的 `inference` 中位数约 39–42 ms，不能把电脑端差异直接当 K230 板端收益。所有板端 FPS 均未验证，不承诺 30 帧。
- 当前最值得保留的 YOLOv8n 权重：`best.pt`（val 选择）和 `last.pt`（legacy 固定阈值 F1 更好）；两者均需按业务阈值复选，不能只看一个总 mAP。

## 8. 数据与环境核对

- 训练清单 `D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/build_manifest.json` SHA-256 `15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa`，1445 唯一图 / 2409 加权条目，`nc=1 names={0:fire}`。
- 开发 val 243 图（115 框、153 空标签）；legacy 286 图（77 框、215 空标签）。
- exact SHA 重复：train-val 0、train-test 0、val-test 0；dHash≤8 近重复：train-val 45、train-test 76。kitchen_stove_fire 的 DSC ±20 邻接 val 15/27、test 10/14；nofire_real_indoor 编号 ±20 内 val 120/120、test 100/100。
- **val 与 legacy test 都是同源开发数据，不是独立测试集**；四张历史预留图（context3_02/03、context4_01/10）SHA 命中 train/val/test 为 0/4，未参与训练、预测或调参。
- 官方预训练权重 `model_work/pretrained/yolov8n.pt` SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`，3,157,200 参数、80 类 COCO；加载日志 `Transferred 319/355 items`。

## 9. 训练过程与复现

- 正式配置：imgsz=640、epochs=100、patience=20、batch=8、SGD lr0=0.01、lrf=0.01、momentum=0.937、weight_decay=0.0005、cos_lr、warmup=3、close_mosaic=10、seed=20261120、FP32/AMP；全网络微调，无冻结 backbone。
- 实际完成 **61 个 epoch**，best epoch **54**；两次 Windows page-file/内存分配失败分别发生在 epoch 61 附近（原始脚本最终没有写出 `training_complete.json`，本报告已补录 `training_complete.json` 并保留失败日志）。这不是把失败隐藏成 100 轮完成。
- 另做了一个 mosaic-off/AdamW 1e-3 的小型 refinement（`model_work/runs/fire-yolov8n-refine-20261121`），15 个 epoch 后主动停止；其 val mAP50≈0.192、legacy 286 mAP50≈0.155，未优于基线，未选为交付权重。
- best/last 及 `results.csv`、`args.yaml`、训练日志均在 `model_work/runs/fire-yolov8n-baseline-r2-20261120/`；原始训练日志 `model_work/yolov8n_train_r2_20261120.log`、`model_work/yolov8n_resume_20261121_r2.log`。
- 复现命令：`python -B model_work/src/train_yolov8n_fire_20261120.py --out <new-dir> --workers 0`；评估：`python -B model_work/src/eval_yolov8n_20261120.py --training model_work/runs/fire-yolov8n-baseline-r2-20261120 --out <new-dir>`；ONNX：`python -B model_work/src/export_yolov8n_20261120.py --training ... --out ... --parity-image <image>`。
- 环境：Python 3.13.13、torch 2.12.0+cu132、ultralytics 8.4.70、RTX 5060 Laptop 8 GB、驱动 591.86、cuDNN 9.2。

## 10. 交付与未验证事项

- 权重：`model_work/runs/fire-yolov8n-baseline-r2-20261120/native/weights/best.pt`、`last.pt`；部署副本在 `model_work/deploy/yolov8n_fire_20261120/weights/`。
- ONNX：`model_work/deploy/yolov8n_fire_20261120/onnx/`（单类 `[1,5,N]`）及 `vendor80/`（旧厂商 80 类适配 `[1,84,N]`，fire=class slot 3/channel 7）。
- 每个尺寸的预处理、量化校准、输入输出形状与类别映射：已完成 ONNX 输入/输出形状及 PyTorch/ONNX 数值一致性；已用 WSL nncase 2.9.0、100 张 v20 训练图对 best 的 320/480/640 做离线 PTQ，生成 KModel；`kmodel_manifest.json` 记录 3 张校准图的 ONNX/Simulator 数值冒烟，79 个非 fire 类通道最大绝对值为 0。KModel 的 SHA-256 与尺寸见 `YOLOV8N_FIRE_20261120_HASHES.md`。
- 未验证：K230 板端 FPS、真实摄像头识别帧率、板上内存/后处理开销、量化精度损失、KModel 板端兼容性、长时间稳定性；未连接开发板、未刷固件、未覆盖板上模型、未修改启动项。
- 仓库中已有的 `model_work/docs/BOARD_YOLOV8N_BRINGUP_20261121.md` 记录的是另一条工程化快照（epoch27 中间权重）的板端诊断，不是本报告最终 `best.pt/last.pt` 的板端验收；两类证据不能混用。

## 11. 完整运行命令

```powershell
$py = 'C:\Users\ASUS\miniconda3\python.exe'
$root = 'C:\Users\ASUS\Documents\ChatGPT\SRTP'

# 0) 数据只读审计（输出 audit.json 与报告）
& $py -B "$root\model_work\src\audit_yolov8n_data_20261120.py"

# 1) 3-batch 冒烟（独立新目录）
& $py -B "$root\model_work\src\train_yolov8n_fire_20261120.py" `
  --out "$root\model_work\runs\fire-yolov8n-smoke-r7-20261120" --smoke-batches 3

# 2) 正式训练（新目录；本机 Windows page-file 限制需 workers=0）
& $py -B "$root\model_work\src\train_yolov8n_fire_20261120.py" `
  --out "$root\model_work\runs\fire-yolov8n-baseline-r2-20261120" --workers 0

# 若被 page-file 中断，可保守续训（--cache-images 600 限制内存）
& $py -B "$root\model_work\src\train_yolov8n_fire_20261120.py" `
  --out "$root\model_work\runs\fire-yolov8n-baseline-r2-20261120" `
  --workers 0 --resume --cache-images 600

# 3) 同输入 1305 行评估（YOLOv8n 320/480/640 + YOLO11s v16/v18 @640）
& $py -B "$root\model_work\src\eval_yolov8n_20261120.py" `
  --training "$root\model_work\runs\fire-yolov8n-baseline-r2-20261120" `
  --out "$root\model_work\out\yolov8n_comparison_20261120"

# 4) 导出原始单类 ONNX（320/480/640）并校验 PyTorch/ONNX
& $py -B "$root\model_work\src\export_yolov8n_20261120.py" `
  --training "$root\model_work\runs\fire-yolov8n-baseline-r2-20261120" `
  --out "$root\model_work\out\yolov8n_onnx_r2_20261121" `
  --parity-image "D:\SRTP_Datasets\kitchen_fire_binary_codex_20260927\images\val\kitchen_stove_fire__DSC_5174_JPG_JPG.rf.ff60ed2af1f6dcf0a0e3ff12ae1e5fc4.jpg"

# 5) 组装部署包（含厂商80类适配；KModel 因缺少 nncase 2.9.0/SDK 不生成）
& $py -B "$root\model_work\src\prepare_yolov8n_deploy_20261120.py" `
  --training "$root\model_work\runs\fire-yolov8n-baseline-r2-20261120" `
  --onnx "$root\model_work\out\yolov8n_onnx_r2_20261121" `
  --out "$root\model_work\deploy\yolov8n_fire_20261120"

# 6) 适配器单元测试（8 项）
& $py -B -m unittest "$root\model_work\src\test_make_vendor80_onnx_yolov8n_20261120.py"
```

完整哈希清单见 `YOLOV8N_FIRE_20261120_HASHES.md` 和 `YOLOV8N_FIRE_20261120_MANIFEST.json`；部署检查见 `YOLOV8N_DEPLOY_COMPAT_20261120.md`。
