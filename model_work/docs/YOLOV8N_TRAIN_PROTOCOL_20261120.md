# YOLOv8n 单类火焰训练协议（2026-11-20）

## 1. 目标与边界

本轮在现有 SRTP 项目内新增一个 **YOLOv8n 单类 fire** 实验，用于与当前保留的 YOLO11s 候选做同图、同视频帧、同阈值比较，并准备离线 K230 部署包。烟雾不并入本模型，继续走既有独立烟雾路线。

本轮只做电脑端训练、评估和离线部署包准备：

- 不连接开发板，不刷固件，不覆盖板上模型，不修改启动项。
- 不修改旧数据、标签、划分、旧权重或旧实验。
- 四张历史预留图（`context3_02`、`context3_03`、`context4_01`、`context4_10`）与所有隔离素材不用于训练、预测或调参。
- 开发 val / legacy test 都是已曝光同源开发数据，不能称为独立测试集。

## 2. 数据

| 项目 | 值 |
|---|---|
| 训练清单 | `D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/build_manifest.json` |
| 清单 SHA-256 | `15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa` |
| 训练图 | 1445 唯一图，`train.txt` 2409 个加权条目 |
| 训练标注 | 1949 个 fire 框，381 张空标签 |
| 验证集 | `D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927/images/val`，243 图，115 框，153 空标签 |
| 类别 | `nc=1`, `names={0: fire}` |
| 角色 | 均为同源开发数据；val 用于早停/模型选择，legacy 286 图仅作历史回归 benchmark |

审计详见 [YOLOV8N_DATA_AUDIT_20261120.md](YOLOV8N_DATA_AUDIT_20261120.md)。关键泄漏结论：train/val 有 45 个 dHash≤8 近重复对，train/test 有 76 个；kitchen_stove_fire 的 DSC 连拍编号、nofire_real_indoor 的编号段与 train 均存在重叠。val/test 都不能称独立测试集。

## 3. 预训练权重身份

- 官方下载来源：`https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt`
- 本地路径：`model_work/pretrained/yolov8n.pt`
- SHA-256：`f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`
- 大小：6,549,796 bytes
- 架构核验：3,157,200 参数，80 类 COCO，depth_multiple=0.33，width_multiple=0.25，C2f backbone；加载时日志显示 `Transferred 319/355 items from pretrained weights`。训练后单类头为 3,011,043 参数。

## 4. 训练配置

| 参数 | 值 |
|---|---|
| 起点 | 官方 `yolov8n.pt`（不是 YOLO11s 检查点） |
| epochs | 100 |
| patience | 20 |
| imgsz | 640 |
| batch | 8 |
| seed | 20261120 |
| 优化器 | SGD, lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005 |
| 调度 | warmup_epochs=3.0, cos_lr=True, close_mosaic=10 |
| AMP | True（AMP checks passed） |
| 数据加载 | workers=0（DSH Windows 沙箱禁止 multiprocessing 管道；使用内存中的已解码/缩放图像副本，原始文件与标签未改） |
| 设备 | RTX 5060 Laptop GPU, 8 GB, CUDA 12.13 / torch 2.12.0+cu132 |
| 网络策略 | 全网络微调，不冻结 backbone，不使用 YOLO11s 的自定义极低 lr / 仅检测头配置 |

## 5. 运行命令

```powershell
$py = 'C:\Users\ASUS\miniconda3\python.exe'
$root = 'C:\Users\ASUS\Documents\ChatGPT\SRTP'

# 1) 少量 batch 冒烟（3 或 20 个真实 optimizer step；只写新目录）
& $py -B "$root\model_work\src\train_yolov8n_fire_20261120.py" `
  --out "$root\model_work\runs\fire-yolov8n-smoke-r7-20261120" --smoke-batches 3

# 2) 正式训练（独立新目录，不覆盖 smoke）
& $py -B "$root\model_work\src\train_yolov8n_fire_20261120.py" `
  --out "$root\model_work\runs\fire-yolov8n-baseline-r2-20261120" --workers 0
```

正式训练日志：`model_work/yolov8n_train_r2_20261120.log`；训练输出：`model_work/runs/fire-yolov8n-baseline-r2-20261120/native/`（`best.pt`、`last.pt`、`results.csv`、`args.yaml`、曲线）。

## 6. 评估协议

- 与 YOLO11s 对照使用 `model_work/out/fire_resolution_20261029/predictions.jsonl` 的 1305 个同身份输入：286 张 legacy test、5 张蓝焰诊断图、9 段视频共 1014 帧（视频 7 全 734 帧 + 其他 8 段 307 采样帧，去重后 1014）。
- 固定阈值：conf=0.25、NMS IoU=0.6、max_det=300、FP32、rect=True、GPU 0。
- YOLOv8n best/last 分别测试 320/480/640；保留的 YOLO11s 候选 v16 best、v18 last 在 640 下同批比较。
- AP 另在原始 243 图开发 val 与 286 图 legacy test 上用 Ultralytics `val` 计算（conf=0.001, IoU=0.6）。
- 代表性画框：蓝焰 5 图、视频 7 第 560/714 帧、legacy 漏检与无火误检案例。

## 7. 解释边界

- 电脑 GPU 上的 FPS/耗时不是 K230 板端 FPS。
- 摄像头预览帧率不是识别帧率。
- 没有板端实测时，所有板端性能均写“未验证”；不承诺 30 帧。
- 现有厂商 `ob_det.elf` 是 80 类 `[1,84,N]` 接口；单类模型必须通过 slot 3（fire）适配，不能直接覆盖旧模型或谎称兼容。
- 本机没有 nncase 2.9.0/K230 SDK，KModel 未生成；详见 [YOLOV8N_DEPLOY_COMPAT_20261120.md](YOLOV8N_DEPLOY_COMPAT_20261120.md)。
