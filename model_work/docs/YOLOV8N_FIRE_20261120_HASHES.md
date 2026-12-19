# YOLOv8n 单类火焰：数据、模型、版本与 SHA-256 清单（2026-11-20/21）

## 数据

| 项目 | 路径 | SHA-256 |
|---|---|---|
| v20 训练清单 | `D:\SRTP_Datasets\fire_kitchen_source_v20_20261003\build_manifest.json` | `15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa` |
| v20 train.txt | `D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/train.txt` | `148b3fd6c97c815399f2c813ccb33d1322c796b61cb4937a8cd0740d2a35c59d` |
| v20 data.yaml | `D:/SRTP_Datasets/fire_kitchen_source_v20_20261003/data.yaml` | `183d69e62f9651de158ad07d9c4fe8d9546c25eae4f2747b0c8e226ca7aab079` |
| legacy manifest.csv | `D:/SRTP_Datasets/kitchen_fire_binary_codex_20260927/manifest.csv` | `00df0d72e3b967592dcd6b2f0d17dadd862a4bff6e9b56e4491ac07c1e99fd8f` |

## 模型与部署文件

| 文件 | SHA-256 | 字节 |
|---|---:|---:|
| official yolov8n.pt | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` | 6549796 |
| baseline best.pt | `7969db8f8aa8813d18e5a0edffa58367089a6d07943c01d9fa1e3814d828fa53` | 12330495 |
| baseline last.pt | `db5a913cc31446a4b9098bacbdbb0357bb8ed2db85d4531e11ffb5060886efd0` | 12331391 |
| deploy/weights/yolov8n_fire_best.pt | `7969db8f8aa8813d18e5a0edffa58367089a6d07943c01d9fa1e3814d828fa53` | 12330495 |
| deploy/weights/yolov8n_fire_last.pt | `db5a913cc31446a4b9098bacbdbb0357bb8ed2db85d4531e11ffb5060886efd0` | 12331391 |
| deploy/onnx/yolov8n_fire_best_320.onnx | `926822603504003cfd283d2b9189b76fa7b64fbde354043c03add769ecb8c5ba` | 12112448 |
| deploy/onnx/yolov8n_fire_best_480.onnx | `3f8a93bef8c1524cd5cf8db972b496a0170e0d169658233bfb8a3b20a37b8cad` | 12164952 |
| deploy/onnx/yolov8n_fire_best_640.onnx | `4529717e6a75cfc33cee7353ad52bc5039f95cbd8e82a6a2cc0e5a0328ab2c7f` | 12238452 |
| deploy/onnx/yolov8n_fire_last_320.onnx | `02fc5f0113734e768848c86f0902030a7a1a40c0d5168b31969a9359439d12cb` | 12112448 |
| deploy/onnx/yolov8n_fire_last_480.onnx | `d9b6812fca556d4179d4f4b61da9bed4fddc6fcca651ebb0ff61294018f1e2bf` | 12164952 |
| deploy/onnx/yolov8n_fire_last_640.onnx | `d188ea059bfafac1c75d52a01ce2249f1ab0d5b1f8345714440057cefc231a07` | 12238452 |
| deploy/vendor80/yolov8n_fire_best_320_vendor80.onnx | `089eb387e3b0fa57c808e20b88cdcd10d11f3fe070c663b5164b5a577e8d3789` | 12793242 |
| deploy/vendor80/yolov8n_fire_best_480_vendor80.onnx | `1fdacc95e6653c10fecf1129f4bf8c3bed2153b1ad3a37ad61fae3cefb6f8f90` | 13675248 |
| deploy/vendor80/yolov8n_fire_best_640_vendor80.onnx | `05e7a585550e0ebdc9189fb425652281ff5b075f218f8dfaf015db1e291d67ee` | 14910090 |
| deploy/vendor80/yolov8n_fire_last_320_vendor80.onnx | `fbdc9501065d25c023c12e15020fd83ba7c3cf06ba260538d4b23e668e4310d9` | 12793242 |
| deploy/vendor80/yolov8n_fire_last_480_vendor80.onnx | `5220988c0577c126345e54c35fb512dfef5a81906443ee6ad7a4b2e6fe6900e3` | 13675248 |
| deploy/vendor80/yolov8n_fire_last_640_vendor80.onnx | `57cd6fbac56f0557d59a296e17ea7de96eb175076b32f0f8236305f64d38ef29` | 14910090 |
| deploy/kmodel/yolov8n_fire_best_320_vendor80.kmodel | `16c77a802716dee913dd4f48475947196dd667e93f22248b1a459c7c5a6362c8` | 4011256 |
| deploy/kmodel/yolov8n_fire_best_480_vendor80.kmodel | `65c91c36b63983e960440f98ef2bdc49a67c7a582fc782d50b9233a55dc805c7` | 4972280 |
| deploy/kmodel/yolov8n_fire_best_640_vendor80.kmodel | `7e07d80da0651ac718dacde9240552b1b1b5c041aad6677bdcb5b437156a49f3` | 6325400 |
| report | `7ba39de6598649bcb321c426c1cbc50491fc5567df6384d5eb551e44c062a55f` | 13713 |

## 版本

- Python: 3.13.13
- torch: 2.12.0+cu132
- ultralytics: 8.4.70
- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- 驱动: 591.86

## 备注

- 四张历史预留图 SHA 命中 train/val/test 为 0/4；数据审计见 `YOLOV8N_DATA_AUDIT_20261120.md`。
- KModel 已在 WSL nncase 2.9.0 离线生成（best 320/480/640），未上板验证；见 `deploy/yolov8n_fire_20261120/kmodel/kmodel_manifest.json`。
- 报告：`YOLOV8N_FIRE_20261120_REPORT.md`。
