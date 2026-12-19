# YOLOv8n板端工程接通与低频测速｜2026-11-21

> 最新现场请读 artifacts/board_diagnosis_20261119/晚间最新状态与交接_20261121.md：当前PID24、200MHz/OFF；NoClip工程模型通过三图数值检查及60秒板端诊断，约12.31fps；训练仍为中断状态，800MHz根因未修复。下文为历史工程记录。

本轮在保留DS训练和板端原模型的条件下，接通了nncase2.9转换、仿真和实际板端推理。DS训练未完成，采用其第28轮保存的best工程快照（checkpoint epoch字段27，SHA494c8884…），只做兼容性与性能诊断，未作为正式检测模型。

## 实际结果

- 输入320×320，YOLOv8n单类fire，量化后按厂商接口适配[1,84,2100]，fire在slot3。
- KPU固定200MHz；静态推理30.4571ms，后处理5.08204ms，正常退出。
- 摄像头采集、模型识别、修正信息面板同时运行，面板保持60秒；记录724条完整帧耗时，中位81.7958ms，换算约12.23帧/秒；P95 83.2358ms。
- 零VB警告、无整机复位，UI和视觉均退出status0，释放和销毁缓冲均返回0，测试后恢复800MHz。
- 旧YOLO11s640在200MHz约3帧/秒；本轮同时改变网络和输入尺寸，不能当同尺寸、同精度的架构公平对比。小蓝焰效果仍须评估。

## 未通过项与验收边界

32张校准图仅从既有训练清单取样，未读取四张预留或隔离素材。三张校准图的仿真中，一张的最大逐锚点火焰置信度偏差0.21548，超过本轮0.2自检阈值；原失败结果保留，不修改阈值冒充通过。该图ONNX/KModel各保留一个高分框，重合度0.93575，峰值置信度0.98665→0.92676，输出形状和其余79个零类通道正常。因此仅继续运行兼容性和速度诊断，不能宣称量化精度验收、独立效果验收或正式发布通过。

尚未完训、校准仅32张、板端仅短时60秒，且实屏画质未目视确认。800MHz无UI也复位的根因和板端SD初始化异常未解决。没有新高频压力测试、没有刷固件或替换默认模型。

## 00:18历史板子状态（已过时）

同次boot af355424-a6d2-43f4-9e9d-885cfaa0d2e5。已恢复旧验收YOLO11s640＋修正面板的当前开机K1会话，控制器PID49，KPU200MHz、视觉OFF；q退出COM6前台会话后包装器恢复800MHz，重启失去临时会话。COM6当前不是msh输入状态，勿直接发送shell命令。Linux sensor_key414/status_bridge420/fire_guard652正常。

原ELF ec2caafd…与原模型ec475725…SHA再次核验一致。新增文件仅在/sharefs/srtp_clean/model_diag_20261121/，保留engineering身份；不是正式模型目录。

## 已可用的转换环境

WSL Ubuntu-22.04：
- Python虚拟环境：/root/srtp-nncase29-20261120/bin/python
- nncase==2.9.0、nncase-kpu==2.9.0、numpy1.26.4、onnx1.16.2、onnxruntime1.20.1。
- 独立.NET7.0.20：/root/srtp-dotnet7-20261120。
- 启动脚本：D:/SRTP_Deploy_20261120/run_env.sh，已设置KPU插件、仿真器PATH、DOTNET_PROCESSOR_COUNT=2及DOTNET_EnableDiagnostics=0。
- 大文件及全部工作产物放D:/SRTP_Deploy_20261120；WSL依赖位于原生Linux文件系统，避免NTFS加载/解包过慢。

可复核的小模型编译与量化仿真自检：
```powershell
wsl -d Ubuntu-22.04 -- bash /mnt/d/SRTP_Deploy_20261120/run_env.sh /mnt/d/SRTP_Deploy_20261120/validate_smoke.py
```
实测生成1240字节KModel，量化输出最大绝对误差0.0007242。受限会话拒绝访问WSL不等于主机没有环境；旧K230-Ubuntu发行版因F盘VHDX路径不存在而不可用，本轮没有修复它。

DS的YOLOV8N_DEPLOY_COMPAT_20261120.md中“缺少nncase/SDK”的描述是本轮搭环境前的历史状态；本轮已经实际生成并上板运行KModel。后续应读取本文件及环境收据，不要据旧描述重复搭建。

## 正式权重完成后的接续

先冻结最终best/last权重与哈希，完成既定320/480/640效果对照，再按实际板端预处理准备更充分的训练来源校准集。不要直接晋升本轮epoch27工程样本。沿用本轮环境生成新目录中的ONNX/KModel，复核数值/框、单图、低频限时视频及完整退出，再讨论默认模型切换。转换成功不代表准确率或高频复位已修复。

工程脚本写有本轮样本绝对路径，不能原样重跑覆盖现有目录；审计副本及SHA见artifacts/board_diagnosis_20261119/capture_probe/v8n_bringup_20261121/。正式训练和现有DS源码均未修改。

原始双串口日志与小型收据：capture_probe/new_v8n320_static_*_20261121.log、new_v8n320_video60_*_20261121.log、runtime_k1_restored_*_20261121.log、v8n_engineering_board_benchmark_20261121.json、nncase29_environment_20261121.json、v8n_engineering_simulation_receipt.json与geometry_receipt.json。


> 最新现场：用户重连后已恢复boot03517b98下的RAM临时K1会话PID13，200MHz/视觉OFF，当前源码面板修正已通过旧模型60秒监督运行195帧且正常退出；不是v8n新测速，也不是高频根因修复。详见板端最新记录。
