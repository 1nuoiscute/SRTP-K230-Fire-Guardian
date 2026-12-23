# K230 中期录制程序

当前板上演示版使用 YOLOv8n `last@640`，KPU 固定 200 MHz。相机 VI0 的 960×540 NV12 画面由独立线程取帧并提交 VO1，另一路 1280×720 RGB 供推理。识别框、面板和数据页共用双缓冲 OSD0。写入前检查 VB 引用，退出时停用视频层后才归还仍持有的预览帧。

开机默认摄像头加状态面板。底板 KEY1 显隐面板，KEY2 切换全屏数据页。副板 K1 开关整套视觉，副板 K2 沿用原 Linux 传感器与 OLED 控制器。无外接传感器时读数显示 `--`。

在原 WSL Ubuntu-22.04 构建环境执行 `bash src/recording_demo/build.sh`，默认产物在 `artifacts/recording_demo_20261124`。脚本目前引用原工作目录和已有诊断缓存。移机需配置其中的 RT-Smart 工具链、MPP 用户库和传感器对象、nncase 2.9.0 RTOS 运行库及对应头文件。`low200.elf` 会在会话结束后恢复原档位，视觉程序在未进入 200 MHz 时拒绝启动。GC2093 是固定焦点，相机适配跳过当前固件不支持的焦点供电 ioctl。

安装复用已有 Linux 准备脚本和大核自启入口。`prepare.sh` 校验基础包并优先选择 `/usr/share/srtp_recording_nv12_20261125`，校验失败时依次尝试之前的两个硬件预览包和基础包，最后发布 `READY`。应用截图只包含 OSD 叠加层。版本身份、按键实测与实屏稳定性记录见[演示版与板端故障复盘](../../docs/K230_RECORDING_DEMO_20261125.md)。


## 视觉遥测候选

    SRTP_VIS1 seq monotonic_ms width height box_count [x1 y1 x2 y2 score ...]

每约 0.5 秒通过 RT-Smart 串口发送一次。坐标来自后处理的原始 VI1 画面，先于旋转、画框和数据页绘制。最多传 12 个框，box_count 始终为实际数量。零框对应有效空检测。视觉停用后由接收端超时判定缺数据。参见 [上位机综合判断](../../tools/board_monitor/README.md#综合判断)。

遥测候选仅涉及视觉 ELF 的换版。当前板上控制器身份独立核对，候选构建目录中的控制器供工程构建检查。

## 双 ABI 大核入口与 VIS2

本分支已接入 [single_owner_vision.cc](single_owner_vision.cc)。以下步骤适用于把改动合入另一份保留相同 VI1 接口的维修版。保留该版本自己的预览、按键、退出和资源释放逻辑。

1. 同目录放入 [dual_vision.h](dual_vision.h)、[dual_vision.cc](dual_vision.cc)、[single_owner_fire.h](single_owner_fire.h) 和 [vis2_telemetry_emitter.h](vis2_telemetry_emitter.h)。构建命令在 `single_owner_vision.cc` 后追加 `dual_vision.cc`，使用 C++17、`-ffp-contract=off` 和原 pthread 链接选项。
2. 删除旧常量 `MW=640,N=8400`。在已有 DIR、SW、SH、RGB_BYTES、seconds() 定义后，把从 `struct Box {` 至 `struct Frame {` 之前的旧 Box 和 Network 替换成一行 `#include "single_owner_fire.h"`。保留 Frame。加载路径仍为 DIR/last640.kmodel，按实际张量选择 ABI，拒绝不匹配的类型、数量或形状。
3. 在 `net=std::make_unique<Network>();` 后同作用域创建 `VisWriter vis;`。在循环的 `auto boxes=net->infer(rgb.data());if(!live)break;` 后、显示旋转和叠加前调用 `vis.submit(begun,boxes);`。begun 是单调时钟秒数。独立线程约 6 Hz 写最新值，慢时覆盖待写帧。原串口 VIS1 仍独立运行。
4. 使用已校验的模型和新 ELF 更新发布包及校验清单。留意 prepare.sh 会优先选择已有的预览覆盖包，确认最终 ELF 哈希和 SINGLE_MODEL_READY 日志。新版 prepare.sh 自动生成模型摘要。手工部署时，在模型目录执行 `sha256sum last640.kmodel > last640.kmodel.sha256`，每次换模型重新生成。缺失或格式错误时关闭 VIS2，读取摘要不会二次验证模型文件。
5. 确认大核能在 `/sharefs/srtp_clean/ui_overlay/status_ram` 创建 vision.v2.next 并 rename 为 vision.v2。只允许一个写者，遗留 .next 会阻止发布。检查非零会话、递增序号和时间戳，再按 [守护部署说明](../../handoff/FROM_GPT_007_STATUS.md) 配置 VIS_ENABLE 和现场 ROI。必须同时部署 fire_guard.awk。

| ABI | KPU 输入 uint8 NCHW | 输入字节 | 输出 float32 | 输出字节 | 火焰通道 |
|---|---|---:|---|---:|---:|
| vendor80_640 | 1×3×640×640 | 1228800 | 1×84×8400 | 2822400 | 7 |
| native1_640x384 | 1×3×384×640 | 737280 | 1×5×5040 | 100800 | 4 |

沿用 CPU 写共享输入张量，不额外启用 ai2d。VI1 必须为紧排 RGB planar 1280×720。各通道按 (四像素和 + 2) / 4 整数下采样，左上对齐 640×360，底部 280 或 24 行填 114。若改用 ai2d，目标尺寸见表，需另做逐字节对照。输出按 xywh 转原图、裁剪、稳定取前 300、IoU > 0.6 抑制、保留前 100。Model::decode 第四参数可调置信度，默认 0.25，受 VIS2 契约限制取值 0.25 至 1。传输保留总数和前 12 框。

### 主机复验

在工作树根目录执行。导出使用本地 ONNX、视频与 M5 固定 PTS，模型目录所在主仓通过 MAIN 指定。第二步在 WSL 运行，需 g++、BusyBox 和 Python 3。交叉构建另需上文的 SDK 缓存。

```sh
python -B tools/board_monitor/export_dual_tensors.py "$MAIN" artifacts/m5_v25_yolo11n_roi6 artifacts/m8
g++ -O2 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off src/recording_demo/dual_vision.cc src/recording_demo/test_dual_vision.cc -o artifacts/m8/driver
python3 -B tools/board_monitor/check_dual_stream.py artifacts/m8/driver artifacts/m8 artifacts/m5_v25_yolo11n_roi6
bash src/recording_demo/build.sh "$PWD/artifacts/m8/elf"
```

驱动只接收形状、画幅、模型前缀、时间和原始 float32 张量。每轮等待 C++ 原子替换文件，再驱动 BusyBox 读取，收到本轮判定才发送下一帧。打印的四项最大误差依次为解码坐标、解码分数、VIS2 还原坐标、VIS2 还原分数。
