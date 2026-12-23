# M8 双 ABI 大核与 VIS2 闭环回执

代码提交 `2c7fd4a6b71baf1a20814252141272944dcf2cb1`，基线 `0733f23`。见[接入清单、缓冲长度与复验命令](../src/recording_demo/README.md#双-abi-大核入口与-vis2)。

## 构建

- Ubuntu 22.04 WSL，G++ 11.4.0，C++17、-O2、-ffp-contract=off、-Wall -Wextra -Werror。双 ABI、错误形状/类型、短缓冲、阈值、同分 top-300、IoU 边界、top-100 和 VIS2 截断测试通过。固定 VI1 两种前处理与 Python 逐字节相同。
- riscv64-unknown-linux-musl-g++ 12.0.1，medany、rv64imafdcv、lp64d。dual_vision.o 零错误，维修版 9a79ce0 入口只读复制后套用清单，repair_preview.o 也编译通过。未改维修工作树。
- nncase 2.9.0 RTOS + MPP 链接成功。本地 artifacts/m8/elf/single_owner_vision.elf SHA-256 为 `e46ad0197bc5ebbdd9f9f5a105c0a4cbfae570d39258d778d87f7440b916ab3a`。三个 ELF 均有链接器 LOAD 段 RWX 警告。二进制、张量不入库。
- Windows 回归 242 + 136 + 150 通过，另 9 项 Linux 专用在 WSL 通过。KEY1 自检和公开仓检查通过。

## ONNX CPU 真张量与板端守护仿真

v25 YOLO11n native1 和 v24 last vendor80 的 ONNX 摘要前缀分别为 57a2d8ecb9d7f56b、c3d25d3844939025。按原视频尺寸、M5 PTS 与 release 缩放重跑推理，逐帧比较 Python decode 和 C++。下表为阈值 0.25 的 NMS 后框数。

|视频|每模型帧数|v25|v24|
|---|---:|---:|---:|
|teppanyaki|67|41|43|
|0.mp4|187|0|0|
|1.mp4|188|188|188|
|gimbaled|168|0|0|
|heater_ignition|113|106|104|
|wok_sunsep|94|77|32|

合计 1634 帧框数一致率 100%，779 框解码最大坐标及分数误差均为 0。VIS2 百万分之一量化后还原最大误差 0.000953047 px、4.99112×10⁻⁷。

v25 三段共 442 帧，C++ 从原始张量解码并原子替换同一 vision.v2，BusyBox fire_guard.sh replay → fire_guard.awk 逐帧确认，传感器模拟 420/800 mV、26℃。0/1 全程 NORMAL/open。铁板烧事件如下，时间单位 ms，退出清理 close 不计。

```text
   0 NORMAL  open
2002 WATCH   open
2336 NORMAL  open
2503 WATCH   open
2669 NORMAL  open
2836 WATCH   open
3670 WARNING closed
5839 NORMAL  closed visual-hold
6006 WARNING closed
6507 NORMAL  closed visual-hold
8509 NORMAL  open
```

仅 Linux 主机仿真与交叉构建。回放按 PTS 握手，未验证实板 KPU 数值、异步写线程调度、sharefs 原子性、实测帧率或实体阀位。上线前须匹配 KModel 摘要、确认部署 ELF、标定现场 ROI 并显式启用 VIS2。
