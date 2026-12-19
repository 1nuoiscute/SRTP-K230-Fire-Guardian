# 录制、模型与上位机分支的 VIS2 接入草案（2026-12-19）

2026-12-20 更新。文件交集、两处视觉主循环冲突、合入次序和回滚节点以[固定提交审计](MERGE_PLAN_20261220.md)为准。v22 的 Drop-in 替换不需要这份补丁。这里的生产者是可单独编译的主机原型，尚未接入 K230 的推理和共享文件系统。

## 保持原有入口

- 在 `src/recording_demo/single_owner_vision.cc` 保留 `vision_telemetry.h`、VIS1 串口记录及 KEY1 / KEY2 / 标定快照。`src/recording_demo/vis2_telemetry_emitter.h` 提供新的单头文件接口。旧的 `src/key_controls/fusion_vision_v2.h` 转发到同一个实现，复制旧入口时需保留两者的相对路径。
- 保留 R 的 `if(display)` 预览条件、无显示时的按键保护、按需刷新、空帧校验及退出逻辑。新投递点不依赖 `display` 或 OSD 刷新。不开第二个相机、KPU 或显示所有者。
- 另加显式开关，默认关闭。在模型加载阶段核对正在运行的 KModel 全量 SHA-256，得到 `char model_prefix[17]`。v22 交接文件前缀为 `ea58a3f3dd33a3e3`。PC 评测中的 ONNX 前缀只用于模拟链路。
- 使用系统启动内递增的非零 `uint64_t session`。若看不到同一个可靠时基，须由两核协商代次，不能假定任意随机数满足顺序。`ts_ms` 取 RT 侧单调采集时间。Linux 按到达时刻判新鲜度，不将两个核的计时器直接相减。

## C++ 投递草案

合入 `R` 以后复核 `net->infer(rgb.data())` 返回的仍为未旋转 VI1 坐标的 `Box{x1,y1,x2,y2,score}`，按分数降序排列。接入点在检测返回并检查 `live` 后，任何旋转、OSD、录制绘制之前。`next_telemetry` 在循环外初始化为零。`srtp_vis2_pack` 已有主机编译与跨语言测试。`writer.try_offer` 表示待接入的单写者队列接口，不能在采集线程直接调用文件写入。

```cpp
#include "vis2_telemetry_emitter.h"

// Inside the existing post-inference sampling block.
if (begun >= next_telemetry) {
    emit_vision(frames + 1, begun, SW, SH, boxes);  // keep VIS1
    if (vis2_enabled) {
        SrtpVisionV2 snapshot{};
        const bool valid = srtp_vis2_pack(
            &snapshot, session, static_cast<uint64_t>(frames) + 1,
            static_cast<uint64_t>(begun * 1000.0), SW, SH,
            model_prefix, boxes.data(), boxes.size());
        if (!valid) ++vis2_invalid;
        else if (!writer.try_offer(snapshot)) ++vis2_busy;
    }
    next_telemetry = begun + 0.5;
}

// In the sole writer, on a private local snapshot.
if (srtp_vis2_publish(vision_path, &snapshot) != 0) ++vis2_write_errors;
```

`try_offer` 应仅拷贝结构体值，采用有界单槽和一次非阻塞尝试。写线程取走副本后立即释放队列，再做 I/O。生产者遇忙记数并继续，不引用 `boxes.data()` 的后续生命周期。必须规定关闭顺序、线程退出及文件系统失去响应时的看门狗边界，单头文件不负责线程或实时调度。实际 RT 工具链对 POSIX 原语的支持和共享挂载可见性都待板测。

## 帧契约与故障行为

单行 ASCII，空格分隔，末尾恰好一个 LF。结构体内存布局不直接上链。建议目标路径 `/sharefs/srtp_clean/ui_overlay/status_ram/vision.v2`。同目录单写者独占创建 `.next`，循环处理短写与 EINTR，关闭成功后原子替换。原型使用固定栈数组和十进制整数编码，不调用堆分配或格式化文件流。它不承诺持久化、共享文件系统时延或 RTOS 支持。

```text
SRTP_VIS2 session seq ts_ms width height box_count max_conf model_sha_prefix [x1 y1 x2 y2 score]...\n
```

- `session`、`seq`、`ts_ms` 为无符号 64 位，前两项非零。`width/height` 为 1 到 4096，`box_count` 为 NMS 后 0 到 100 的原始框数。只发前 `min(box_count,12)` 个框，截断必须保留原计数。
- 坐标按原图宽高分别归一化后乘百万，四舍五入。分数也用百万分数，范围 250000 到 1000000。左右、上下边界严格有序，取整坍缩整帧拒绝。最大分数等于第一框分数，空帧传 0。前缀恰为 16 个小写十六进制字符。Linux 用 `read_record` 与 `parse_vision` 消费。
- RT 以 `frames+1` 间歇上报时，序号可跳，3/5 以新鲜、不同的上报样本计。源时间或到达间隔超过 1.6 s 重新累计。若为每帧发送或单独连续计数，可开启 `require_adjacent_seq`。静止反光对照始终要求连续帧。默认旧路径未启用确认门控。
- 遗留 `.next` 会使发布失败，并保留旧快照。只有确认写者已停止、文件归属明确后才由维护者清理。生产失败不伪造空帧。旧快照不会刷新视觉覆盖。现有状态桥序号冻结超过 6 s 的保护继续独立工作。
- 双类时使用 `SRTP_VIS3`，在 VIS2 的火焰框列表末尾追加 `smoke_count smoke_peak [x1 y1 x2 y2 score]...`。烟框同样最多传 12 个，单独降序、独立峰值。VIS2 拒绝多余尾字段。当前仅预埋 Python 消费端，尚无双类模型输出 ABI 和 C 生产者。

## 仅主机验证

```powershell
python -B -m unittest discover -s src/key_controls -p 'test_vis2_emitter.py' -v
python -B -m unittest discover -s src/key_controls -p 'test_host_contracts.py' -v
python -B -m unittest discover -s src/key_controls -p 'test_visual_policy.py' -v
```

第一组以 GCC C11 及 G++ C++17 编译 [C 夹具](../src/recording_demo/test_vis2_telemetry_emitter.c)，验证空帧、单框、12 框、100 框截断、64 位上界、覆盖旧文件、错误顺序、无效坐标、失效文件与 C++ 检测框值拷贝。再以 Python 原始解析器逐字段核对 LF、分数、像素及身份。第二组覆盖旧入口和模拟 Shell。第三组含 `python -S` 子进程，未连接硬件。
