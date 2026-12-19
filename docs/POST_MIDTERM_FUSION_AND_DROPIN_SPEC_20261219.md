# K230 中期后交接 · Drop-in 模型、融合守护和离线告警

2026-12-19 · 分支 `codex/board-monitor-0.1.0`

**替换模型与启用新遥测是两次独立变更**。兼容的 640×640 vendor80 KModel 可以沿用现有视觉 ELF。新增文件协议、显示阈值和小核守护仍是源码候选。本轮仅进行了 Windows 主机 CPU 回放、模拟文件故障注入、主机 C/C++ 数学与协议测试、回环 MQTT 测试。没有连接开发板，没有进行量化、交叉构建、硬件关阀或实屏验收。

## 1. 给拿板队友的替换步骤

### 1.1 先核对 ABI

以 [single_owner_vision.cc](../src/recording_demo/single_owner_vision.cc) 的 `Network` 为准。请交付新 ONNX 和 KModel 各自的完整 SHA-256、转换记录、输入归一化、类别映射和固定输入对照。两种文件有各自的哈希。

| 项目 | 沿用当前 ELF 的要求 |
|---|---|
| 输入 | 唯一的 uint8 `[1,3,640,640]`，RGB 平面 NCHW，KModel 内部承担所需的归一化 |
| 输出 | 唯一的 float32 `[1,84,8400]`，0–3 通道是输入像素单位的 cx、cy、w、h，零基通道 7 是 fire 最终分数 |
| 布局 | 通道优先，无额外 objectness 乘法、sigmoid、图内 NMS 或转置。用确定的有火样本核验通道 7，形状相同不能证明类别相同 |
| 视觉链 | VI1 原图 1280×720。每通道 2×2 方块求和加 2 再整除 4，贴左上角得到 640×360，下面 280 行填 114。映回原图乘 2，裁剪后去退化框 |
| 后处理 | `score >= 0.25`，按分数降序取前 300，严格 `IoU > 0.6` 才抑制，最多保留 100。原生 `[1,5,8400]` 只在评测台读通道 4，不能直接交给现有 ELF |

### 1.2 先做一次可回退的 RAM 替换

下列命令留给持板队友在隔离台架的 Linux 小核终端使用。本轮未执行。先隔离燃气和执行器，确认可以安全停视觉。参考 [历史 NV12 身份](K230_RECORDING_DEMO_20261125.md) 和 [准备脚本](../src/recording_demo/prepare.sh)。历史 READY 为 `hardware-preview-last640-200-nv12-20261125`，旧模型 SHA-256 为 `e9e529c7cff080eeb11f37983ea4ac5ce49a0a91a7e3f6807ee6321b50e12b96`。现场以实际读回为准。

1. 确认 `/tmp/srtp_demo_last640_20261124` 绑定到 `/sharefs/srtp_clean/demo_last640_20261124`。保存 READY、启动号、现有 ELF 和 KModel 哈希，核对空间并另存原包。若布局或版本无法解释，停在核对阶段。
2. 通过副板 K1 关闭视觉，等待 `SINGLE_END status=0`、子进程退出和 `DEMO_CONTROLLER_OFF`。核实控制器仍在、视觉子进程已经退出。KEY1 隐藏面板不会停止推理。保留 200 MHz 启动器及其恢复流程。
3. 将新文件单独暂存成 `/tmp/dropin.candidate.kmodel`。在同一终端将 `EXPECTED` 填为队友交付的新 KModel 完整 SHA-256。下面的子 shell 保留首次备份并先校验后改名。

~~~sh
r=/tmp/srtp_demo_last640_20261124
cat "$r/READY"
cat /proc/sys/kernel/random/boot_id
sha256sum "$r/last640.kmodel" "$r/single_owner_vision.elf" "$r/low200.elf"
df -k "$r"
# EXPECTED 必须来自交付清单
(
  set -eu
  test -n "$EXPECTED"
  cd "$r"
  test ! -e last640.kmodel.before_dropin
  test ! -e last640.kmodel.next
  sha256sum last640.kmodel > before_dropin.sha256
  cp last640.kmodel last640.kmodel.before_dropin
  cp /tmp/dropin.candidate.kmodel last640.kmodel.next
  printf '%s  last640.kmodel.next\n' "$EXPECTED" | sha256sum -c -
  mv last640.kmodel.next last640.kmodel
  printf '%s  last640.kmodel\n' "$EXPECTED" | sha256sum -c -
)
~~~

4. K1 重新启动，依次核对 `KPU_AFTER profile=2 ret=0`、`SINGLE_MODEL_READY last640 shape1x84x8400`、`SINGLE_READY`、`SINGLE_PROGRESS` 的帧号持续增加。核验两条路径读出的模型 SHA 都等于 EXPECTED。日志中的 last640 是固定名字。用预先记录的无火、正常灶火及受控视觉样本检查框、方向、分数、KEY1/KEY2 和退出。单独记录闪屏、黑屏、复位、启动号变化和实际阀位反馈。PC 延迟不能代替这些观察。
5. 若加载、输出、显示或退出异常，停止该次试验。确认视觉已经停止，按下列命令恢复并重验原哈希。若原控制器已退出，按已验证的原包启动流程恢复。回退后再做相同的启动与退出检查。

~~~sh
(
  set -eu
  cd /tmp/srtp_demo_last640_20261124
  cp last640.kmodel.before_dropin last640.kmodel.restore
  old=$(cut -d' ' -f1 before_dropin.sha256)
  printf '%s  last640.kmodel.restore\n' "$old" | sha256sum -c -
  mv last640.kmodel.restore last640.kmodel
  sha256sum -c before_dropin.sha256
)
~~~

**RAM 替换随重启丢失**。要固化时另制可回退的基础包，在 `/usr/share/srtp_recording_release_20261124` 对应的打包目录替换 `demo/last640.kmodel`，更新 `demo.sha256` 与覆盖它的 `manifest.sha256`，保留 `linux.sha256` 的校验。按 `prepare.sh` 的目录关系离线验包，确认原包可恢复后再由持板人安排发布。NV12 包覆盖视觉 ELF，模型仍来自基础包。不要把 READY 提前发布。模型变更后须重新绑定机位版本和 KModel 全量哈希。

## 2. PC 评测和复算

在本分支根目录使用 Python 3.10+。推理依赖 `numpy opencv-python onnxruntime`，生成端到端测试样本另需 `onnx`。GUI 不导入这些推理依赖。每次输出使用新目录。将下列 `$dev` 指向含 `viedos` 的开发仓库，`$model` 改成待测 ONNX。

~~~powershell
$dev = Join-Path $HOME 'Documents\ChatGPT\SRTP'
$model = Join-Path $dev 'model_work\deploy\yolov8n_fire_20261120\vendor80\yolov8n_fire_last_640_vendor80.onnx'
$videos = 0..3 | ForEach-Object { Join-Path $dev "viedos\$_.mp4" }
python -B tools/board_monitor/offline_video_fusion_bench.py --model $model --video @videos --labels tools/board_monitor/development_video_labels.json --roi 0.22 0.18 0.80 0.46 --n 3 --m 5 --threads 2 --out artifacts/dropin_new
~~~

用 `--expected-sha256` 可在推理前校对 ONNX 哈希。默认每段只推理一遍，显式选择 CPUExecutionProvider。float32 ONNX 得到 uint8 板端张量除以 255，uint8 ONNX 直接接收。竖屏和其他非 VI1 尺寸保持文件方向、按长边缩放、右/下补灰、按实际缩放宽高逆变换。恰好减半时使用同一整数公式，其他缩小用面积插值，放大用双线性。等分框的 NumPy 排序按原序稳定，C++ `std::sort` 对完全相同的分数没有稳定性保证。

- `summary.json` 保存模型、视频、脚本、规则、标签与轨迹哈希，逐事件数据和汇总。`summary.md` 是速读表。`trace_000.jsonl` 等按输入顺序编号，每行有媒体毫秒、实际传感器更新或空、每个阈值的状态。有视觉帧的行另有 1 起始序号、扫阈下限对应的原图 `[x1,y1,x2,y2,score]`、框数、最高分和逐框越界面积比例。没有新帧的传感器时刻不会补造视觉证据。
- `--thresholds 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50` 为默认扫描。低于 0.25 的点只在离线使用。ROI 是原图归一化矩形。外部面积比例至少达到 `--min-outside`（默认 0.35）才算越界。最近 M 帧至少 N 帧越界且当前帧也有越界框才向 `Fusion` 传递越界证据。间隔超过 1.6 秒时清空窗口。设 `--n 1 --m 1` 可关闭额外确认。
- `--labels` 按视频文件名给出不重叠的左闭右开区间，例如 `{"clip.mp4":[{"kind":"normal","end_ms":5000},{"kind":"abnormal","start_ms":5000}]}`。还接受 `no_fire`、`unlabelled`。省略时间边界时使用片首或片尾。未标注片段不进入正负事件分母。媒体时钟为 `round(零起始帧号 × 1000 / 标称 FPS)`，未验证可变帧率时间戳。
- 默认 `--synthetic normal` 用 1 Hz、26 ℃ 和 420 mV，片头前附 30 秒平稳样本。`rise` 从第 5 秒起每秒升 2 ℃，总升温封顶 16 ℃。`gas` 从第 5 秒到片尾为 700 mV。`none` 不提供环境证据。`--sensor-csv` 取代合成流，表头严格为 `video,ms,temp_c,mq2_mv`，每片按毫秒递增，空单元格表示本通道没有新采样，`invalid` 表示采样失败，显式温升由同一温度时间序列算出。CSV 不假设预热历史。
- `--from-report` 替换 `--model` 和 `--video`，校验轨迹哈希、帧数、帧序和时钟后复算。最低阈值不得低于原轨迹下限。复算时重新指定标签、ROI 和传感器流。示例如下。

~~~sh
python -B tools/board_monitor/offline_video_fusion_bench.py --from-report artifacts/dropin_new/summary.json --labels tools/board_monitor/development_video_labels.json --roi 0.22 0.18 0.80 0.46 --thresholds 0.25 0.50 --n 2 --m 3 --synthetic rise --out artifacts/dropin_rescan
~~~

**指标口径**。分别统计越界确认、WARNING 或以上、HIGH 的事件触发率。区分度为异常事件触发率减正常灶火事件触发率，无火另列。延迟从标注起点算至首次新触发，P50/P95 只汇总已命中的异常事件，事前已激活且未解除的不计新命中。闪现分母限于无火和正常区间内前后相邻帧均未越界的单帧越界，分子为其中被 N-of-M 拦下的次数。缺少分母记 null 或 —。有框帧数不等于正确定位次数，软件 HIGH 也不等于阀位确认。

## 3. 本次基线和边界

基线 `yolov8n_fire_last_640_vendor80.onnx` 的 SHA-256 为 `57cd6fbac56f0557d59a296e17ea7de96eb175076b32f0f8236305f64d38ef29`。Python 3.13.13，ONNX Runtime 1.27.0，NumPy 2.4.4，OpenCV 4.13.0，CPU 两线程。四个文件均为 720×1280、30 fps，总计 3,819 帧。素材语义来自[四段视频诊断](../model_work/docs/USER_FOUR_VIDEO_PROBE_20260927.md)，[开发曝光记录](../model_work/docs/USER_VIDEO_ADAPTATION_RUN_20260927.md)表明它们已用于开发。没有独立测试或真实异常火情。

用每段第 2 秒画面估计一个共用的竖屏灶区 `[0.22,0.18,0.80,0.46]`，仅供开发回归。原横屏示例区域 `[0.30,0.35,0.70,0.85]` 在相同设置下导致三段蓝焰均预警。以下为竖屏假设、0.25、3/5、合成平稳环境的结果。同帧可能同时有内外框。

| 视频 | 内容 | 总帧 | 有框 | ROI 内 | 越界 | 确认越界 | WARNING | HIGH |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.mp4 | 关火 | 931 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1.mp4 | 开放蓝焰 | 940 | 940 | 940 | 0 | 0 | 0 | 0 |
| 2.mp4 | 锅下蓝焰 | 956 | 955 | 955 | 0 | 0 | 0 | 0 |
| 3.mp4 | 近视角锅下蓝焰 | 992 | 992 | 992 | 731 | 721 | 478 | 0 |

**新模型优先复查 3.mp4 的画面下方**。第 151 帧有一处灶火框和另一处约 `[13,985,392,1278]` 的低位框。全片首次确认越界在 3,067 ms，首次预警在 5,067 ms。门限升至 0.50 仍有 212 帧越界、63 帧 WARNING。正常灶火事件中 1/3 触发预警，0/3 触发 HIGH，关火段均未触发。0.25 下没有符合定义的单帧闪现。开发视频的闪现抑制率、异常触发率、区分度以及异常触发延迟均无可用分母。不应为了消除该片误报把整幅画面划为灶区。

**单列的合成控制组**用 4 Hz 人工框和 1 Hz 人工传感器数据，完全绕过模型。0.25、3/5 下蓝焰闪现被抑制 1/1，扩火伴温升与扩火伴气体的 HIGH 分别延迟 7,000、4,000 ms。两例的 P50 为 5,500 ms，线性插值 P95 为 6,850 ms，异常和正常的 HIGH 触发率差为 1。这里只核对软件时间逻辑。小核的独立硬通道不等待上述 HIGH 窗口。

## 4. 下一版大核文件遥测契约

现有 [SRTP_VIS1](../src/recording_demo/vision_telemetry.h) 为串口像素框，可以保留。新增的 [fusion_vision_v2.h](../src/key_controls/fusion_vision_v2.h) 已提供独立 C/C++ 写入函数，本轮未改 `single_owner_vision.cc`。下一版在 `auto boxes=net->infer(rgb.data())` 后、屏幕旋转或叠加前，以现有 `begun>=next_telemetry` 节拍约每 0.5 秒投递一次。仅向单写者后台线程交付最新值副本，不把 `/sharefs` 阻塞 I/O 放在采集、显示或按键线程。

~~~c
#define SRTP_VIS_MAX 12
typedef struct {
    uint32_t x1, y1, x2, y2, score;
} SrtpBoxV2;

typedef struct {
    uint64_t session, seq, ts_ms;
    uint32_t width, height, box_count, max_conf;
    char model_sha_prefix[17];
    SrtpBoxV2 boxes[SRTP_VIS_MAX];
} SrtpVisionV2;

static inline int srtp_vision_publish(const char *path, const SrtpVisionV2 *v);
~~~

`/sharefs/srtp_clean/ui_overlay/status_ram/vision.v2` 的传输单位为单行 ASCII，空格分隔，末尾 LF，最大 2,048 字节。禁止直接写 C 结构体内存。

~~~text
SRTP_VIS2 session seq ts_ms width height box_count max_conf model_sha_prefix [x1 y1 x2 y2 score]...
SRTP_VIS2 10001 1 50200 1280 720 0 0 aaaaaaaaaaaaaaaa
SRTP_VIS2 10001 2 50700 1280 720 1 900000 aaaaaaaaaaaaaaaa 400000 400000 550000 600000 900000
~~~

- `session` 是同次系统启动内递增的非零视觉进程代次，可用 RT 进程启动单调时钟纳秒。`seq=frames+1`，允许跳号。`ts_ms=floor(begun*1000)` 是 RT 单调采集时刻。同代新帧序号、源时间都要递增。Linux 启动时忽略已有静止快照，按新帧的本地到达时刻对齐。两核时钟不直接相减。跨核重启后重新建立代次，回退或相同序号改内容不能续期。
- `width/height` 为原始 VI1 尺寸。坐标按 `round(原图坐标 / 对应边长 × 1000000)` 编码，分数按 `round(score × 1000000)` 编码，按分数降序。检查量化后仍为正面积。`box_count` 为 NMS 后总数 0–100，只传前 min(总数,12) 个。非空时 `max_conf` 等于第一框分数，范围 250000–1000000。空帧写 0 个框及 0 分。截断时已传越界框仍有效，未见越界不能当作可靠阴性。
- `model_sha_prefix` 是当前 **KModel** 的小写 SHA-256 前 16 个十六进制字符，余一字节为 C 字符串终止符。由加载器在校验实际文件后传入。Linux 服务启动时用 `--model` 比较完整哈希，再检查每条前缀。示例字母 a 是测试占位符。换模型、换机位、重启大核时按新现场重新核验和绑定。
- 写入方先校验再写同目录 `.next`，关闭成功后 rename 替换。失败返回 -1，保留上一完整记录。序号不动仍会过期。主机验证了单写者协议，跨核 sharefs 原子可见性、缓存时延和进程退出时的线程回收待上板确认。

### 可选的 384×640 速度试验

固定 H=384、W=640，`uint8 [1,3,384,640]`。对当前 VI1 保持上方 640×360 有效区，底部 24 行补 114，映回原图仍乘 2。标准 stride 8、16、32 的候选数为 `80×48 + 40×24 + 20×12 = 5040`。目标输出 `float32 [1,84,5040]` 读通道 7，或独立原生接口 `[1,5,5040]` 读通道 4。按实际导出形状逐项核对。该候选需要改输入校验、通道平面步长、填充长度、输出跨度、模型身份和推理工具，不属于 640 方形直接替换。本轮未测速度或精度。

## 5. Linux 小核守护

入口为 [fusion_service.py](../src/key_controls/fusion_service.py)，同目录的 [fusion_io.py](../src/key_controls/fusion_io.py)、[fusion_guard.py](../src/key_controls/fusion_guard.py)、[mqtt_alerts.py](../src/key_controls/mqtt_alerts.py) 和原版 [fusion.py](../tools/board_monitor/fusion.py) 一起使用。在源码树运行时已配置相对导入，单独打包时将同一个 `fusion.py` 复制到脚本旁，记录两个文件哈希相等。要求 Linux Python 3.10+ 标准库和 CLOCK_BOOTTIME。没有核实当前小核镜像已包含 Python，未自动安装服务。未改动原 `fire_guard.sh`、自启项和按键逻辑。

### 5.1 输入、配置和控制输出

| 输入或输出 | 文件及含义 |
|---|---|
| 视觉 | 上节的 `vision.v2`。维度、标定和模型必须相符。接收超时 1.6 s，采集时间跳变重置视觉持续时段 |
| 环境 | [sensor_mvp](../src/sensor_mvp/fusion_sample.h) 在 `/tmp/srtp_fusion_env.v1` 发布 `v1 producer_ns temp_seq temp_boottime_ms temp_valid temp_c mq2_seq mq2_boottime_ms mq2_valid mq2_mv`。Linux 本地 BOOTTIME，同一进程每路序号各自前进。无效标志或超出量程降级，年龄大于 5 s 过期 |
| 桥接 | `/sharefs/srtp_clean/ui_overlay/status_ram/status.txt` 的 `v2 seq sht temp humidity bmp pressure wifi mq2 flame`。用于桥接看门狗、通道健康和旧火焰电压联锁，不能用桥接序号代替独立物理采样序号 |
| 阈值 | [srtp_fireguard.conf](../src/key_controls/srtp_fireguard.conf) 对应 Linux `/etc/srtp_fireguard.conf`。只认十进制赋值，守护要求 `POLICY_NO_DATA=close` 和自洽回差。缺失或非法配置拒绝启动。机位文件的温度与气体参数在小核由该配置覆盖 |
| 输出 | `--state` 指定独立本地文件，单写者在同目录临时写入再原子替换。每轮记录 `ms/level/state/advisory/reasons/faults/latched/reset_ready/baseline/request/actuator/position/mqtt` 等。`position=unknown`，无物理反馈。启动读回 S3 锁存，原文件损坏按故障锁存处理。若 RAM 状态文件随掉电消失，不能恢复旧锁存 |

仅在具备运行时、已启用对应采样候选的 Linux 环境使用下列**影子模式**。使用现场重新标定的 `camera.json`，其结构参考[示例](../tools/board_monitor/fusion.profile.example.json)，示例本身保持未标定。约每 100 ms 轮询一次。缺少视觉或未通过身份检查时继续判断物理硬通道。原型默认不会连接网络、触碰 GPIO 或给出开阀指令。

~~~sh
python3 -B src/key_controls/fusion_service.py --profile camera.json --conf /etc/srtp_fireguard.conf --model /tmp/srtp_demo_last640_20261124/last640.kmodel --state /tmp/fusion-shadow.json
~~~

PC 离线可加 `--replay fixture.jsonl`。每行输入为 `{"ms":100000,"visual":null,"sensors":"v1 10 1 100000 1 25 1 100000 1 700","status":"v2 1 1 25 50 1 980 0 700 800","reset":false}`，输出逐行 JSON。`ms` 为与环境样本同域的模拟毫秒。回放拒绝启用 `--broker` 或 `--close-hook`。每次独立试验使用新的 `--state` 路径。下面的单行示例预期输出 S3、`mq2_hard`、`simulated_close`，示例文件写在本地忽略的 artifacts 下。

~~~powershell
New-Item -ItemType Directory -Force artifacts/fusion-example | Out-Null
'{"ms":100000,"visual":null,"sensors":"v1 10 1 100000 1 25 1 100000 1 700","status":"v2 1 1 25 50 1 980 0 700 800","reset":false}' | Set-Content -Encoding ascii artifacts/fusion-example/event.jsonl
python -B -S src/key_controls/fusion_service.py --conf src/key_controls/srtp_fireguard.conf --state artifacts/fusion-example/result.json --replay artifacts/fusion-example/event.jsonl
~~~

### 5.2 判断层与关断层

`advisory` 直接来自 PC 使用的 `Fusion.judgement`。共同规则保留有效空帧、低置信度、截断、样本去重、源断档、温升历史、气体回差、2 s 持续与 3 s 有效异常重叠。软件高风险只接受视觉越界与温度或 MQ-2 的交叠。重复样本不延长持续时间。额外的 `level` 由以下小核策略决定，两层结果都留在输出中。

| 级别 | 条件与动作 |
|---|---|
| S0 NORMAL | 证据已就绪，未发现异常，不发开阀命令 |
| S1 WATCH | 单次越界、环境或自适应异常、视觉缺失、机位未绑定或温升预热。原始 UNKNOWN 保留在 advisory |
| S2 WARNING | 单路持续异常满 2 s 时预警。任一必需物理通道缺失、无效、过期，或桥接缺失、内容矛盾时立即降级并请求 CLOSE，健康通道继续独立工作。普通视觉预警不会单独请求关断 |
| S3 HIGH_SHUTOFF | 多源 HIGH、MQ-2 ≥650 mV、温度 ≥60 ℃、旧火焰电压 ≥1200 mV、桥接序号回退或超过 6 s 未前进任一成立，即锁存并请求 CLOSE。独立物理阈值不等视觉、不等网络。旧火焰模块未完成物理响应标定 |

正常烹饪的温度、MQ-2 各使用最近 60 个独立正常样本，满 12 个后按 μ + 3 × max(总体 σ, 下限) 计算关注线，噪声下限分别为 0.5 ℃ 和 10 mV。先判定当前点，再决定是否学习。任一路异常、缺数、未就绪或锁存均暂停学习，断档清相应历史。自适应只产生关注或预警，不提高硬关断阈值。温升按 30 s 升高至少 8 ℃ 进入温度异常。旧 Shell 的独立温升联锁保持原有行为。

解除 S3 需要所有通道重新正常、气体 ≤490 mV、温度 <45 ℃、30 s 温升 ≤2 ℃、旧火焰 ≤1000 mV。所有来源必须有覆盖连续 5 s 的新证据，`reset_ready=true` 后本地管理员向该进程发送一次 SIGUSR1，或在离线行中设置 `reset=true`。提前请求被拒绝，不排队。解除只回到 HOLD。没有自动重新开阀。

`--close-hook` 是可选的**独占关断适配器**。程序只追加一个 `close` 参数，用独立子进程调用，超时或失败会重试。仅用本地记日志的替身验证过。不能与会自动开阀的旧守护同时驱动继电器。执行器返回成功仍不证明阀门动作。本次未配置实际适配器。

### 5.3 MQ-2 统一与升级范围

OLED 进程与 Linux 桥接均在启动时通过 [mq2_config.h](../src/key_controls/mq2_config.h) 读取同一配置。`MQ2_BASE_MV=250` 只定义 LCD 零刻度，`MQ2_CLEAR_MV=490` 为恢复值，`MQ2_ALARM_MV=650` 为报警和 LCD 满刻度。LCD 数字取 `clamp((mV - base) × 100 / (alarm - base), 0, 100)` 的整数部分，仅表示相对刻度。没有 ppm 或 %LEL 标定。

桥接首次发布 v2 前原子写 `status.txt.mq2` 副本，旧 v2 字段数不变。录制版和旧版面板、全屏页在初始化时读取副本，渲染时不新增文件访问。配置无效时相对刻度显示 `--`，OLED 提示配置错误。换配置后先重启桥接，再重新初始化 OLED、显示和守护。安装时须一起更新配置、传感器、桥接和显示二进制。仅换模型不会更新旧屏幕或旧守护。原 Shell 为兼容仍允许环境变量覆盖，不要用单进程覆盖值做一致性验收。

## 6. MQTT 弱网处理

仅在明确指定 `--broker <隔离测试网 IPv4> --port 1883 --device k230 --spool <本机私有目录>` 时启用。原型使用明文 MQTT 3.1.1、Clean Session、QoS 1，不含 TLS、鉴权、订阅或远程复位功能。本次仅测试 `127.0.0.1` 的随机端口。每个设备独占一个队列目录。

主题为 `srtp/v1/<device>/alarm`，UTF-8 JSON 示例为

~~~json
{"schema":"srtp.alert.v1","device":"k230","session":"1234567890abcdef","seq":7,"event_id":"1234567890abcdef-0000000000000007","ts_ms":100000,"level":3,"state":"HIGH_SHUTOFF","advisory":"WATCH","reasons":["mq2_hard"],"faults":["vision"],"latched":["mq2_hard"],"simulated":true,"request":"CLOSE"}
~~~

- 主循环先处理本地关断。级别、关断请求或锁存原因集合改变时，才向 SimpleQueue 投递。写盘、JSON 编码、连接、发送、等待 CONNACK/PUBACK 与退避均不在判断线程上。`ts_ms` 来自 Linux 启动时钟。
- S0–S2 默认每 2 s 保留窗口末值，64 条环形缓存满后覆盖最早普通消息并计数。S3 跳过限速，独立优先队列，后台线程逐条原子写文件。网络超时默认 1 s，指数退避 0.5–30 s。仅收到匹配包标识的 PUBACK 后删除该条文件。重连与重启补发保持 `event_id`，接收端按设备及事件 ID 去重，同一会话按 seq 判新旧，不能让迟到的普通消息覆盖更新的 S3。
- 本地状态报告 pending、evicted、coalesced、retries、pubacks 及存储错误。写盘失败时继续用内存转发，进程重启保障随之下降。入队后尚未写盘的消息、无限期断网导致资源耗尽、掉电前文件系统未落盘以及 Broker 后续业务消费都不在零丢失实测范围。软件线程隔离不等于硬实时调度保证。

## 7. 本次实跑记录与复现

在仓库根目录执行。Windows 需要可用的 GCC、G++、Git Bash 的 sh.exe 和带 Tk 的 Python。Shell 用例由 `test_host_contracts.py` 在私有临时目录内适配路径，使用原判据、原断言和阀门替身。无需执行任何板端构建脚本。

~~~powershell
python -B -m unittest discover -s tools/board_monitor -p 'test_*.py' -v
python -B -m unittest discover -s src/key_controls -p 'test_*.py' -v
python -B -m unittest discover -s model_work/src -p 'test_*.py' -v
python -B tools/check_key1_draw_path.py --self-test
New-Item -ItemType Directory -Force artifacts/fusion_validation | Out-Null
gcc -std=c11 -O2 -Wall -Wextra -Werror src/board_ui_overlay/test_key1_mix_guard.c -o artifacts/fusion_validation/key1_mix_guard_test.exe
& .\artifacts\fusion_validation\key1_mix_guard_test.exe
python -B tools/check_public_repo.py
git diff --cached --check
~~~

| 本地主机检查 | 结果 |
|---|---|
| 上位机 | 66/66 PASS。含既有会话测试、真实 ORT 两种合成 ABI、传感器 CSV、模型哈希、缓存核验、前处理与后处理。在主机提取并编译原 C++ 的纯数学代码块，VI1 输入逐字节一致，8、240、8,400 个候选位置的唯一分数样本逐框一致 |
| 小核策略 | 71/71 PASS。含逐时刻同源判断、正常灶火、扩火、蒸汽、油烟、拔线、倒序、超时、回差和复位 |
| 守护入口 | 12/12 PASS。含无第三方包的 `python -S` 回放、旧快照、执行器替身、状态恢复和 Broker 等待期间先处理本地关断 |
| MQTT | 14/14 PASS。额外连续五轮均通过。4 个提交者并发产生 800 次状态变化，普通环形容量 8，普通事件覆盖 592 次，200 个 S3 ID 重连后全部确认。另测错包、超时、断连、重启与写盘失败 |
| 主机接口回归 | 5/5 PASS。含 C11/C++17 写出与 Python 回读，650/815 mV 配置联动、默认 PC 参数一致，以及原 Shell 的 19 项判据与 5 项温升全部通过 |
| 既有模型侧 CPU 测试 | 242/242 PASS。无数据集扫描、训练或量化 |
| 仓库与 KEY1 | 公开文件检查、绘制路径自测、主机假寄存器事务、暂存差异空白检查均 PASS |

合计 410 个 unittest 用例，包含小核目录 102 个。Shell 的 24 项已包含在两个封装用例里，重复压测不叠加计数。四段完整推理与缓存复算在 8 个阈值下的逐事件结果一致。CI 工作流已补上测试命令，本次未推送远端或运行云端 CI。

本地完整输出目录为 `artifacts/fusion_validation/dropin_20261219/`。`summary.json`、`summary.md` 及 `trace_000.jsonl` 至 `trace_003.jsonl` 随机器保留。仓库不提交视频、模型、测试二进制或逐帧轨迹。
