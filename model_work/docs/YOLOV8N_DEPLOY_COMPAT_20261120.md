# YOLOv8n 单类 fire → 厂商 80 类部署兼容性检查（2026-11-20）

## 1. 结论摘要

- 本轮训练目标是 **YOLOv8n 单类 fire**，标准 Detect 导出为 `[1, 5, N]`（4 个 box 通道 + 1 个 class 通道）。
- 在用厂商 `ob_det.elf` 是 **80 类 COCO 输出接口**，期望 `[1, 84, N]`（4 个 box 通道 + 80 个 class 通道）；单类模型不能直接送入厂商 ELF，必须追加输出适配。
- 已新增 `model_work/src/make_vendor80_onnx_yolov8n_20261120.py`：把单类 `[1,5,N]` 适配为 `[1,84,N]`，fire 只写入 COCO class slot 3（0-based，即输出 channel 7），其余 79 个 class 通道全部为 0。脚本通过 `Slice` / `Concat` / `Constant` 实现，不覆盖输入文件。
- 已新增并实际运行单元测试：`model_work/src/test_make_vendor80_onnx_yolov8n_20261120.py`，**8 项全部通过**（`Ran 8 tests ... OK`，退出码 0）。
- **2026-11-21 后续更新（以本行为准）**：已在既有 WSL `Ubuntu-22.04` 的 `nncase 2.9.0` 环境中，实际为本轮最终 `best` 适配 ONNX 生成 **320/480/640 三个 KModel**（输出 `[1,84,N]`，fire=channel 7），校准 100 张 v20 训练图，并用 nncase Simulator 做了 3 图数值冒烟。文件与哈希在 `model_work/deploy/yolov8n_fire_20261120/kmodel/`。**未上板验证**，没有连接或修改开发板。下方 2026-11-20 段落中的“本机没有 nncase / KModel 未生成”是当时历史状态，已由本行更新。
- 2026-11-20 历史检查结论：主 Python 与 yolo 环境均无 `nncase`，当时未找到 K230 SDK；因此当时没有生成 KModel。该历史段落保留。
- **未上板验证**：没有连接开发板，没有写入或覆盖任何板端文件，不能声称新模型与厂商 ELF 已在板上兼容。
- 额外开销：84N 是 5N 的 **16.8 倍**；单类模型中 **79/84（约 94.0%）的输出通道是零填充**。640 输入时 `output_det` 需要 705,600 个 float（约 2.69 MiB）而不是 42,000 个（约 164 KiB），多出约 2.53 MiB；后处理转置和 80 类分数扫描各多出 79N 次元素操作。详细数字见第 5 节。

## 2. 现有源码与脚本的真实输入输出/槽位假设

### 2.1 `src/kitchen_fire_yolov8/ob_det.cc` / `ob_det.h`

- `ob_det.h` 中的类别表是 **4 类**：`{"fire", "smoke", "stove", "pan"}`。
- `ob_det.cc` 构造函数中：
  - `rows_det = (S/8)^2 + (S/16)^2 + (S/32)^2 = N`；
  - `dimensions_det = classes.size() + 4 = 4 + 4 = 8`；
  - `output_det = new float[rows_det * dimensions_det]`，即 `N × 8` 个 float。
- `post_process()` 把 `p_outputs_[0]` 按 `[1, 8, N]` 的 channel-first 布局转成 `N × 8`，再对每行前 4 个值当 box、后 4 个值当 4 类分数做 `minMaxLoc`。
- **结论：仓库里的这份 `ob_det.cc/h` 是本地修改的 SDK 参考源码，期望 `[1, 8, N]`（4 类），不是厂商 ELF 的 80 类 `[1, 84, N]` 接口。** 仓库文档也明确说明 `src/kitchen_fire_yolov8/` 不是与在用厂商 ELF 同源的已验收源码（历史上自行编译的 MPP 版本出现过 GC2093/显示 ABI 兼容问题）。不能把该源码当作厂商 ELF 的等价实现，也不能把 `[1,84,N]` 模型直接交给按 8 通道逻辑读取的后处理。

### 2.2 `src/kitchen_fire_yolov8/make_vendor80_onnx.py`

- 输入假设：单输入 `[1, 3, S, S]`，S 为 32 的倍数；单输出 `[1, 8, N]`（即 **4 类**模型，4 box + 4 class）。
- 输出：`[1, 84, N]`，其中 4 个 box 通道保留，4 个项目类别写入 COCO 槽位：
  - `fire -> 3`（motorcycle）
  - `smoke -> 9`（traffic light）
  - `stove -> 10`（fire hydrant）
  - `pan -> 12`（parking meter）
  - 其余 76 个类通道填零。
- 该脚本使用 `Slice` + `Concat`，通过 initializer 提供 Slice 参数；它不接受单类 `[1,5,N]` 模型，因此本轮不能直接复用。

### 2.3 `src/kitchen_fire_yolov8/compile_vendor80_kmodel.py`

- 输入：一个 ONNX 文件、输出 kmodel 路径、校准图片目录、`--samples`（默认 100）、`--size`（默认 **576**）。
- 使用 `nncase.CompileOptions()`，设置 `target="k230"`、`preprocess=True`、`input_shape=[1,3,size,size]`、`input_type="uint8"`、`quant_type="uint8"`，然后 PTQ 编译。
- 该脚本不检查 ONNX 的输入/输出通道数；如果模型与 `--size` 或厂商接口不匹配，错误会由 nncase 在导入/编译阶段报出。使用 640 模型时必须显式传 `--size 640`（默认 576 只适合历史 576 模型）。
- 顶层 `import nncase`；本机两个 Python 环境均无此模块，因此脚本不能实际运行（详见第 6 节）。

### 2.4 `src/kitchen_fire_yolov8/patch_vendor_obdet_labels.py`

- 它只修改厂商 ELF **副本**中的 4 个固定 COCO 标签字符串，且每个原始字节串必须只出现一次：
  - `motorcycle -> fire`
  - `traffic light -> smoke`
  - `fire hydrant -> stove`
  - `parking meter -> pan`
- 它不改 ELF 输出通道数、不改变模型接口，只影响屏幕显示文字；原厂商 ELF 始终保留。历史记录给出的四个文件偏移分别是 `0x983B80`、`0x983BA0`、`0x983BB0`、`0x983BD0`（对应上述四个标签）。
- **本轮单类模型只需要 fire slot 3**；如果继续使用历史已打标签的 `ob_det_fire_mvp_spaces.elf`，slot 3 显示 `fire`，slot 9/10/12 即使保留 `smoke/stove/pan` 文字也不会显示，因为本适配把对应 class 通道全部置零。若使用未打标签的原厂 ELF，slot 3 会显示 `motorcycle`；这只是标签显示问题，不改变输出接口。

### 2.5 厂商接口的事实核对

- 原始厂商 `ob_det.elf`：`12,194,784` 字节，SHA-256 `3BDF55AE5B6723BE5887167D1EE6319686CFAF7B787D65160ABC275597E24334`（D 盘资料和 `artifacts/board_backup_2026-09-24_vendor_ob_det/ob_det.elf` 一致）。
- 厂商配套 `yolov8n.onnx`（`D:\111\06_AI应用开发学习资料\02_目标检测相关\03_模型转换源码\yolov8_Analysis\detect\yolov8n.onnx`）实测：输入 `[1, 3, 320, 320]`，输出 `[1, 84, 2100]`（opset 19）。这与 80 类 COCO 输出 `[1,84,N]` 的接口一致，也可作为 `N=(320/8)^2+(320/16)^2+(320/32)^2=2100` 的独立核对。
- 历史适配说明（4 类 → COCO 槽位）来自 `2026-09-23_RT-Thread_Smart_AI套件实机验证记录.md` 第 16.3 节；该节明确记录厂商程序按 80 类接口使用 `1×84×N` 输出，且 `fire -> 3 (motorcycle)`。
- 历史已打标签 ELF `ob_det_fire_mvp_spaces.elf`：`12,194,784` 字节，SHA-256 `EC2CAAFD85E56851C44C838B4C9A2A15477CAE8B24AC915F1C571F1A0F9A2AC1`，仍保留 80 类输出接口，只改了标签显示字节。

### 2.6 `docs/BOARD_BASELINE.md` 的边界

- 该文档记录板端当前正式视觉身份为原视觉 ELF SHA-256 `ec2caafd85e56851c44c838b4c9a2a15477cae8b24ac915f1c571f1a0f9a2ac1`，并记录早期 640 KModel `ec475725794417e83b58c661769a915c7a0e7a71ed61a6e2d267ddc7e49096a7`（早期四类映射模型）。
- 文档同时明确：原厂视觉 ELF 缺少同源源码，`src/kitchen_fire_yolov8/` 不是与在用 ELF 等价且已实机验收的正式源码；不得覆盖旧 ELF/旧模型，不得把编译成功当作可替换板端程序。
- 本次只新增文件；旧 ELF、旧 KModel、旧脚本和板端文件均未改动。

## 3. 单类 fire 的映射规则（本轮新增脚本）

输入（单类 YOLOv8n，标准 Detect 输出）：

```text
[1, 5, N]
channel 0..3 : box (x, y, w, h)
channel 4    : fire score
N = (S/8)^2 + (S/16)^2 + (S/32)^2
```

输出（厂商 `ob_det.elf` 期望）：

```text
[1, 84, N]
channel 0..3   : box，原样保留
channel 4..6   : 0  （COCO class slot 0,1,2）
channel 7      : fire（COCO class slot 3，motorcycle 槽位）
channel 8..83  : 0  （COCO class slot 4..79）
```

即**只有 fire 一个 class 通道非零，其余 79 个 class 通道严格为 0**。输出 tensor 的 84 个通道中，真正有意义的只有 5 个（4 box + 1 fire），其余 79 个是零通道。

`model_work/src/make_vendor80_onnx_yolov8n_20261120.py` 的实现要点：

- 校验模型恰好一个输入、一个输出；
- 输入必须是静态 `[1, 3, S, S]`，且 `S ∈ {320, 480, 640}`；
- 输出必须是静态 `[1, 5, N]`，且 `N` 必须严格等于 `(S/8)^2 + (S/16)^2 + (S/32)^2`；
- 使用 2 个 `Slice`（boxes 0:4、fire 4:5）、2 个零 `Constant`（`[1,3,N]` 和 `[1,76,N]`）和 1 个 `Concat(axis=1)`；
- 拒绝输出路径与输入路径相同；默认拒绝覆盖已存在的输出文件（`--overwrite` 才允许覆盖输出，但仍绝不允许覆盖输入）；
- 保存后校验输入文件 SHA-256 未改变，并打印输入/输出 shape、行数、输出 SHA-256；
- 只依赖 `onnx` / `numpy`，不需要 nncase、不需要 GPU。

使用示例：

```powershell
& 'C:\Users\ASUS\miniconda3\python.exe' -B `
  model_work\src\make_vendor80_onnx_yolov8n_20261120.py `
  path\to\best_single_class_fire.onnx `
  path\to\best_vendor80_yolov8n_20261120.onnx
```

## 4. 单元测试结果

测试文件：`model_work/src/test_make_vendor80_onnx_yolov8n_20261120.py`

覆盖内容：

1. `expected_rows` 对 320/480/640 分别等于 2100/4725/8400；
2. 三种合法 S 的输入/输出形状均通过 `validate_io`；
3. 用合成 `[1,5,N]` ONNX 实际转换并跑 `onnxruntime`，验证：
   - 输出 shape `[1,84,N]`；
   - channel 0..3 与源 box 完全一致；
   - channel 7 等于源 fire channel 4；
   - channel 4..6 和 8..83 全为零；
   - 图节点包含 `Slice` / `Concat` / `Constant`；
4. 拒绝非 320/480/640 输入、非方形输入、4 通道输入、动态维度、输出 6 通道、错误 N、多输出；
5. 拒绝输入/输出同路径、拒绝覆盖已存在输出；输入文件字节和 SHA-256 保持不变。

实际运行（工作目录 `model_work/src`）：

```text
$ python -B -m unittest -v test_make_vendor80_onnx_yolov8n_20261120
test_module_entry_point_help_does_not_require_nncase ... ok
test_expected_rows_formula_for_supported_sides ... ok
test_validate_accepts_all_supported_sides ... ok
test_fire_moves_to_output_channel_7_class_slot_3 ... ok
test_refuses_to_overwrite_input_or_existing_output ... ok
test_rejects_multiple_outputs ... ok
test_rejects_unsupported_or_non_square_input ... ok
test_rejects_wrong_output_channels_or_rows ... ok

----------------------------------------------------------------------
Ran 8 tests in 1.763s

OK
EXITCODE=0
```

说明：测试仅验证 ONNX 图结构和输出映射，不验证真实训练权重精度、不验证 nncase 量化、不验证开发板。合成 ONNX 不依赖真实权重或 GPU。

补充的 640 端到端形状检查（同一合成方法，只用于确认 640 输出尺寸）：

```text
side=640, rows=8400, output_shape=[1, 84, 8400]
fire_output_channel=7, zero_class_channels=79, output_size=2,824,038 bytes
EXITCODE=0
```


## 5. 84N 与 5N 的额外输出元素/内存与后处理循环开销

### 5.1 输出元素数量

| 输入 S | N = (S/8)²+(S/16)²+(S/32)² | 单类输出 5N 元素 | 厂商输出 84N 元素 | 额外 79N 元素 | 84N / 5N |
|---:|---:|---:|---:|---:|---:|
| 320 | 2,100 | 10,500 | 176,400 | 165,900 | 16.8× |
| 480 | 4,725 | 23,625 | 396,900 | 373,275 | 16.8× |
| 640 | 8,400 | 42,000 | 705,600 | 663,600 | 16.8× |

### 5.2 float32 内存（`output_det` 拷贝缓冲，单帧）

厂商 `ob_det.cc` 的 `output_det` 是 `new float[rows_det * dimensions_det]`；若按 80 类 `dimensions_det=84` 计算：

| 输入 S | 5N float32 | 84N float32 | 额外 79N float32 |
|---:|---:|---:|---:|
| 320 | 42,000 B = 41.0 KiB | 705,600 B = 689.1 KiB（0.673 MiB） | 663,600 B = 648.0 KiB（0.633 MiB） |
| 480 | 94,500 B = 92.3 KiB | 1,587,600 B = 1,550.4 KiB（1.514 MiB） | 1,493,100 B = 1,458.1 KiB（1.424 MiB） |
| 640 | 168,000 B = 164.1 KiB | 2,822,400 B = 2,756.3 KiB（2.692 MiB） | 2,654,400 B = 2,592.2 KiB（2.531 MiB） |

注意：这是**仅 host 端 `output_det` 拷贝缓冲**的下限；模型输出 tensor 自身还会按 84N 个元素分配/映射，所以实际内存压力高于该表。若输出按 float32 读取，单类基线为 5N float32；两者比例固定 16.8×。

### 5.3 后处理循环开销

`ob_det.cc::post_process()` 的主要循环：

1. **ncw → nwc 转置**：`for r in [0,N) for c in [0,84)` = 84N 次元素复制。单类若只处理 5 通道则为 5N 次；额外 79N 次（16.8×）。
2. **逐行类别扫描**：共 N 行；每行 `cv::minMaxLoc` 扫描 `classes.size()=80` 个类别分数，而单类只需扫描 1 个分数；额外 79N 次分数读取/比较（N 行循环本身不变，但每行内层从 1 个分数变成 80 个）。
3. **NMS**：由于其他 79 类严格为零且阈值 > 0，这些零通道不会产生候选框；候选框数量基本不变，但上述 80 类分数扫描的固定成本仍发生。

| 输入 S | 转置 84N vs 5N | 类别扫描 80N vs 1N | 两项合计约（单类 6N vs 厂商 164N） |
|---:|---:|---:|---:|
| 320 | 176,400 vs 10,500 | 168,000 vs 2,100 | 344,400 vs 12,600（约 27.3×） |
| 480 | 396,900 vs 23,625 | 378,000 vs 4,725 | 774,900 vs 28,350（约 27.3×） |
| 640 | 705,600 vs 42,000 | 672,000 vs 8,400 | 1,377,600 vs 50,400（约 27.3×） |

以上只是**元素操作数量**的静态估算，不等于实际板端耗时；实际耗时还受内存带宽、cache、量化类型、NMS 候选数和绘制影响。历史 640 四类适配程序在板端约 238–245 ms/帧，但这不是本轮单类模型的实测数据，不能直接引用为新模型的性能。

## 6. nncase / K230 SDK / kmodel 编译环境检查

检查项与结果：

| 检查项 | 结果 |
|---|---|
| 主 Python `C:\Users\ASUS\miniconda3\python.exe` | Python `3.13.13`；`import nncase` → `ModuleNotFoundError: No module named 'nncase'` |
| conda 环境 | 仅有 `base` 和 `yolo`；`yolo` Python `3.11.15`，`import nncase` 同样失败 |
| pip 包 | 两个环境 `pip show nncase nncase-kpu` 均 `Package(s) not found` |
| pip 缓存 | `pip cache list` 只有 `crcmod-1.7`、`esptool-5.6.0`，没有 nncase/nncase-kpu wheel |
| PATH | 没有包含 `nncase` / `k230` / `kendryte` 的目录；`Get-Command nncase` 无结果 |
| Docker | 未安装 `docker` 命令（`Get-Command docker` 无结果） |
| WSL | `wsl.exe` 存在，但 `wsl -l -v` 返回 `Wsl/E_ACCESS_DENIED`，无法检查 WSL 内环境 |
| K230 SDK / 编译器 | 在 `C:\Users\ASUS`、`D:\` 的限定深度内没有找到 `k230_sdk`、`nncase` 或 RISC-V 工具链目录；`riscv64-unknown-elf-gcc` / `objdump` 不在 PATH |
| D 盘资料 | `D:\111` 只有 CanMV K230 固件镜像（文件名含 `nncase_v2.11.0`，属于板端 runtime 固件），没有 nncase 2.9.0 编译 wheel 或 K230 SDK 编译树 |
| 直接执行 `compile_vendor80_kmodel.py --help` | 顶层 `import nncase` 即失败：`ModuleNotFoundError: No module named 'nncase'` |

**KModel 未生成的确切原因：**

1. 本机没有安装 `nncase==2.9.0` / `nncase-kpu==2.9.0`，两个可用 Python 解释器均无法导入 `nncase`；
2. 没有 K230 SDK 编译树、RISC-V 工具链或可用 Docker/WSL 编译环境，无法按历史命令在 `ghcr.io/kendryte/k230_sdk:v1.9` 容器中编译；
3. 因此 `compile_vendor80_kmodel.py` 在 `import nncase` 阶段即退出，**没有产生任何 kmodel 文件，也没有执行 PTQ 或假编译**。

如果后续在具备 nncase 2.9.0 的环境编译，必须：

- 使用本轮适配后的 `[1,84,N]` ONNX；
- 显式传入与模型一致的 `--size`（320/480/640）和校准图目录；
- 记录 ONNX 与 kmodel 的 SHA-256，不覆盖历史 `best_vendor80_640.kmodel` 等已有产物；
- 编译成功后仍需独立验证 nncase 量化输出与 ONNX 输出的数值一致性，不能仅凭“编译成功”推断可上板。

## 7. 上板状态与不得声称的事项

- **未上板验证**：没有连接开发板、没有读取或写入板端设备、没有替换板端 `/sharefs` 文件、没有生成或部署新 kmodel。
- 未修改旧脚本、旧 ELF、旧模型或任何板上文件；本报告和两个新增源码文件均为新增文件。
- 不能声称：
  - “单类模型可直接在厂商 ELF 上运行”；
  - “已经生成可部署 kmodel”；
  - “已上板验证通过”；
  - “old ELF 的 80 类输出已被改成单类输出”——**旧 ELF 仍是 80 类接口，只是通过适配把其余 79 类置零**；
  - “fire 在 COCO slot 3 等同于语义上的 motorcycle”——slot 3 只是历史兼容的通道位置，标签显示需靠 ELF 标签补丁或接受显示 `motorcycle`。
- 后续上板前的必要步骤：
  1. 用真实训练后的单类 `best.onnx` 运行适配脚本并核对输出 `[1,84,N]` 与 SHA-256；
  2. 在 nncase 2.9.0 环境编译 kmodel，记录量化前后数值对比；
  3. 用厂商 ELF 副本（保留原 ELF）做单图测试，确认 `post_process` 正常、输出框与分数合理；
  4. 再进行连续帧测试，并明确记录延迟、误报/漏报和火焰显示效果；在得到这些证据前，不得宣称部署成功。
