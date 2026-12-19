# v22 灶台裁剪、反光与融合回放记录（2026-12-20）

**建议保留全幅主路，2× 裁剪仅作第二视图实验。** 炒锅片里放大有利于贴锅火舌，仍然漏掉暗灶膛的弱紫蓝焰，也会丢失原本能看到的汤锅火焰。12% 面积阈值只做复核标记。删除大框或几何静止框会损失真实火焰信号。

数据来自本地 CPU 推理、公开开发片和合成环境。未评测 KModel 运行结果、实体 K230、阀位、串口、热稳定性或真实事故召回。未读取独立封存集或预留图。完整分项数据见[数值归档](v22_stove_crop_and_fusion_audit_20261220.json)，分支整合见[合入方案](MERGE_PLAN_20261220.md)。

## 1. 口径和输入

- ONNX Runtime 1.27.0，仅 `CPUExecutionProvider`，2 线程。NumPy 2.4.4、OpenCV 4.13.0、Pillow 12.2.0。v22 ONNX SHA-256 为 `93e6318eee62743688a1f6da976d57b89f8251a612ae3e9f8538554281bd9478`。v22 文件校验覆盖清单内 11 个文件，`last640.kmodel` 为 6,334,368 字节，SHA-256 为 `ea58a3f3dd33a3e388f4230a564ba37c433c20dcbc300f54a1d6d28d453b86a2`。
- `board_top` 左上贴齐，右下 114，RGB uint8 NCHW [1,3,640,640]。float 类型 ONNX 再除以 255。`[1,84,8400]` 第 7 通道，从 0 起算。裁边后 NMS IoU 严格大于 0.6 抑制。0.15 至 0.50 步长 0.05，正文主表取 0.25。VIS2 使用 0.25 下限。
- 1280×720 的 VI1 采用逐通道整数 2×2 均值。其他尺寸有两种开发模拟。原默认 `--resize opencv` 按 INTER_AREA / INTER_LINEAR 缩放。正式对照使用 `--resize release`，与 V 分支 `eval_board_parity_20261219.py` 的 Pillow BOX / BILINEAR 相同。只改变这一项时，船灶有框帧 v22 为 3 → 1、v21 为 700 → 660、旧版为 558 → 552，炒锅 v22 为 265 → 268。横向比较需固定插值，二者都只反映离线缩放。
- 片源 SHA、实解帧数和各自 ROI 固定在 [development_video_cases.json](../tools/board_monitor/development_video_cases.json)。顺序解码，使用相对首帧的单调 PTS 毫秒。船灶、米饭、热水器和铁板烧的标称/实解分别为 837/838、214/212、452/445、335/333。已锁定片源缺帧、哈希变化或 PTS 回退均报错。没带 `--cases` 时沿用原标称帧率与帧数核验。
- 四段开发视频延用原 ROI 和标签。其余五段使用各自的离线假设机位，事件类型设为 `unlabelled`。同一条件下使用归一化 ROI，框面积的至少 35% 落在 ROI 外计为越界。3/5 要求当前帧阳性且最近 5 个视觉样本至少 3 个阳性。影子 Guard 通过百万分数 VIS2 重新解析输入，用 25 ℃ / 420 mV、1 Hz 环境与 800 mV 模拟火焰通道独立复核。原评测台的 normal 流为 26 ℃ / 420 mV。两者都预热 30 s，未启用长时灶火升级。低于 0.25 只扫 PC 轨迹。
- 各表的有框数、越界数与告警均按帧计数。`summary.json` 的 `events` 是原 Fusion + 越界窗口，配对报告的 `guard` 是小核影子 Guard，待确认帧可表现为 S1。人工区域只用于定点复核。没有全片事件真值时不计算事故检出率或延迟。

## 2. v22 全幅回归

指定八片共 5,904 帧，加米饭对照后 6,116 帧。含三代模型和全部裁剪共 7 批 19 个视图、11,720 次帧评测。重复观看同一片源不增加独立样本数。

|片源|实解|有框|越界 / 确认|面积中位 / P95 / 最大 %|大框帧|多框帧|Guard S1 / S2 / S3|
|---|---:|---:|---:|---:|---:|---:|---:|
|0.mp4|931|0|0 / 0|—|0|0|0 / 0 / 0|
|1.mp4|940|940|0 / 0|9.44 / 9.67 / 9.92|0|0|0 / 0 / 0|
|2.mp4|956|955|0 / 0|0.74 / 0.77 / 0.78|0|0|0 / 0 / 0|
|3.mp4|992|992|0 / 0|4.00 / 4.06 / 4.22|0|0|0 / 0 / 0|
|gimbaled.webm|838|1|1 / 0|67.73 / 67.73 / 67.73|1|0|1 / 0 / 0|
|heater_ignition.ogv|445|322|5 / 3|11.09 / 18.01 / 19.75|120|0|5 / 0 / 0|
|wok_sunsep_1080p.webm|469|268|10 / 0|0.79 / 7.61 / 13.01|2|38|10 / 0 / 0|
|teppanyaki_1080p.webm|333|203|103 / 81|15.33 / 29.59 / 36.31|136|24|103 / 0 / 0|
|rice.webm|212|0|0 / 0|—|0|0|0 / 0 / 0|

四段开发片 3,819 帧，八档均 0 越界、0 WARNING、0 HIGH。铁板烧画面有明显火焰和 81 帧确认越界，分成 13 段。最长一段为 #98–127，首末样本相距 968 ms，未满足连续 2 s 告警条件。可见火焰条件下零 S2/S3 不能当作安全结论，尤其要复核间断漏检与 ROI 位置。

## 3. 2× 裁剪的收益与代价

`--stove-crop` 使用原图归一化 xyxy，乘宽高后四舍五入，右下边界不包含。先裁剪再送入相同 `board_top`。所有检测框回映到原图后计算越界、面积与配对。`--roi` 只定义融合机位。裁剪外的区域没有视觉覆盖。1080p 全图与 960×540 裁剪均形成 640×360 有效内容。船灶原图 748×420，缩放取整后有效高度为 359。

|炒锅设置|有框 / 469|前景区|汤锅区|仅全图|仅裁剪|同时有框|
|---|---:|---:|---:|---:|---:|---:|
|全幅|268|77|220|—|—|—|
|主裁剪 `0.28 0.40 0.78 0.90`|194|92|116|148|74|120|
|补充下半幅 `0.25 0.50 0.75 1.00`|210|36|181|122|64|146|

区域按框中心粗分，前景 x∈[0.35,0.61)、y∈[0.28,0.92]，汤锅 x∈[0.61,0.78]、y∈[0.42,0.68]。同帧可计入两个区域。268 表示全图任意位置有框，不能直接等同于汤锅框数。主裁剪与全幅在 342 帧上至少一个视图有框。这是集合并集，未做跨视图融框，也未实测双路负载。

### 定点人工可见区

在看本次推理结果前每 10 帧查看一张原画缩略图，共 47 张，人工圈出 43 帧上 63 处可辨认目标。粗框及坐标系见 [wok_visible_samples.json](../tools/board_monitor/wok_visible_samples.json)。样本分组允许同帧多个区域，主指标取该区域与任一预测框的最大 IoU ≥ 0.20。小目标观察对门限敏感，同时给出 0.10 与 0.50。此处没有逐帧完整独立 GT，不作 AP、全片召回或火情确认的推断。

|粗标类别|样本|IoU 0.10 全图 → 2×|IoU 0.20 全图 → 2×|IoU 0.50 全图 → 2×|
|---|---:|---:|---:|---:|
|灶膛弱紫蓝焰|30|2 → 2|0 → 0|0 → 0|
|贴锅火舌|18|1 → 6|1 → 5|1 → 3|
|亮焰对照|15|4 → 5|2 → 5|0 → 1|

主门限下贴锅火舌新增零基帧 50、150、260、370。弱焰在八个分数门限、两个 2× 窗口以及全图都为 0/30。下半幅主要检验暗灶膛对窗口位置的敏感性，靠上的目标可能直接被裁掉。降低全局阈值到 0.15 时船灶片已有 12 帧候选和 4 帧确认越界。

### 船灶反弹检查

- 全图只在 #726（24.200 s）见占画面 67.73% 的粗框，得分 0.437。该帧 Guard 为 S1，整个 838 帧无 S2/S3。
- 水壶窗口 `0.125 0.02 0.625 0.52` 在 #205 / #206 命中壶体高光，得分 0.253 / 0.254。大锅窗口 `0.45 0.12 0.95 0.62` 在 #24 命中锅身，得分 0.276，面积比 18.05%。每个窗口单独跑满 838 帧，均 0 确认越界、0 WARNING、0 HIGH。两个窗口不合并计算误报率。
- 船灶有锅底蓝焰窄缝，视频不能整体标成无火。这里记录的 4 个具体候选已经过原画复核。锅体和水壶分区仅是粗定位，旧版的其余框未经逐一真值标注。

## 4. 反光和大框实验

相邻帧按最高 IoU 优先做一对一匹配，IoU 至少 0.5，断帧断轨。中心步长和宽高步长分别取归一化二维向量变化的 L2 范数。面积统计用所有框，帧统计按任一符合条件的框去重。

- 面积模式逐框删除面积比严格大于 0.12 的框。几何静止模式要求至少 5 个连续样本且跨度 ≥ 800 ms。各步中心和宽高变化分别 ≤ 0.003 和 0.008，相对起点变化不超过各自的两倍。
- 亮度模式再要求框内 12×12 灰度格相邻平均绝对变化 ≤ 3，相对起点 ≤ 6，亮度范围 0–255。缺少像素时不能证明亮度稳定。该特征能表征局部亮度和边界变化，但不能识别物体语义。
- 下表“丢帧”指原本有框、删除后整帧无框。多框同帧可能仅删除其中一框。比例分母是该片原有框帧。所有反事实过滤均单独计数，原始 ONNX 轨迹和未过滤的融合结果保持不变。

|片源与模型|有框|大框帧|面积模式丢帧|几何静止丢帧|再要求亮度稳定的丢帧|
|---|---:|---:|---:|---:|---:|
|船灶旧 last640|552|206|168（30.4%）|0|0|
|船灶 v21|660|116|11（1.7%）|0|0|
|船灶 v22|1|1|1（100%，分母仅 1）|0|0|
|热水器旧 last640|288|38|37（12.8%）|0|0|
|热水器 v21|305|266|266（87.2%）|0|0|
|热水器 v22|322|120|120（37.3%）|0|0|
|铁板烧 v22|203|136|128（63.1%）|0|0|
|正常开发灶火 2.mp4，v22|955|0|0|841|692|

船灶 v21 有 106 帧多框。按中心落在 x∈[0.19,0.52)、y∈[0.03,0.61) 的水壶区计，面积模式前后均为 641 帧。锅区 x∈[0.52,0.99]、y∈[0.08,0.60) 从 116 帧降到 0，仍有大量壶体候选。摇晃机位上 v21 的中心步长中位约 0.396%，热水器为 0.378%。几何稳定性不足以安全区分反光和蓝焰。米饭三版均 0/212。热水器有框变化仅反映该片候选保留情况。

### 合成反例

独立注入 5 Hz 视觉、1 Hz 环境，每例 81 个视觉样本。环境在第 1 s 后按每秒 2 ℃ 升温至增量上限 20 ℃，或从第 1 s 开始给 730 mV。给定 3/5 窗口和额外 3 s 共同证据，未过滤的升温扩火例首次 S3 在媒体时刻 8,000 ms。

- 静态反光例的亮度模式去掉 77/81 个框，最高 S2 降至 S1。同样静态、但确有升温的模拟异常从 S3 降为 S2，丢失视觉协同触发。
- 几何静止而亮度闪烁的模拟火，纯几何模式丢失 S3，增加亮度条件后在 8,000 ms 保留 S3。整片大火例被面积模式全部删除，也从 S3 降为 S2。
- 燃气快断例所有模式都在第 1,000 ms 到 S3。异常温度、燃气和状态桥硬通道不依赖这些框。此处验证的是软件状态变化，未驱动物理执行器。

## 5. 复跑

以下 PowerShell 从本分支根目录运行。`$src` 只提供模型与视频，输出为当前树下的新目录。使用带桌面支持的 OpenCV、Pillow、NumPy 与 CPU ONNX Runtime。发布版入口在 [verify_dropin_bundle.py](../tools/board_monitor/verify_dropin_bundle.py)，校验工具只读取文件，输出供持板队友手动核验的压缩与传输命令。不要将打印结果直接传给执行器。

```powershell
$src = 'C:\Users\ASUS\Documents\ChatGPT\SRTP'
$rel = Join-Path $src 'model_work/deploy/release_20261220_yolov8n_v22_dropin640'
$model = Join-Path $rel 'yolov8n_fire_v22_last_640_vendor80.onnx'
$sha = '93e6318eee62743688a1f6da976d57b89f8251a612ae3e9f8538554281bd9478'
$km = 'ea58a3f3dd33a3e388f4230a564ba37c433c20dcbc300f54a1d6d28d453b86a2'
$tool = 'tools/board_monitor'
python -B "$tool/verify_dropin_bundle.py" $rel --expected-kmodel-sha256 $km --expected-onnx-sha256 $sha
if ($LASTEXITCODE) { throw 'Release mismatch' }
$data = Join-Path $src 'model_work/data'
$boat = Join-Path $data 'public_video_probe_20260930/gimbaled.webm'
$rice = Join-Path $data 'public_video_probe_20260930/rice.webm'
$heater = Join-Path $data 'public_heater_probe_20260930/heater_ignition.ogv'
$wok = Join-Path $data 'unseen_demo_20261220/wok_sunsep_1080p.webm'
$tepp = Join-Path $data 'unseen_demo_20261220/teppanyaki_1080p.webm'
$clips = @(0..3 | ForEach-Object { Join-Path $src "viedos/$_.mp4" }) + @($boat,$heater,$wok,$tepp,$rice)
$results = 'artifacts/agy002/repeat_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$common = @('--model',$model,'--expected-sha256',$sha,'--resize','release','--cases',"$tool/development_video_cases.json",'--threads','2','--audit-sheets','--audit-pixels')
python -B "$tool/offline_video_fusion_bench.py" @common --video @clips --out "$results/v22"
if ($LASTEXITCODE) { throw 'Full run failed' }
python -B "$tool/offline_video_fusion_bench.py" @common --video $wok --stove-crop 0.28 0.40 0.78 0.90 --out "$results/wok2"
python -B "$tool/offline_video_fusion_bench.py" @common --video $wok --stove-crop 0.25 0.50 0.75 1.00 --out "$results/wok_lower"
python -B "$tool/offline_video_fusion_bench.py" @common --video $boat --stove-crop 0.125 0.02 0.625 0.52 --out "$results/kettle2"
python -B "$tool/offline_video_fusion_bench.py" @common --video $boat --stove-crop 0.45 0.12 0.95 0.62 --out "$results/pot2"
python -B "$tool/compare_stove_replays.py" --full "$results/v22/summary.json" --wok "$results/wok2/summary.json" --wok-secondary "$results/wok_lower/summary.json" --kettle "$results/kettle2/summary.json" --pot "$results/pot2/summary.json" --wok-video $wok --boat-video $boat --out "$results/comparison"
```

后续模型使用相同源文件与配置，并替换 `$rel / $model / $sha / $km`。对照两套历史模型时各跑 `--video $boat $rice $heater`，其余选项不变，比较命令再附两个 `--baseline`，依次指向旧版与 v21 的 `summary.json`。本次历史输入如下。

- `model_work/deploy/yolov8n_fire_20261120/vendor80/yolov8n_fire_last_640_vendor80.onnx`，SHA-256 `57cd6fbac56f0557d59a296e17ea7de96eb175076b32f0f8236305f64d38ef29`。
- `model_work/deploy/release_20261219_yolov8n_v21_dropin640/yolov8n_fire_v21_polish_640_vendor80.onnx`，SHA-256 `1b75e9f7874f8dc72882051094e9aad4166a60d4bd2e532b85f8ded935f7d9c4`。

每批输出 `summary.md/json`、`trace_NNN.jsonl`、`audit_NNN.jsonl`。可选 `--audit-sheets` 输出同号 JSON 与 JPEG，分别按异常、大框、多框排序，每类取最多 4 帧、间隔至少 500 ms，重复帧合并。缺少候选时输出明确的空清单。`--audit-pixels` 添加逐框亮度波动。重用轨迹时以 `--from-report …/summary.json --audit-videos @clips` 替换模型和视频参数，重新指定 `--cases`，不能改变原裁剪或缩放。正式推理在 `artifacts/agy002/release`，复核结果在 `artifacts/agy002/validated`，复核前后所有 19 份逐帧轨迹及审计 JSONL 哈希一致。发布仓库只归档数值和步骤。

## 6. 给 v23 和 M3 的建议

保留全图通道并单独评估可调机位的第二视图，对亮焰、贴锅、暗灶膛和蒸汽遮挡分别记录可见性与未检帧。采集新的低亮度、多曝光、离火焰距离不同的真实素材，按源视频隔离开发与验收。已经反复诊断的这批片源不可再宣称全新盲测。特别检查灶膛弱焰与蓝色手柄、金属高光的共现。若研究短时断续确认，先复测船灶误报和真实闪现代价，保留燃气与超温独立通道。

M3 的烟框必须独立标定类别、分数、NMS 和阈值，区分蒸汽、油烟和可见烟雾。消费端可先用 [VIS3 约定](BRANCH_MERGE_AND_VIS2_INTEGRATION_PLAN_20261219.md) 回放，保持单类 VIS2 和 vendor80 通道 7 不变，待双类输出契约、校准和实板证据齐备后再决定是否启用。

## 7. 本分支自动验证

从仓库根运行。主机夹具需要 GCC/G++ 和 POSIX sh，Windows 使用 Git 自带的 sh。测试的文件与进程使用临时目录，MQTT 网络只用本机 Mock Broker。模型侧只运行现有单元测试。

```powershell
python -B -m unittest discover -s tools/board_monitor -p 'test_*.py' -v
python -B -m unittest discover -s src/key_controls -p 'test_*.py' -v
python -B -m unittest discover -s model_work/src -p 'test_*.py' -v
python -B tools/check_key1_draw_path.py --self-test
New-Item -ItemType Directory -Force artifacts/agy002 | Out-Null
gcc -std=c11 -O2 -Wall -Wextra -Werror src/board_ui_overlay/test_key1_mix_guard.c -o artifacts/agy002/key1_mix_guard_test.exe
& '.\artifacts\agy002\key1_mix_guard_test.exe'
python -B tools/check_public_repo.py
```

Python 3.13.13 主机实跑为 131 + 147 + 242 = **520 项通过，无跳过**，含既有 410 项及本次新增 110 项。KEY1 路径自测、模拟寄存器夹具与公开仓 688 个文件检查均通过。C/C++ 主机互通与旧 Shell 模拟已计入 147 项，不另行相加。当前未把 K230 的实板、GPU 训练或重新量化列为本次验证。
