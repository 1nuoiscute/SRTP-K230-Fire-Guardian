# 三分支合入前检查与回滚方案（2026-12-20）

本次只读比较已有提交，没有在任一分支执行合并。录制分支和模型分支分别由持板侧、模型侧维护。以下对象固定到交接时指定的版本，合入日以重新核对的对象为准。

|简称|分支|固定提交|职责|
|---|---|---|---|
|M|`codex/board-monitor-0.1.0`|`90eaaa42df04a6f8be59a9183dcadd01ca9baa8c` 加本次增量|监控、离线基准、统一 MQ-2、影子守护、遥测适配器|
|V|`codex/vision-resume-20261028`|`62d090ed3bd6b97091a8b3628ee225af4f5c17e4`|v22 数据与模型报告、发布契约|
|R|`codex/k230-recording-demo-20261125`|`9a79ce07c63e67bd98b5b7f84315381f2602b50d`|录制与预览、频率试验、显示更新和硬件历史|

## 哪些文件需要一起看

先找每对分支的 `merge-base`，再取两边相对共同祖先的改动路径交集。表中的路径数固定在 M 的 `90eaaa42`，不随后续新增文件漂移。按本次提交前的暂存树再次计算，M/V 的路径数为 86 / 158，M/R 为 76 / 25，双方同改路径仍分别是 2 和 5 个。文本冲突数来自取出指定文件的三份内容在独立临时目录预演的结果，并逐处用行差异复查。它不覆盖构建产物、运行时依赖或后续三方整合的间接问题。

|比较|共同祖先|两边修改路径数|交集|同文件冲突段|
|---|---|---:|---:|---:|
|M / V|`ae807001d7317cc5b4918b2d8b3bbe2c7c4c9097`|66 / 158|2|1|
|M / R|`1e8ccf12fd3a6aa26c72efc5544e5c03b3d8baaa`|56 / 25|5|6|
|V / R|`ae807001d7317cc5b4918b2d8b3bbe2c7c4c9097`|158 / 33|1|0|

|路径|涉及分支|预演结果与处理|
|---|---|---|
|`README.md`|M/V|1 段。两边都插入“Windows 上位机”表格行。合并为一行，改为仓内相对链接，保留 V 的 v22 发布说明和实板待验边界。|
|`docs/STATUS.md`|M/V、R/V|各 0 段。M 与 R 在这里同一 blob `8f2922a`。保留 V 的最新摘要与一份 11 月预览历史，复核交叉链接。|
|`.gitattributes`|M/R|1 段。保留 `src/sd_data/rcS_sd_sharefs` 和 `src/key_controls/S09srtp_wifi_isolate` 两条 LF 规则，以及共同的 BusyBox 脚本规则。|
|`src/recording_demo/README.md`|M/R|1 段。保留 R 的试验入口和历史版本条件，追加 M 的 VIS1 与可选 VIS2 说明。|
|`src/recording_demo/build.sh`|M/R|1 段。沿用 R 的 `SRC`、源树 include、输出绝对路径和试验目标。保留 M 的带引号安全路径处理，避免把头文件或输出串回主工作区。此脚本仍有环境路径，合入前先参数化核查。|
|`src/recording_demo/panel_renderer.c`|M/R|1 段。`panel_init` 同时保留 R 的 `valid/last_seq/seen` 清零和 M 的 `gas_config = mq2_load(SRTP_MQ2_DISPLAY)`。保留 `panel_update` 的按变化刷新。确认显示使用 `mq2_percent`，避免 R 中旧 500 mV 常量回流。|
|`src/recording_demo/single_owner_vision.cc`|M/R|2 段。在 R 的预览线程、`display`、`options.seconds`、空物理地址处理和画布生命周期上，补 M 的 `next_telemetry`、`ev & 8` 标定快照与 VIS1。第二处保留无显示时的按键隔离，遥测在推理后、LCD 变换前独立采样。|

V 的指定快照没有 `src/recording_demo/single_owner_vision.cc`。该文件需要处理的两处冲突都在 M 与 R 之间。按行复核可看 M 的 196、203–211 行及 R 的 219–237 行。未在本次分支改动推理主循环。

可用以下只读 PowerShell 片段复算当前树的交集。显式指定提交，避免检出其他工作树。

```powershell
function Get-SrtpOverlap([string]$Left, [string]$Right) {
    $base = git merge-base $Left $Right
    $leftFiles = @(git diff --no-renames --name-only $base $Left)
    $rightFiles = @(git diff --no-renames --name-only $base $Right)
    $leftFiles | Where-Object { $rightFiles -ccontains $_ }
}
Get-SrtpOverlap HEAD 62d090e
Get-SrtpOverlap HEAD 9a79ce0
Get-SrtpOverlap 62d090e 9a79ce0
```

## 建议顺序

1. 由整合负责人从 V 的已确认提交新建隔离整合分支，记录 V/R/M 完整 SHA、原运行包、当前生效配置和原模型身份。先引入 R，保留录制/预览测试、相机单一所有者和频率试验开关。检查 `docs/STATUS.md`，单独形成可回滚节点。
2. 引入 M 的工具、共享融合和测试。处理上表 5 个录制交集和根 README，逐段对照祖先。串口 VIS1、旧 Shell 守护和现场开机入口保持可独立运行。不要把整份文件固定选任意一侧。
3. 用整合树同时运行 M 的三组离线测试、KEY1 检查、公开仓检查，以及 R 的 `tests/test_verify_run.py`、`test_session.sh` 和 `test_panel_update.c` 等主机夹具。后者只存在于 R，本次未检出执行。复核 V 新加测试的实测计数。若移动了视觉数学代码，先重新审查 `test_single_owner_math.py` 提取的 ABI，再更新锚点。
4. v22 文件校验和模型替换单列变更。保持原 ELF，只读核对发布目录和 KModel 身份，先验证替换与恢复。保持原运行时的 VIS1。随后另开一个提交接入 [VIS2 写出草案](BRANCH_MERGE_AND_VIS2_INTEGRATION_PLAN_20261219.md)，开关默认关闭。先验证后台单写者和只读消费者，确认两核实际能看到同一状态文件，并记录冻结、丢帧和耗时。
5. 获得持板方的台架证据后，再讨论启用策略。录制试验、高频、模型替换、遥测接入、执行器控制分别验证。任一时刻只允许一个阀门控制者。记录现场电源条件、启动号、模型和程序哈希、试验环境、显示/采集/推理时序与故障轨迹。离线零报警不覆盖装置可靠性。

## 分层撤回

- 整合尚未发布时，保留原分支不动。在隔离分支从最近通过的节点另建修订。若已共享，按依赖逆序撤销对应提交。对合并提交先核对父节点与差异，再由维护者选择正确主线执行 `git revert -m`，避免重写共享历史。
- VIS2 异常时，关闭投递开关并退出写线程，回到原 VIS1。先确认没有写者，再检查遗留 `.next`。停止影子进程不得清除既有锁存、改阀位或自动开阀。
- v22 异常时，持板方按[原包交接步骤](POST_MIDTERM_FUSION_AND_DROPIN_SPEC_20261219.md)在已隔离环境恢复此前核过哈希的备份和对应配置，重新核对加载身份。不得将 ONNX 哈希当作 KModel 哈希或混用标定。
- 若显示/录制异常，退回完整的已验证运行包及其配套配置，保留故障记录。历史硬件试验只对当时版本与供电条件成立。
