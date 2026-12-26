# M9 交付与三分支合并预检 · 2026-12-26

交付基线为 board-monitor 的 7c904f9900870c87155a85383f35683f86d9cc64。当前阶段仅做 Windows 和 WSL 验证，未通电、未在板上执行脚本、未合并。详见[实测回执](../handoff/FROM_GPT_009_STATUS.md)、[答辩操作](../tools/board_monitor/README.md)与[上板指南](../tools/board_deploy/GUIDE.md)。

## 本地复验

先在 Windows 工作树根目录执行。MAIN 指向已有视频和 release 的主仓，不能把本地硬件产物加进索引。保留 artifacts 下的 v22_roi_cases.json、m4_v24_vendor80_roi6、m5_v25_yolo11n_roi6 和 m8/elf。三者中的视频顺序、SHA、PTS 与模型摘要应匹配，禁止使用 Python -O 跳过断言。

```powershell
python -B tools/board_monitor/export_dual_tensors.py "$MAIN" artifacts/m5_v25_yolo11n_roi6 artifacts/m9
python -B tools/board_deploy/build_k230_field_bundle.py --deploy "$MAIN/model_work/deploy"
python -B -m unittest discover -s model_work/src
python -B -m unittest discover -s tools/board_monitor
python -B -m unittest discover -s src/key_controls
python -B tools/check_key1_draw_path.py --self-test
python -B tools/check_public_repo.py
```

再在同一目录的 WSL 终端执行。编译和运行驱动须在同次 WSL 会话完成。

```sh
set -e
sh src/recording_demo/test_sanitize.sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off src/recording_demo/dual_vision.cc src/recording_demo/test_dual_vision.cc -o /tmp/m9driver
python3 -B tools/board_monitor/check_dual_stream.py /tmp/m9driver artifacts/m9 artifacts/m5_v25_yolo11n_roi6
python3 -B src/key_controls/test_board_guard.py
sh src/key_controls/test_fire_guard.sh
python3 -B tools/board_deploy/test_field.py
```

每组 session 目录有 vision.v2 和 fire_guard.log，同级 JSON 带机位 ROI。回放文件逐行保存原子快照，现场生产者只保留最新帧。ONNX 摘要只用于离线归属，现场必须核对 KModel 摘要。现场录制需同时保存 Linux 时钟，不能直接拿 RT 毫秒对齐 Linux uptime。

## 三分支预检

|简称|本地分支|提交|
|---|---|---|
|B|codex/board-monitor-0.1.0|7c904f9900870c87155a85383f35683f86d9cc64|
|V|codex/vision-resume-20261028|db0e880c402b4c05f8ec156ce764d0d7f71b83a0|
|H|codex/k230-recording-demo-20261125|9a79ce07c63e67bd98b5b7f84315381f2602b50d|

Git 2.53.0.windows.1。以仓库对象库为只读 alternate，GIT_OBJECT_DIRECTORY 单独指向忽略目录。用 git merge-tree --write-tree --name-only 两两计算。V 与 H 无文本冲突，结果树 15add04c8b956439bf9036e61dbfedafd8ca12ac。用 git commit-tree 在临时库为此树构造两个父节点，不更新引用。再以 B 对虚拟提交做 merge-tree，返回 1，共六个冲突。B 与 V 仅根 README，B 与 H 为其余五个。未操作维修工作树或创建集成分支。

建议待硬件维修结论明确并获准集成后，从 V 的冻结点新开集成分支，先纳入 H，单独回归维修试验与模型清单，再纳入 B。届时重新计算冲突，逐项审查以下文件。

|路径|保留策略|
|---|---|
|README.md|保留 V 的模型谱系、烟雾模型限制，追加 B 的监控、采集和回滚入口，区分硬件历史与 M9 仿真。|
|.gitattributes|并集保留 *.awk、S09srtp_wifi_isolate、rcS_sd_sharefs、启动脚本与 launcher 的 LF 规则。|
|src/recording_demo/README.md|保留 H 的现场试验选项、退出条件，合入 B 的双 ABI 形状、侧车摘要和复验步骤。|
|src/recording_demo/build.sh|基于 H 的工具链、试验目标和链接依赖，补 B 的 dual_vision.cc、C++17、浮点选项、线程和摘要检查。|
|src/recording_demo/panel_renderer.c|逐函数比对 H 灰阶、面板更新与 B 的显示布局、KEY1 路径，运行 H 面板测试和 B 混合寄存器测试。|
|src/recording_demo/single_owner_vision.cc|以 H 的初始化、频率、会话参数和清理顺序为主，移植 B 的 Network、VisWriter 和推理提交点，确保摄像头单一所有者，验证异常退出与写线程回收。|

自动合并的 prepare.sh 仍要审查旧预览包覆盖、READY 发布顺序及最终 ELF/KModel/侧车一致性。复查 docs/STATUS.md 的验收范围。旧 ELF 的 RWX LOAD 段链接警告仍待处理。合并后需重新交叉构建、更新白名单与发布清单，跑双 ABI、面板、传感器和回滚测试。最终由持板人员验证供电、实际频率、KPU 映射、sharefs 原子替换、帧率、继电器和阀位，禁止凭本次仿真放行。
