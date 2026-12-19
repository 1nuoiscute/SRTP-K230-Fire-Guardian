# gc_kitchen上游版本增量审查｜2026-11-18

## 新发现与当前结论

[上游主页面](https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation)当前列2006图片记录、6个版本。实际本地YAML/readme仍为v2、四类、CC BY 4.0。复查D盘根、SRTP_Datasets根和Downloads根只见旧v2目录/ZIP；这不是全盘穷举。新版本值得优先核对，尚未获得新导出，不能宣布多出920张可训练图片或新厨房。

|版本|导出总图|train/valid/test|训练图输出倍数|由数量推得源记录|
|---|---:|---|---:|---:|
|[v2](https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation/dataset/2)|1848|1524/215/109|2|1086|
|[v3](https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation/dataset/3)|2610|2286/215/109|3|1086|
|[v6](https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation/dataset/6)|5346|5010/223/113|3|2006|

公式为train/输出倍数+valid+test，依赖页面对输出倍数的定义。v3的数字不支持源记录增长，增加可由增强2→3解释，但仅凭数字也不能证明文件完全相同。v6推得2006，与主页面数量一致，比旧v2多920；这是值得验证的源记录增量线索，须拿到导出比对，不是已核实新画面，更不是独立厨房数。

v2/v3页面列640方形拉伸；v6页面仅列自动方向，不能把未显示Resize直接写成已拿到原分辨率。v6生成日为2026-09-30，不能因11月18日才发现就称11月新发布。

## 本地原身份已冻结

只读哈希旧v2全部1848图及对应标签，记录来源文件名前缀与split：train1524图/762前缀、valid215图/215前缀、test109图/109前缀，共1086前缀，跨split同前缀0。未解码图像；前缀不是厨房/事件。旧YAML、两个README和清单SHA绑定，原文件未改。

冻结目录model_work/out/gc_kitchen_v2_identity_freeze_20261118/。old_export_identity.json SHA a81ba9c67bf4e0ea2b760fc130d3f90e1dcaa258afc2e5b762677cc512108be5。它保留旧valid/test，即使v6把同源文件移到train，也不能当新训练样本。只检查当前TRAIN无法完成此保护。

## 获取状态及下一步

公开版本元数据由Web工具读取；一次普通HTTP保存尝试在v2页返回403，0页/0图取得，失败状态已登记，没有换UA或绕过限制。当前未配置ROBOFLOW_API_KEY、未安装SDK；下载页面需动态交互，当前没有取得可用导出链接。没有声称数据集本身不可公开下载，也没有扫描凭据、使用搜索结果泄漏令牌或自动注册。

下一步优先通过正常登录/公开导出流程取得v6导出，然后执行docs/gc_kitchen_v6_intake_protocol_20261118.json；先比旧v2全部划分与当前TRAIN，后核实际可见火焰和新场景。待审原件不覆盖旧数据。下载前计划上限800MB压缩包/3GB解压/20000条目；需检验路径与压缩膨胀，不执行包内脚本。

旧gc_kitchen四类中反光和no-flame不直接当火焰；即使新增图确有火，也要重新核框语义。训练图数变化不能自动触发V31，默认v16/v18保持。当前没有新图预测、训练、独立验收或上板。本轮实拍可行性询问仍未假定用户答复，持续推进active。

## 其他检索去重

Roboflow搜索结果中的gc_kitchen正是本项目既有来源，避免把旧项目当全新数据集；DetectiumFire已有旧记录且许可/大包问题仍待核。fireviewer HF页面返回401，未尝试绕过；SAFIRE只读取公开GitHub仓库元数据（license字段null），没有将仓库默认许可当图像许可或下载图像。两个有明确AI标记的图库候选已排除，详queue6记录。


## 接收工具落地与用户偏好更新

用户已答复暂时只能继续找公开素材，后续不以新实拍为前置条件。拍摄清单只作备用，不再记录为等待用户安排拍摄。

已读取Computer Use完整技能及其guidance/api/confirmations，通过@oai/sky初始化并检查应用清单。Edge可执行文件存在，一次launch_app未产生可选浏览器窗口；观察句柄过期后重读list_windows也未见Edge，未操作无关窗口，未登录、创建账号/API key、提交表单或开始下载。此前“没有UI能力”应理解为当时未取得可用接口，本轮已核对原生接口但没有目标窗口。当前获取障碍仍是没有可用导出，不能宣称v6正在下载。

inventory_gc_kitchen_v6_archive.py已经实现第一阶段ZIP盘点：先验证压缩包、成员数与展开大小限制、原始成员文件名、Windows非法路径/设备名、大小写碰撞、加密条目和符号链接；核根data.yaml项目/版本/四类，再只读哈希图片与标签、计数原四类标注。它不解码、不解压图片，不创建训练集或预测。

与旧v2文件前缀和精确字节同时比较。旧valid/test身份即使改名后出现在v6/train，也保持held，并将该身份传播到同前缀增强组；未知前缀只记待核候选，不能自动批准。后续跨分辨率像素、原作别名、相关厨房/事件和框语义检查仍须继续，工具不冒充完整去泄漏验收。

新增6项测试，含恶意路径/符号链接、资源上限、改名旧test、变像素同valid前缀、未知来源不自动批准，以及两图合成ZIP的端到端测试。合成包用字节占位，验证不解码路径，绝非新厨房样本。首次测试发现Windows zipfile会规范化文件名，需要改查orig_filename并在测试中保留原始ZIP头；随后一处导入遗漏也已修正。失败日志保留，最终全套302项通过（gc_v6_intake_full_tests_r2_20261118.log）。尚未用真实v6包验收。

实际导出取得后可运行：

    python -B model_work/src/inventory_gc_kitchen_v6_archive.py --archive <v6-export.zip> --protocol docs/gc_kitchen_v6_intake_protocol_20261118.json --out <new-quarantine-inventory-directory>

输出inventory.json和intake_complete.json，后者只描述档案身份筛查，training_admissions固定为0。旧数据、默认v16/v18和模型权重未变；无提交/推送，目标active。
