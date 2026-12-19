# 新厨房来源队列5/5b｜2026-11-17

## 当前证据

已批准TRAIN覆盖审核完成：1445图/2409加权图次，固定121图/21页实际无预测检查。文件去重不能解决相关场景集中；完整厨房弱蓝焰仍需要新来源。默认v16 best电脑演示/v18 last定位开发保持，V30不追加轮数。

第一轮5个候选只读3次API元数据响应，51个已知原作全部解析。初筛仅清洗作者显示名，未发现Infrogmation与Infrogmation of New Orleans的别名关系。第二轮以Commons/Flickr稳定账号链接补充匹配，解析7个保护原作，作者筛查明确取代首轮资格状态；此前没有下载图片。

- Home kitchen details June 2023 - Range with pot and kettle：与预留作者Infrogmation账号关联，继续封存，未下载/解码。
- Wok Cooking：作者字段为空，暂缓，未下载。
- Gas powered kitchen：元数据明确博物馆厨房陈列，排除本次真实烹饪来源获取。
- DZ6 2566街边摊：PattayaPatrol，与已有开发来源作者相同，允许相关开发审核，不作独立测试。
- Kawah Wok fired up：作者未匹配登记，不等于厨房/事件独立。

独立冻结两图获取清单和10MB总上限，1600目标宽度经Commons返回1920像素缩略图。实际取得2图1197526字节，均在2048边长/单图5MB限制内；保留原下载字节、原作SHA1、下载SHA256、RGB像素SHA、原始API及源码快照。未进TRAIN，未运行模型。

两图已实际查看：街边摊有明确橙/白黄焰，包含人物、锅具、台面和户外篷架；不能当新增弱蓝焰。Kawah大锅图炉头被遮挡，没有可确认火焰；标题fired up和锅内黄色油不能作火焰标签。详细逐图记录在visual_review_complete.json。

## 扩展检索与许可复核

四个广义全文查询各取15条文件结果，含大量旧书全文误命中；标题JSON成功保存，控制台输出非GBK字符时失败，不是API获取失败。另四个标题限定查询各最多20条，排除书籍后选择5个新标题；椰子加工系列候选来自首轮广义检索。搜索仅元数据，无图片获取。

5b候选：Cooking on a gas stove、Gas cooking stove in Russian kitchen、3 burner gas stove、9129Processing and cooking of coconut healing oil in the Philippines 18、Portable gas stove and frying pan。三张CC0条目URL为http版/publicdomain/zero/1.0/deed.en，旧检查器仅接受HTTPS规范根路径，因此保守暂缓。

核对保存元数据中的CC0/cc0/own-work字段，并核对[Creative Commons官方CC0说明与规范地址](https://creativecommons.org/publicdomain/zero/1.0/deed.en)，新增queue5b专用精确URL兼容模块，保留历史获取器与原筛查。只接受creativecommons.org精确域名、CC0名称和指定1.0根/deed.en路径；任意Public domain字符串不直接放行，Portable一张继续暂缓。license_screening_complete.json仅取代许可状态，保护作者与缺失作者限制保持优先。

首次准备脚本编码名称utf8-sig拼写失败，尚未发起获取；修正为utf-8-sig后完成清单。首次5b获取在首张图片HTTP429中止，0图取得；原失败目录保留。冷却超过60秒后，以每张图片请求前额外15秒重试到新r2目录。

## 边界与目录

作者未匹配只是来源筛查信号；新文件、新作者或新视角都不能直接称独立厨房或新事件。所有新来源开发待审，无独立测试声明。旧四张预留、已有隔离图及原训练集未动。无提交、推送或新训练。

- queue5发现：model_work/out/kitchen_context_queue5_discovery_20261117/
- queue5两图待审：model_work/data/kitchen_context_queue5_pending_20261117/
- queue5b发现：model_work/out/kitchen_context_queue5b_discovery_20261117/
- queue5b首次失败：model_work/data/kitchen_context_queue5b_pending_20261117/
- queue5b低频重试：model_work/data/kitchen_context_queue5b_pending_r2_20261117/
- 获取计划：docs/kitchen_context_queue5_acquisition_plan_20261117.json及5b对应文件。


## 2026-11-18：开发标签与实际诊断已完成

5b低频r2仍在首张图片HTTP429中止，0图保存；相隔超过22小时后按相同15秒等待重试到r3，仍返回429且0图保存。这三次均为图片下载服务失败，元数据响应已保存；停止本轮继续请求。四张候选仍未查看，不能记录为新增蓝焰/厨房样本。未来获取须继续遵循来源角色，避免盲目重开或把失败当运行中。

queue5两图已对已批准TRAIN1445图独立完成字节/解码像素和pHash近邻检查，无精确重复；实际查看两张近邻页，最近两个分别是车火/建筑与山火/建筑，未见同场景。范围仅当前TRAIN，不是全网、预训练或全历史曝光证明；pHash不能认证场景独立。没有读取预留/隔离图像。

在新协议中先冻结两图development_only角色和人工标签，再运行模型：街边摊一处连通橙焰范围[742,884,1013,996]，已看坐标局部；大锅图为空标签，仅表示无明确可见火焰。标签只在probe目录，无TRAIN合并或训练数据清单变更。PattayaPatrol继续相关开发身份。

固定640/conf .25/NMS IoU .6/rect true/batch1/FP32 CPU，对v16 best、v18 last、V30 best/last完成8次预测，两个四模型面板均已实际查看。全部在橙焰图产生3框：两处重叠火焰框，以及远离炉火的生菜/食物托盘区域误检。大锅图全部0框。最大人工框IoU依次.570437/.586337/.562238/.562838，仅描述此图与当前人工矩形，不作模型排名或泛化结论。

生菜误检是本次新画面的明确开发错误例，可供后续完整背景负例设计；尚不能说明是否来自颜色、纹理或上下文。不得只靠这两图启动V31或宣布解决蓝焰。下一步继续寻找锅下遮挡/弱蓝焰的真实宽视角场景；外部服务恢复前可以整理跨来源标注方案，当前默认v16/v18不替换。

独立复核14冻结依赖、8唯一模型/图片配对、2标签文件/1框及向量化IoU重算，最大差0；两面板身份已绑定。机器inference_complete中的visually_reviewed=false是生成阶段，后续visual_review_complete为实际完成记录，不追改原产物。原模型/训练清单未变。当前296项测试通过，日志queue5_final_tests_20261118.log。

诊断目录model_work/out/kitchen_context_queue5_probe_20261118/；重叠核查model_work/out/kitchen_context_queue5_train_overlap_20261118/；18日协议docs/kitchen_context_queue5_probe_plan_20261118.json。持续推进目标保持active，未完成独立事件或K230验收。
