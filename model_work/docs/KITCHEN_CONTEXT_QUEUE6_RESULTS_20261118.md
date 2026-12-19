# 新来源队列6：替代摄影来源与可见性审查｜2026-11-18

## 实际结果

本轮取得并实际看完两张tOrange原图链接返回的照片，共751237字节。鱼汤图无明确可见火焰；露营锅图炉头很暗，局部蓝色带状细节不能可靠区分火焰与反光，保持unknown，不能当无火负例，也不凭蓝色生成正框。

两张同作者Valdemar Fishmen关联组均暂缓，尚未生成标签、推理、并入TRAIN或训练。取得新文件不等于补齐弱蓝焰：本轮新增明确弱蓝焰仍0。默认v16 best演示/v18 last定位开发保持。

## 来源发现与取舍

普通Web检索命中已有Commons原作、炉头特写、Flickr标签页及商业图。随后使用exa-search技能补充三次auto检索，分别面向一般摄影来源、Flickr和tOrange，保存共30条结果记录；这不是30个已审核/独立照片。所有检索结果仅作候选，标题和描述不能作火焰真值。

Pexels出现锅下蓝焰和家庭灶台候选，但[当前服务条款第8节](https://www.pexels.com/terms-of-service/)对未经授权的自动数据提取（包括机器学习用途）有明确限制；本轮没有下载其图片。该状态属于候选获取方法不满足当前条件，不能将网页Free标签直接写成训练许可。Pixabay/PxHere近景也未下载：原摄影作者/跨站身份尚未厘清，像素尺寸相同只是可能的关联线索。商业收费图不购入。没有联系任何作者或平台。

转向[鱼汤9340](https://torange.biz/fish-soup-9340)与[露营烹饪5468](https://torange.biz/cooking-food-march-5468)，页面署名Valdemar Fishmen、许可[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，[站点规则](https://torange.biz/Rules.html)要求署名。署名保留为Valdemar Fishmen / Image: [tOrange.biz](https://torange.biz)。只获取页面HD original链接，没有获取AI Enhanced链接，不因页面AI生成描述或2011日期就认证像素真实性。

两页原始HTML已保存。作者显示身份与预留/held元数据比较未匹配；这不排除未知跨站别名，亦不证明新厨房或独立事件。冻结既有8份来源登记、作者筛查、HTML及获取计划的哈希；不读取既有预留或隔离图片。

## 图像与身份核验

先冻结两图原作链接和每图15MB/总30MB/20M像素上限，间隔5秒。虽请求/photo/.../HD/原图路径，服务器实际返回1920×1440与1920×1280，低于网页标注4320×3240与4752×3168；保留原字节和水印，不能称已取得标注的全分辨率照片，没有裁去水印或请求AI增强。

对当前批准TRAIN1445图完成字节、解码像素去重及pHash近邻排序，0精确匹配。两张近邻页均实际查看：鱼汤近邻为手持火焰/土灶；露营锅近邻为已有炉头context4_11/户外火堆，未见同场景证据。感知近邻只是检查线索，未核查全网、预训练或未知派生图。

露营图另看一次炉头坐标局部，仍不足以定火焰标签。同作者组整体保持held，避免将疑似火焰漏标负例后再凭模型结果调标签。当前没有运行新模型预测。

独立核对14冻结依赖、1445参考文件SHA、2候选解码像素及审核页身份。复用下载边界的2项检查通过；上一阶段全套296项通过，本轮没有宣称重跑全套。公共源检查及新增源码/JSON语法检查另行完成。

## 产物与后续

- metadata：model_work/out/kitchen_context_queue6_discovery_20261118/
- pending：model_work/data/kitchen_context_queue6_pending_20261118/（manifest、原字节、visual_review_complete与independent_recheck）
- overlap：model_work/out/kitchen_context_queue6_train_overlap_20261118/
- 获取计划：docs/kitchen_context_queue6_acquisition_plan_20261118.json
- 汇总：docs/kitchen_context_queue6_results_20261118.json

Commons三次限流尝试仍按既有终态理解，本轮没有重开。替代提供者原图获取已实际成功，下一步优先查可见炉头的侧视原照或开放许可实拍视频；保留锅具/彩色背景，并在预测前确认弱蓝焰，避免继续只积累无火或近景。当前弱蓝焰覆盖缺口、独立厨房/事件和K230验收均未完成。无提交/推送；持续推进目标active。


## 同系列侧视补查：累计3图，仍无明确弱蓝焰

页面pan-camping-cooker-9335经Web工具超时后，由一次普通HTTP元数据请求成功保存；没有跳过登录、验证码或下载限制。核对同作者与CC BY 4.0，并另冻单图清单后取得其HD原图链接返回图，1920×1440、328107字节。实际查看：红色带盖锅、绿色便携灶、调料瓶、花纹台面与砖墙背景，没有明确可见火焰。与既有鱼汤/露营锅同作者整体held，不因本图清楚就解封另张unknown。

当前队列6累计3图1079344字节：2图无明确可见火焰，1图炉头语义不确定，明确弱蓝焰仍0。新增一图对1445 TRAIN去重无字节/像素重复；实际看过近邻页，最近画面为大火/土灶，不见同场景证据。获取冻结依赖已重核，未生成标签/推理或训练。

新检索中，tOrange猫与锅图57211作者明确Created with AI (FLUX)，ccnull 1106720页面明确由KI生成，两者均未下载；开放许可不等于真实相机采集。PMC7180889网页返回reCAPTCHA，未继续获取该页或图片。本轮没有自动下载研究图表或PDF。

补充实拍可行性已向用户异步询问，不假定答复或拍摄已安排。已准备BLUE_FLAME_CAPTURE_CHECKLIST_20261118.md，聚焦正常烹饪时的侧视弱蓝焰、宽背景和无可见火焰对照。继续公开来源工作不以用户拍摄为已满足条件。

新产物：model_work/data/kitchen_context_queue6_series_pending_20261118/；重叠目录model_work/out/kitchen_context_queue6_series_train_overlap_20261118/；小型汇总docs/kitchen_context_queue6_series_results_20261118.json。无提交/推送，目标active。
