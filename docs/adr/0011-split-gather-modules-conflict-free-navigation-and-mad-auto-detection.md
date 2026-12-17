# 基地主动补采三模块拆分、4 步零冲突导航、双帧 MAD 自动判别与 60 秒低频返基地差额复采

针对 macOS `WeChat.app` 实机下旧单体 `island.gather` 暴露出的基地视口漂移盲点点空、**潜水**第 5/7 行与付费硬黑名单几何重叠、跨进场记忆型「自动」开关静态同色导致反关停，以及三子场景界面布局、满船/多趟重置语义与退出路径高度异构的问题，在 [ADR-0009](./0009-modular-gameplay-engine-registry-and-shared-capabilities.md) 与 [ADR-0010](./0010-live-calibrated-vision-perception-and-self-referenced-slot-matching.md) 之上锁定四项主动补采架构契约：(1) **三独立模块与一等复合能力聚合**：将主动补采拆分为**拾荒**（`island.gather.salvage`）、**钓鱼**（`island.gather.fishing`）与**潜水**（`island.gather.diving`）三个一等模块并彻底退役旧单体 `island.gather`，同时将**漂浮物**（`island.floater`）升格为一等能力键并在三主动补采全关时按需只读懒加载会话 `epoch` 级共享**基础原料**水位；共享静态资产 `backend/assets/capabilities.json` 将 `island:采集` 配置分组映射为含未实现 `enhance`/`extra` 的 6 元复合组（四采集全齐诚实展示为 `partial`），将「资源」日志卡片映射为 4 元复合卡（子集 `partial`、四齐 `connected`，剔除跨卡主模块 `island.basic` 的整组短路陷阱并保留 `island.gather`/`resources` 向后兼容别名）；(2) **4 步零冲突导航与固定安全行**：所有主动补采统一经「干净 HUD 点左侧原料栏 -> 资源储量 -> 获取途径 -> 前往居中（显式传入 `in_go_get_context=True` 豁免白色引导手）-> 点居中设施右圆钮」四步进入并执行正交进场锚点验真，且无论实际缺口原料为何，**拾荒**固定点第 3 行木材 `(720, 724)`、**钓鱼**固定点第 1 行鱼 `(720, 444)`、**潜水**固定点第 6 行玻璃 `(718, 1144)`，彻底避开付费硬黑名单；(3) **双帧 `250 ms MAD` 记忆型「自动」齿轮判别**：第 0 秒先做满仓/耗氧短路，再间隔 `250 ms`（50 ms 可中断分片）抓取右下角齿轮区 `(730, 1455, 850, 1545)` 计算平均绝对像素差（MAD），`MAD >= 3.0` 判定记忆态已开启并严禁盲点反关停，`MAD < 3.0` 仅安全点击一次 `(792, 1495)` 后复测确认；若**钓鱼**复测仍静止且中央常驻 `甩杆`（进场瞬间被动产出满仓），则正常按 `full` 撤回而不误判降级，真正未解锁内置自动时安全退回干净 HUD 后仅对单模块记入本会话局部降级；(4) **60 秒低频判满与返基地干净 HUD 零点击真实差额复采**：子场景驻留期按默认 `60 s` 轮询间隔（50 ms 可中断）与 `300 s` 驻留上限低频截帧（**潜水**遇水底开箱或过场幕布致顶部锚点瞬时不可见时等待 `2.5 s` 复拍容忍，氧气归零立即撤回），任何终止原因统一点击左下红返回 `(65, 1515)` 并按需点安全空白 `(560, 1545)` 关闭结算层，通过干净 HUD 门禁（失败穿透**安全熔断**）后零点击复用干净 HUD 帧重采 7 行**基础原料**，严格按 `入库后 - 进场前` 真实库存差额回写上下文与自由库存。

## Considered Options

- **继续盲点基地静态设施坐标，或按实际缺口原料动态点击「资源储量」对应行**：基地视角会随历史交互漂移导致盲点点空与假阳性空转；若**潜水**按缺口点击第 5 行（废金属）或第 7 行（海藻），其按钮分别与 `material_selectable_pack_use` 和 `farm_auto_plant_vip` 付费硬黑名单几何重叠，固定走第 6 行（玻璃）即可零碰撞导航至同一潜水船坞。
- **采用单帧按钮文字/颜色阈值或进场默认点一次切换「自动」开关**：实机「自动」按钮开启态与关闭态文字和静态配色完全一致且跨进场记忆，单帧静态识别或进场盲点都会把本已开启的自动采集反关停；双帧 `250 ms MAD` 直接观测齿轮旋转帧差，零外部模板依赖且准确区分运转与静止态。
- **高频（1–2 秒）轮询子场景胶囊累加单趟收获，并点击中央 `返航`/`返回` 大圆钮退出**：高频 OCR 徒增主机功耗与视觉开销，且**拾荒**满船自动入库归零、**潜水**抵底过场重置导致子场景内胶囊读数不等于真实总入库增量；中央大圆钮又与 `shortage_modal_buy_diamond` 硬黑名单重叠。采用 60 秒低频判满 + 左下红返回 + 返基地干净 HUD 零点击差额复采可同时保障低功耗、零误购与 100% 账实相符。
- **保留单一 `island.gather` 模块并通过内部配置分支兼容三大子场景**：单模块无法实现子场景级故障隔离（单个子场景导航异常或未解锁自动会拖累同轮其余采集），也无法支撑前端**托管控制台**对 `island:采集`（`partial`）与「资源」复合**运行快照**卡片（`partial`/`connected`）的诚实能力聚合。

## Consequences

- `backend/engine/core/registry.py` 默认注册表切换为显式装配 `island.gather.salvage`、`island.gather.fishing`、`island.gather.diving` 与 `island.floater`，旧单体 `backend/engine/modules/island/gather.py` 彻底退役并收敛至 `backend/engine/modules/island/gather/` 子包；`backend/assets/capabilities.json`、`backend/engine/capabilities.py` 与 `frontend/src/engine/capabilities.ts` 同步升级为 62 项规范能力键与对称的跨卡别名防短路解析。
- 共享水位防误判规则（`cap > 0` 唯一判满、未知上限真红条阈值收紧至 `R>185, R-G>85, R-B>85`、纯数字噪点清洗）与会话 `epoch` 级上限缓存沉淀于 `gather/materials.py`，子场景 4 步导航与故障隔离骨架沉淀于 `gather/subscene.py`；全量 7 阶段与单子场景离线回放测试统一迁移至新三模块契约。
- 本次决策未新增或修改业务领域词汇，`GLOSSARY.md` 保持纯净不变。
- **后续演进修订（PR #143）**：为缩短基础原料满仓后的空等延迟，主动补采子场景默认满仓/耗氧轮询间隔 `gather_poll_interval_s` 由原 `60 s` 演进调整为 `10 s`，并收敛为单一真值常量 `DEFAULT_GATHER_POLL_INTERVAL_S`（由 `ExecutionTuningConfig`、`CycleContext` 与 `RealSchedulerConfig` 共享引用）；`50 ms` 可中断分片、`300 s` 单次驻留上限、左下红返回及返基地干净 HUD 零点击差额复采契约保持不变。
