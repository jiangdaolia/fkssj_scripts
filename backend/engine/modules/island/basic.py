"""基地基础设置与每日固定减时校准模块（`island.basic`）。

独立职责（ADR-0006 / ADR-0007 / ADR-0009）：
1. 阶段 0（`StageSlot.CALIBRATION`）：复用干净 HUD 帧只读 OCR 顶栏资源（零点击顶栏，严避 `top_diamond_bar`）；
   按 `Asia/Shanghai` 自然日每日一次只读采样指挥中心委任与藏品全局固定减时档案，落盘复用并生成预判秒产清单写入 `CycleContext`。
2. 卡片投影（「登录与连接」）：覆盖五活跃子态（`running` / `cooling` / `yielding` / `paused` / `resting`）、
   唤醒窗口、当日固定减时档案及当前会话局部降级摘要。
"""

from __future__ import annotations

from datetime import datetime, timedelta
import re
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    FinishScope,
    ModuleDescriptor,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionOutcome,
    TaskRole,
)
from backend.engine.mock_engine import (
    SHANGHAI_TZ,
    _parse_hhmm_to_minutes,
    format_shanghai_day,
)
from backend.engine.modules.island._supply_helpers import (
    RED_BACK_PT,
    SAFE_MODAL_DISMISS_PT,
    capture_frame,
    extract_free_working_stock,
    format_shanghai_hhmmss,
    live_now_ms,
    ocr_roi,
    parse_duration_seconds,
    raise_if_interrupted,
    safe_click,
    sync_working_stock_to_context,
)
from backend.engine.modules.island.gather.materials import (
    RAW_MATERIAL_BAR_ROI,
    parse_basic_material_bar,
)
from backend.engine.pipeline_types import (
    BasicMaterialStatus,
    FixedReductionCalibration,
    Stage0Result,
    TopBarObservation,
)
from backend.engine.recipe_dag import predict_instant_craft_items
from backend.vision.ports import CapturedFrame, OcrLine

# 基准 894×1674 坐标系 ROI 与安全点击点（零触碰 top_diamond_bar 等 9 类付费硬黑名单）
TOP_BAR_ROI: tuple[int, int, int, int] = (0, 88, 894, 235)
COMMAND_CENTER_APPOINT_ROI: tuple[int, int, int, int] = (80, 360, 815, 1380)
COLLECTION_BONUS_INFO_ROI: tuple[int, int, int, int] = (80, 320, 815, 1380)

COMMAND_CENTER_ENTRY_PT: tuple[float, float] = (447.0, 560.0)
COMMAND_CENTER_APPOINT_TAB_PT: tuple[float, float] = (320.0, 1480.0)
COLLECTION_BOTTOM_TAB_PT: tuple[float, float] = (355.0, 1635.0)
COLLECTION_INFO_BTN_PT: tuple[float, float] = (78.0, 255.0)

REAL_STATUS_LABELS: dict[str, str] = {
    "running": "巡检运行中",
    "cooling": "轮间冷却中",
    "yielding": "人工退让中",
    "paused": "手动暂停中",
    "resting": "托管休息中",
    "error": "安全熔断停机",
    "stopped": "已停止托管",
}

COOLDOWN_TIER_LABELS: dict[str, str] = {
    "quiescent": "队列静止休眠 (5~10分钟)",
    "regular": "常规轮间冷却 (5~10分钟)",
    "p0_truncated": "强时效定时唤醒前休眠",
    "busy": "忙碌追赶 (4~8分钟)",
    "calm": "平稳值守 (12~20分钟)",
    "resting": "托管休息待命",
}

_SUBSTATE_TITLES: dict[str, str] = {
    "running": "真实视觉执行引擎巡检运行中",
    "cooling": "轮间冷却休眠中（零截屏 · 零抢焦）",
    "yielding": "检测到人工活动，静默人工退让中",
    "paused": "真实执行引擎已手动暂停",
    "resting": "托管时间窗外，静默托管休息中",
    "error": "触发安全熔断，已保护性停机",
}


def parse_reduction_bonus_lines(lines: list[OcrLine]) -> tuple[int, float]:
    """从委任 / 藏品 [i] OCR 行中提取固定减时秒数累计与百分比加速比例。"""
    fixed_secs = 0
    speed_bonus_pct = 0.0
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if any(kw in txt for kw in ("减少", "缩减", "减时", "缩短")):
            secs = parse_duration_seconds(txt)
            if secs > 0:
                fixed_secs += secs
        if any(kw in txt for kw in ("速度", "加速", "效率")):
            pct_m = re.search(r"[+]?\s*(\d+(?:\.\d+)?)\s*%", txt)
            if pct_m:
                speed_bonus_pct += float(pct_m.group(1)) / 100.0
    return fixed_secs, round(speed_bonus_pct, 4)


def parse_top_bar_lines(lines: list[OcrLine]) -> TopBarObservation:
    """从顶栏 OCR 文本行提取可观测等级、战力、钻石、金币与居民（兼容关键词文本与实机无汉字坐标分区）。"""
    level: int | None = None
    power_text = ""
    diamond_text = ""
    gold_text = ""
    residents_text = ""
    non_empty_lines = [line for line in lines if line.text.strip()]
    raw_texts = tuple(line.text.strip() for line in non_empty_lines)

    # 1. 优先保持对中文关键词 / LV 前缀格式的 100% 兼容
    for line in non_empty_lines:
        txt = line.text.strip()
        if level is None:
            lv_m = re.search(r"(?:LV\.?\s*(\d+)|(\d+)\s*级)", txt, flags=re.IGNORECASE)
            if lv_m:
                level = int(lv_m.group(1) or lv_m.group(2))
        if not residents_text and "居民" in txt:
            res_m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
            if res_m:
                residents_text = f"{int(res_m.group(1))}/{int(res_m.group(2))}"
        if not power_text and "战力" in txt:
            val_m = re.search(r"战力\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                power_text = val_m.group(1)
        if not diamond_text and "钻石" in txt:
            val_m = re.search(r"钻石\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                diamond_text = val_m.group(1)
        if not gold_text and "金币" in txt:
            val_m = re.search(r"金币\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                gold_text = val_m.group(1)

    # 2. 实机无汉字顶栏按相对 TOP_BAR_ROI=(0,88,894,235) 的局部 bbox 分区识别
    for line in non_empty_lines:
        if line.bbox == (0, 0, 0, 0):
            continue
        txt = line.text.strip()
        if any(kw in txt for kw in ("战力", "钻石", "金币", "居民", "级")) or re.search(
            r"LV\.?", txt, flags=re.IGNORECASE
        ):
            continue
        bx1, by1, bx2, _by2 = line.bbox
        cx = (bx1 + bx2) / 2.0 if bx2 > bx1 else float(bx1)
        if by1 < 70:
            if not residents_text:
                frac_m = re.match(r"^(\d+)\s*/\s*(\d+)$", txt)
                if frac_m:
                    residents_text = f"{int(frac_m.group(1))}/{int(frac_m.group(2))}"
                    continue
            if level is None and bx1 < 240 and re.match(r"^\d{1,3}$", txt):
                level = int(txt)
                continue
        else:
            num_m = re.match(r"^([0-9.,]+\s*[万亿kKmMbB]?)$", txt)
            if not num_m:
                continue
            cleaned_val = num_m.group(1).replace(" ", "")
            if not diamond_text and bx1 >= 310 and cx >= 310 and re.match(r"^[0-9.,]+$", cleaned_val):
                diamond_text = cleaned_val
            elif not gold_text and bx1 < 320:
                gold_text = cleaned_val

    return TopBarObservation(
        level=level,
        power_text=power_text,
        diamond_text=diamond_text,
        gold_text=gold_text,
        raw_lines=raw_texts,
        residents_text=residents_text,
    )


def next_hosting_window_open_ms(hosting_time: str, now_ms: int) -> int | None:
    """按 Asia/Shanghai 计算 `basic.hostingTime` 下一次窗口开启时刻（毫秒时间戳）。"""
    cleaned = (hosting_time or "").strip()
    if not cleaned:
        return None

    valid_segments: list[tuple[int, int]] = []
    for raw_seg in cleaned.split(","):
        seg = raw_seg.strip()
        if not seg or "-" not in seg:
            continue
        left, right = seg.split("-", 1)
        start_min = _parse_hhmm_to_minutes(left, allow_24=False)
        end_min = _parse_hhmm_to_minutes(right, allow_24=True)
        if start_min is None or end_min is None:
            continue
        if start_min == end_min:
            return None
        valid_segments.append((start_min, end_min))

    if not valid_segments:
        return None

    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    day_start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    candidates: list[int] = []
    for day_offset in (0, 1):
        base = day_start + timedelta(days=day_offset)
        for start_min, _end_min in valid_segments:
            cand_dt = base + timedelta(minutes=start_min)
            cand_ms = int(cand_dt.timestamp() * 1000)
            if cand_ms > now_ms:
                candidates.append(cand_ms)

    if not candidates:
        return None
    return min(candidates)


def _status_chip_color(run_status: str) -> str:
    if run_status == "running":
        return "green"
    if run_status == "cooling":
        return "blue"
    if run_status in ("paused", "resting", "yielding"):
        return "amber"
    if run_status == "error":
        return "red"
    return "blue"


def observe_clean_hud_baseline(
    ctx: CycleContext,
    *,
    hud_frame: CapturedFrame | None = None,
    force: bool = False,
) -> tuple[TopBarObservation | None, dict[str, BasicMaterialStatus]]:
    """波次 `stale -> fresh` 干净主界面零点击前置观测：读取顶栏属性与 7 类基础原料水位并同步共享账本。"""
    raise_if_interrupted(ctx)
    if ctx.ports is None:
        return ctx.top_bar, dict(ctx.material_statuses)

    active_frame = (
        hud_frame
        if hud_frame is not None
        else (
            ctx.safety.last_clean_hud_frame
            if (ctx.safety is not None and ctx.safety.last_clean_hud_frame is not None)
            else capture_frame(ctx)
        )
    )

    if force or ctx.top_bar is None:
        top_lines = ocr_roi(ctx, active_frame, TOP_BAR_ROI, roi_name="top_bar")
        ctx.top_bar = parse_top_bar_lines(top_lines)

    if force or not ctx.material_statuses_sampled or len(ctx.material_statuses) < 7:
        working_stock = extract_free_working_stock(ctx)
        physical_fallback = dict(ctx.stock)
        for k, v in working_stock.items():
            physical_fallback.setdefault(
                k, v + max(0, int(ctx.reserved_inventory.get(k, 0)))
            )

        bar_lines = ocr_roi(
            ctx, active_frame, RAW_MATERIAL_BAR_ROI, roi_name="basic_materials_bar"
        )
        cached_caps = ctx.material_cap_cache.get_caps(epoch=ctx.epoch)
        statuses = parse_basic_material_bar(
            bar_lines,
            fallback_stock=physical_fallback,
            gatherable_gaps=ctx.gatherable_net_gaps,
            frame_bgr=active_frame.frame_bgr,
            cached_caps=cached_caps,
        )
        for mat_name, st in statuses.items():
            if st.owned is not None:
                rsv = max(0, int(ctx.reserved_inventory.get(mat_name, 0)))
                working_stock[mat_name] = max(0, int(st.owned) - rsv)

        sync_working_stock_to_context(ctx, working_stock)
        ctx.material_statuses = statuses
        ctx.all_raw_full = bool(statuses) and all(st.is_full for st in statuses.values())
        ctx.material_statuses_sampled = True

        if ctx.ledger is not None:
            for mat_name, st in statuses.items():
                if st.owned is not None:
                    ctx.ledger.observe_live_stock(mat_name, st.owned)
                if st.is_full:
                    ctx.ledger.mark_stock_capped(mat_name, is_raw_full=True)

    return ctx.top_bar, dict(ctx.material_statuses)


class IslandBasicModule(BaseGameplayModule):
    """基地顶栏观测与每日一次全局固定减时校准模块（`island.basic` -> 「登录与连接」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id="island.basic",
        target_card="登录与连接",
        domain="island",
        stage_slots=(StageSlot.CALIBRATION,),
        priority=10,
    )

    tasks: tuple[TaskDescriptor, ...] = (
        TaskDescriptor(
            task_id="island.basic:calibration",
            display_name="每日固定减时校准",
            role=TaskRole.BOOTSTRAP,
            default_order=10,
            finish_scope=FinishScope.DAILY,
            requires_fresh_ledger=False,
        ),
    )

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id != "island.basic:calibration":
            return TaskEligibility.disabled(f"未知任务: {task_id}")
        day_key = format_shanghai_day(live_now_ms(ctx))
        ledger_day = str(ctx.daily_ledger.get("dayKey") or ctx.day_key or "")
        if ledger_day == day_key and bool(ctx.daily_ledger.get("fixedReductionCalibrated")):
            return TaskEligibility.finished_daily("当日已完成固定减时校准")
        return TaskEligibility.runnable()

    async def execute_task(
        self, task_id: str, ctx: CycleContext
    ) -> TaskExecutionOutcome:
        if task_id != "island.basic:calibration":
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.DAILY, made_progress=False
            )

        observe_clean_hud_baseline(ctx, force=True)
        stage_out = await self._run_daily_calibration(ctx, observe_top_bar=False)
        if ctx.ledger is not None:
            ctx.ledger.set_inventory_snapshot(
                effective_instant_items=ctx.effective_instant_items
            )

        from_cache = bool(ctx.calibration is not None and ctx.calibration.from_cache)
        if from_cache or stage_out is None or stage_out.event is None:
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.DAILY,
                made_progress=False,
            )

        ev = stage_out.event
        if isinstance(ev, StageEventContribution):
            task_ev: TaskEventContribution | None = TaskEventContribution(
                module=ev.module,
                title=ev.title,
                desc=ev.desc,
                status=ev.status,
                meta=dict(ev.meta),
            )
        else:
            task_ev = None
        return TaskExecutionOutcome.completed(
            finish_scope=FinishScope.DAILY,
            made_progress=True,
            event=task_ev,
        )

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> None:
        _ = task_id
        if ctx.safety is not None:
            await ctx.safety.resolve_connectivity_and_hud(
                desired_config=ctx.desired_config,
                stage="task_recover_island_basic_calibration",
            )

    async def _run_daily_calibration(
        self,
        ctx: CycleContext,
        *,
        observe_top_bar: bool = True,
    ) -> StageModuleOutcome | None:
        raise_if_interrupted(ctx)

        if observe_top_bar:
            # 复用门禁刚验证通过的干净 HUD 帧读取顶栏基础属性（零额外截帧、零点击顶栏）
            hud_frame = (
                ctx.safety.last_clean_hud_frame
                if (ctx.safety is not None and ctx.safety.last_clean_hud_frame is not None)
                else capture_frame(ctx)
            )
            top_lines = ocr_roi(ctx, hud_frame, TOP_BAR_ROI, roi_name="top_bar")
            top_bar = parse_top_bar_lines(top_lines)
            ctx.top_bar = top_bar
        else:
            top_bar = ctx.top_bar or TopBarObservation()

        now_ms = live_now_ms(ctx)
        day_key = format_shanghai_day(now_ms)
        ctx.day_key = day_key

        ledger = await ctx.sink.get_daily_ledger(
            ctx.account_id, day_key=day_key, now_ms=now_ms
        )
        ctx.daily_ledger = dict(ledger)
        observed_items = frozenset(
            str(x).strip()
            for x in (ledger.get("observedInstantItems") or ())
            if str(x).strip()
        )
        ctx.observed_instant_items.update(observed_items)

        if ledger.get("fixedReductionCalibrated"):
            cached_secs = int(ledger.get("fixedReductionSecs") or 0)
            profile = dict(ledger.get("reductionProfile") or {})
            cmd_secs = int(profile.get("commandCenterSecs", 0) or 0)
            coll_secs = int(profile.get("collectionSecs", 0) or 0)
            speed_ratio = float(profile.get("speedBonusRatio", 0.0) or 0.0)
            predicted = predict_instant_craft_items(
                fixed_reduction_seconds=cached_secs,
                speed_bonus_ratio=0.0,
                threshold_seconds=0.0,
                observed_instant_items=observed_items,
                recipes=ctx.recipes,
            )
            calibration = FixedReductionCalibration(
                day_key=day_key,
                calibrated=True,
                from_cache=True,
                command_center_secs=cmd_secs,
                collection_secs=coll_secs,
                total_fixed_reduction_secs=cached_secs,
                speed_bonus_ratio=speed_ratio,
                predicted_instant_items=predicted,
                observed_instant_items=observed_items,
                profile=profile,
            )
            ctx.calibration = calibration
            ctx.predicted_instant_items = set(predicted)
            ctx.set_module_output(
                "island.basic",
                Stage0Result(
                    hud_gate_passed=True,
                    window_raised=True,
                    top_bar=top_bar,
                    calibration=calibration,
                ),
            )
            return StageModuleOutcome(event=None, busy_work=False)

        # 当日首次：只读访问 指挥中心 -> 委任 与 藏品 -> [i] 采样全局固定减时下界并落盘
        safe_click(
            ctx,
            COMMAND_CENTER_ENTRY_PT[0],
            COMMAND_CENTER_ENTRY_PT[1],
            label="stage0:open_command_center",
        )
        safe_click(
            ctx,
            COMMAND_CENTER_APPOINT_TAB_PT[0],
            COMMAND_CENTER_APPOINT_TAB_PT[1],
            label="stage0:open_command_center_appoint",
        )
        cmd_frame = capture_frame(ctx)
        cmd_lines = ocr_roi(
            ctx,
            cmd_frame,
            COMMAND_CENTER_APPOINT_ROI,
            roi_name="command_center_appoint",
        )
        cmd_secs, cmd_speed = parse_reduction_bonus_lines(cmd_lines)
        safe_click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage0:close_command_center")

        safe_click(
            ctx,
            COLLECTION_BOTTOM_TAB_PT[0],
            COLLECTION_BOTTOM_TAB_PT[1],
            label="stage0:open_collection_tab",
        )
        safe_click(
            ctx,
            COLLECTION_INFO_BTN_PT[0],
            COLLECTION_INFO_BTN_PT[1],
            label="stage0:open_collection_info",
        )
        coll_frame = capture_frame(ctx)
        coll_lines = ocr_roi(
            ctx,
            coll_frame,
            COLLECTION_BONUS_INFO_ROI,
            roi_name="collection_bonus_info",
        )
        coll_secs, coll_speed = parse_reduction_bonus_lines(coll_lines)
        safe_click(
            ctx,
            SAFE_MODAL_DISMISS_PT[0],
            SAFE_MODAL_DISMISS_PT[1],
            label="stage0:dismiss_collection_info",
        )
        safe_click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage0:close_collection_tab")

        total_fixed_secs = cmd_secs + coll_secs
        total_speed = round(cmd_speed + coll_speed, 4)
        profile = {
            "commandCenterSecs": cmd_secs,
            "collectionSecs": coll_secs,
            "totalFixedReductionSecs": total_fixed_secs,
            "speedBonusRatio": total_speed,
        }
        saved_ledger = await ctx.sink.save_fixed_reduction_calibration(
            ctx.account_id,
            fixed_reduction_secs=total_fixed_secs,
            reduction_profile=profile,
            day_key=day_key,
            now_ms=live_now_ms(ctx),
        )
        ctx.daily_ledger = dict(saved_ledger)

        predicted = predict_instant_craft_items(
            fixed_reduction_seconds=total_fixed_secs,
            speed_bonus_ratio=0.0,
            threshold_seconds=0.0,
            observed_instant_items=observed_items,
            recipes=ctx.recipes,
        )
        calibration = FixedReductionCalibration(
            day_key=day_key,
            calibrated=True,
            from_cache=False,
            command_center_secs=cmd_secs,
            collection_secs=coll_secs,
            total_fixed_reduction_secs=total_fixed_secs,
            speed_bonus_ratio=total_speed,
            predicted_instant_items=predicted,
            observed_instant_items=observed_items,
            profile=profile,
        )
        ctx.calibration = calibration
        ctx.predicted_instant_items = set(predicted)
        ctx.set_module_output(
            "island.basic",
            Stage0Result(
                hud_gate_passed=True,
                window_raised=True,
                top_bar=top_bar,
                calibration=calibration,
            ),
        )
        return StageModuleOutcome(
            event=StageEventContribution(
                module="登录与连接",
                status="info",
                title=f"完成当日固定减时校准（-{calibration.total_fixed_reduction_secs}s）",
                desc=(
                    f"指挥中心 -{calibration.command_center_secs}s + 藏品 -{calibration.collection_secs}s，"
                    f"预判秒产 {len(calibration.effective_instant_items)} 项。"
                ),
                meta={
                    "dayKey": calibration.day_key,
                    "totalFixedReductionSecs": calibration.total_fixed_reduction_secs,
                    "predictedInstantCount": len(calibration.effective_instant_items),
                },
                priority=10,
            ),
            busy_work=False,
        )

    async def execute_stage(
        self, stage: StageSlot, ctx: CycleContext
    ) -> StageModuleOutcome | None:
        if stage != StageSlot.CALIBRATION:
            return None
        return await self._run_daily_calibration(ctx, observe_top_bar=True)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        run_status = ctx.run_status
        status_label = REAL_STATUS_LABELS.get(run_status, "运行中")
        hosting_time = str(ctx.get_config_slice("basic", "hostingTime", default="") or "")

        wake_min = ctx.next_wake_min_at
        wake_max = ctx.next_wake_max_at
        tier = ctx.last_cooldown_tier
        if ctx.runtime_state:
            if wake_min is None:
                wake_min = ctx.runtime_state.get("nextWakeMinAt")
            if wake_max is None:
                wake_max = ctx.runtime_state.get("nextWakeMaxAt")
            if not tier:
                tier = str(ctx.runtime_state.get("lastCooldownTier") or "")

        if run_status in ("cooling", "resting") and wake_min and wake_max:
            tier_text = COOLDOWN_TIER_LABELS.get(tier, tier or "轮间冷却")
            wake_desc = (
                f"{format_shanghai_hhmmss(int(wake_min))} ~ "
                f"{format_shanghai_hhmmss(int(wake_max))} · {tier_text}"
            )
        elif run_status == "paused":
            wake_desc = "已手动暂停，等待 Web 或悬浮条显式继续"
        elif run_status == "yielding":
            wake_desc = "等待本机空闲自动恢复（恢复后强制过干净 HUD 门禁）"
        else:
            wake_desc = "活跃执勤中"

        cal = ctx.calibration
        cal_chip = f"-{cal.total_fixed_reduction_secs}s" if (cal and cal.calibrated) else "待校准"
        cal_detail = (
            f"指挥中心 {cal.command_center_secs}s + 藏品 {cal.collection_secs}s = "
            f"{cal.total_fixed_reduction_secs}s（秒产 {len(cal.effective_instant_items)} 项）"
            if (cal and cal.calibrated)
            else "待阶段 0 每日一次校准"
        )

        degraded_buildings = ctx.degradation.list_degraded_buildings()
        degraded_modules = ctx.degradation.list_degraded_modules()
        degraded_tasks = ctx.degradation.list_degraded_tasks()
        degraded_names = (
            [r.building_name for r in degraded_buildings]
            + [r.module_id for r in degraded_modules]
            + [r.display_name or r.task_id for r in degraded_tasks]
        )
        degraded_text = "、".join(degraded_names) if degraded_names else "无"

        tb = ctx.top_bar
        kv_list: list[dict[str, Any]] = [
            {"label": "绑定窗口", "value": ctx.window_title or "本机真实视觉引擎"},
            {"label": "当前会话 Epoch", "value": ctx.epoch},
            {
                "label": "托管时间窗 (Asia/Shanghai)",
                "value": hosting_time or "全天 00:00-24:00",
            },
            {"label": "预计下轮唤醒窗口", "value": wake_desc},
            {"label": "当日固定减时档案", "value": cal_detail},
            {"label": "本会话局部降级建筑", "value": degraded_text},
        ]
        if tb is not None:
            if tb.level is not None:
                kv_list.append({"label": "角色等级", "value": f"Lv.{tb.level}"})
            if tb.residents_text:
                kv_list.append({"label": "居民", "value": tb.residents_text})
            if tb.gold_text:
                kv_list.append({"label": "金币", "value": tb.gold_text})
            if tb.diamond_text:
                kv_list.append({"label": "钻石", "value": tb.diamond_text})

        header_stats: list[dict[str, Any]] = [
            {
                "label": "运行状态",
                "value": status_label,
                "color": _status_chip_color(run_status),
            },
            {"label": "配置修订", "value": f"#v{ctx.config_revision}"},
            {"label": "已完成轮次", "value": f"{ctx.completed_cycles} 轮"},
            {"label": "固定减时", "value": cal_chip},
            {"label": "投影版本", "value": f"p{ctx.projection_version}"},
        ]
        if tb is not None:
            if tb.level is not None:
                header_stats.append({"label": "等级", "value": f"Lv.{tb.level}"})
            if tb.residents_text:
                header_stats.append({"label": "居民", "value": tb.residents_text})
            if tb.gold_text:
                header_stats.append({"label": "金币", "value": tb.gold_text})
            if tb.diamond_text:
                header_stats.append({"label": "钻石", "value": tb.diamond_text})

        latest_status = (
            "running"
            if run_status == "running"
            else ("error" if run_status == "error" else "waiting")
        )
        return CardContribution(
            card_name="登录与连接",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            timeline=True,
            header_stats=header_stats,
            kv_list=kv_list,
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": _SUBSTATE_TITLES.get(run_status, "真实视觉执行引擎已就绪"),
                "desc": (
                    f"绑定窗口：{ctx.window_title or '未指定窗口'} · "
                    f"配置修订 #v{ctx.config_revision} · {wake_desc}"
                ),
            },
        )


__all__ = [
    "COLLECTION_BONUS_INFO_ROI",
    "COLLECTION_BOTTOM_TAB_PT",
    "COLLECTION_INFO_BTN_PT",
    "COMMAND_CENTER_APPOINT_ROI",
    "COMMAND_CENTER_APPOINT_TAB_PT",
    "COMMAND_CENTER_ENTRY_PT",
    "COOLDOWN_TIER_LABELS",
    "IslandBasicModule",
    "REAL_STATUS_LABELS",
    "TOP_BAR_ROI",
    "format_shanghai_hhmmss",
    "next_hosting_window_open_ms",
    "observe_clean_hud_baseline",
    "parse_duration_seconds",
    "parse_reduction_bonus_lines",
    "parse_top_bar_lines",
]
