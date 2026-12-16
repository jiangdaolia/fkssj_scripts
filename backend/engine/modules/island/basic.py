"""基地基础设置与每日固定减时校准模块（`island.basic`）。

独立职责（ADR-0006 / ADR-0007 / ADR-0009）：
1. 前置建账（`island.basic:calibration`）：复用干净 HUD 帧只读 OCR 顶栏资源（零点击顶栏，严避 `top_diamond_bar`）；
   按 `Asia/Shanghai` 自然日每日一次只读采样指挥中心委任与藏品全局固定减时档案，落盘复用并生成预判秒产清单写入 `CycleContext`。
2. 卡片投影（「登录与连接」）：覆盖五活跃子态（`running` / `cooling` / `yielding` / `paused` / `resting`）、
   唤醒窗口、当日固定减时档案及当前会话局部降级摘要。
"""

from __future__ import annotations

from datetime import datetime, timedelta
import re
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FactProvision,
    FactRequirement,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskExecutionOutcome,
    TaskRole,
    WithdrawReason,
)
from backend.engine.core.fact_store import FACT_HUD_TOP_BAR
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
    require_ports,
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

# 跨批次共享自然日级固定减时校准前置事实键（ADR-0014，供 #112 island.factory:produce 软依赖）
FACT_BASIC_FIXED_REDUCTION: str = "island.basic:fixed_reduction"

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


_REDUCTION_SEMANTIC_KEYWORDS: tuple[str, ...] = (
    "减少",
    "缩减",
    "减时",
    "缩短",
    "速度",
    "加速",
    "效率",
    "委任",
    "指挥中心",
    "藏品",
    "生产",
    "加成",
    "无加成",
)


def _has_reduction_panel_semantics(lines: list[OcrLine]) -> bool:
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if any(kw in txt for kw in _REDUCTION_SEMANTIC_KEYWORDS):
            return True
    return False


def _click_with_tuning(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    resolved_settle = (
        float(ctx.tuning.post_click_settle_s)
        if settle_s is None
        else float(settle_s)
    )
    safe_click(
        ctx,  # type: ignore[arg-type]
        x,
        y,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=resolved_settle,
    )


def _resolve_top_bar_from_ctx(ctx: TaskExecutionContext | CycleContext) -> TopBarObservation:
    fact_store = getattr(ctx, "fact_store", None)
    if fact_store is not None and hasattr(fact_store, "get_value"):
        tb_fact = fact_store.get_value(FACT_HUD_TOP_BAR)
        if isinstance(tb_fact, TopBarObservation):
            return tb_fact
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else ctx
    if legacy is not None and getattr(legacy, "top_bar", None) is not None:
        return legacy.top_bar
    return TopBarObservation()


def _sync_calibration_outputs(
    ctx: TaskExecutionContext,
    *,
    calibration: FixedReductionCalibration,
    top_bar: TopBarObservation,
    day_key: str,
    observed_at_ms: int,
    daily_ledger: dict[str, Any] | None = None,
) -> None:
    if daily_ledger is not None:
        ctx.daily_ledger = dict(daily_ledger)
    ctx.day_key = day_key
    if ctx.fact_store is not None and hasattr(ctx.fact_store, "set_fact"):
        ctx.fact_store.set_fact(
            FACT_BASIC_FIXED_REDUCTION,
            calibration,
            scope=FactScope.DAILY,
            producer_task_id="island.basic:calibration",
            observed_at_ms=observed_at_ms,
            day_key=day_key,
            epoch=ctx.epoch,
            meta={
                "totalFixedReductionSecs": calibration.total_fixed_reduction_secs,
                "fromCache": calibration.from_cache,
            },
        )
    if ctx.ledger is not None and hasattr(ctx.ledger, "set_inventory_snapshot"):
        ctx.ledger.set_inventory_snapshot(
            effective_instant_items=calibration.effective_instant_items
        )
    stage0_out = Stage0Result(
        hud_gate_passed=True,
        window_raised=True,
        top_bar=top_bar,
        calibration=calibration,
    )
    ctx.set_output("island.basic", stage0_out)
    ctx.set_output("island.basic:calibration", calibration)

    legacy = ctx.as_legacy_cycle_context()
    if legacy is not None:
        legacy.day_key = day_key
        if daily_ledger is not None:
            legacy.daily_ledger = dict(daily_ledger)
        legacy.calibration = calibration
        legacy.predicted_instant_items = set(calibration.predicted_instant_items)
        legacy.observed_instant_items.update(calibration.observed_instant_items)
        if top_bar and legacy.top_bar is None:
            legacy.top_bar = top_bar
        legacy.set_module_output("island.basic", stage0_out)


class IslandBasicCalibrationTask(BaseAutonomousTask):
    """每日固定减时校准一等自治任务单元（`island.basic:calibration`，ADR-0014）。"""

    descriptor = TaskDescriptor(
        task_id="island.basic:calibration",
        display_name="每日固定减时校准",
        role=TaskRole.BOOTSTRAP,
        default_order=10,
        finish_scope=FinishScope.DAILY,
        requires_fresh_ledger=False,
        preemptible=False,
        watched_config_paths=(("basic", "hostingTime"),),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_HUD_TOP_BAR,
                hard=False,
                description="主界面顶栏零点击观测（软依赖，复用 entry_gate 干净帧自动补齐）",
            ),
        ),
        provides_facts=(
            FactProvision(
                fact_key=FACT_BASIC_FIXED_REDUCTION,
                scope=FactScope.DAILY,
                description="当日指挥中心委任与藏品固定减时校准档案",
            ),
        ),
        leaves_clean_hud=True,
    )

    def __init__(self) -> None:
        self._pending_cmd_lines: list[OcrLine] = []
        self._pending_cmd_frame_id: str = ""
        self._pending_ledger: dict[str, Any] = {}

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        day_key = view.day_key or format_shanghai_day(view.now_ms)
        ledger_day = str(view.daily_ledger.get("dayKey") or "")
        if (not ledger_day or ledger_day == day_key) and bool(
            view.daily_ledger.get("fixedReductionCalibrated")
        ):
            return TaskEligibility.finished_daily("当日已完成固定减时校准")
        fact = view.get_fact(FACT_BASIC_FIXED_REDUCTION)
        if fact is not None and (not fact.day_key or fact.day_key == day_key):
            cal_val = fact.value
            if isinstance(cal_val, FixedReductionCalibration) and cal_val.calibrated:
                return TaskEligibility.finished_daily("当日已完成固定减时校准")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        self._pending_cmd_lines = []
        self._pending_cmd_frame_id = ""
        self._pending_ledger = {}

        now_ms = live_now_ms(ctx)
        day_key = format_shanghai_day(now_ms)
        ctx.day_key = day_key

        if ctx.sink is not None:
            ledger = await ctx.sink.get_daily_ledger(
                ctx.account_id, day_key=day_key, now_ms=now_ms
            )
            ctx.daily_ledger = dict(ledger)
        else:
            ledger = dict(ctx.daily_ledger or {})

        ledger_day = str(ledger.get("dayKey") or "")
        if (not ledger_day or ledger_day == day_key) and bool(
            ledger.get("fixedReductionCalibrated")
        ):
            self._pending_ledger = dict(ledger)
            return EntryVerificationResult.ok(
                target_name="daily_ledger_cache",
                matched_anchors=("daily_ledger",),
                ocr_summary="fixedReductionCalibrated=True",
                meta={"fromCache": True, "dayKey": day_key},
            )

        ports = require_ports(ctx)
        _click_with_tuning(
            ctx,
            COMMAND_CENTER_ENTRY_PT[0],
            COMMAND_CENTER_ENTRY_PT[1],
            label="stage0:open_command_center",
        )
        _click_with_tuning(
            ctx,
            COMMAND_CENTER_APPOINT_TAB_PT[0],
            COMMAND_CENTER_APPOINT_TAB_PT[1],
            label="stage0:open_command_center_appoint",
        )
        cmd_frame = capture_frame(ctx)
        if ports.vision.check_clean_hud(cmd_frame.frame_bgr).is_clean_hud:
            return EntryVerificationResult.failed(
                "点击指挥中心后仍停留在干净主界面，未命中委任面板",
                target_name="command_center_appoint",
                frame_id=cmd_frame.frame_id,
            )

        cmd_lines = ocr_roi(
            ctx,
            cmd_frame,
            COMMAND_CENTER_APPOINT_ROI,
            roi_name="command_center_appoint",
        )
        non_empty = [line.text.strip() for line in cmd_lines if line.text.strip()]
        if not non_empty:
            return EntryVerificationResult.failed(
                "指挥中心委任面板 OCR 空读，拒绝写入当日台账",
                target_name="command_center_appoint",
                frame_id=cmd_frame.frame_id,
            )
        if not _has_reduction_panel_semantics(cmd_lines):
            return EntryVerificationResult.failed(
                f"指挥中心委任面板文案无法分类（{' / '.join(non_empty[:3])}），拒绝进入校准",
                target_name="command_center_appoint",
                ocr_summary=" | ".join(non_empty[:4]),
                frame_id=cmd_frame.frame_id,
            )

        self._pending_cmd_lines = list(cmd_lines)
        self._pending_cmd_frame_id = cmd_frame.frame_id
        self._pending_ledger = dict(ledger)
        return EntryVerificationResult.ok(
            target_name="command_center_appoint",
            matched_anchors=("non_clean_hud", "command_center_appoint_ocr"),
            ocr_summary=" | ".join(non_empty[:4]),
            frame_id=cmd_frame.frame_id,
            meta={"fromCache": False, "dayKey": day_key},
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        ports = require_ports(ctx)

        now_ms = live_now_ms(ctx)
        day_key = str(entry.meta.get("dayKey") or format_shanghai_day(now_ms))
        top_bar = _resolve_top_bar_from_ctx(ctx)
        ledger = dict(self._pending_ledger or ctx.daily_ledger or {})
        observed_items = frozenset(
            str(x).strip()
            for x in (ledger.get("observedInstantItems") or ())
            if str(x).strip()
        )

        if entry.meta.get("fromCache"):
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
            _sync_calibration_outputs(
                ctx,
                calibration=calibration,
                top_bar=top_bar,
                day_key=day_key,
                observed_at_ms=now_ms,
                daily_ledger=ledger,
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="当日固定减时校准已命中持久化台账缓存",
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="fixed_reduction_cached",
                    observed_text=f"cached_fixed_reduction={cached_secs}s",
                    verified_on_target=True,
                    source="daily_ledger",
                ),
            )

        # 1. 解析进场已验真的指挥中心委任 OCR 并关闭指挥中心
        cmd_secs, cmd_speed = parse_reduction_bonus_lines(self._pending_cmd_lines)
        _click_with_tuning(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="stage0:close_command_center",
        )

        # 2. 进入藏品 -> [i] 并执行正交界面验真与 OCR 采样
        _click_with_tuning(
            ctx,
            COLLECTION_BOTTOM_TAB_PT[0],
            COLLECTION_BOTTOM_TAB_PT[1],
            label="stage0:open_collection_tab",
        )
        _click_with_tuning(
            ctx,
            COLLECTION_INFO_BTN_PT[0],
            COLLECTION_INFO_BTN_PT[1],
            label="stage0:open_collection_info",
        )
        coll_frame = capture_frame(ctx)
        if ports.vision.check_clean_hud(coll_frame.frame_bgr).is_clean_hud:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="collection_panel_not_opened",
                    verified_on_target=False,
                    ocr_empty=True,
                    frame_id=coll_frame.frame_id,
                ),
            )

        coll_lines = ocr_roi(
            ctx,
            coll_frame,
            COLLECTION_BONUS_INFO_ROI,
            roi_name="collection_bonus_info",
        )
        coll_non_empty = [line.text.strip() for line in coll_lines if line.text.strip()]
        if not coll_non_empty:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="collection_bonus_ocr_empty",
                    verified_on_target=True,
                    ocr_empty=True,
                    frame_id=coll_frame.frame_id,
                ),
            )
        if not _has_reduction_panel_semantics(coll_lines):
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="collection_bonus_unclassified",
                    observed_text=" | ".join(coll_non_empty[:4]),
                    verified_on_target=True,
                    unclassified_text=True,
                    frame_id=coll_frame.frame_id,
                ),
            )

        coll_secs, coll_speed = parse_reduction_bonus_lines(coll_lines)
        _click_with_tuning(
            ctx,
            SAFE_MODAL_DISMISS_PT[0],
            SAFE_MODAL_DISMISS_PT[1],
            label="stage0:dismiss_collection_info",
        )
        _click_with_tuning(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label="stage0:close_collection_tab",
        )

        total_fixed_secs = cmd_secs + coll_secs
        total_speed = round(cmd_speed + coll_speed, 4)
        profile = {
            "commandCenterSecs": cmd_secs,
            "collectionSecs": coll_secs,
            "totalFixedReductionSecs": total_fixed_secs,
            "speedBonusRatio": total_speed,
        }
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

        async def _commit_daily() -> None:
            commit_ts = live_now_ms(ctx)
            if ctx.sink is not None:
                saved_ledger = await ctx.sink.save_fixed_reduction_calibration(
                    ctx.account_id,
                    fixed_reduction_secs=total_fixed_secs,
                    reduction_profile=profile,
                    day_key=day_key,
                    now_ms=commit_ts,
                )
                saved_map = dict(saved_ledger)
            else:
                saved_map = dict(ctx.daily_ledger or {})
                saved_map.update(
                    {
                        "dayKey": day_key,
                        "fixedReductionCalibrated": True,
                        "fixedReductionSecs": total_fixed_secs,
                        "reductionProfile": dict(profile),
                    }
                )
            _sync_calibration_outputs(
                ctx,
                calibration=calibration,
                top_bar=top_bar,
                day_key=day_key,
                observed_at_ms=commit_ts,
                daily_ledger=saved_map,
            )

        ev = TaskEventContribution(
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
        )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.DAILY,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="fixed_reduction_calibrated",
                    summary=f"commandCenter={cmd_secs}s, collection={coll_secs}s",
                    before=False,
                    after={
                        "calibrated": True,
                        "commandCenterSecs": cmd_secs,
                        "collectionSecs": coll_secs,
                        "totalFixedReductionSecs": total_fixed_secs,
                    },
                    delta=total_fixed_secs if total_fixed_secs > 0 else 1,
                    verified=True,
                    frame_id=coll_frame.frame_id,
                ),
            ),
            daily_exhaustion=DailyExhaustionEvidence(
                kind="fixed_reduction_calibrated",
                observed_text=f"cmd={cmd_secs}s,coll={coll_secs}s,speed={total_speed}",
                verified_on_target=True,
                source="ui",
                frame_id=coll_frame.frame_id,
            ),
            event=ev,
            daily_commit_fn=_commit_daily,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        ports = require_ports(ctx)
        for step in range(3):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
                return
            try:
                back_match = ports.vision.match_ui_anchor(frame.frame_bgr, "red_back_btn")
                has_red_back = bool(back_match.matched)
            except KeyError:
                has_red_back = False
            if has_red_back:
                _click_with_tuning(
                    ctx,
                    RED_BACK_PT[0],
                    RED_BACK_PT[1],
                    label=f"stage0:withdraw_red_back_{step}",
                )
            else:
                _click_with_tuning(
                    ctx,
                    SAFE_MODAL_DISMISS_PT[0],
                    SAFE_MODAL_DISMISS_PT[1],
                    label=f"stage0:withdraw_dismiss_modal_{step}",
                )


class IslandBasicModule(BaseGameplayModule):
    """基地顶栏观测与每日一次全局固定减时校准模块（`island.basic` -> 「登录与连接」卡片，薄宿主）。"""

    descriptor = ModuleDescriptor(
        module_id="island.basic",
        target_card="登录与连接",
        domain="island",
        priority=10,
    )

    def __init__(self) -> None:
        self._calibration_unit = IslandBasicCalibrationTask()
        self.units = (self._calibration_unit,)
        self.tasks = (self._calibration_unit.descriptor,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._calibration_unit,)

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return (self._calibration_unit.descriptor,)

    def evaluate_task_eligibility(self, task_id: str, ctx: CycleContext) -> TaskEligibility:
        if task_id != "island.basic:calibration":
            return TaskEligibility.disabled(f"未知任务: {task_id}")
        return self._calibration_unit.evaluate_eligibility(EligibilityView.from_context(ctx))

    async def execute_task(
        self, task_id: str, ctx: CycleContext
    ) -> TaskExecutionOutcome:
        if task_id != "island.basic:calibration":
            return TaskExecutionOutcome.completed(
                finish_scope=FinishScope.DAILY, made_progress=False
            )
        from backend.engine.core.executor import TaskPipelineExecutor

        report = await TaskPipelineExecutor().run_task_unit(
            self._calibration_unit,
            ctx,
            skip_preflight=True,
            module_card=self.descriptor.target_card,
        )
        return report.outcome

    async def recover_to_clean_hud(self, task_id: str, ctx: CycleContext) -> None:
        _ = task_id
        task_ctx = ctx.to_task_context(module_id=self.descriptor.module_id)
        await self._calibration_unit.withdraw(
            task_ctx, reason=WithdrawReason.RECOVERABLE_ERROR
        )
        if ctx.safety is not None:
            await ctx.safety.resolve_connectivity_and_hud(
                desired_config=ctx.desired_config,
                stage="task_recover_island_basic_calibration",
            )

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
        if cal is None and getattr(ctx, "fact_store", None) is not None:
            fact_cal = ctx.fact_store.get_value(FACT_BASIC_FIXED_REDUCTION)
            if isinstance(fact_cal, FixedReductionCalibration):
                cal = fact_cal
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
        if tb is None and getattr(ctx, "fact_store", None) is not None:
            fact_tb = ctx.fact_store.get_value(FACT_HUD_TOP_BAR)
            if isinstance(fact_tb, TopBarObservation):
                tb = fact_tb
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
    "FACT_BASIC_FIXED_REDUCTION",
    "IslandBasicCalibrationTask",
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
