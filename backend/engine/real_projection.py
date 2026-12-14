"""真实视觉执行引擎 10 类已实现模块原生运行快照、实机 role_card 与阶段聚合事件投影器（ADR-0007）。

严格边界：
1. 首批 10 类已实现卡片（登录与连接 / 资源 / 建筑 / 工厂 / 农田 / 居民需求 / 贸易港口 / 联盟 / 试炼副本 / 福利）
   全部采用 LogModuleCard.vue 原生渲染区块（headerStats / overview / kvList / grid / tables / alert），
   彻底淘汰未渲染的 layout.metrics。
2. 严禁写入其余 15 类 unimplemented 模块键，严禁伪造工厂精确倒计时 endsAt 或货轮船期 arrivalAt。
3. 联盟卡片仅渲染「联盟募兵」1 个 section（自动聚合为 partial）。
4. 每个产生实际动作或状态变更的阶段末尾最多产出 1 条聚合业务事件，module 严限上述 10 张卡片中文名。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

from backend.engine.mock_engine import (
    SHANGHAI_TZ,
    _parse_hhmm_to_minutes,
    format_shanghai_datetime,
    format_shanghai_day,
    is_within_hosting_window,
)
from backend.engine.pipeline_types import (
    FixedReductionCalibration,
    FullCycleResult,
    Stage0Result,
    Stage0To2Result,
    Stage1Result,
    Stage2Result,
    Stage3Result,
    Stage4Result,
    Stage5BacktrackResult,
    Stage6Result,
    TopBarObservation,
)
from backend.engine.safety_runtime import EpochDegradationRegistry
from backend.engine.scheduling_projector import SchedulingProjection

CONNECTED_10_CARD_MODULES: frozenset[str] = frozenset(
    {
        "登录与连接",
        "资源",
        "建筑",
        "工厂",
        "农田",
        "居民需求",
        "贸易港口",
        "联盟",
        "试炼副本",
        "福利",
    }
)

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
    "busy": "忙碌追赶 (4~8分钟)",
    "calm": "平稳值守 (12~20分钟)",
    "resting": "托管休息待命",
}

_REDEEM_STATUS_LABELS: dict[str, str] = {
    "redeemed": "已兑换",
    "skipped_claimed": "已领跳过",
    "skipped_expired": "全局失效",
    "failed": "兑换失败",
}


def format_shanghai_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def next_hosting_window_open_ms(hosting_time: str, now_ms: int) -> int | None:
    """按 Asia/Shanghai 计算 basic.hostingTime 下一次窗口开启时刻（毫秒时间戳）。

    若全天 24h 或当前已在窗口内但无明确分段边界，返回 None。
    """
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


@dataclass
class RealObservationState:
    """当前会话最新一轮实机巡检观测缓存（严格限定于单 epoch 内存，不跨重连伪造）。"""

    top_bar: TopBarObservation | None = None
    calibration: FixedReductionCalibration | None = None
    stage1: Stage1Result | None = None
    stage2: Stage2Result | None = None
    stage3: Stage3Result | None = None
    stage4: Stage4Result | None = None
    stage5: Stage5BacktrackResult | None = None
    stage6: Stage6Result | None = None
    completed_cycles: int = 0
    last_cooldown_tier: str = ""
    next_wake_min_at: int | None = None
    next_wake_max_at: int | None = None
    next_wake_at: int | None = None
    last_checkpoint: str = "init"

    def apply_stage0_and_stage1(
        self, stage0: Stage0Result, stage1: Stage1Result
    ) -> None:
        self.top_bar = stage0.top_bar
        self.calibration = stage0.calibration
        self.stage1 = stage1
        self.last_checkpoint = "stage1"

    def apply_stage2_to_stage5(
        self,
        stage0_to_2: Stage0To2Result,
        stage3: Stage3Result,
        stage4: Stage4Result,
        stage5: Stage5BacktrackResult,
    ) -> None:
        self.top_bar = stage0_to_2.stage0.top_bar
        self.calibration = stage0_to_2.stage0.calibration
        self.stage1 = stage0_to_2.stage1
        self.stage2 = stage0_to_2.stage2
        self.stage3 = stage3
        self.stage4 = stage4
        self.stage5 = stage5
        self.last_checkpoint = "stage5"

    def apply_stage6_and_cooldown(
        self,
        stage6: Stage6Result,
        *,
        cooldown_tier: str,
        next_wake_min_at: int | None,
        next_wake_max_at: int | None,
        next_wake_at: int | None,
    ) -> None:
        self.stage6 = stage6
        self.completed_cycles += 1
        self.last_cooldown_tier = str(cooldown_tier or "")
        self.next_wake_min_at = next_wake_min_at
        self.next_wake_max_at = next_wake_max_at
        self.next_wake_at = next_wake_at
        self.last_checkpoint = "stage6_cooldown"

    def set_wake_window(
        self,
        *,
        cooldown_tier: str,
        next_wake_min_at: int | None,
        next_wake_max_at: int | None,
        next_wake_at: int | None,
    ) -> None:
        self.last_cooldown_tier = str(cooldown_tier or "")
        self.next_wake_min_at = next_wake_min_at
        self.next_wake_max_at = next_wake_max_at
        self.next_wake_at = next_wake_at


def _build_degradation_alert(
    degradation: EpochDegradationRegistry | None,
    module_card: str,
    *,
    include_any_building_fallback: bool = False,
) -> dict[str, str] | None:
    if degradation is None:
        return None
    direct = degradation.build_module_alert(module_card)
    if direct is not None:
        return direct
    if include_any_building_fallback:
        records = degradation.list_degraded_buildings()
        if records:
            names = "、".join(r.building_name for r in records)
            return {
                "type": "warning",
                "message": (
                    f"当前会话检测到基地建筑定位异常并局部降级跳过：{names}"
                    "（HUD 直达玩法继续正常运行，新会话自动复检）"
                ),
            }
    return None


def _attach_alert(layout: dict[str, Any], alert: dict[str, str] | None) -> dict[str, Any]:
    if alert is not None:
        layout["alert"] = alert
    return layout


def _extract_hosting_time(desired_config: Mapping[str, Any]) -> str:
    basic = desired_config.get("basic")
    if isinstance(basic, Mapping):
        return str(basic.get("hostingTime", "") or "")
    return ""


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


# ---------------------------------------------------------------------------
# 10 Native Module Card Builders (Zero layout.metrics, Zero Fake Countdowns)
# ---------------------------------------------------------------------------


def build_card_island_basic(
    *,
    desired_config: Mapping[str, Any],
    epoch: str,
    config_revision: int,
    projection_version: int,
    run_status: str,
    now_ms: int,
    window_title: str,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    runtime_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    status_label = REAL_STATUS_LABELS.get(run_status, "运行中")
    hosting_time = _extract_hosting_time(desired_config)
    title_map = {
        "running": "真实视觉执行引擎巡检运行中",
        "cooling": "轮间冷却休眠中（零截屏 · 零抢焦）",
        "yielding": "检测到人工活动，静默人工退让中",
        "paused": "真实执行引擎已手动暂停",
        "resting": "托管时间窗外，静默托管休息中",
        "error": "触发安全熔断，已保护性停机",
    }

    wake_min = observation.next_wake_min_at
    wake_max = observation.next_wake_max_at
    tier = observation.last_cooldown_tier
    if runtime_state:
        if wake_min is None:
            wake_min = runtime_state.get("nextWakeMinAt")
        if wake_max is None:
            wake_max = runtime_state.get("nextWakeMaxAt")
        if not tier:
            tier = str(runtime_state.get("lastCooldownTier") or "")

    if run_status in ("cooling", "resting") and wake_min and wake_max:
        tier_text = COOLDOWN_TIER_LABELS.get(tier, tier or "轮间冷却")
        wake_desc = (
            f"{format_shanghai_hhmmss(int(wake_min))} ~ {format_shanghai_hhmmss(int(wake_max))} · {tier_text}"
        )
    elif run_status == "paused":
        wake_desc = "已手动暂停，等待 Web 或悬浮条显式继续"
    elif run_status == "yielding":
        wake_desc = "等待本机空闲自动恢复（恢复后强制过干净 HUD 门禁）"
    else:
        wake_desc = "活跃执勤中"

    cal = observation.calibration
    cal_chip = f"-{cal.total_fixed_reduction_secs}s" if (cal and cal.calibrated) else "待校准"
    cal_detail = (
        f"指挥中心 {cal.command_center_secs}s + 藏品 {cal.collection_secs}s = "
        f"{cal.total_fixed_reduction_secs}s（秒产 {len(cal.effective_instant_items)} 项）"
        if (cal and cal.calibrated)
        else "待阶段 0 每日一次校准"
    )

    degraded_records = degradation.list_degraded_buildings() if degradation else ()
    degraded_text = "、".join(r.building_name for r in degraded_records) if degraded_records else "无"

    kv_list = [
        {"label": "绑定窗口", "value": window_title or "本机真实视觉引擎"},
        {"label": "当前会话 Epoch", "value": epoch},
        {"label": "托管时间窗 (Asia/Shanghai)", "value": hosting_time or "全天 00:00-24:00"},
        {"label": "预计下轮唤醒窗口", "value": wake_desc},
        {"label": "当日固定减时档案", "value": cal_detail},
        {"label": "本会话局部降级建筑", "value": degraded_text},
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "timeline": True,
        "headerStats": [
            {"label": "运行状态", "value": status_label, "color": _status_chip_color(run_status)},
            {"label": "配置修订", "value": f"#v{config_revision}"},
            {"label": "已完成轮次", "value": f"{observation.completed_cycles} 轮"},
            {"label": "固定减时", "value": cal_chip},
            {"label": "投影版本", "value": f"p{projection_version}"},
        ],
        "kvList": kv_list,
    }
    _attach_alert(layout, _build_degradation_alert(degradation, "登录与连接"))
    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "running" if run_status == "running" else ("error" if run_status == "error" else "waiting"),
            "title": title_map.get(run_status, "真实视觉执行引擎已就绪"),
            "desc": f"绑定窗口：{window_title or '未指定窗口'} · 配置修订 #v{config_revision} · {wake_desc}",
        },
        "layout": layout,
    }


def build_card_island_gather(
    *,
    projection: SchedulingProjection,
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
) -> dict[str, Any]:
    tb = observation.top_bar
    s1 = observation.stage1
    s3 = observation.stage3
    s6 = observation.stage6

    collector_label = "待巡检"
    if s1 is not None:
        if s1.collector.claimed:
            collector_label = "已收取"
        elif s1.collector.degraded:
            collector_label = "局部降级"
        else:
            collector_label = "无待收气泡"

    floater_label = "待短扫"
    if s6 is not None:
        if s6.floaters.scanned:
            floater_label = f"已打捞 {s6.floaters.floaters_clicked} 个"
        elif s6.floaters.skipped_reason:
            floater_label = f"已跳过({s6.floaters.skipped_reason})"

    header_stats: list[dict[str, Any]] = [
        {"label": "战力", "value": (tb.power_text if tb and tb.power_text else "--"), "color": "blue"},
        {"label": "金币", "value": (tb.gold_text if tb and tb.gold_text else "--")},
        {"label": "钻石", "value": (tb.diamond_text if tb and tb.diamond_text else "--"), "color": "blue"},
        {"label": "收集器", "value": collector_label},
        {"label": "漂浮物", "value": floater_label},
    ]

    grid_items: list[dict[str, Any]] = []
    if s3 is not None and s3.material_statuses:
        for mat_name, st in s3.material_statuses.items():
            item: dict[str, Any] = {
                "id": f"raw_{mat_name}",
                "label": f"{mat_name} ({st.scene})",
                "value": (
                    f"{st.owned}/{st.cap}"
                    if (st.owned is not None and st.cap is not None)
                    else ("已满仓" if st.is_full else "待采样")
                ),
            }
            if st.is_full:
                item["badge"] = "已满仓"
            elif st.gap_demand > 0:
                item["badge"] = f"缺口 {st.gap_demand}"
            if st.owned is not None and st.cap is not None and st.cap > 0:
                item["progress"] = {"current": st.owned, "total": st.cap, "label": "原料仓"}
            grid_items.append(item)

    if s3 is not None and s3.scenes_entered:
        scenes_text = "、".join(s3.scenes_entered)
        gained_text = (
            "、".join(f"{k}+{v}" for k, v in s3.gained_materials.items() if v > 0) or "已执行自动采集"
        )
        latest_title = f"基础原料主动补采完成（{scenes_text}）"
        latest_desc = f"采集入库：{gained_text}"
        latest_status = "success"
    elif s3 is not None and s3.all_full_skipped:
        latest_title = "七类基础原料已满仓，跳过主动补采"
        latest_desc = f"资源收集器：{collector_label} · 外海漂浮物：{floater_label}"
        latest_status = "info"
    elif s1 is not None:
        latest_title = f"海湾资源收集器状态：{collector_label}"
        latest_desc = "已同步一趟收货建账，等待阶段 3 原料水位采样"
        latest_status = "info"
    else:
        latest_title = "等待实机采集同步"
        latest_desc = "已接入基础原料主动补采、海湾资源收集器与外海漂浮物子模块"
        latest_status = "info"

    kv_list = [
        {"label": "库存上限基准", "value": str(projection.native_stock_cap)},
        {"label": "淡水优先补仓水位", "value": str(projection.factory.fresh_water.effective_stock)},
        {
            "label": "本轮主动补采场景",
            "value": ("、".join(s3.scenes_entered) if (s3 and s3.scenes_entered) else "未触发"),
        },
        {
            "label": "外海漂浮物冷却",
            "value": (
                f"下次短扫 {format_shanghai_hhmmss(s6.floaters.next_due_at_ms)}"
                if (s6 and s6.floaters.next_due_at_ms)
                else floater_label
            ),
        },
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": header_stats,
        "kvList": kv_list,
    }
    if grid_items:
        layout["grid"] = {"columns": 3, "items": grid_items}
    _attach_alert(layout, _build_degradation_alert(degradation, "资源"))

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": latest_status,
            "title": latest_title,
            "desc": latest_desc,
        },
        "layout": layout,
    }


def build_card_island_building(
    *,
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
) -> dict[str, Any]:
    s1 = observation.stage1
    s6 = observation.stage6
    degraded_records = degradation.list_degraded_buildings() if degradation else ()

    collector_val = "待巡检"
    if s1 is not None:
        collector_val = "已收取" if s1.collector.claimed else ("局部降级" if s1.collector.degraded else "无可收气泡")

    bubble_val = "待巡检"
    if s6 is not None:
        if s6.facility_bubbles.claimed:
            bubble_val = "已收取"
        elif s6.facility_bubbles.skipped_reason:
            bubble_val = f"冷却跳过({s6.facility_bubbles.skipped_reason})"
        else:
            bubble_val = "未开启"

    grid_items = [
        {
            "id": "real_collector",
            "label": "海湾资源收集器",
            "value": collector_val,
            "badge": "被动基础原料",
        },
        {
            "id": "real_training_smelter",
            "label": "训练营 / 冶炼厂挂机气泡",
            "value": bubble_val,
            "badge": (
                f"下次 {format_shanghai_hhmmss(s6.facility_bubbles.next_due_at_ms)}"
                if (s6 and s6.facility_bubbles.next_due_at_ms)
                else "5h±20% 冷却"
            ),
        },
    ]

    kv_list = [
        {"label": "建筑建造/升级需求源", "value": "尚未实现（已从排产优先级安全跳过）"},
        {
            "label": "本会话位移降级建筑",
            "value": ("、".join(r.building_name for r in degraded_records) if degraded_records else "无"),
        },
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": [
            {"label": "资源收集器", "value": collector_val, "color": "green" if collector_val == "已收取" else "blue"},
            {"label": "经验气泡", "value": bubble_val},
            {
                "label": "降级建筑",
                "value": len(degraded_records),
                "color": "amber" if degraded_records else "green",
            },
        ],
        "grid": {"columns": 2, "items": grid_items},
        "kvList": kv_list,
    }
    _attach_alert(
        layout,
        _build_degradation_alert(degradation, "建筑", include_any_building_fallback=True),
    )

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "warning" if degraded_records else ("success" if collector_val == "已收取" or bubble_val == "已收取" else "info"),
            "title": "基地建筑收取与经验气泡巡检完成" if (s1 or s6) else "基地建筑收取与经验气泡已接入",
            "desc": f"资源收集器：{collector_val} · 训练营/冶炼厂气泡：{bubble_val}",
        },
        "layout": layout,
    }


def build_card_island_factory(
    *,
    projection: SchedulingProjection,
    projection_summary: Mapping[str, Any],
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    daily_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    s1 = observation.stage1
    s2 = observation.stage2
    s4 = observation.stage4
    cal = observation.calibration

    active_prio_text = (
        " > ".join(projection.factory.active_demand_priority)
        if projection.factory.active_demand_priority
        else "无激活需求源"
    )
    instant_total = sum(s4.instant_crafted_totals.values()) if s4 else 0
    long_total = sum(s4.long_queued_totals.values()) if s4 else 0
    visited_count = len(s1.factories) if s1 else 0

    observed_instant_set: set[str] = set()
    predicted_instant_set: set[str] = set()
    if cal is not None:
        observed_instant_set.update(cal.observed_instant_items)
        predicted_instant_set.update(cal.predicted_instant_items)
    if s1 is not None:
        observed_instant_set.update(s1.observed_instant_items)
    if s4 is not None:
        observed_instant_set.update(s4.newly_observed_instant_items)
    if daily_ledger and isinstance(daily_ledger.get("observedInstantItems"), Sequence):
        for name in daily_ledger["observedInstantItems"]:
            if isinstance(name, str) and name.strip():
                observed_instant_set.add(name.strip())
    effective_instant_set = observed_instant_set | predicted_instant_set
    effective_instant_count = len(effective_instant_set)

    factories_payload: list[dict[str, Any]] = []
    if s1 is not None:
        for official_name, b_snap in s1.factories.items():
            policy = projection.factory.get_building(official_name)
            pass2 = s4.buildings.get(official_name) if s4 else None
            # 构造真实槽位占用，严禁伪造精确倒计时 endsAt
            slots_payload: list[dict[str, Any]] = []
            for item_name, qty in b_snap.in_progress.items():
                for _ in range(max(0, int(qty))):
                    if len(slots_payload) >= b_snap.queue_capacity:
                        break
                    slots_payload.append(
                        {"name": item_name, "empty": False, "state": "生产中", "endsAt": None}
                    )
            if pass2 is not None:
                for item_name, qty in {**pass2.long_mandatory_queued, **pass2.long_idle_queued}.items():
                    for _ in range(max(0, int(qty))):
                        if len(slots_payload) >= b_snap.queue_capacity:
                            break
                        slots_payload.append(
                            {"name": item_name, "empty": False, "state": "本轮入队", "endsAt": None}
                        )
            while len(slots_payload) < b_snap.queue_capacity:
                slots_payload.append(
                    {"name": "", "empty": True, "state": "空闲", "endsAt": None}
                )

            products_payload: list[dict[str, Any]] = []
            for prod_name, qty in list(b_snap.stock.items())[:8]:
                target_qty = (
                    policy.effective_keep_stock
                    if (policy and not policy.is_disabled_for_regular_restock)
                    else projection.factory.effective_keep_stock
                )
                products_payload.append(
                    {
                        "id": f"p_{official_name}_{prod_name}",
                        "name": prod_name,
                        "stock": int(qty),
                        "target": int(target_qty),
                        "unlocked": True,
                        "materials": [],
                    }
                )

            factories_payload.append(
                {
                    "id": f"fac_{b_snap.short_name}",
                    "buildingId": official_name,
                    "name": official_name,
                    "level": int(b_snap.level) if b_snap.level is not None else 0,
                    "disabled": bool(policy and policy.is_disabled_for_regular_restock),
                    "queueCapacity": int(b_snap.queue_capacity),
                    "slots": slots_payload,
                    "products": products_payload,
                }
            )

    kv_list = [
        {"label": "生效需求优先级", "value": active_prio_text},
        {"label": "选种厂模式", "value": projection.factory.seed_factory.mode},
        {"label": "兵工厂模式", "value": projection.factory.arsenal_factory.mode},
        {"label": "收货开关", "value": "开启" if projection.factory.gain_enabled else "关闭"},
        {
            "label": "当日生效秒产品类",
            "value": f"{effective_instant_count} 项" if (cal or observed_instant_set) else "待校准",
        },
    ]

    # 原生 tables 1：净需求缺口表
    net_gap_rows: list[dict[str, Any]] = []
    seen_gap_items: set[str] = set()
    if s2 is not None:
        for item_name, gap_qty in s2.instant_craft_gaps.items():
            if gap_qty <= 0:
                continue
            seen_gap_items.add(item_name)
            crafted = s4.instant_crafted_totals.get(item_name, 0) if s4 else 0
            rem = max(0, int(gap_qty) - int(crafted))
            status_text = f"本轮秒产 {crafted}" if rem == 0 else f"本轮秒产 {crafted} · 余缺 {rem}"
            net_gap_rows.append(
                {
                    "item": item_name,
                    "type": "秒产",
                    "gap": int(gap_qty),
                    "progress": status_text,
                }
            )
        for item_name, gap_qty in s2.long_craft_gaps.items():
            if gap_qty <= 0 or item_name in seen_gap_items:
                continue
            seen_gap_items.add(item_name)
            queued = s4.long_queued_totals.get(item_name, 0) if s4 else 0
            rem = s4.pending_unmet_gaps.get(item_name, max(0, int(gap_qty) - int(queued))) if s4 else int(gap_qty)
            status_text = f"本轮入队 {queued}" if rem == 0 else f"本轮入队 {queued} · 余缺 {rem}"
            net_gap_rows.append(
                {
                    "item": item_name,
                    "type": "长耗时",
                    "gap": int(gap_qty),
                    "progress": status_text,
                }
            )
    if s4 is not None:
        for item_name, rem_qty in s4.pending_unmet_gaps.items():
            if rem_qty <= 0 or item_name in seen_gap_items:
                continue
            seen_gap_items.add(item_name)
            net_gap_rows.append(
                {
                    "item": item_name,
                    "type": "秒产" if item_name in effective_instant_set else "长耗时",
                    "gap": int(rem_qty),
                    "progress": f"挂起待排 {rem_qty}",
                }
            )

    # 原生 tables 2：当日实测秒产清单表
    instant_rows: list[dict[str, Any]] = []
    for item_name in sorted(observed_instant_set):
        crafted_now = s4.instant_crafted_totals.get(item_name, 0) if s4 else 0
        instant_rows.append(
            {
                "item": item_name,
                "source": "当日实测(≤5s/瞬领)",
                "craftedNow": f"{crafted_now} 件" if crafted_now > 0 else "已记录",
            }
        )
    for item_name in sorted(predicted_instant_set - observed_instant_set):
        crafted_now = s4.instant_crafted_totals.get(item_name, 0) if s4 else 0
        instant_rows.append(
            {
                "item": item_name,
                "source": "固定减时预判",
                "craftedNow": f"{crafted_now} 件" if crafted_now > 0 else "待实测",
            }
        )

    factory_tables: list[dict[str, Any]] = [
        {
            "id": "factory_net_gaps",
            "label": "净需求缺口表",
            "title": "净需求缺口表",
            "columns": [
                {"key": "item", "label": "商品"},
                {"key": "type", "label": "排产类型"},
                {"key": "gap", "label": "净缺口"},
                {"key": "progress", "label": "本轮状态"},
            ],
            "rows": net_gap_rows,
        },
        {
            "id": "factory_instant_items",
            "label": "当日实测秒产清单表",
            "title": "当日实测秒产清单表",
            "columns": [
                {"key": "item", "label": "商品"},
                {"key": "source", "label": "判定来源"},
                {"key": "craftedNow", "label": "本轮秒产"},
            ],
            "rows": instant_rows,
        },
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": [
            {
                "label": "已巡检工厂",
                "value": f"{visited_count} 座",
                "color": "green" if visited_count > 0 else "blue",
            },
            {"label": "本轮秒产", "value": f"{instant_total} 件"},
            {"label": "本轮长排", "value": f"{long_total} 槽"},
            {"label": "生效备货", "value": str(projection.factory.effective_keep_stock)},
        ],
        "overview": {
            "schemaVersion": 1,
            "kind": "factory",
            "summary": {
                "count": visited_count,
                "disabled": list(projection.factory.disabled_factories_short),
                "demandProduce": projection.factory.demand_produce_enabled,
                "instantItemCount": effective_instant_count,
            },
            "factories": factories_payload,
        },
        "kvList": kv_list,
        "tables": factory_tables,
        "meta": {"schedulingProjection": projection_summary["factory"]},
    }
    _attach_alert(layout, _build_degradation_alert(degradation, "工厂"))

    if s4 is not None:
        latest_title = (
            "工厂二趟排产短路跳过（满槽无秒产）"
            if s4.pass2_short_circuited
            else f"工厂排产完成（秒产 {instant_total} 件 · 长排 {long_total} 槽）"
        )
        latest_desc = f"动态闭环巡检 {visited_count} 座生产建筑 · 需求源：{active_prio_text}"
        latest_status = "success" if (instant_total > 0 or long_total > 0) else "info"
    elif s1 is not None:
        latest_title = f"阶段 1 工厂收货建账完成（{visited_count} 座）"
        latest_desc = f"需求源：{active_prio_text} · 备货上限 {projection.factory.effective_keep_stock}"
        latest_status = "success" if visited_count > 0 else "info"
    else:
        latest_title = "内部排产投影已加载" if projection.factory.enabled else "工厂排产未开启"
        latest_desc = f"生效需求源：{active_prio_text} · 备货上限 {projection.factory.effective_keep_stock}"
        latest_status = "running" if projection.factory.enabled else "waiting"

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": latest_status,
            "title": latest_title,
            "desc": latest_desc,
        },
        "layout": layout,
    }


def build_card_island_farm(
    *,
    projection: SchedulingProjection,
    projection_summary: Mapping[str, Any],
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    runtime_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    s1 = observation.stage1
    s4 = observation.stage4
    harvested = s1.farm.harvested_plots if s1 else 0
    planted = len(s4.farm.planted_records) if s4 else 0
    empty_after = max(0, (s1.farm.empty_plots if s1 else 0) - planted)

    grid_items: list[dict[str, Any]] = []
    if s1 is not None:
        for crop_name, qty in s1.farm.crop_stock.items():
            seed_qty = s1.farm.seed_stock.get(f"{crop_name}种子")
            val_text = f"作物库存 {qty}" + (f" · 种子 {seed_qty}" if seed_qty is not None else "")
            grid_items.append(
                {
                    "id": f"crop_{crop_name}",
                    "label": crop_name,
                    "value": val_text,
                    "badge": (
                        f"本轮种 {s4.farm.planted_by_crop[crop_name]} 块"
                        if (s4 and s4.farm.planted_by_crop.get(crop_name, 0) > 0)
                        else None
                    ),
                }
            )
    if not grid_items and runtime_state and isinstance(runtime_state.get("farmPlots"), Mapping):
        for plot_id, info in list(runtime_state["farmPlots"].items())[:9]:
            if isinstance(info, Mapping):
                grid_items.append(
                    {
                        "id": f"plot_{plot_id}",
                        "label": f"{plot_id}号耕地 · {info.get('crop', '未知作物')}",
                        "value": "台账记录生长中",
                    }
                )
    for gi in grid_items:
        if gi.get("badge") is None:
            gi.pop("badge", None)

    kv_list = [
        {"label": "种植模式", "value": projection.farm.plant_mode},
        {"label": "自动收割", "value": "开启" if projection.farm.harvest_enabled else "关闭"},
        {
            "label": "缺种借用选种厂",
            "value": "开启" if projection.farm.use_seed_factory_on_shortage else "关闭",
        },
        {"label": "本轮收割 / 补种", "value": f"收割 {harvested} 块 · 补种 {planted} 块"},
    ]

    # 原生 tables：播种地块台账表（融合本轮新种记录与 SQLite 持久化地块台账）
    merged_plots: dict[str, dict[str, Any]] = {}
    if runtime_state and isinstance(runtime_state.get("farmPlots"), Mapping):
        for pid, info in runtime_state["farmPlots"].items():
            if isinstance(info, Mapping):
                merged_plots[str(pid)] = {
                    "crop": str(info.get("crop", "") or "未知作物"),
                    "plantedAt": info.get("plantedAt") or info.get("planted_at_ms"),
                    "status": "台账生长中",
                }
    if s4 is not None:
        if s4.farm.persisted_farm_plots:
            for pid, info in s4.farm.persisted_farm_plots.items():
                if isinstance(info, Mapping) and str(pid) not in merged_plots:
                    merged_plots[str(pid)] = {
                        "crop": str(info.get("crop", "") or "未知作物"),
                        "plantedAt": info.get("plantedAt") or info.get("planted_at_ms"),
                        "status": "台账生长中",
                    }
        for rec in s4.farm.planted_records:
            merged_plots[str(rec.plot_index)] = {
                "crop": rec.crop,
                "plantedAt": rec.planted_at_ms,
                "status": "本轮新种",
            }

    def _plot_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
        try:
            return (0, f"{int(item[0]):04d}")
        except ValueError:
            return (1, item[0])

    farm_plot_rows: list[dict[str, Any]] = []
    for pid, pinfo in sorted(merged_plots.items(), key=_plot_sort_key):
        raw_ts = pinfo.get("plantedAt")
        ts_text = format_shanghai_datetime(int(raw_ts)) if isinstance(raw_ts, (int, float)) and raw_ts > 0 else "--"
        farm_plot_rows.append(
            {
                "plot": f"{pid}号耕地",
                "crop": pinfo["crop"],
                "plantedAt": ts_text,
                "status": pinfo["status"],
            }
        )

    farm_tables: list[dict[str, Any]] = [
        {
            "id": "farm_planted_plots",
            "label": "播种地块台账表",
            "title": "播种地块台账表",
            "columns": [
                {"key": "plot", "label": "地块"},
                {"key": "crop", "label": "作物"},
                {"key": "plantedAt", "label": "播种时间"},
                {"key": "status", "label": "状态"},
            ],
            "rows": farm_plot_rows,
        }
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": [
            {"label": "种植模式", "value": projection.farm.plant_mode},
            {
                "label": "本轮收割",
                "value": f"{harvested} 块",
                "color": "green" if harvested > 0 else "blue",
            },
            {"label": "本轮补种", "value": f"{planted} 块"},
            {"label": "空余耕地", "value": f"{empty_after} 块"},
        ],
        "kvList": kv_list,
        "tables": farm_tables,
        "meta": {"schedulingProjection": projection_summary["farm"]},
    }
    if grid_items:
        layout["grid"] = {"columns": 3, "items": grid_items}
    _attach_alert(layout, _build_degradation_alert(degradation, "农田"))

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "success" if (harvested > 0 or planted > 0) else ("running" if projection.farm.enabled else "waiting"),
            "title": (
                f"农田巡检完成（收割 {harvested} 块 · 补种 {planted} 块）"
                if (s1 or s4)
                else f"农田种植模式：{projection.farm.plant_mode}"
            ),
            "desc": (
                "允许缺种借用选种厂"
                if projection.farm.use_seed_factory_on_shortage
                else "不借用选种厂"
            ),
        },
        "layout": layout,
    }


def build_card_island_resident(
    *,
    projection: SchedulingProjection,
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    daily_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    s2 = observation.stage2
    res = s2.resident if s2 else None
    submitted_now = res.submitted_count if res else 0
    today_done = (
        res.orders_completed_today
        if res is not None
        else int((daily_ledger or {}).get("residentOrdersCompleted", 0))
    )
    daily_cap = res.daily_cap if res is not None else 40

    orders_payload: list[dict[str, Any]] = []
    if res is not None:
        for rec in res.records:
            orders_payload.append(
                {
                    "id": f"res_slot_{rec.slot_index}",
                    "state": "ready" if rec.submitted else "waiting",
                    "stateName": "本轮已交付" if rec.submitted else "已跳过/待补料",
                    "ready": bool(rec.submitted),
                    "reason": (
                        "已按自由库存交付（未侵占高优预留）"
                        if rec.submitted
                        else (rec.skipped_reason or "可用自由库存不足")
                    ),
                    "exp": 0,
                    "gold": 0,
                    "requirements": [
                        {"name": name or "未知物资", "count": int(need)}
                        for name, _owned, need in rec.items
                    ],
                    "refreshAt": None,
                }
            )

    unmet_text = (
        "、".join(f"{k}×{v}" for k, v in (res.unmet_demands if res else {}).items())
        or "无"
    )
    kv_list = [
        {
            "label": "库存保护策略",
            "value": (
                "仅消耗扣除高优预留后的自由库存"
                if projection.resident.skip_production_required_orders
                else "允许按优先级排产补缺"
            ),
        },
        {"label": "未满足物资缺口", "value": unmet_text},
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": [
            {
                "label": "今日已交",
                "value": f"{today_done}/{daily_cap}" if daily_cap > 0 else str(today_done),
                "color": "green" if today_done > 0 else "blue",
            },
            {"label": "本轮交付", "value": f"{submitted_now} 单"},
            {
                "label": "跳过预产单",
                "value": "开启" if projection.resident.skip_production_required_orders else "关闭",
            },
        ],
        "overview": {
            "schemaVersion": 1,
            "kind": "resident",
            "serverTime": now_ms // 1000,
            "orders": orders_payload,
        },
        "kvList": kv_list,
    }
    _attach_alert(layout, _build_degradation_alert(degradation, "居民需求"))

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "success" if submitted_now > 0 else ("running" if projection.resident.enabled else "waiting"),
            "title": (
                f"本轮交付居民订单 {submitted_now} 单（今日累计 {today_done} 单）"
                if res is not None
                else ("居民订单已接入" if projection.resident.enabled else "居民订单未开启")
            ),
            "desc": (
                "仅消耗扣除高优预留后的自由库存"
                if projection.resident.skip_production_required_orders
                else "允许按优先级排产补缺"
            ),
        },
        "layout": layout,
    }


def build_card_island_cargo(
    *,
    projection: SchedulingProjection,
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    daily_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    s2 = observation.stage2
    s5 = observation.stage5
    trade = s2.trade if s2 else None

    loaded_s2 = trade.crates_loaded_now if trade else 0
    loaded_s5 = s5.trade_crates_loaded if s5 else 0
    total_loaded = loaded_s2 + loaded_s5
    daily_limit = projection.trade.daily_load_limit
    daily_used = (
        int((daily_ledger or {}).get("cargoLoadsCompleted", 0))
        if daily_ledger is not None
        else (trade.daily_loads_used + loaded_s5 if trade else 0)
    )
    if trade is not None:
        daily_used = max(daily_used, trade.daily_loads_used + loaded_s5)

    ships_payload: list[dict[str, Any]] = []
    if trade is not None:
        departed_s5 = set(s5.trade_berths_completed) if s5 else set()
        for berth in trade.berths:
            departed = berth.ship_departed or (berth.berth_index in departed_s5)
            if departed:
                state_name = "本轮已装满发船"
            elif berth.state == "returning":
                state_name = "返航途中"
            elif berth.state == "claim":
                state_name = "待领取航行奖励"
            else:
                state_name = f"在港装船（缺 {berth.missing_crates} 箱）"
            ships_payload.append(
                {
                    "id": f"berth_{berth.berth_index}",
                    "state": "departed" if departed else berth.state,
                    "stateName": state_name,
                    "arrivalAt": None,
                    "products": [
                        {"name": c.item_name or f"货箱#{c.crate_index}", "count": int(c.need or 0)}
                        for c in berth.crates
                        if c.item_name
                    ],
                }
            )

    reserved_text = (
        "、".join(f"{k}×{v}" for k, v in (trade.reserved_inventory if trade else {}).items())
        or "无"
    )
    unmet_text = (
        "、".join(f"{k}×{v}" for k, v in (trade.unmet_demands if trade else {}).items())
        or "无"
    )
    kv_list = [
        {
            "label": "每日装货上限",
            "value": f"{daily_used}/{daily_limit}" if daily_limit > 0 else f"{daily_used} 次（不限）",
        },
        {"label": "当前库存预留", "value": reserved_text},
        {"label": "待补产货箱缺口", "value": unmet_text},
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": [
            {
                "label": "今日装货",
                "value": f"{daily_used}/{daily_limit}" if daily_limit > 0 else f"{daily_used} 次",
                "color": "green" if total_loaded > 0 else "blue",
            },
            {"label": "本轮装船", "value": f"{total_loaded} 箱"},
            {
                "label": "回头交单",
                "value": "已发船" if (s5 and s5.trade_berths_completed) else "未触发",
            },
        ],
        "overview": {
            "schemaVersion": 1,
            "kind": "cargo",
            "serverTime": now_ms // 1000,
            "ships": ships_payload,
        },
        "kvList": kv_list,
    }
    _attach_alert(layout, _build_degradation_alert(degradation, "贸易港口"))

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "success" if total_loaded > 0 else ("running" if projection.trade.enabled else "waiting"),
            "title": (
                f"贸易港口本轮装船 {total_loaded} 箱（今日累计 {daily_used} 次）"
                if trade is not None
                else ("贸易订单已接入" if projection.trade.enabled else "贸易订单未开启")
            ),
            "desc": (
                f"已锁定库存预留：{reserved_text} · 缺口：{unmet_text}"
                if trade is not None
                else (
                    f"每日装货上限：{daily_limit} 次" if daily_limit > 0 else "每日装货上限：不限"
                )
            ),
        },
        "layout": layout,
    }


def build_card_guild_order(
    *,
    projection: SchedulingProjection,
    projection_summary: Mapping[str, Any],
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    daily_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """联盟卡片（partial）：严格仅渲染「联盟募兵」1 个 section，绝不混入未实现的互助/城战/礼包 section。"""
    gr = projection.guild_recruitment
    s2 = observation.stage2
    s5 = observation.stage5
    guild = s2.guild if s2 else None

    submitted_now = bool((guild and guild.submitted_now) or (s5 and s5.guild_submitted))
    today_done = int((daily_ledger or {}).get("guildOrdersCompleted", 0))
    if guild is not None:
        today_done = max(today_done, guild.orders_completed_today + (1 if (s5 and s5.guild_submitted) else 0))

    has_rec = guild.has_recommended_city if guild is not None else False
    if not gr.enabled:
        sec_status = "网页配置未开启联盟募兵"
    elif submitted_now:
        sec_status = "本轮已向联盟推荐城市提交募兵"
    elif guild is not None and guild.skipped_reason:
        sec_status = f"本轮跳过：{guild.skipped_reason}"
    elif guild is not None and guild.unmet_demands:
        sec_status = "已建立库存预留，等待缺口补产"
    else:
        sec_status = "待实机同步推荐城市募兵槽位"

    requirements = (
        [
            {"name": slot.item_name or f"槽位#{slot.slot_index}", "count": int(slot.need or 0)}
            for slot in guild.slots
        ]
        if guild is not None
        else []
    )

    # 严格仅 1 个 section（联盟募兵）
    sections = [
        {
            "id": "guild_order",
            "kind": "order",
            "title": "联盟募兵（推荐城市优先）",
            "known": guild is not None,
            "status": sec_status,
            "count": today_done,
            "limit": gr.effective_daily_limit,
            "targetCity": "联盟推荐城市" if has_rec else "待识别推荐城市",
            "recommended": bool(has_rec),
            "nextRefreshAt": None,
            "requirements": requirements,
        }
    ]

    kv_list = [
        {
            "label": "上限来源",
            "value": (
                f"安全熔断兜底（日≤{gr.effective_daily_limit}，单槽≤{gr.slot_quantity_limit}）"
                if gr.using_default_circuit_breaker
                else f"网页设定（日≤{gr.effective_daily_limit}，单槽≤{gr.slot_quantity_limit}）"
            ),
        },
        {"label": "缺货策略", "value": gr.shortage_action},
        {"label": "联盟互助/科技/城战", "value": "尚未实现（仅同步联盟募兵）"},
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": [
            {
                "label": "今日募兵",
                "value": f"{today_done}/{gr.effective_daily_limit}",
                "color": "green" if submitted_now else "blue",
            },
            {
                "label": "上限来源",
                "value": "安全熔断兜底" if gr.using_default_circuit_breaker else "网页设定",
            },
            {"label": "缺货策略", "value": gr.shortage_action},
        ],
        "overview": {
            "schemaVersion": 1,
            "kind": "guild",
            "serverTime": now_ms // 1000,
            "sections": sections,
        },
        "kvList": kv_list,
        "meta": {"schedulingProjection": projection_summary["guildRecruitment"]},
    }
    _attach_alert(layout, _build_degradation_alert(degradation, "联盟"))

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "success" if submitted_now else ("running" if gr.enabled else "waiting"),
            "title": (
                f"联盟募兵本轮已提交（今日 {today_done}/{gr.effective_daily_limit}）"
                if submitted_now
                else ("联盟募兵子模块已接入" if gr.enabled else "联盟募兵未开启")
            ),
            "desc": sec_status,
        },
        "layout": layout,
    }


def build_card_battle_trial(
    *,
    now_ms: int,
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    daily_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    s6 = observation.stage6
    trials = s6.trials if s6 else None
    exhausted_map: Mapping[str, Any] = (
        daily_ledger.get("trialsExhausted", {})
        if isinstance(daily_ledger, Mapping) and isinstance(daily_ledger.get("trialsExhausted"), Mapping)
        else {}
    )

    default_meta = (
        ("heroExp", "英雄经验试炼"),
        ("forge", "强化石试炼"),
        ("petExp", "海兽经验试炼"),
    )
    entry_by_key = {e.trial_key: e for e in trials.entries} if trials else {}

    grid_items: list[dict[str, Any]] = []
    all_exhausted = True
    for key, label in default_meta:
        entry = entry_by_key.get(key)
        is_ex = bool(entry.exhausted) if entry is not None else bool(exhausted_map.get(key, False))
        if not is_ex:
            all_exhausted = False
        if entry is not None:
            val_text = (
                f"本轮免费扫荡 {entry.sweeps_done} 次"
                if entry.sweeps_done > 0
                else ("今日免费已清" if is_ex else (entry.skipped_reason or "待巡检"))
            )
            badge = "拦截钻石陷阱" if entry.diamond_trap_detected else ("已日清" if is_ex else "零钻石")
        else:
            val_text = "今日免费已清" if is_ex else "待阶段 6 免费巡检"
            badge = "已日清" if is_ex else "零钻石"
        grid_items.append(
            {
                "id": f"trial_{key}",
                "label": label,
                "value": val_text,
                "badge": badge,
            }
        )

    total_sweeps = trials.total_sweeps_done if trials else 0
    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "headerStats": [
            {
                "label": "本轮扫荡",
                "value": f"{total_sweeps} 次",
                "color": "green" if (total_sweeps > 0 or all_exhausted) else "blue",
            },
            {"label": "免费次数", "value": "今日已清" if all_exhausted else "待检/有余量"},
            {"label": "付费门禁", "value": "零钻石纯免费"},
        ],
        "grid": {"columns": 3, "items": grid_items},
        "kvList": [
            {"label": "日清日期键", "value": format_shanghai_day(now_ms)},
            {"label": "安全红线", "value": "严禁触碰钻石扫荡与广告激励按钮"},
        ],
    }
    _attach_alert(layout, _build_degradation_alert(degradation, "试炼副本"))

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "success" if (total_sweeps > 0 or all_exhausted) else "info",
            "title": (
                f"三本试炼免费扫荡完成（本轮 {total_sweeps} 次，零钻石）"
                if trials is not None
                else "免费经验试炼扫荡子模块已接入"
            ),
            "desc": "仅执行零钻石免费扫荡，严禁触碰付费或广告按钮。",
        },
        "layout": layout,
    }


def build_card_welfare_daily(
    *,
    now_ms: int,
    pending_redeem_codes: Sequence[Mapping[str, Any]],
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None,
    daily_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    s6 = observation.stage6
    idle_chest = s6.idle_chest if s6 else None
    evening = s6.evening_tasks if s6 else None
    redeem = s6.redeem_codes if s6 else None

    evening_claimed = bool(
        (evening and evening.claimed)
        or (daily_ledger and daily_ledger.get("eveningTasksClaimed"))
    )
    if idle_chest is not None:
        idle_label = (
            "本轮已领取"
            if idle_chest.claimed
            else (
                f"下次 {format_shanghai_hhmmss(idle_chest.next_due_at_ms)}"
                if idle_chest.next_due_at_ms
                else (idle_chest.skipped_reason or "待巡检")
            )
        )
    else:
        idle_label = "待巡检"

    claimed_items: list[dict[str, Any]] = []
    if idle_chest and idle_chest.claimed:
        claimed_items.append({"name": "挂机宝箱", "count": 1})
    if evening and evening.claimed:
        if evening.daily_tasks_claimed > 0:
            claimed_items.append({"name": "日常任务", "count": evening.daily_tasks_claimed})
        if evening.activity_chests_claimed > 0:
            claimed_items.append({"name": "活跃宝箱", "count": evening.activity_chests_claimed})
        if evening.growth_tasks_claimed > 0:
            claimed_items.append({"name": "成长任务", "count": evening.growth_tasks_claimed})
    redeemed_now = (
        sum(1 for a in redeem.attempts if a.status == "redeemed") if redeem else 0
    )
    if redeemed_now > 0:
        claimed_items.append({"name": "游戏兑换码", "count": redeemed_now})
    total_claimed_count = sum(int(it["count"]) for it in claimed_items)

    tables: list[dict[str, Any]] = []
    if redeem and redeem.attempts:
        tables.append(
            {
                "id": "real_redeem_attempts",
                "label": "本轮游戏兑换码核销回执",
                "columns": [
                    {"key": "code", "label": "兑换码"},
                    {"key": "status", "label": "核销状态"},
                    {"key": "message", "label": "实机回执"},
                ],
                "rows": [
                    {
                        "code": att.code,
                        "status": _REDEEM_STATUS_LABELS.get(att.status, att.status),
                        "message": att.message or "--",
                    }
                    for att in redeem.attempts
                ],
            }
        )
    elif pending_redeem_codes:
        tables.append(
            {
                "id": "real_redeem_pending",
                "label": "待实机核销游戏兑换码",
                "columns": [
                    {"key": "code", "label": "兑换码"},
                    {"key": "status", "label": "状态"},
                    {"key": "note", "label": "备注"},
                ],
                "rows": [
                    {
                        "code": str(item.get("code", "")),
                        "status": "待核销",
                        "note": str(item.get("note", "") or "--"),
                    }
                    for item in pending_redeem_codes
                ],
            }
        )

    kv_list = [
        {"label": "挂机宝箱状态", "value": idle_label},
        {"label": "20:00 晚间任务领奖", "value": "今日已领" if evening_claimed else "待 20:00 触发"},
        {"label": "待核销兑换码", "value": f"{len(pending_redeem_codes)} 条"},
    ]

    layout: dict[str, Any] = {
        "schemaVersion": 2,
        "timeline": True,
        "headerStats": [
            {"label": "挂机宝箱", "value": idle_label},
            {
                "label": "晚间任务",
                "value": "今日已领" if evening_claimed else "待 20:00",
                "color": "green" if evening_claimed else "blue",
            },
            {"label": "待兑口令", "value": len(pending_redeem_codes), "color": "blue"},
        ],
        "overview": {
            "schemaVersion": 1,
            "kind": "welfare",
            "todayTotals": {
                "day": format_shanghai_day(now_ms),
                "updatedAt": now_ms,
                "count": total_claimed_count,
                "observed": s6 is not None,
                "items": claimed_items,
            },
        },
        "kvList": kv_list,
    }
    if tables:
        layout["tables"] = tables
    _attach_alert(layout, _build_degradation_alert(degradation, "福利"))

    return {
        "updatedAt": now_ms,
        "latest": {
            "ts": now_ms,
            "status": "success" if total_claimed_count > 0 else "info",
            "title": (
                f"福利与兑换码巡检完成（本轮入账 {total_claimed_count} 项）"
                if s6 is not None
                else "免费奖励与游戏兑换码子模块已接入"
            ),
            "desc": f"挂机宝箱：{idle_label} · 晚间任务：{'已领' if evening_claimed else '待 20:00'} · 待兑口令：{len(pending_redeem_codes)} 条",
        },
        "layout": layout,
    }


def build_native_10_modules_snapshot(
    *,
    projection: SchedulingProjection,
    projection_summary: Mapping[str, Any],
    desired_config: Mapping[str, Any],
    epoch: str,
    config_revision: int,
    projection_version: int,
    run_status: str,
    now_ms: int,
    window_title: str,
    pending_redeem_codes: Sequence[Mapping[str, Any]],
    observation: RealObservationState,
    degradation: EpochDegradationRegistry | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    runtime_state: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """一次性生成全部 10 张已实现模块的原生 LogModuleCard 快照载荷（零 layout.metrics，零 unimplemented 键）。"""
    return {
        "登录与连接": build_card_island_basic(
            desired_config=desired_config,
            epoch=epoch,
            config_revision=config_revision,
            projection_version=projection_version,
            run_status=run_status,
            now_ms=now_ms,
            window_title=window_title,
            observation=observation,
            degradation=degradation,
            runtime_state=runtime_state,
        ),
        "资源": build_card_island_gather(
            projection=projection,
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
        ),
        "建筑": build_card_island_building(
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
        ),
        "工厂": build_card_island_factory(
            projection=projection,
            projection_summary=projection_summary,
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
        ),
        "农田": build_card_island_farm(
            projection=projection,
            projection_summary=projection_summary,
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
            runtime_state=runtime_state,
        ),
        "居民需求": build_card_island_resident(
            projection=projection,
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
            daily_ledger=daily_ledger,
        ),
        "贸易港口": build_card_island_cargo(
            projection=projection,
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
            daily_ledger=daily_ledger,
        ),
        "联盟": build_card_guild_order(
            projection=projection,
            projection_summary=projection_summary,
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
            daily_ledger=daily_ledger,
        ),
        "试炼副本": build_card_battle_trial(
            now_ms=now_ms,
            observation=observation,
            degradation=degradation,
            daily_ledger=daily_ledger,
        ),
        "福利": build_card_welfare_daily(
            now_ms=now_ms,
            pending_redeem_codes=pending_redeem_codes,
            observation=observation,
            degradation=degradation,
            daily_ledger=daily_ledger,
        ),
    }


def build_real_role_card(
    *,
    account_row: Mapping[str, Any] | None,
    now_ms: int,
    window_title: str,
    config_revision: int,
    run_status: str,
    observation: RealObservationState,
    daily_ledger: Mapping[str, Any] | None = None,
    projection: SchedulingProjection | None = None,
) -> dict[str, Any]:
    """仅填充实机可观测字段的 role_card；未实现域严格固定为 '--' / 0 / '仅同步已实现模块'。"""
    server_name = str((account_row or {}).get("serverName", "") or "") or "S1"
    status_label = REAL_STATUS_LABELS.get(run_status, run_status)
    tb = observation.top_bar

    guild_orders_today = int((daily_ledger or {}).get("guildOrdersCompleted", 0))
    if observation.stage2 is not None:
        s5_guild = 1 if (observation.stage5 and observation.stage5.guild_submitted) else 0
        guild_orders_today = max(
            guild_orders_today,
            observation.stage2.guild.orders_completed_today + s5_guild,
        )

    cargo_loads_today = int((daily_ledger or {}).get("cargoLoadsCompleted", 0))
    if observation.stage2 is not None:
        s5_crates = observation.stage5.trade_crates_loaded if observation.stage5 else 0
        cargo_loads_today = max(
            cargo_loads_today,
            observation.stage2.trade.daily_loads_used + s5_crates,
        )
    if observation.stage2 is not None or cargo_loads_today > 0:
        limit = projection.trade.daily_load_limit if projection else 0
        cargo_text = (
            f"今日装货 {cargo_loads_today}/{limit}"
            if limit > 0
            else f"今日装货 {cargo_loads_today} 次"
        )
    else:
        cargo_text = "--"

    return {
        "level": int(tb.level) if (tb is not None and tb.level is not None) else 0,
        "powerText": (tb.power_text if (tb and tb.power_text) else "--"),
        "diamondText": (tb.diamond_text if (tb and tb.diamond_text) else "--"),
        "goldText": (tb.gold_text if (tb and tb.gold_text) else "--"),
        "guildName": "--",
        "arenaRank": "--",
        "leagueRankText": "--",
        "leagueScoreText": "--",
        "leagueDanText": "--",
        "cargoRemainingText": cargo_text,
        "worldBossText": "--",
        "guildAidTimes": 0,
        "guildOrderTimes": guild_orders_today,
        "season": server_name,
        "seasonRemainingText": "仅同步已实现模块",
        "chipMineText": f"{window_title or '本机真实视觉引擎'} · {status_label}",
        "updatedAtText": format_shanghai_datetime(now_ms),
        "configRevision": int(config_revision),
    }


# ---------------------------------------------------------------------------
# Per-Stage Business Aggregated Event Builders (<= 1 Event per Stage, 10 Modules)
# ---------------------------------------------------------------------------


def build_stage0_event(stage0: Stage0Result, *, now_ms: int) -> dict[str, Any] | None:
    cal = stage0.calibration
    if not (cal.calibrated and not cal.from_cache):
        return None
    return {
        "ts": now_ms,
        "module": "登录与连接",
        "status": "info",
        "title": f"完成当日固定减时校准（-{cal.total_fixed_reduction_secs}s）",
        "desc": (
            f"指挥中心 -{cal.command_center_secs}s + 藏品 -{cal.collection_secs}s，"
            f"预判秒产 {len(cal.effective_instant_items)} 项。"
        ),
        "meta": {
            "stage": "stage0",
            "dayKey": cal.day_key,
            "totalFixedReductionSecs": cal.total_fixed_reduction_secs,
            "predictedInstantCount": len(cal.effective_instant_items),
        },
    }


def build_stage1_event(stage1: Stage1Result, *, now_ms: int) -> dict[str, Any] | None:
    claimed_factories = [
        name for name, snap in stage1.factories.items() if snap.claimed_finished
    ]
    harvested = stage1.farm.harvested_plots
    collector_claimed = stage1.collector.claimed
    if not (claimed_factories or harvested > 0 or collector_claimed):
        return None

    parts: list[str] = []
    if harvested > 0:
        parts.append(f"农田收割 {harvested} 块")
    if claimed_factories:
        parts.append(f"工厂收货 {len(claimed_factories)} 座（{'、'.join(claimed_factories[:4])}）")
    if collector_claimed:
        parts.append("海湾资源收集器已收取")

    if claimed_factories:
        module = "工厂"
    elif harvested > 0:
        module = "农田"
    else:
        module = "建筑"

    return {
        "ts": now_ms,
        "module": module,
        "status": "success",
        "title": "阶段 1 收货建账完成",
        "desc": " · ".join(parts),
        "meta": {
            "stage": "stage1",
            "harvestedPlots": harvested,
            "claimedFactories": claimed_factories,
            "collectorClaimed": collector_claimed,
            "visitedBuildings": list(stage1.visited_buildings),
        },
    }


def build_stage2_event(stage2: Stage2Result, *, now_ms: int) -> dict[str, Any] | None:
    trade_loaded = stage2.trade.crates_loaded_now
    guild_sub = stage2.guild.submitted_now
    res_sub = stage2.resident.submitted_count
    if not (trade_loaded > 0 or guild_sub or res_sub > 0):
        return None

    parts: list[str] = []
    if trade_loaded > 0:
        parts.append(f"贸易装船 {trade_loaded} 箱")
    if guild_sub:
        parts.append(f"联盟募兵提交 1 次（今日 {stage2.guild.orders_completed_today} 次）")
    if res_sub > 0:
        parts.append(f"居民订单交付 {res_sub} 单")

    if trade_loaded > 0:
        module = "贸易港口"
    elif guild_sub:
        module = "联盟"
    else:
        module = "居民需求"

    return {
        "ts": now_ms,
        "module": module,
        "status": "success",
        "title": "阶段 2 订单履约与库存预留完成",
        "desc": " · ".join(parts),
        "meta": {
            "stage": "stage2",
            "tradeCratesLoaded": trade_loaded,
            "guildSubmitted": guild_sub,
            "residentSubmitted": res_sub,
            "reservedItems": dict(stage2.total_reserved),
        },
    }


def build_stage3_event(stage3: Stage3Result, *, now_ms: int) -> dict[str, Any] | None:
    if not stage3.scenes_entered:
        return None
    gained_desc = (
        "、".join(f"{k}+{v}" for k, v in stage3.gained_materials.items() if v > 0)
        or "已按自动模式完成补采"
    )
    return {
        "ts": now_ms,
        "module": "资源",
        "status": "success",
        "title": f"阶段 3 基础原料补采完成（{'、'.join(stage3.scenes_entered)}）",
        "desc": f"补采成果：{gained_desc}",
        "meta": {
            "stage": "stage3",
            "scenesEntered": list(stage3.scenes_entered),
            "gained": dict(stage3.gained_materials),
        },
    }


def build_stage4_event(stage4: Stage4Result, *, now_ms: int) -> dict[str, Any] | None:
    planted = len(stage4.farm.planted_records)
    instant_total = sum(stage4.instant_crafted_totals.values())
    long_total = sum(stage4.long_queued_totals.values())
    if not (planted > 0 or instant_total > 0 or long_total > 0):
        return None

    parts: list[str] = []
    if planted > 0:
        parts.append(f"农田补种 {planted} 块")
    if instant_total > 0:
        parts.append(f"原地连搓秒产 {instant_total} 件")
    if long_total > 0:
        parts.append(f"长耗时入队 {long_total} 槽")

    module = "工厂" if (instant_total > 0 or long_total > 0) else "农田"
    return {
        "ts": now_ms,
        "module": module,
        "status": "success",
        "title": "阶段 4 农田补种与工厂排产完成",
        "desc": " · ".join(parts),
        "meta": {
            "stage": "stage4",
            "plantedPlots": planted,
            "instantCrafted": dict(stage4.instant_crafted_totals),
            "longQueued": dict(stage4.long_queued_totals),
        },
    }


def build_stage5_event(stage5: Stage5BacktrackResult, *, now_ms: int) -> dict[str, Any] | None:
    if not stage5.triggered or not (stage5.trade_crates_loaded > 0 or stage5.guild_submitted):
        return None
    parts: list[str] = []
    if stage5.trade_crates_loaded > 0:
        parts.append(f"回头发船装货 {stage5.trade_crates_loaded} 箱")
    if stage5.guild_submitted:
        parts.append("回头提交联盟募兵 1 次")
    module = "贸易港口" if stage5.trade_crates_loaded > 0 else "联盟"
    return {
        "ts": now_ms,
        "module": module,
        "status": "success",
        "title": "阶段 5 轻量回头交单完成",
        "desc": " · ".join(parts),
        "meta": {
            "stage": "stage5",
            "tradeCratesLoaded": stage5.trade_crates_loaded,
            "tradeBerthsCompleted": list(stage5.trade_berths_completed),
            "guildSubmitted": stage5.guild_submitted,
        },
    }


def build_stage6_event(stage6: Stage6Result, *, now_ms: int) -> dict[str, Any] | None:
    parts: list[str] = []
    if stage6.floaters.floaters_clicked > 0:
        parts.append(f"打捞外海漂浮物 {stage6.floaters.floaters_clicked} 个")
    if stage6.idle_chest.claimed:
        parts.append("收取挂机宝箱")
    if stage6.facility_bubbles.claimed:
        parts.append("收取训练营/冶炼厂气泡")
    if stage6.trials.total_sweeps_done > 0:
        parts.append(f"免费试炼扫荡 {stage6.trials.total_sweeps_done} 次")
    if stage6.evening_tasks.claimed:
        parts.append("领取 20:00 日常与成长任务")
    if stage6.redeem_codes.attempted_count > 0:
        redeemed = sum(1 for a in stage6.redeem_codes.attempts if a.status == "redeemed")
        parts.append(
            f"核销兑换码 {stage6.redeem_codes.attempted_count} 条（成功 {redeemed} 条）"
        )
    if not parts:
        return None

    if (
        stage6.redeem_codes.attempted_count > 0
        or stage6.evening_tasks.claimed
        or stage6.idle_chest.claimed
    ):
        module = "福利"
    elif stage6.trials.total_sweeps_done > 0:
        module = "试炼副本"
    elif stage6.facility_bubbles.claimed:
        module = "建筑"
    else:
        module = "资源"

    return {
        "ts": now_ms,
        "module": module,
        "status": "success",
        "title": "阶段 6 低频日常与兑换码收尾完成",
        "desc": " · ".join(parts),
        "meta": {
            "stage": "stage6",
            "floatersClicked": stage6.floaters.floaters_clicked,
            "idleChestClaimed": stage6.idle_chest.claimed,
            "facilityBubblesClaimed": stage6.facility_bubbles.claimed,
            "trialSweeps": stage6.trials.total_sweeps_done,
            "eveningTasksClaimed": stage6.evening_tasks.claimed,
            "redeemAttempted": stage6.redeem_codes.attempted_count,
        },
    }


def build_stage_aggregated_events(
    cycle: FullCycleResult, *, now_ms: int
) -> list[dict[str, Any]]:
    """从单轮 FullCycleResult 生成全部产生实际动作的阶段聚合事件（每阶段至多 1 条，module 严限 10 类）。"""
    candidates = [
        build_stage0_event(cycle.stages_0_to_2.stage0, now_ms=now_ms),
        build_stage1_event(cycle.stages_0_to_2.stage1, now_ms=now_ms),
        build_stage2_event(cycle.stages_0_to_2.stage2, now_ms=now_ms),
        build_stage3_event(cycle.stages_3_to_6.stage3, now_ms=now_ms),
        build_stage4_event(cycle.stages_3_to_6.stage4, now_ms=now_ms),
        build_stage5_event(cycle.stages_3_to_6.stage5, now_ms=now_ms),
        build_stage6_event(cycle.stages_3_to_6.stage6, now_ms=now_ms),
    ]
    return [ev for ev in candidates if ev is not None]


__all__ = [
    "CONNECTED_10_CARD_MODULES",
    "COOLDOWN_TIER_LABELS",
    "REAL_STATUS_LABELS",
    "RealObservationState",
    "build_native_10_modules_snapshot",
    "build_real_role_card",
    "build_stage0_event",
    "build_stage1_event",
    "build_stage2_event",
    "build_stage3_event",
    "build_stage4_event",
    "build_stage5_event",
    "build_stage6_event",
    "build_stage_aggregated_events",
    "format_shanghai_hhmmss",
    "next_hosting_window_open_ms",
]
