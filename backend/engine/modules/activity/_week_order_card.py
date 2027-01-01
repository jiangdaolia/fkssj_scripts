"""「活动」复合卡片的「不差钱商人」区块贡献构建器与结构化运行结果类型（#314）。

职责：
- 定义 `ACTIVITY_CARD_NAME = "活动"`、冷却键常量与 `WeekOrderRunResult` 结构化回执；
- 产出原生 `CardContribution`，向「活动」复合卡片贡献独立的「不差钱商人」section，
  清晰呈现外圈 `done/total`、中心大奖状态、活动剩余倒计时、缺料明细或高优礼让 / 休眠摘要；
- 严禁伪造 `refreshAt`。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.shared.time_utils import SHANGHAI_TZ, format_shanghai_hhmmss

ACTIVITY_CARD_NAME: str = "活动"
WEEK_ORDER_MODULE_ID: str = "activity.weekOrder"
WEEK_ORDER_TASK_ID: str = "activity.weekOrder:deliver"

WEEK_ORDER_COOLDOWN_KEY: str = "deliver_next_due_at"
WEEK_ORDER_COOLDOWN_KIND_KEY: str = "deliver_cooldown_kind"
WEEK_ORDER_COOLDOWN_KIND_INACTIVE: int = 1
WEEK_ORDER_COOLDOWN_KIND_COMPLETED: int = 2

WEEK_ORDER_INACTIVE_SLEEP_MS: int = 6 * 3600 * 1000
WEEK_ORDER_COMPLETED_BUFFER_MS: int = 5 * 60 * 1000
WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS: int = 12 * 3600 * 1000

WEEK_ORDER_RUNTIME_SNAPSHOT_KEY: str = "activityWeekOrderSnapshot"


@dataclass
class WeekOrderRunResult:
    """不差钱商人单次巡检的结构化执行回执。"""

    enabled: bool = False
    verified: bool = True
    event_open: bool = True
    orders_done: int | None = None
    orders_total: int | None = None
    remaining_seconds: int | None = None
    remaining_text: str = ""
    submitted_count: int = 0
    grand_prize_claimed: bool = False
    grand_prize_claimed_now: bool = False
    grand_prize_claimable: bool = False
    skip_animation_checked: bool = False
    missing_deficits: dict[str, int] = field(default_factory=dict)
    table_demands: dict[str, int] = field(default_factory=dict)
    yielded_to_higher_priority: bool = False
    yielding_sources: tuple[str, ...] = ()
    preempted: bool = False
    cooldown_kind: str = ""
    next_due_at_ms: int | None = None
    skipped_reason: str = ""
    error_reason: str = ""
    notes: tuple[str, ...] = ()

    @property
    def is_outer_complete(self) -> bool:
        return (
            self.orders_done is not None
            and self.orders_total is not None
            and self.orders_total > 0
            and self.orders_done >= self.orders_total
        )

    def to_snapshot_dict(self) -> dict[str, Any]:
        return {
            "eventOpen": bool(self.event_open),
            "ordersDone": self.orders_done,
            "ordersTotal": self.orders_total,
            "remainingSeconds": self.remaining_seconds,
            "remainingText": self.remaining_text,
            "submittedCount": int(self.submitted_count),
            "grandPrizeClaimed": bool(self.grand_prize_claimed),
            "grandPrizeClaimable": bool(self.grand_prize_claimable),
            "missingDeficits": dict(self.missing_deficits),
            "yieldedToHigherPriority": bool(self.yielded_to_higher_priority),
            "yieldingSources": list(self.yielding_sources),
            "cooldownKind": self.cooldown_kind,
            "nextDueAtMs": self.next_due_at_ms,
            "skippedReason": self.skipped_reason,
            "errorReason": self.error_reason,
        }


def _parse_positive_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def read_week_order_stored_cooldown(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = WEEK_ORDER_MODULE_ID,
    module_cooldowns: Mapping[str, int] | None = None,
) -> tuple[int | None, int | None]:
    """从持久化 runtime_state 读取 `(next_due_at_ms, cooldown_kind_code)`。

    同时兼容 `runtime_state["cooldowns"]["activity.weekOrder:..."]` 与
    `runtime_state["moduleCooldowns"]["activity.weekOrder"][...]`。
    """
    due_ms: int | None = None
    kind_code: int | None = None

    if isinstance(module_cooldowns, Mapping):
        due_ms = _parse_positive_int(module_cooldowns.get(WEEK_ORDER_COOLDOWN_KEY))
        kind_code = _parse_positive_int(module_cooldowns.get(WEEK_ORDER_COOLDOWN_KIND_KEY))

    if isinstance(runtime_state, Mapping):
        cooldowns = runtime_state.get("cooldowns")
        if isinstance(cooldowns, Mapping):
            if due_ms is None:
                due_ms = _parse_positive_int(
                    cooldowns.get(f"{module_id}:{WEEK_ORDER_COOLDOWN_KEY}")
                )
            if kind_code is None:
                kind_code = _parse_positive_int(
                    cooldowns.get(f"{module_id}:{WEEK_ORDER_COOLDOWN_KIND_KEY}")
                )
        raw_mod_cds = runtime_state.get("moduleCooldowns")
        if isinstance(raw_mod_cds, Mapping):
            mod_map = raw_mod_cds.get(module_id)
            if isinstance(mod_map, Mapping):
                if due_ms is None:
                    due_ms = _parse_positive_int(mod_map.get(WEEK_ORDER_COOLDOWN_KEY))
                if kind_code is None:
                    kind_code = _parse_positive_int(
                        mod_map.get(WEEK_ORDER_COOLDOWN_KIND_KEY)
                    )

    return due_ms, kind_code


def _format_wake_time(ts_ms: int | None, *, now_ms: int) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    now_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    if dt.date() == now_dt.date():
        return format_shanghai_hhmmss(ts_ms)
    return dt.strftime("%m-%d %H:%M")


def format_week_order_remaining(
    remaining_seconds: int | None,
    remaining_text: str = "",
) -> str:
    """将活动剩余倒计时格式化为易读中文摘要。"""
    if remaining_seconds is not None and remaining_seconds > 0:
        total = int(remaining_seconds)
        days, rem = divmod(total, 86400)
        hours, rem = divmod(rem, 3600)
        minutes, seconds = divmod(rem, 60)
        if days > 0:
            return f"{days}天{hours}小时" if hours > 0 else f"{days}天"
        if hours > 0:
            return f"{hours}小时{minutes}分" if minutes > 0 else f"{hours}小时"
        if minutes > 0:
            return f"{minutes}分{seconds}秒" if seconds > 0 else f"{minutes}分"
        return f"{seconds}秒"
    clean_text = str(remaining_text or "").strip()
    return clean_text or "--"


def _format_deficits(deficits: Mapping[str, int]) -> str:
    if not deficits:
        return ""
    return "、".join(f"{name}×{int(qty)}" for name, qty in deficits.items() if int(qty) > 0)


def _format_grand_prize_label(
    *,
    event_open: bool,
    claimed: bool,
    claimable: bool,
    orders_done: int | None,
    orders_total: int | None,
) -> str:
    if not event_open:
        return "未开放"
    if claimed:
        return "已领取"
    if claimable or (
        orders_done is not None
        and orders_total is not None
        and orders_total > 0
        and orders_done >= orders_total
    ):
        return "待领取"
    if orders_done is not None and orders_total is not None:
        return "未解锁"
    return "--"


def build_week_order_card(
    ctx: CycleContext,
    *,
    module_id: str = WEEK_ORDER_MODULE_ID,
    result: WeekOrderRunResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """构建「不差钱商人」对「活动」复合卡片的原生 `CardContribution`（严禁伪造 `refreshAt`）。"""
    raw_snap = ctx.runtime_state.get(WEEK_ORDER_RUNTIME_SNAPSHOT_KEY)
    snap = dict(raw_snap) if isinstance(raw_snap, Mapping) else {}
    stored_due_ms, stored_kind_code = read_week_order_stored_cooldown(
        ctx.runtime_state, module_id=module_id
    )

    if not enabled:
        desc = "可在「活动 › 不差钱商人」开启自动完成订单（严守零钻石红线）"
        return CardContribution(
            card_name=ACTIVITY_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": "不差钱商人未开启",
                "desc": desc,
            },
            header_stats=[
                {"label": "不差钱商人", "value": "已关闭", "color": "gray"},
            ],
            kv_list=[
                {"label": "不差钱商人", "value": "已关闭"},
            ],
            sections=[
                {
                    "id": "activity_week_order",
                    "title": "不差钱商人",
                    "status": "已关闭",
                    "summary": desc,
                    "items": [
                        {"label": "开关状态", "value": "已关闭"},
                    ],
                }
            ],
            meta={
                "weekOrderEnabled": False,
            },
        )

    next_due_ms = (
        result.next_due_at_ms
        if (result is not None and result.next_due_at_ms is not None)
        else stored_due_ms
    )
    in_cooldown = next_due_ms is not None and now_ms < next_due_ms

    event_open = (
        result.event_open
        if result is not None
        else (
            False
            if (in_cooldown and stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_INACTIVE)
            else bool(snap.get("eventOpen", True))
        )
    )
    orders_done = (
        result.orders_done if result is not None else snap.get("ordersDone")
    )
    orders_total = (
        result.orders_total if result is not None else snap.get("ordersTotal")
    )
    remaining_seconds = (
        result.remaining_seconds
        if result is not None
        else snap.get("remainingSeconds")
    )
    remaining_text = (
        result.remaining_text
        if result is not None
        else str(snap.get("remainingText") or "")
    )
    grand_claimed = (
        result.grand_prize_claimed
        if result is not None
        else bool(
            snap.get("grandPrizeClaimed", False)
            or (in_cooldown and stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_COMPLETED)
        )
    )
    grand_claimable = (
        result.grand_prize_claimable
        if result is not None
        else bool(snap.get("grandPrizeClaimable", False))
    )
    missing_deficits: dict[str, int] = (
        dict(result.missing_deficits)
        if result is not None
        else (
            {str(k): int(v) for k, v in snap.get("missingDeficits", {}).items()}
            if isinstance(snap.get("missingDeficits"), Mapping)
            else {}
        )
    )
    yielded = (
        result.yielded_to_higher_priority
        if result is not None
        else bool(snap.get("yieldedToHigherPriority", False))
    )
    yielding_sources: tuple[str, ...] = (
        tuple(result.yielding_sources)
        if result is not None
        else tuple(str(x) for x in (snap.get("yieldingSources") or ()) if str(x))
    )
    submitted_count = result.submitted_count if result is not None else 0

    progress_label = (
        f"{orders_done}/{orders_total}"
        if (orders_done is not None and orders_total is not None)
        else ("未开放" if not event_open else "--")
    )
    remaining_label = (
        "未开放"
        if not event_open
        else format_week_order_remaining(remaining_seconds, remaining_text)
    )
    grand_prize_label = _format_grand_prize_label(
        event_open=event_open,
        claimed=grand_claimed,
        claimable=grand_claimable,
        orders_done=orders_done,
        orders_total=orders_total,
    )
    wake_label = _format_wake_time(next_due_ms, now_ms=now_ms)
    deficit_text = _format_deficits(missing_deficits)

    is_round_complete = bool(
        (
            orders_done is not None
            and orders_total is not None
            and orders_total > 0
            and orders_done >= orders_total
            and grand_claimed
        )
        or (
            result is None
            and in_cooldown
            and stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_COMPLETED
        )
    )

    if result is not None and (not result.verified or result.error_reason):
        status = "warning"
        section_status = "巡检异常"
        title = "不差钱商人巡检异常"
        desc = result.error_reason or result.skipped_reason or "界面验真或缺料解析异常，已局部降级"
    elif not event_open or (
        result is None and in_cooldown and stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_INACTIVE
    ):
        status = "waiting"
        section_status = "非活动期休眠"
        title = "不差钱商人当前未开放（6 小时休眠）"
        desc = (
            f"基地右侧活动栏未发现入口，已清需求表并休眠至 {wake_label}"
            if next_due_ms
            else "基地右侧活动栏未发现入口，6 小时后复检"
        )
    elif is_round_complete:
        status = "success" if (submitted_count > 0 or (result and result.grand_prize_claimed_now)) else "info"
        section_status = "本轮已完成"
        title = f"不差钱商人本轮已完成（{progress_label}，中心大奖已领取）"
        desc = (
            f"已清空模块需求表，休眠至 {wake_label}"
            if next_due_ms
            else "外圈订单与中心大奖均已完成"
        )
    elif yielded:
        status = "success" if submitted_count > 0 else "waiting"
        section_status = "高优需求礼让"
        src_hint = "、".join(yielding_sources) if yielding_sources else "高优模块"
        title = (
            f"不差钱商人交单 {submitted_count} 单后礼让高优需求（{progress_label}）"
            if submitted_count > 0
            else f"不差钱商人高优需求保守礼让（{progress_label}）"
        )
        desc = f"存在活跃高优需求（{src_hint}），保留物资待 {wake_label} 重检"
    elif missing_deficits:
        status = "success" if submitted_count > 0 else "waiting"
        section_status = "缺料待产"
        title = (
            f"不差钱商人本轮交单 {submitted_count} 单，当前缺料（{progress_label}）"
            if submitted_count > 0
            else f"不差钱商人缺料已登记模块需求表（{progress_label}）"
        )
        desc = f"缺料：{deficit_text} · 下次重检 {wake_label}"
    elif result is not None and result.preempted:
        status = "success" if submitted_count > 0 else "info"
        section_status = "软抢占让出"
        title = (
            f"不差钱商人交单 {submitted_count} 单后响应软抢占（{progress_label}）"
            if submitted_count > 0
            else f"不差钱商人响应软抢占（{progress_label}）"
        )
        desc = "已安全撤回干净主界面，待高优任务完成后续跑"
    elif submitted_count > 0 or (result is not None and result.grand_prize_claimed_now):
        status = "success"
        section_status = "已交付"
        title = f"不差钱商人本轮交付 {submitted_count} 单（{progress_label}）"
        desc = f"中心大奖：{grand_prize_label} · 剩余时间：{remaining_label}"
    elif in_cooldown:
        status = "waiting"
        section_status = "冷却中"
        title = f"不差钱商人冷却中，下次复检 {wake_label}"
        desc = f"外圈进度 {progress_label} · 中心大奖 {grand_prize_label}"
    else:
        status = "info"
        section_status = "待巡检"
        title = "不差钱商人待巡检"
        desc = f"外圈进度 {progress_label} · 剩余时间 {remaining_label}"

    kv_list: list[dict[str, str]] = [
        {"label": "不差钱商人", "value": section_status},
        {"label": "外圈进度", "value": progress_label},
        {"label": "中心大奖", "value": grand_prize_label},
        {"label": "活动剩余", "value": remaining_label},
    ]
    if deficit_text:
        kv_list.append({"label": "缺料明细", "value": deficit_text})
    if yielded:
        kv_list.append(
            {
                "label": "高优礼让",
                "value": "、".join(yielding_sources) if yielding_sources else "高优需求活跃",
            }
        )
    if next_due_ms:
        kv_list.append({"label": "下次复检", "value": wake_label})

    section_items: list[dict[str, str]] = [
        {"label": "外圈订单", "value": progress_label},
        {"label": "中心大奖", "value": grand_prize_label},
        {"label": "剩余时间", "value": remaining_label},
    ]
    if submitted_count > 0:
        section_items.append({"label": "本轮交单", "value": f"{submitted_count} 单"})
    if deficit_text:
        section_items.append({"label": "当前缺料", "value": deficit_text})
    if yielded:
        section_items.append(
            {
                "label": "礼让来源",
                "value": "、".join(yielding_sources) if yielding_sources else "高优需求",
            }
        )
    if next_due_ms:
        section_items.append({"label": "下次复检", "value": wake_label})

    progress_color = (
        "green"
        if (is_round_complete or submitted_count > 0)
        else ("amber" if status == "warning" else "blue")
    )

    return CardContribution(
        card_name=ACTIVITY_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": status,
            "title": title,
            "desc": desc,
        },
        header_stats=[
            {"label": "不差钱商人", "value": progress_label, "color": progress_color},
            {
                "label": "中心大奖",
                "value": grand_prize_label,
                "color": "green" if grand_claimed else "gray",
            },
            {"label": "活动剩余", "value": remaining_label},
        ],
        kv_list=kv_list,
        sections=[
            {
                "id": "activity_week_order",
                "title": "不差钱商人",
                "status": section_status,
                "summary": desc,
                "eventOpen": bool(event_open),
                "progress": progress_label,
                "ordersDone": orders_done,
                "ordersTotal": orders_total,
                "grandPrize": grand_prize_label,
                "grandPrizeClaimed": bool(grand_claimed),
                "remainingText": remaining_label,
                "missingDeficits": dict(missing_deficits),
                "yieldedToHigherPriority": bool(yielded),
                "items": section_items,
            }
        ],
        meta={
            "weekOrderEnabled": True,
            "weekOrderEventOpen": bool(event_open),
            "weekOrderNextDueAtMs": next_due_ms,
            "weekOrderCooldownKind": (
                result.cooldown_kind
                if (result is not None and result.cooldown_kind)
                else (
                    "inactive"
                    if stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_INACTIVE
                    else (
                        "completed"
                        if stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_COMPLETED
                        else ""
                    )
                )
            ),
        },
    )


__all__ = [
    "ACTIVITY_CARD_NAME",
    "WEEK_ORDER_COOLDOWN_KEY",
    "WEEK_ORDER_COOLDOWN_KIND_COMPLETED",
    "WEEK_ORDER_COOLDOWN_KIND_INACTIVE",
    "WEEK_ORDER_COOLDOWN_KIND_KEY",
    "WEEK_ORDER_COMPLETED_BUFFER_MS",
    "WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS",
    "WEEK_ORDER_INACTIVE_SLEEP_MS",
    "WEEK_ORDER_MODULE_ID",
    "WEEK_ORDER_RUNTIME_SNAPSHOT_KEY",
    "WEEK_ORDER_TASK_ID",
    "WeekOrderRunResult",
    "build_week_order_card",
    "format_week_order_remaining",
    "read_week_order_stored_cooldown",
]
