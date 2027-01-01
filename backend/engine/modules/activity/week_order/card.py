"""「活动」复合卡片的「不差钱商人」区块贡献构建器（Layer 3）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.time_utils import SHANGHAI_TZ, format_shanghai_hhmmss

from .layout import (
    ACTIVITY_CARD_NAME,
    WEEK_ORDER_COMPLETED_BUFFER_MS,
    WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS,
    WEEK_ORDER_COOLDOWN_KEY,
    WEEK_ORDER_COOLDOWN_KIND_COMPLETED,
    WEEK_ORDER_COOLDOWN_KIND_INACTIVE,
    WEEK_ORDER_COOLDOWN_KIND_KEY,
    WEEK_ORDER_INACTIVE_SLEEP_MS,
    WEEK_ORDER_MODULE_ID,
    WEEK_ORDER_RUNTIME_SNAPSHOT_KEY,
    WEEK_ORDER_TASK_ID,
    WeekOrderRunResult,
)
from .state import read_week_order_stored_cooldown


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


@dataclass(frozen=True)
class _ResolvedCardView:
    next_due_ms: int | None
    in_cooldown: bool
    stored_kind_code: int | None
    event_open: bool
    orders_done: int | None
    orders_total: int | None
    grand_claimed: bool
    missing_deficits: dict[str, int]
    yielded: bool
    yielding_sources: tuple[str, ...]
    submitted_count: int
    progress_label: str
    remaining_label: str
    grand_prize_label: str
    wake_label: str
    deficit_text: str
    is_round_complete: bool


def _resolve_card_view(
    ctx: CycleContext,
    *,
    module_id: str,
    result: WeekOrderRunResult | None,
    now_ms: int,
) -> _ResolvedCardView:
    raw_snap = ctx.runtime_state.get(WEEK_ORDER_RUNTIME_SNAPSHOT_KEY)
    snap = dict(raw_snap) if isinstance(raw_snap, Mapping) else {}
    stored_due_ms, stored_kind_code = read_week_order_stored_cooldown(
        ctx.runtime_state, module_id=module_id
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
    orders_done = result.orders_done if result is not None else snap.get("ordersDone")
    orders_total = result.orders_total if result is not None else snap.get("ordersTotal")
    remaining_seconds = (
        result.remaining_seconds if result is not None else snap.get("remainingSeconds")
    )
    remaining_text = (
        result.remaining_text if result is not None else str(snap.get("remainingText") or "")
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
    return _ResolvedCardView(
        next_due_ms=next_due_ms,
        in_cooldown=in_cooldown,
        stored_kind_code=stored_kind_code,
        event_open=event_open,
        orders_done=orders_done,
        orders_total=orders_total,
        grand_claimed=grand_claimed,
        missing_deficits=missing_deficits,
        yielded=yielded,
        yielding_sources=yielding_sources,
        submitted_count=submitted_count,
        progress_label=progress_label,
        remaining_label=remaining_label,
        grand_prize_label=grand_prize_label,
        wake_label=wake_label,
        deficit_text=deficit_text,
        is_round_complete=is_round_complete,
    )


def _resolve_status_copy(
    view: _ResolvedCardView,
    result: WeekOrderRunResult | None,
) -> tuple[str, str, str, str]:
    """根据当前视图与执行回执计算 `(status, section_status, title, desc)`。"""
    if result is not None and (not result.verified or result.error_reason):
        return (
            "warning",
            "巡检异常",
            "不差钱商人巡检异常",
            result.error_reason or result.skipped_reason or "界面验真或缺料解析异常，已局部降级",
        )
    if not view.event_open or (
        result is None
        and view.in_cooldown
        and view.stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_INACTIVE
    ):
        return (
            "waiting",
            "非活动期休眠",
            "不差钱商人当前未开放（6 小时休眠）",
            (
                f"基地右侧活动栏未发现入口，已清需求表并休眠至 {view.wake_label}"
                if view.next_due_ms
                else "基地右侧活动栏未发现入口，6 小时后复检"
            ),
        )
    if view.is_round_complete:
        status = (
            "success"
            if (view.submitted_count > 0 or (result and result.grand_prize_claimed_now))
            else "info"
        )
        return (
            status,
            "本轮已完成",
            f"不差钱商人本轮已完成（{view.progress_label}，中心大奖已领取）",
            (
                f"已清空模块需求表，休眠至 {view.wake_label}"
                if view.next_due_ms
                else "外圈订单与中心大奖均已完成"
            ),
        )
    if view.yielded:
        src_hint = "、".join(view.yielding_sources) if view.yielding_sources else "高优模块"
        title = (
            f"不差钱商人交单 {view.submitted_count} 单后礼让高优需求（{view.progress_label}）"
            if view.submitted_count > 0
            else f"不差钱商人高优需求保守礼让（{view.progress_label}）"
        )
        return (
            "success" if view.submitted_count > 0 else "waiting",
            "高优需求礼让",
            title,
            f"存在活跃高优需求（{src_hint}），保留物资待 {view.wake_label} 重检",
        )
    if view.missing_deficits:
        title = (
            f"不差钱商人本轮交单 {view.submitted_count} 单，当前缺料（{view.progress_label}）"
            if view.submitted_count > 0
            else f"不差钱商人缺料已登记模块需求表（{view.progress_label}）"
        )
        return (
            "success" if view.submitted_count > 0 else "waiting",
            "缺料待产",
            title,
            f"缺料：{view.deficit_text} · 下次重检 {view.wake_label}",
        )
    if result is not None and result.preempted:
        title = (
            f"不差钱商人交单 {view.submitted_count} 单后响应软抢占（{view.progress_label}）"
            if view.submitted_count > 0
            else f"不差钱商人响应软抢占（{view.progress_label}）"
        )
        return (
            "success" if view.submitted_count > 0 else "info",
            "软抢占让出",
            title,
            "已安全撤回干净主界面，待高优任务完成后续跑",
        )
    if view.submitted_count > 0 or (result is not None and result.grand_prize_claimed_now):
        return (
            "success",
            "已交付",
            f"不差钱商人本轮交付 {view.submitted_count} 单（{view.progress_label}）",
            f"中心大奖：{view.grand_prize_label} · 剩余时间：{view.remaining_label}",
        )
    if view.in_cooldown:
        return (
            "waiting",
            "冷却中",
            f"不差钱商人冷却中，下次复检 {view.wake_label}",
            f"外圈进度 {view.progress_label} · 中心大奖 {view.grand_prize_label}",
        )
    return (
        "info",
        "待巡检",
        "不差钱商人待巡检",
        f"外圈进度 {view.progress_label} · 剩余时间 {view.remaining_label}",
    )


def build_week_order_card(
    ctx: CycleContext,
    *,
    module_id: str = WEEK_ORDER_MODULE_ID,
    result: WeekOrderRunResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """构建「不差钱商人」对「活动」复合卡片的原生 `CardContribution`（严禁伪造 `refreshAt`）。"""
    if not enabled:
        desc = "可在「活动 › 不差钱商人」开启自动完成订单（严守零钻石红线）"
        return (
            CardBuilder(ACTIVITY_CARD_NAME, module_id=module_id, updated_at=now_ms)
            .latest("waiting", "不差钱商人未开启", desc)
            .add_header_stat("不差钱商人", "已关闭", color="gray")
            .add_kv("不差钱商人", "已关闭")
            .add_section(
                {
                    "id": "activity_week_order",
                    "title": "不差钱商人",
                    "status": "已关闭",
                    "summary": desc,
                    "items": [{"label": "开关状态", "value": "已关闭"}],
                }
            )
            .set_meta("weekOrderEnabled", False)
            .build()
        )

    view = _resolve_card_view(ctx, module_id=module_id, result=result, now_ms=now_ms)
    status, section_status, title, desc = _resolve_status_copy(view, result)

    kv_list: list[dict[str, str]] = [
        {"label": "不差钱商人", "value": section_status},
        {"label": "外圈进度", "value": view.progress_label},
        {"label": "中心大奖", "value": view.grand_prize_label},
        {"label": "活动剩余", "value": view.remaining_label},
    ]
    if view.deficit_text:
        kv_list.append({"label": "缺料明细", "value": view.deficit_text})
    if view.yielded:
        kv_list.append(
            {
                "label": "高优礼让",
                "value": "、".join(view.yielding_sources) if view.yielding_sources else "高优需求活跃",
            }
        )
    if view.next_due_ms:
        kv_list.append({"label": "下次复检", "value": view.wake_label})

    section_items: list[dict[str, str]] = [
        {"label": "外圈订单", "value": view.progress_label},
        {"label": "中心大奖", "value": view.grand_prize_label},
        {"label": "剩余时间", "value": view.remaining_label},
    ]
    if view.submitted_count > 0:
        section_items.append({"label": "本轮交单", "value": f"{view.submitted_count} 单"})
    if view.deficit_text:
        section_items.append({"label": "当前缺料", "value": view.deficit_text})
    if view.yielded:
        section_items.append(
            {
                "label": "礼让来源",
                "value": "、".join(view.yielding_sources) if view.yielding_sources else "高优需求",
            }
        )
    if view.next_due_ms:
        section_items.append({"label": "下次复检", "value": view.wake_label})

    progress_color = (
        "green"
        if (view.is_round_complete or view.submitted_count > 0)
        else ("amber" if status == "warning" else "blue")
    )

    builder = (
        CardBuilder(ACTIVITY_CARD_NAME, module_id=module_id, updated_at=now_ms)
        .latest(status, title, desc)
        .add_header_stat("不差钱商人", view.progress_label, color=progress_color)
        .add_header_stat(
            "中心大奖",
            view.grand_prize_label,
            color="green" if view.grand_claimed else "gray",
        )
        .add_header_stat("活动剩余", view.remaining_label)
    )
    for kv in kv_list:
        builder.add_kv(kv["label"], kv["value"])

    cooldown_kind = (
        result.cooldown_kind
        if (result is not None and result.cooldown_kind)
        else (
            "inactive"
            if view.stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_INACTIVE
            else (
                "completed"
                if view.stored_kind_code == WEEK_ORDER_COOLDOWN_KIND_COMPLETED
                else ""
            )
        )
    )
    return (
        builder.add_section(
            {
                "id": "activity_week_order",
                "title": "不差钱商人",
                "status": section_status,
                "summary": desc,
                "eventOpen": bool(view.event_open),
                "progress": view.progress_label,
                "ordersDone": view.orders_done,
                "ordersTotal": view.orders_total,
                "grandPrize": view.grand_prize_label,
                "grandPrizeClaimed": bool(view.grand_claimed),
                "remainingText": view.remaining_label,
                "missingDeficits": dict(view.missing_deficits),
                "yieldedToHigherPriority": bool(view.yielded),
                "items": section_items,
            }
        )
        .update_meta(
            {
                "weekOrderEnabled": True,
                "weekOrderEventOpen": bool(view.event_open),
                "weekOrderNextDueAtMs": view.next_due_ms,
                "weekOrderCooldownKind": cooldown_kind,
            }
        )
        .build()
    )


__all__ = [
    "ACTIVITY_CARD_NAME",
    "WEEK_ORDER_COMPLETED_BUFFER_MS",
    "WEEK_ORDER_COMPLETED_FALLBACK_SLEEP_MS",
    "WEEK_ORDER_COOLDOWN_KEY",
    "WEEK_ORDER_COOLDOWN_KIND_COMPLETED",
    "WEEK_ORDER_COOLDOWN_KIND_INACTIVE",
    "WEEK_ORDER_COOLDOWN_KIND_KEY",
    "WEEK_ORDER_INACTIVE_SLEEP_MS",
    "WEEK_ORDER_MODULE_ID",
    "WEEK_ORDER_RUNTIME_SNAPSHOT_KEY",
    "WEEK_ORDER_TASK_ID",
    "WeekOrderRunResult",
    "build_week_order_card",
    "format_week_order_remaining",
    "read_week_order_stored_cooldown",
]
