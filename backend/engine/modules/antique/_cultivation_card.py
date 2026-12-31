"""「藏品」卡片 · 藏品培养（`antique.core`）状态投影构建器（ADR-0037 / Issue #322）。

与 `antique.recruit` 共享 `compositeLogCards["藏品"]`，由 `CardAssembler` 自动合并至「藏品」卡片：
- 清晰展示当日周活动门控态（非周三抑制 / 周三窗口放行 / 已达标 / 16,000 分整包止损）；
- 一期标注「周活动（估算积分）」，二期面板真值积分注入时自动切换为「周活动（面板积分）」；
- 明确体现零万能碎片红线、禁碰藏品经验与禁碰 `antique.suit` 套装保护状态。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import CardContribution
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.activity.weekly_policy import (
    evaluate_weekly_gating,
    format_weekly_score_display,
)
from backend.engine.modules.antique._cultivation_policy import (
    ANTIQUE_CORE_MODULE_ID,
    ANTIQUE_CULTIVATION_TASK_ID,
    is_antique_activate_enabled,
    is_antique_cultivation_enabled,
    is_antique_upgrade_enabled,
)

ANTIQUE_CARD_NAME: str = "藏品"


@dataclass(frozen=True)
class AntiqueCultivationOutcomeSnapshot:
    """当轮藏品培养与周三小步迭代结果快照（供「藏品」卡片投影消费）。"""

    verified: bool
    upgrade_count: int
    activate_count: int
    score_gained: int
    recruit_rounds: int
    tickets_consumed: int
    stop_loss_triggered: bool
    downgraded_target: int | None
    projected_total_score: int | None
    next_due_at_ms: int | None
    summary: str = ""


def _fmt_hhmm(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M")


def _weekly_score_kv_label(score_source: str) -> str:
    return "周活动（面板积分）" if score_source == "panel_truth" else "周活动（估算积分）"


def build_antique_cultivation_card(
    ctx: CycleContext,
    *,
    module_id: str = ANTIQUE_CORE_MODULE_ID,
    task_id: str = ANTIQUE_CULTIVATION_TASK_ID,
) -> CardContribution:
    """构建 `antique.core` 模块对「藏品」复合卡片的投影贡献。"""
    now_ms = ctx.now_ms()
    enabled = is_antique_cultivation_enabled(ctx)
    upgrade_on = is_antique_upgrade_enabled(ctx)
    activate_on = is_antique_activate_enabled(ctx)

    raw_out = ctx.get_module_output(task_id)
    snap = raw_out if isinstance(raw_out, AntiqueCultivationOutcomeSnapshot) else None

    if not enabled and snap is None:
        return CardContribution(
            card_name=ANTIQUE_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": "藏品升星与激活未开启",
                "desc": "可在「藏品 › 藏品」开启自动升星/自动激活（绝不消耗藏品经验或触碰套装）",
            },
            header_stats=[
                {"label": "藏品培养", "value": "已关闭", "color": "gray"},
            ],
            kv_list=[
                {"label": "藏品培养", "value": "关闭（零万能碎片 · 禁碰经验与套装）"},
            ],
        )

    decision = evaluate_weekly_gating("antique", now_ms=now_ms, ctx=ctx)
    score_label = _weekly_score_kv_label(decision.score_source)

    header_stats: list[dict[str, Any]] = []
    kv_list: list[dict[str, Any]] = []
    latest: dict[str, Any] = {
        "ts": now_ms,
        "status": "idle",
        "title": "藏品培养待命",
        "desc": "仅执行零万能碎片专属碎片升星/激活，禁碰藏品经验与套装",
    }

    if decision.gating_active and decision.suppressed:
        badge_val = "周活动已达标" if decision.phase == "score_reached" else "活动日抑制"
        header_stats.append(
            {
                "label": "周三藏品门控",
                "value": badge_val,
                "color": "green" if decision.phase == "score_reached" else "blue",
            }
        )
        kv_list.append({"label": "周三藏品门控", "value": decision.summary})
        kv_list.append(
            {"label": score_label, "value": format_weekly_score_display(decision)}
        )
        latest = {
            "ts": now_ms,
            "status": "success" if decision.phase == "score_reached" else "waiting",
            "title": (
                "周三藏品培养已达标"
                if decision.phase == "score_reached"
                else "非周三抑制中（静默休眠）"
            ),
            "desc": decision.summary,
        }
    elif snap is not None and snap.stop_loss_triggered:
        header_stats.append(
            {"label": "周三藏品门控", "value": "16,000 止损憋下周", "color": "amber"}
        )
        kv_list.append({"label": "周三藏品门控", "value": snap.summary})
        if decision.gating_active:
            kv_list.append(
                {"label": score_label, "value": format_weekly_score_display(decision)}
            )
        latest = {
            "ts": now_ms,
            "status": "waiting",
            "title": "周三藏品整包止损（一分不动）",
            "desc": snap.summary,
        }
    else:
        total_ops = (snap.upgrade_count + snap.activate_count) if snap is not None else 0
        if decision.gating_active:
            header_stats.append(
                {"label": "周三藏品门控", "value": "活动窗口放行", "color": "green"}
            )
            kv_list.append({"label": "周三藏品门控", "value": decision.summary})
            kv_list.append(
                {"label": score_label, "value": format_weekly_score_display(decision)}
            )
        else:
            header_stats.append(
                {
                    "label": "藏品培养",
                    "value": f"本轮 {total_ops} 次" if total_ops > 0 else "已启用",
                    "color": "green" if total_ops > 0 else "blue",
                }
            )

        modes: list[str] = []
        if upgrade_on:
            modes.append("自动升星")
        if activate_on:
            modes.append("自动激活")
        kv_list.append(
            {
                "label": "培养策略",
                "value": f"{' / '.join(modes) or '待启用'}（零万能碎片 · 禁碰经验/套装）",
            }
        )

        if snap is not None:
            op_parts = [f"升星 {snap.upgrade_count} 次", f"激活 {snap.activate_count} 次"]
            if snap.recruit_rounds > 0:
                op_parts.append(
                    f"小步补抽 {snap.recruit_rounds} 轮（耗 {snap.tickets_consumed} 券）"
                )
            kv_list.append({"label": "本轮藏品培养", "value": " · ".join(op_parts)})
            if snap.downgraded_target is not None:
                kv_list.append(
                    {"label": "自动降档目标", "value": f"{snap.downgraded_target} 分"}
                )
            if snap.next_due_at_ms is not None and now_ms < snap.next_due_at_ms:
                kv_list.append(
                    {"label": "培养复检", "value": _fmt_hhmm(snap.next_due_at_ms)}
                )
            if total_ops > 0 or snap.recruit_rounds > 0 or not snap.verified:
                latest = {
                    "ts": now_ms,
                    "status": "warning" if not snap.verified else "success",
                    "title": (
                        f"藏品培养完成（升星 {snap.upgrade_count} · 激活 {snap.activate_count}）"
                        if snap.verified
                        else "藏品培养状态异常"
                    ),
                    "desc": snap.summary,
                }

    return CardContribution(
        card_name=ANTIQUE_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest=latest,
        header_stats=header_stats,
        kv_list=kv_list,
        meta={
            "zeroUniversalGuard": True,
            "forbidAntiqueExp": True,
            "forbidAntiqueSuit": True,
            "weeklyPhase": decision.phase,
            "scoreSource": decision.score_source,
        },
    )


__all__ = [
    "ANTIQUE_CARD_NAME",
    "AntiqueCultivationOutcomeSnapshot",
    "build_antique_cultivation_card",
]
