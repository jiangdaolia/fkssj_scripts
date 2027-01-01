"""家园工坊玩法模块薄宿主与「建筑」通用状态卡片投射（`island.homeland.card`）。"""

from __future__ import annotations

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    AutonomousTaskUnit,
    BaseGameplayModule,
    CardContribution,
    ModuleDescriptor,
)
from backend.engine.modules.island.homeland.task import (
    HOMELAND_MODULE_ID,
    HOMELAND_OUTPUT_KEY,
    HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT,
    HOMELAND_TARGET_CARD,
    HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA,
    HomelandWorkshopResult,
    IslandHomelandWorkshopTask,
    is_homeland_workshop_enabled,
    read_homeland_workshop_next_due_ms,
)
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.time_utils import format_shanghai_md_hhmm


class IslandHomelandModule(BaseGameplayModule):
    """家园工坊玩法模块薄宿主（`island.homeland`，`capability_status="partial"`，复用既有「建筑」通用卡片通道）。"""

    descriptor = ModuleDescriptor(
        module_id=HOMELAND_MODULE_ID,
        target_card=HOMELAND_TARGET_CARD,
        domain="island",
        priority=58,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(
        self,
        *,
        workshop_task: IslandHomelandWorkshopTask | None = None,
    ) -> None:
        self._workshop_task = (
            workshop_task
            if workshop_task is not None
            else IslandHomelandWorkshopTask(module_id=HOMELAND_MODULE_ID)
        )
        self.units: tuple[AutonomousTaskUnit, ...] = (self._workshop_task,)

    @property
    def workshop_task(self) -> IslandHomelandWorkshopTask:
        return self._workshop_task

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        enabled = is_homeland_workshop_enabled(ctx)
        raw_out = ctx.get_module_output(HOMELAND_OUTPUT_KEY)
        result = raw_out if isinstance(raw_out, HomelandWorkshopResult) else None
        if not enabled and result is None:
            return None

        now_ms = ctx.now_ms()
        next_due_ms = (
            result.next_due_at_ms
            if result is not None and result.next_due_at_ms is not None
            else read_homeland_workshop_next_due_ms(
                ctx.runtime_state, module_id=HOMELAND_MODULE_ID
            )
        )
        in_cooldown = next_due_ms is not None and now_ms < next_due_ms
        if result is not None and result.degraded_reason:
            status = "warning"
            title = "家园工坊局部降级"
            desc = result.degraded_reason
            alert_text: str | None = f"家园工坊：{result.degraded_reason}"
        elif result is not None and result.made_progress:
            status = "success"
            title = "家园工坊本轮已完成"
            desc = (
                result.summary
                or f"下次 10 小时周期：{format_shanghai_md_hhmm(next_due_ms)}"
            )
            alert_text = None
        elif in_cooldown:
            status = "waiting"
            title = f"家园工坊休眠中（下次 {format_shanghai_md_hhmm(next_due_ms)}）"
            desc = "固定 10 小时持久化周期冷却中，满 10 小时自动进场"
            alert_text = None
        else:
            status = "info"
            title = "家园工坊待巡检"
            desc = (
                result.summary
                if result is not None and result.summary
                else "已启用无钻家园工坊 10 小时固定周期自动化"
            )
            alert_text = None

        metrics = dict(result.metrics) if result is not None else {}
        kv_items = [
            {
                "label": "家园工坊",
                "value": "局部降级"
                if alert_text
                else ("休眠冷却" if in_cooldown else "就绪"),
            },
            {
                "label": "回体唤醒",
                "value": f"满 {HOMELAND_WORKSHOP_WAKE_TARGET_STAMINA} 点（{HOMELAND_STAMINA_REGEN_MINUTES_PER_POINT} 分钟/点）",
            },
            {"label": "下次唤醒", "value": format_shanghai_md_hhmm(next_due_ms)},
        ]
        if "latestStamina" in metrics or "latestCoins" in metrics:
            st_val = metrics.get("latestStamina")
            cn_val = metrics.get("latestCoins")
            kv_items.append(
                {
                    "label": "工坊体力",
                    "value": "--" if st_val is None else str(st_val),
                }
            )
            kv_items.append(
                {
                    "label": "家园币",
                    "value": "--" if cn_val is None else str(cn_val),
                }
            )
        if (
            "ordersSubmitted" in metrics
            or "mergesCompleted" in metrics
            or "cobwebsUnlocked" in metrics
        ):
            kv_items.append(
                {
                    "label": "本轮统计",
                    "value": (
                        f"交单 {int(metrics.get('ordersSubmitted', 0))} / "
                        f"合成 {int(metrics.get('mergesCompleted', 0))} / "
                        f"解格 {int(metrics.get('cobwebsUnlocked', 0))}"
                    ),
                }
            )
        if "emptyCells" in metrics:
            kv_items.append(
                {
                    "label": "盘面空位",
                    "value": f"{int(metrics.get('emptyCells', 0))} 格",
                }
            )
        builder = (
            CardBuilder(
                HOMELAND_TARGET_CARD,
                module_id=self.descriptor.module_id,
                updated_at=now_ms,
            )
            .latest(status, title, desc)
            .add_header_stat(
                "家园工坊",
                format_shanghai_md_hhmm(next_due_ms) if in_cooldown else "待巡检",
                color="blue" if in_cooldown else "green",
            )
        )
        for kv in kv_items:
            builder.add_kv(kv["label"], kv["value"])
        builder.add_section(
            {
                "title": "家园工坊（10 小时周期）",
                "items": kv_items,
            }
        )
        if alert_text is not None:
            builder.set_alert("warning", alert_text, text_key="text")
        return builder.build()


__all__ = [
    "IslandHomelandModule",
]
