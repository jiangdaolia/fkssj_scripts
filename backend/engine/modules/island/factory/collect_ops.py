"""基地生产建筑气泡收取、收货同步与环状面板导航器（L5）。"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.scheduling_projector import SchedulingProjection
from backend.engine.modules.island.factory.layout import (
    DEFAULT_FACTORY_CLAIM_BUBBLE_SETTLE_S,
    FACTORY_CLAIMABLE_PT,
    FACTORY_CLAIMABLE_ROI,
    FACTORY_TITLE_ROI,
    MAX_FACTORY_LOOP_STEPS,
)
from backend.engine.modules.island.factory.vision import parse_factory_title
from backend.engine.modules.island.factory.ledger_sync import (
    _is_live_rhythm_fac,
    _post_click_settle_s_fac,
)
from backend.engine.modules.island.factory.navigation import (
    _click_verified_fac,
    _dismiss_shortage_modal_fac,
    _recapture_factory_title_once_if_needed_fac,
    _step_factory_ring_common,
    choose_shortest_ring_direction,
)
from backend.engine.modules.island.factory.stock_scan import (
    read_detail_card_snapshot,
    sync_detail_card_truth,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
)
from backend.vision.ports import CapturedFrame


def claim_visible_bubble_once(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    anchor_label: str,
    settle_s: float | None = None,
) -> tuple[CapturedFrame, bool]:
    """检测工厂面板「可领取」气泡并执行单次验签点击；严格校验点击返回值，拒签绝不误报。"""
    claim_text = "".join(
        line.text
        for line in ocr_roi(
            ctx,
            frame,
            FACTORY_CLAIMABLE_ROI,
            roi_name="factory_claimable",  # type: ignore[arg-type]
        )
    )
    if ("可领取" not in claim_text) and ("领取" not in claim_text):
        return frame, False
    clicked = _click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_claimable",
        expected_pt=FACTORY_CLAIMABLE_PT,
        panel_verified=True,
        label=anchor_label,
        safe_radius_px=4.0,
        settle_s=settle_s,
    )
    if not clicked:
        return frame, False
    return capture_frame(ctx), True  # type: ignore[arg-type]


def _claim_visible_bubble_before_leave_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame | None,
    *,
    official_name: str,
    collect_allowed: bool = True,
    label_prefix: str = "task_produce",
) -> CapturedFrame | None:
    """切换工厂或关闭面板前顺手收取当前画面可见的 `可领取` 气泡（纯 UI 动作，绝不参与任何判类）。

    严格最多点 1 下（不循环）：无气泡则 0 点击直接返回；有气泡则点 1 下收起并重拍一帧返回。
    """
    if not collect_allowed or frame is None:
        return frame

    base_settle = _post_click_settle_s_fac(ctx)
    settle_s = (
        max(DEFAULT_FACTORY_CLAIM_BUBBLE_SETTLE_S, base_settle)
        if _is_live_rhythm_fac(ctx)
        else base_settle
    )
    updated_frame, _clicked = claim_visible_bubble_once(
        ctx,  # type: ignore[arg-type]
        frame,
        anchor_label=f"{label_prefix}:claim_before_leave:{official_name}",
        settle_s=settle_s,
    )
    return updated_frame


class _FactoryRingNavigator:
    """工厂双向 `< / >` 最短路径环状导航共享封装（去重切厂、收气泡与标题解析）。"""

    def __init__(
        self,
        ctx: TaskExecutionContext,
        *,
        initial_frame: CapturedFrame,
        initial_building: str | None,
        initial_level: int | None,
        initial_raw_title: str,
        loop_direction: str,
        proj: SchedulingProjection,
        ring_order: Sequence[str] = (),
        on_after_claim: Callable[["_FactoryRingNavigator"], None] | None = None,
        on_pass_building: Callable[["_FactoryRingNavigator"], None] | None = None,
    ) -> None:
        self.ctx = ctx
        self.frame: CapturedFrame = initial_frame
        self.building: str | None = initial_building
        self.level: int | None = initial_level
        self.raw_title: str = initial_raw_title
        self.loop_direction = loop_direction
        self.proj = proj
        self.ring_order: list[str] = list(ring_order)
        self.preempted: bool = False
        self._on_after_claim = on_after_claim
        self._on_pass_building = on_pass_building
        self._in_pass_callback: bool = False

    def set_ring_order(self, ring_order: Sequence[str]) -> None:
        """更新沿 `self.loop_direction` 步进观测到的最新工厂环顺序。"""
        cleaned = [b for b in ring_order if b]
        if cleaned:
            self.ring_order = cleaned

    def _collect_allowed_for(self, building: str | None) -> bool:
        if not building:
            return bool(self.proj.factory.gain_enabled)
        policy = self.proj.factory.get_building(building)
        if policy is not None:
            return bool(policy.collect_enabled)
        return bool(self.proj.factory.gain_enabled)

    def claim_visible_bubble(self) -> bool:
        if self.building is None:
            return False
        prev_frame = self.frame
        updated = _claim_visible_bubble_before_leave_fac(
            self.ctx,
            prev_frame,
            official_name=self.building,
            collect_allowed=self._collect_allowed_for(self.building),
            label_prefix="task_produce",
        )
        if updated is not None and updated is not prev_frame:
            self.frame = updated
            if self._on_after_claim is not None:
                bubble_still_present = False
                if getattr(self.ctx, "ports", None) is not None:
                    post_claim_text = "".join(
                        line.text
                        for line in ocr_roi(
                            self.ctx,
                            updated,
                            FACTORY_CLAIMABLE_ROI,
                            roi_name="factory_claimable",  # type: ignore[arg-type]
                        )
                    )
                    bubble_still_present = (
                        "可领取" in post_claim_text or "领取" in post_claim_text
                    )
                if not bubble_still_present:
                    self._on_after_claim(self)
            return True
        return False

    def step_once(
        self,
        *,
        stage_prefix: str = "task_produce",
        claim_before_leave: bool = True,
        direction: str | None = None,
    ) -> bool:
        raise_if_interrupted(self.ctx)  # type: ignore[arg-type]
        if self.ctx.should_preempt():
            self.preempted = True
            return False
        if claim_before_leave:
            self.claim_visible_bubble()
        eff_direction = direction or self.loop_direction
        if not _step_factory_ring_common(
            self.ctx,
            eff_direction,
            frame=self.frame,
            panel_verified=True,
            stage_prefix=stage_prefix,
        ):
            return False
        nxt_frame = capture_frame(self.ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(
            self.ctx, nxt_frame, label="stage3_6_shortage_modal_close"
        )
        title_lines = ocr_roi(
            self.ctx,
            nxt_frame,
            FACTORY_TITLE_ROI,
            roi_name="factory_title",  # type: ignore[arg-type]
        )
        official_name, level, raw_title = parse_factory_title(title_lines)
        if official_name is None:
            nxt_frame, official_name, level, raw_title = (
                _recapture_factory_title_once_if_needed_fac(
                    self.ctx,
                    nxt_frame,
                    official_name,
                    level,
                    raw_title,
                    shortage_label="stage3_6_shortage_modal_close",
                )
            )
        self.frame = nxt_frame
        self.building = official_name
        self.level = level
        self.raw_title = raw_title
        return True

    def navigate_to(
        self,
        target_building: str,
        *,
        ring_order: Sequence[str] | None = None,
        ring_size_hint: int = 15,
        stage_prefix: str = "task_produce",
    ) -> bool:
        if self.building == target_building:
            return True
        order = tuple(ring_order) if ring_order is not None else tuple(self.ring_order)
        chosen_dir, _est_steps = choose_shortest_ring_direction(
            order,
            self.building,
            target_building,
            forward_direction=self.loop_direction,
        )
        max_steps = max(MAX_FACTORY_LOOP_STEPS, max(1, ring_size_hint) + 2)
        remaining_steps = max_steps
        fell_back = False
        first_hop = True
        while remaining_steps > 0:
            remaining_steps -= 1
            # 离厂单次收气泡铁律（ADR-0024）：仅离开当前停留建筑的第 1 步收取气泡，
            # 途经中间建筑跳步时绝不多余点击气泡。
            stepped = self.step_once(
                stage_prefix=stage_prefix,
                claim_before_leave=first_hop,
                direction=chosen_dir,
            )
            first_hop = False
            if not stepped:
                if self.preempted:
                    return False
                if chosen_dir != self.loop_direction and not fell_back:
                    # 反向箭头（如右侧 > 锚点证明拒签）不可用时无缝回退主方向，并补足完整单向步数预算
                    fell_back = True
                    chosen_dir = self.loop_direction
                    remaining_steps = max(remaining_steps, max_steps - 1)
                    if not self.step_once(
                        stage_prefix=stage_prefix,
                        claim_before_leave=False,
                        direction=chosen_dir,
                    ):
                        return False
                else:
                    return False
            if self.building == target_building:
                return True
            if (
                self.building is not None
                and self._on_pass_building is not None
                and not self._in_pass_callback
            ):
                self._in_pass_callback = True
                try:
                    self._on_pass_building(self)
                finally:
                    self._in_pass_callback = False
                if self.preempted:
                    return False
        return self.building == target_building


__all__ = [
    "_FactoryRingNavigator",
    "_claim_visible_bubble_before_leave_fac",
    "claim_visible_bubble_once",
    "read_detail_card_snapshot",
    "sync_detail_card_truth",
]
