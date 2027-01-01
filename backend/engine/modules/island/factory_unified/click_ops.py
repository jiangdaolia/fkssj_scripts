"""统一工厂排产单格选品、详情卡校真、环状导航、5 秒探测与共享点击动作封装。"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.factory_production_planner import (
    DEFAULT_QUEUE_CAPACITY,
    has_forbidden_ingredient,
)
from backend.engine.factory_progress_bridge import persist_factory_progress_state
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    DEFAULT_MISSING_COUNTDOWN_FALLBACK_S,
    classify_entry_queue_snapshot,
    record_building_action_mutation,
)
from backend.engine.modules.island._factory_slot1_drain import (
    DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    DEFAULT_SLOT1_PROBE_POLL_S,
)
from backend.engine.modules.island._factory_stock_scan import (
    extract_green_cell_templates,
    read_detail_card_truth as _read_detail_card_truth,
    scan_factory_green_cells_with_badge_digits,
)
from backend.engine.shared.time_utils import (
    parse_duration_seconds,
    parse_duration_seconds_optional,
    parse_named_counts,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
    sleep_interruptible,
)
from backend.engine.shared.vision_io import sleep_preemptible
from backend.engine.recipe_dag import (
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    RecipeNode,
)
from backend.engine.scheduling_projector import SchedulingProjection
from backend.vision.ports import CapturedFrame

if TYPE_CHECKING:
    from backend.engine.modules.island.factory_unified.runtime import (
        UnifiedProduceRuntime,
    )

ClickOutcome = Literal[
    "crafted_instant",
    "queued_long",
    "queue_full",
    "stock_cap",
    "shortage_modal",
    "shortage",
    "priority_yield",
    "already_satisfied",
    "no_change",
    "preempted",
]


def _fac_module() -> Any:
    """延迟加载 `island.factory` 模块，避免子包导入期与 `factory.py` 循环依赖。"""
    from backend.engine.modules.island import factory as fac

    return fac


def choose_shortest_ring_direction(
    ring_order: Sequence[str],
    current_building: str | None,
    target_building: str,
    *,
    forward_direction: str = "prev",
) -> tuple[str, int]:
    """根据已知环状建筑顺序，在左箭头 `<` 与右箭头 `>` 之间选择最短切厂方向。

    约定 `ring_order` 按 `forward_direction`（默认 `"prev"`）步进记录：
    - 沿 `forward_direction` 步数为 `(tgt_idx - cur_idx) % n`；
    - 沿反方向步数为 `(cur_idx - tgt_idx) % n`；
    - 仅当反方向严格更短时切反方向，步数相等时保留 `forward_direction`。
    """
    fwd = "next" if forward_direction == "next" else "prev"
    rev = "prev" if fwd == "next" else "next"
    if (
        not current_building
        or current_building == target_building
        or len(ring_order) < 2
    ):
        return fwd, 0
    try:
        cur_idx = ring_order.index(current_building)
        tgt_idx = ring_order.index(target_building)
    except ValueError:
        return fwd, len(ring_order)
    n = len(ring_order)
    fwd_steps = (tgt_idx - cur_idx) % n
    rev_steps = (cur_idx - tgt_idx) % n
    if rev_steps < fwd_steps:
        return rev, rev_steps
    return fwd, fwd_steps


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
        fac = _fac_module()
        if self.building is None:
            return False
        prev_frame = self.frame
        updated = fac._claim_visible_bubble_before_leave_fac(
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
                            fac.FACTORY_CLAIMABLE_ROI,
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
        fac = _fac_module()
        raise_if_interrupted(self.ctx)  # type: ignore[arg-type]
        if self.ctx.should_preempt():
            self.preempted = True
            return False
        if claim_before_leave:
            self.claim_visible_bubble()
        eff_direction = direction or self.loop_direction
        if not fac._step_factory_ring_common(
            self.ctx,
            eff_direction,
            frame=self.frame,
            panel_verified=True,
            stage_prefix=stage_prefix,
        ):
            return False
        nxt_frame = capture_frame(self.ctx)  # type: ignore[arg-type]
        fac._dismiss_shortage_modal_fac(
            self.ctx, nxt_frame, label="stage3_6_shortage_modal_close"
        )
        title_lines = ocr_roi(
            self.ctx,
            nxt_frame,
            fac.FACTORY_TITLE_ROI,
            roi_name="factory_title",  # type: ignore[arg-type]
        )
        official_name, level, raw_title = fac.parse_factory_title(title_lines)
        if official_name is None:
            nxt_frame, official_name, level, raw_title = (
                fac._recapture_factory_title_once_if_needed_fac(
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
        fac = _fac_module()
        if self.building == target_building:
            return True
        order = tuple(ring_order) if ring_order is not None else tuple(self.ring_order)
        chosen_dir, _est_steps = choose_shortest_ring_direction(
            order,
            self.building,
            target_building,
            forward_direction=self.loop_direction,
        )
        max_steps = max(fac.MAX_FACTORY_LOOP_STEPS, max(1, ring_size_hint) + 2)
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


def _read_monotonic_s(ctx: TaskExecutionContext) -> float | None:
    ports = getattr(ctx, "ports", None)
    clock = getattr(ports, "clock", None) if ports is not None else None
    mono_fn = getattr(clock, "monotonic", None)
    if callable(mono_fn):
        try:
            return float(mono_fn())
        except Exception:
            return None
    return None


def _observe_building_panel_queue(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    official_name: str,
    ordered_recipes: Sequence[RecipeNode],
    level: int | None,
    first_pass_inspect_cells: bool,
    state: AccountFactoryProgressState,
    raw_inventory: dict[str, int],
) -> tuple[
    CapturedFrame,
    list[tuple[str, Any, Any]],
    set[str],
    list[str | None] | None,
    dict[str, int],
    int,
    float | None,
    dict[str, int],
    int | None,
]:
    """观测当前常规厂面板的已解锁绿格、自匹配模板、6 槽在产队列与第 1 槽倒计时。"""
    fac = _fac_module()

    green_cells = fac.detect_unlocked_green_recipe_cells(frame.frame_bgr)
    templates: list[tuple[str, Any, Any]] = []
    bldg_unlocked: set[str] = set()
    bldg_stock: dict[str, int] = {}
    bldg_stock_cap: int | None = None
    latest_frame = frame

    if green_cells and ordered_recipes:
        if first_pass_inspect_cells:
            scan_res = scan_factory_green_cells_with_badge_digits(
                ctx,
                frame,
                official_name=official_name,
                ordered_recipes=ordered_recipes,
                green_cells=green_cells,
                level=level,
                state=state,
                raw_inventory=raw_inventory,
                label_prefix="task_produce",
            )
            latest_frame = scan_res.latest_frame
            templates = scan_res.templates
            bldg_unlocked = scan_res.bldg_unlocked
            bldg_stock = scan_res.bldg_stock
            bldg_stock_cap = scan_res.bldg_stock_cap
        else:
            bldg_unlocked, templates = extract_green_cell_templates(
                frame.frame_bgr, green_cells, ordered_recipes
            )
    else:
        detail_lines = ocr_roi(
            ctx,
            latest_frame,
            fac.FACTORY_DETAIL_ROI,
            roi_name="factory_detail",  # type: ignore[arg-type]
        )
        parsed_det = fac.parse_factory_detail_stock(detail_lines)
        for item_name, qty in parsed_det.items():
            clean_q = max(0, int(qty))
            bldg_stock[item_name] = clean_q
            raw_inventory[item_name] = clean_q
            state.dynamic.stock[item_name] = clean_q
            if ctx.ledger is not None:
                ctx.observe_live_stock(item_name, clean_q)
        obs_cap = fac.parse_detail_stock_cap(detail_lines)
        if obs_cap is not None:
            bldg_stock_cap = obs_cap
        if official_name == "选种厂" and ordered_recipes:
            inferred_seed_unlocked = {
                item
                for item in bldg_stock
                if item in ctx.recipes
                and ctx.recipes[item].building_official == "选种厂"
            }
            if inferred_seed_unlocked:
                bldg_unlocked.update(inferred_seed_unlocked)
        if not bldg_unlocked:
            for rec_node in ordered_recipes:
                if rec_node.unlock_level is None or (
                    level is not None and rec_node.unlock_level <= level
                ):
                    bldg_unlocked.add(rec_node.item)

    slot_items: list[str | None] | None = None
    bldg_in_progress: dict[str, int] = {}
    if templates:
        slot_items = fac.identify_queue_slots_self_referenced(
            latest_frame.frame_bgr, templates
        )
        for s_it in slot_items:
            if s_it is not None:
                bldg_in_progress[s_it] = bldg_in_progress.get(s_it, 0) + 1
    else:
        queue_lines = ocr_roi(
            ctx,
            latest_frame,
            fac.FACTORY_QUEUE_ROI,
            roi_name="factory_queue",  # type: ignore[arg-type]
        )
        bldg_in_progress = parse_named_counts(queue_lines)

    matched_cnt = sum(bldg_in_progress.values())
    queue_occupied = min(
        DEFAULT_QUEUE_CAPACITY,
        max(matched_cnt, fac._observed_queue_occupied_fac(ctx, latest_frame)),
    )

    slot1_remaining_s: float | None = None
    if queue_occupied > 0:
        cd_text = " ".join(
            line.text.strip()
            for line in ocr_roi(
                ctx,
                latest_frame,
                fac.FACTORY_SLOT1_COUNTDOWN_ROI,
                roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
            )
        )
        cd_raw = parse_duration_seconds_optional(cd_text)
        from backend.engine.factory_progress_ledger import (
            sanitize_factory_countdown_seconds,
        )

        slot1_remaining_s = sanitize_factory_countdown_seconds(cd_raw)

    return (
        latest_frame,
        templates,
        bldg_unlocked,
        slot_items,
        bldg_in_progress,
        queue_occupied,
        slot1_remaining_s,
        bldg_stock,
        bldg_stock_cap,
    )


def _expand_queue_slots(
    slot_items: Sequence[str | None] | None,
    bldg_in_progress: Mapping[str, int],
    *,
    queue_occupied: int = 0,
) -> tuple[str, ...]:
    target_occ = min(DEFAULT_QUEUE_CAPACITY, max(0, int(queue_occupied)))
    if slot_items is not None:
        resolved = [str(s) for s in slot_items if s is not None]
        if resolved:
            while len(resolved) < target_occ:
                resolved.append("__unknown__")
            return tuple(resolved[:DEFAULT_QUEUE_CAPACITY])
    expanded: list[str] = []
    for item_name, qty in bldg_in_progress.items():
        expanded.extend([str(item_name)] * max(0, int(qty)))
    while len(expanded) < target_occ:
        expanded.append("__unknown__")
    return tuple(expanded[:DEFAULT_QUEUE_CAPACITY])


@dataclass(frozen=True)
class _SingleClickAttemptResult:
    """共享单次选格 + 详情卡校真 + 点击生产 + 首帧读数结果。"""

    early_outcome: (
        Literal[
            "shortage_modal",
            "shortage",
            "priority_yield",
            "queue_full",
            "stock_cap",
            "already_satisfied",
        ]
        | None
    )
    frame: CapturedFrame
    pre_detail_qty: int | None = None
    pre_queue_count: int = 0
    post_q_cnt: int = 0
    post_visual_slots: int = 0
    rem_secs: int = 0
    slot1_text: str = ""
    has_claim_ui: bool = False
    queue_increased: bool = False
    post_stock_increased: bool = False
    is_short_cd: bool = False
    has_long_cd: bool = False
    detail_changed: bool = False


def _inspect_probe_frame(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> tuple[int, int, int | None, tuple[tuple[int, int], ...], str, bool]:
    fac = _fac_module()
    s1_text = " ".join(
        line.text.strip()
        for line in ocr_roi(
            ctx,
            frame,
            fac.FACTORY_SLOT1_COUNTDOWN_ROI,
            roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
        )
    )
    raw_r_secs = parse_duration_seconds(s1_text) if s1_text else 0
    from backend.engine.factory_progress_ledger import (
        sanitize_factory_countdown_seconds,
    )

    clean_r_secs = sanitize_factory_countdown_seconds(raw_r_secs)
    r_secs = int(clean_r_secs) if clean_r_secs is not None else 0
    q_cnt = fac._observed_queue_occupied_fac(ctx, frame)
    d_qty, d_fracs = fac._extract_detail_fingerprint_fac(ctx, frame)
    c_text = "".join(
        line.text
        for line in ocr_roi(
            ctx,
            frame,
            fac.FACTORY_CLAIMABLE_ROI,
            roi_name="factory_claimable",  # type: ignore[arg-type]
        )
    )
    has_claim = ("可领取" in c_text) or ("领取" in c_text)
    return r_secs, q_cnt, d_qty, d_fracs, s1_text, has_claim


def _select_validate_and_click_produce_once(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    already_selected: bool,
    raw_inventory: dict[str, int],
    forbidden_ingredients: Collection[str] = (),
    live_calibrated_items: set[str],
) -> _SingleClickAttemptResult:
    """共享单次选格 -> 详情卡真值同步 -> 按表品名级礼让校验 -> 点击生产 -> 首帧读数 helper。

    严格区分：
    - 真实游戏弹出缺料弹窗 -> `"shortage_modal"`；
    - 非秒产所需原料命中严格高于当前目标优先级的高优模块禁耗品 -> `"priority_yield"`（绝不点产、绝不伪造缺料弹窗）；
    - 详情卡物理原料不足 -> `"shortage"`。
    """
    fac = _fac_module()

    fac._select_recipe_slot_fac(
        ctx,
        official_name=official_name,
        node=node,
        slot_fallback_idx=slot_fallback_idx,
        is_instant_mode=False,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
    )
    detail_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if fac._dismiss_shortage_modal_fac(
        ctx, detail_frame, label="stage3_6_shortage_modal_close"
    ):
        return _SingleClickAttemptResult(
            early_outcome="shortage_modal", frame=detail_frame
        )

    pre_obs_stock, _pre_ings, _pre_cap = _read_detail_card_truth(
        ctx, detail_frame, node, state=state, raw_inventory=raw_inventory
    )
    if forbidden_ingredients and has_forbidden_ingredient(node, forbidden_ingredients):
        return _SingleClickAttemptResult(
            early_outcome="priority_yield", frame=detail_frame
        )

    gate = fac.check_recipe_detail_precondition(
        ctx,
        detail_frame,
        node=node,
        live_calibrated_items=live_calibrated_items,
        working_stock=raw_inventory,
        mandatory_gap_ref=None,
        working_stock_is_raw=True,
    )
    if gate in ("already_satisfied", "stock_cap", "shortage"):
        return _SingleClickAttemptResult(early_outcome=gate, frame=detail_frame)

    # 详情卡真值同步后再次核对物理总库存是否足够造 1 件
    for ing_name, req_qty in node.ingredients:
        if req_qty <= 0:
            continue
        raw_avail = raw_inventory.get(ing_name, 0)
        if raw_avail < int(req_qty):
            return _SingleClickAttemptResult(
                early_outcome="shortage", frame=detail_frame
            )

    pre_detail_qty, pre_detail_fracs = fac._extract_detail_fingerprint_fac(
        ctx, detail_frame
    )
    if pre_detail_qty is None:
        pre_detail_qty = pre_obs_stock
    pre_visual_slots = fac.count_visual_occupied_queue_slots(detail_frame.frame_bgr)
    pre_queue_count = fac._observed_queue_occupied_fac(ctx, detail_frame)

    fac._safe_click_fac(
        ctx,
        fac.FACTORY_PRODUCE_BTN_PT[0],
        fac.FACTORY_PRODUCE_BTN_PT[1],
        label=f"stage4:produce:{official_name}:{node.item}",
        safe_radius_px=6.0,
        settle_s=0.0,
    )
    safe_settle = fac._post_click_settle_s_fac(ctx)
    if safe_settle > 0.0:
        sleep_interruptible(ctx, safe_settle)  # type: ignore[arg-type]

    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if fac._dismiss_shortage_modal_fac(
        ctx, post_frame, label="stage3_6_shortage_modal_close"
    ):
        return _SingleClickAttemptResult(
            early_outcome="shortage_modal", frame=post_frame
        )

    toast_text = "".join(
        line.text
        for line in ocr_roi(
            ctx,
            post_frame,
            fac.FACTORY_TOAST_ROI,
            roi_name="factory_toast",  # type: ignore[arg-type]
        )
    )
    if "队列已满" in toast_text:
        return _SingleClickAttemptResult(early_outcome="queue_full", frame=post_frame)
    if "库存已达上限" in toast_text or "已达上限" in toast_text:
        return _SingleClickAttemptResult(early_outcome="stock_cap", frame=post_frame)

    (
        rem_secs,
        post_q_cnt,
        post_detail_qty,
        post_detail_fracs,
        slot1_text,
        has_claim_ui,
    ) = _inspect_probe_frame(ctx, post_frame)
    post_visual_slots = fac.count_visual_occupied_queue_slots(post_frame.frame_bgr)
    queue_increased = (
        post_q_cnt > pre_queue_count or post_visual_slots > pre_visual_slots
    )
    post_stock_increased = (
        pre_detail_qty is not None
        and post_detail_qty is not None
        and post_detail_qty > pre_detail_qty
    )
    is_short_cd = 0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    has_long_cd = rem_secs > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    detail_changed = (
        pre_detail_qty is not None
        and post_detail_qty is not None
        and post_detail_qty != pre_detail_qty
    ) or (
        bool(pre_detail_fracs)
        and bool(post_detail_fracs)
        and post_detail_fracs != pre_detail_fracs
    )

    return _SingleClickAttemptResult(
        early_outcome=None,
        frame=post_frame,
        pre_detail_qty=pre_detail_qty,
        pre_queue_count=pre_queue_count,
        post_q_cnt=post_q_cnt,
        post_visual_slots=post_visual_slots,
        rem_secs=rem_secs,
        slot1_text=slot1_text,
        has_claim_ui=has_claim_ui,
        queue_increased=queue_increased,
        post_stock_increased=post_stock_increased,
        is_short_cd=is_short_cd,
        has_long_cd=has_long_cd,
        detail_changed=detail_changed,
    )


def _click_and_probe_slot1_unknown(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    already_selected: bool,
    raw_inventory: dict[str, int],
    forbidden_ingredients: Collection[str] = (),
    live_calibrated_items: set[str],
    probe_timeout_s: float = DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    poll_interval_s: float = DEFAULT_SLOT1_PROBE_POLL_S,
) -> tuple[
    ClickOutcome,
    float | None,
    float | None,
    ActionEvidence | None,
    CapturedFrame,
]:
    """空厂第 1 槽未知耗时探测：点 1 下后最多等 5 秒。

    - 5 秒内出队（队列归零 / 印刷体库存增长 / ≤5s 倒计时）→ 返回 `("crafted_instant", 0.0, None, ev, frame)`；
    - 5 秒后仍在队列 → 读倒计时算出单件真实耗时 `remaining_s + waited_s`（缺失按配方原始耗时或 300s 兜底），
      写入 `daily.observed_effective_durations_s` 并标记当日非秒产，返回 `("queued_long", unit_dur_s, rem_s, ev, frame)`；
    - 严禁依赖「可领取」气泡判秒产，保持 50ms 软抢占与人工退让硬中断。
    """
    fac = _fac_module()

    attempt = _select_validate_and_click_produce_once(
        ctx,
        state,
        official_name=official_name,
        node=node,
        slot_fallback_idx=slot_fallback_idx,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
        raw_inventory=raw_inventory,
        forbidden_ingredients=forbidden_ingredients,
        live_calibrated_items=live_calibrated_items,
    )
    if attempt.early_outcome is not None:
        return attempt.early_outcome, None, None, None, attempt.frame

    post_frame = attempt.frame
    post_stock_increased = attempt.post_stock_increased

    def _finish_instant(
        ev_frame: CapturedFrame,
        *,
        short_rem: int,
        has_claim: bool,
        before_txt: str,
    ) -> tuple[
        Literal["crafted_instant"],
        float,
        None,
        ActionEvidence,
        CapturedFrame,
    ]:
        final_f = ev_frame
        if short_rem > 0 and not post_stock_increased:
            sleep_interruptible(ctx, float(short_rem))  # type: ignore[arg-type]
            # 倒计时 OCR 往往向下取整（如 1.4s 读成 1s）：补等至队列真正出队归零（最多 1.2s），
            # 避免紧随其后的批量秒产补满读取到未出队旧库存而多点 1 件；不以残留「可领取」气泡跳过等待。
            if getattr(ctx, "ports", None) is not None:
                for _ in range(6):
                    final_f = capture_frame(ctx)  # type: ignore[arg-type]
                    if fac._observed_queue_occupied_fac(ctx, final_f) <= 0:
                        break
                    if sleep_preemptible(ctx, 0.2):
                        break
        # 离厂单次收气泡铁律（ADR-0024）：第 1 槽探测确认秒产后绝不在途中点击「可领取」气泡，
        # 统一留待离开当前生产建筑前由单一离厂边界钩子收口。
        produced = max(1, node.yield_per_batch)
        fac._confirm_instant_permanent_fac(ctx, state, node.item)
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=True,
            now_ms=ctx.now_ms(),
            recipes=ctx.recipes,
            yield_qty=produced,
            observed_queue_slots=(),
        )
        persist_factory_progress_state(ctx, state)
        return (
            "crafted_instant",
            0.0,
            None,
            ActionEvidence(
                kind="factory_instant_crafted",
                summary=f"{official_name} 第 1 槽探测确认秒产 {node.item}×{produced}",
                before=before_txt or "idle",
                after="instant_confirmed",
                delta=produced,
                frame_id=final_f.frame_id,
            ),
            final_f,
        )

    # 即时确认秒产（短倒计时或自身印刷体库存增长，严禁仅靠可领取气泡）
    if attempt.pre_queue_count == 0 and (post_stock_increased or attempt.is_short_cd):
        return _finish_instant(
            post_frame,
            short_rem=attempt.rem_secs,
            has_claim=attempt.has_claim_ui,
            before_txt=attempt.slot1_text,
        )

    if not (attempt.has_long_cd or attempt.queue_increased or attempt.detail_changed):
        return "no_change", None, None, None, post_frame

    # 第 1 槽未知耗时或每日首次实测刷新：等待最多 5.0 秒探测（仅在开启探测/真机节奏时等待；离线无探测按首帧判非秒产）
    prev_obs_raw = state.daily.observed_effective_durations_s.get(node.item)
    prev_obs_s = (
        float(prev_obs_raw)
        if prev_obs_raw is not None and float(prev_obs_raw) > 0.0
        else None
    )
    probe_enabled = fac._is_instant_probe_enabled_fac(ctx)
    waited_s = 0.0
    latest_f = post_frame
    final_rem_secs = attempt.rem_secs
    final_q_cnt = max(attempt.post_q_cnt, 1 if attempt.rem_secs > 0 else 0)

    if probe_enabled:
        timeout = max(0.0, float(probe_timeout_s))
        step_poll = max(0.1, float(poll_interval_s))
        start_mono = _read_monotonic_s(ctx)
        slept_acc = 0.0
        while True:
            now_mono = _read_monotonic_s(ctx) if start_mono is not None else None
            real_elapsed = (
                max(0.0, now_mono - start_mono)
                if (start_mono is not None and now_mono is not None)
                else 0.0
            )
            effective_elapsed = max(real_elapsed, slept_acc)
            remaining_wait = timeout - effective_elapsed
            if remaining_wait <= 1e-6:
                waited_s = timeout
                break
            step_s = min(step_poll, remaining_wait)
            if sleep_preemptible(ctx, step_s):
                return "preempted", None, None, None, latest_f
            slept_acc += step_s
            waited_s = max(real_elapsed, slept_acc)

            poll_f = capture_frame(ctx)  # type: ignore[arg-type]
            latest_f = poll_f
            if fac._dismiss_shortage_modal_fac(
                ctx, poll_f, label="stage3_6_shortage_modal_close"
            ):
                return "shortage_modal", None, None, None, poll_f

            (
                p_rem,
                p_q_cnt,
                p_detail_qty,
                _p_fracs,
                p_slot1_text,
                p_has_claim,
            ) = _inspect_probe_frame(ctx, poll_f)
            eff_p_q = max(p_q_cnt, 1 if p_rem > 0 else 0)
            p_stock_inc = (
                attempt.pre_detail_qty is not None
                and p_detail_qty is not None
                and p_detail_qty > attempt.pre_detail_qty
            )
            p_is_short = 0 < p_rem <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
            p_emptied = eff_p_q == 0

            if p_emptied or p_stock_inc or p_is_short:
                post_stock_increased = p_stock_inc
                return _finish_instant(
                    poll_f,
                    short_rem=p_rem if p_is_short else 0,
                    has_claim=p_has_claim,
                    before_txt=p_slot1_text,
                )

            final_rem_secs = p_rem
            final_q_cnt = eff_p_q

    # 5 秒后仍在队列（或离线无探测模式）-> 确认非秒产，算单件真实耗时写入当日表并标记今日已实测刷新
    # 对实测剩余秒数按配方原始耗时做合理性校验，丢弃 OCR 超大误读并走现有回退链
    from backend.engine.factory_progress_ledger import (
        sanitize_factory_countdown_seconds,
    )

    valid_final_rem = sanitize_factory_countdown_seconds(
        final_rem_secs if final_rem_secs > 0 else None,
        recipe_duration_s=node.duration_seconds,
    )
    if valid_final_rem is not None and valid_final_rem > 0:
        unit_duration_s = float(valid_final_rem) + waited_s
        rem_out_s: float | None = float(valid_final_rem)
        should_mark_refreshed = True
    elif prev_obs_s is not None:
        # 偶发未读出倒计时或离线无倒计时帧时保留既有实测耗时，绝不用配方原始耗时或 300s 覆盖
        unit_duration_s = prev_obs_s
        rem_out_s = prev_obs_s
        should_mark_refreshed = probe_enabled
    elif node.duration_seconds is not None and node.duration_seconds > 0:
        unit_duration_s = float(node.duration_seconds)
        rem_out_s = unit_duration_s
        should_mark_refreshed = probe_enabled
    else:
        unit_duration_s = float(DEFAULT_MISSING_COUNTDOWN_FALLBACK_S)
        rem_out_s = unit_duration_s
        should_mark_refreshed = probe_enabled

    fac._confirm_long_non_instant_fac(
        ctx,
        state,
        node.item,
        unit_duration_s,
        mark_refreshed_today=should_mark_refreshed,
    )
    produced = max(1, node.yield_per_batch)
    record_building_action_mutation(
        state,
        building=official_name,
        item=node.item,
        is_instant=False,
        now_ms=ctx.now_ms(),
        slot1_remaining_s=rem_out_s,
        recipes=ctx.recipes,
        ingredients=dict(node.ingredients),
    )
    persist_factory_progress_state(ctx, state)
    return (
        "queued_long",
        unit_duration_s,
        rem_out_s,
        ActionEvidence(
            kind="factory_long_queued",
            summary=f"{official_name} 第 1 槽探测确认非秒产入队 {node.item}×{produced}（单件 {unit_duration_s:.0f}s）",
            before=attempt.pre_queue_count,
            after=final_q_cnt,
            delta=produced,
            frame_id=latest_f.frame_id,
        ),
        latest_f,
    )


def _click_queue_single_no_probe(
    ctx: TaskExecutionContext,
    state: AccountFactoryProgressState,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    ordered_recipes: Sequence[RecipeNode],
    scroll_state: dict[str, bool],
    already_selected: bool,
    raw_inventory: dict[str, int],
    forbidden_ingredients: Collection[str] = (),
    live_calibrated_items: set[str],
    allow_instant_promotion: bool = False,
) -> tuple[
    ClickOutcome,
    float | None,
    ActionEvidence | None,
    CapturedFrame,
]:
    """零探测等待单次排入 1 件（用于已知耗时非秒产、第 2~6 槽未知项、非空厂空位补秒产）。"""
    fac = _fac_module()

    attempt = _select_validate_and_click_produce_once(
        ctx,
        state,
        official_name=official_name,
        node=node,
        slot_fallback_idx=slot_fallback_idx,
        ordered_recipes=ordered_recipes,
        scroll_state=scroll_state,
        already_selected=already_selected,
        raw_inventory=raw_inventory,
        forbidden_ingredients=forbidden_ingredients,
        live_calibrated_items=live_calibrated_items,
    )
    if attempt.early_outcome is not None:
        return attempt.early_outcome, None, None, attempt.frame

    post_frame = attempt.frame
    if (
        allow_instant_promotion
        and attempt.pre_queue_count == 0
        and (attempt.post_stock_increased or attempt.is_short_cd)
    ):
        produced = max(1, node.yield_per_batch)
        fac._confirm_instant_permanent_fac(ctx, state, node.item)
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=True,
            now_ms=ctx.now_ms(),
            recipes=ctx.recipes,
            yield_qty=produced,
            observed_queue_slots=(),
        )
        persist_factory_progress_state(ctx, state)
        return (
            "crafted_instant",
            0.0,
            ActionEvidence(
                kind="factory_instant_crafted",
                summary=f"{official_name} 秒产瞬领 {node.item}×{produced}",
                before=attempt.slot1_text or "idle",
                after="claimed",
                delta=produced,
                frame_id=post_frame.frame_id,
            ),
            post_frame,
        )

    if attempt.has_long_cd or attempt.queue_increased or attempt.detail_changed:
        produced = max(1, node.yield_per_batch)
        rem_float = float(attempt.rem_secs) if attempt.rem_secs > 0 else None
        record_building_action_mutation(
            state,
            building=official_name,
            item=node.item,
            is_instant=False,
            now_ms=ctx.now_ms(),
            slot1_remaining_s=rem_float,
            recipes=ctx.recipes,
            ingredients=dict(node.ingredients),
        )
        persist_factory_progress_state(ctx, state)
        return (
            "queued_long",
            rem_float,
            ActionEvidence(
                kind="factory_long_queued",
                summary=f"{official_name} 排入队列 {node.item}×{produced}",
                before=attempt.pre_queue_count,
                after=max(
                    attempt.post_q_cnt,
                    attempt.post_visual_slots,
                    attempt.pre_queue_count + 1,
                ),
                delta=produced,
                frame_id=post_frame.frame_id,
            ),
            post_frame,
        )

    return "no_change", None, None, post_frame


@dataclass(frozen=True)
class EntryQueueResolution:
    """进厂 `< 5s` 判空分类、受控 5s 等待清空及 5s 兜底复截统一结果。"""

    preempted: bool
    queue_occupied: int
    slot_items: list[str | None] | None
    bldg_in_progress: dict[str, int]
    slot1_remaining_s: float | None


def _credit_dequeued_items(
    runtime: UnifiedProduceRuntime,
    before_in_progress: Mapping[str, int],
    after_in_progress: Mapping[str, int],
) -> None:
    """将等待期间自然出队完工的物品安全计入原始库存与动态进度账本。"""
    for pre_it, pre_cnt in before_in_progress.items():
        after_cnt = after_in_progress.get(pre_it, 0)
        dequeued_n = max(0, int(pre_cnt) - int(after_cnt))
        if dequeued_n <= 0:
            continue
        node_d = runtime.ctx.recipes.get(pre_it)
        cap_d = (
            node_d.stock_cap
            if (node_d is not None and node_d.stock_cap > 0)
            else runtime.proj.native_stock_cap
        )
        new_qty = min(cap_d, runtime.raw_inventory.get(pre_it, 0) + dequeued_n)
        runtime.raw_inventory[pre_it] = new_qty
        runtime.state.dynamic.stock[pre_it] = new_qty
        if runtime.ctx.ledger is not None:
            runtime.ctx.observe_live_stock(pre_it, new_qty)


def _poll_wait_queue_drain_5s(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
    *,
    templates: Sequence[tuple[str, Any, Any]],
    initial_slot_items: list[str | None] | None,
    initial_bldg_in_progress: Mapping[str, int],
    initial_queue_occupied: int,
    initial_slot1_remaining_s: float | None,
    timeout_s: float = DEFAULT_SLOT1_NON_INSTANT_PROBE_S,
    poll_s: float = DEFAULT_SLOT1_PROBE_POLL_S,
) -> tuple[bool, int, list[str | None] | None, dict[str, int], float | None]:
    """受控等待最多 5 秒复截（用于 `< 5s` 判空等待出队，或已标非秒产但倒计时不可读的 5s 兜底）。

    返回 `(preempted, queue_occupied, slot_items, bldg_in_progress, slot1_remaining_s)`。
    """
    fac = _fac_module()
    timeout = max(0.0, float(timeout_s))
    step_poll = max(0.1, float(poll_s))
    start_mono = _read_monotonic_s(runtime.ctx)
    slept_acc = 0.0

    cur_occ = initial_queue_occupied
    cur_slot_items = initial_slot_items
    cur_in_prog = dict(initial_bldg_in_progress)
    cur_rem_s = initial_slot1_remaining_s

    while cur_occ > 0:
        now_mono = _read_monotonic_s(runtime.ctx) if start_mono is not None else None
        real_elapsed = (
            max(0.0, now_mono - start_mono)
            if (start_mono is not None and now_mono is not None)
            else 0.0
        )
        effective_elapsed = max(real_elapsed, slept_acc)
        remaining_wait = timeout - effective_elapsed
        if remaining_wait <= 1e-6:
            break
        step_s = min(step_poll, remaining_wait)
        if sleep_preemptible(runtime.ctx, step_s):
            return True, cur_occ, cur_slot_items, cur_in_prog, cur_rem_s
        slept_acc += step_s

        poll_frame = capture_frame(runtime.ctx)  # type: ignore[arg-type]
        navigator.frame = poll_frame
        new_slot_items: list[str | None] | None = None
        new_in_prog: dict[str, int] = {}
        if templates:
            new_slot_items = fac.identify_queue_slots_self_referenced(
                poll_frame.frame_bgr, templates
            )
            for s_it in new_slot_items:
                if s_it is not None:
                    new_in_prog[s_it] = new_in_prog.get(s_it, 0) + 1
        else:
            q_lines = ocr_roi(
                runtime.ctx,
                poll_frame,
                fac.FACTORY_QUEUE_ROI,
                roi_name="factory_queue",  # type: ignore[arg-type]
            )
            new_in_prog = parse_named_counts(q_lines)

        matched_cnt = sum(new_in_prog.values())
        new_occ = min(
            DEFAULT_QUEUE_CAPACITY,
            max(matched_cnt, fac._observed_queue_occupied_fac(runtime.ctx, poll_frame)),
        )
        new_rem_s: float | None = None
        if new_occ > 0:
            cd_text = " ".join(
                line.text.strip()
                for line in ocr_roi(
                    runtime.ctx,
                    poll_frame,
                    fac.FACTORY_SLOT1_COUNTDOWN_ROI,
                    roi_name="factory_slot1_countdown",  # type: ignore[arg-type]
                )
            )
            cd_raw = parse_duration_seconds_optional(cd_text)
            from backend.engine.factory_progress_ledger import (
                sanitize_factory_countdown_seconds,
            )

            new_rem_s = sanitize_factory_countdown_seconds(cd_raw)

        cur_occ = new_occ
        cur_slot_items = new_slot_items
        cur_in_prog = new_in_prog
        cur_rem_s = new_rem_s

    return False, cur_occ, cur_slot_items, cur_in_prog, cur_rem_s


def resolve_entry_queue_under_5s(
    runtime: UnifiedProduceRuntime,
    navigator: _FactoryRingNavigator,
    *,
    templates: Sequence[tuple[str, Any, Any]],
    slot_items: list[str | None] | None,
    bldg_in_progress: Mapping[str, int],
    queue_occupied: int,
    slot1_remaining_s: float | None,
) -> EntryQueueResolution:
    """单一共享进厂 `< 5s` 队列分类、5s 受控等待清空与 `fallback_probe_5s` 复截 helper（CODING_STANDARDS #3）。

    由 Wave 1 首圈、Wave 2 现场复查与 Wave 1 跨厂秒产收敛三处共同复用，彻底消除漂移：
    - `empty`（整队已知剩余 `< 5s` 且无未知后槽）：统一最多等 5s 出队清空，并补记自然出队库存；
    - `fallback_probe_5s`（非空且倒计时不可读或含未知后槽且已知总长 `< 5s`）：统一执行 5s 兜底复截
      （未定性第 1 槽走 `_probe_and_drain_non_empty_slot1_fac`，已知非秒产第 1 槽走 5s 轮询），并补记出队库存；
    - `non_empty`（已知剩余下界 `>= 5s`）：0 等待直接返回，若第 1 槽倒计时 `> 5s` 顺手确认当日非秒产。
    """
    cur_in_prog = dict(bldg_in_progress)
    if queue_occupied <= 0:
        return EntryQueueResolution(
            preempted=False,
            queue_occupied=0,
            slot_items=slot_items,
            bldg_in_progress=cur_in_prog,
            slot1_remaining_s=None,
        )

    fac = _fac_module()
    raw_slots_for_cls = _expand_queue_slots(
        slot_items, cur_in_prog, queue_occupied=queue_occupied
    )
    cls_slots = [None if s == "__unknown__" else s for s in raw_slots_for_cls]
    entry_cls = classify_entry_queue_snapshot(
        queue_occupied=queue_occupied,
        queue_slots=cls_slots,
        slot1_remaining_s=slot1_remaining_s,
        daily=runtime.state.daily,
        permanent_instant_items=runtime.effective_instant_items,
    )

    if entry_cls.classification == "empty":
        pre_wait_in_prog = dict(cur_in_prog)
        (
            preempted_wait,
            queue_occupied,
            slot_items,
            cur_in_prog,
            slot1_remaining_s,
        ) = _poll_wait_queue_drain_5s(
            runtime,
            navigator,
            templates=templates,
            initial_slot_items=slot_items,
            initial_bldg_in_progress=cur_in_prog,
            initial_queue_occupied=queue_occupied,
            initial_slot1_remaining_s=slot1_remaining_s,
        )
        if preempted_wait:
            runtime.preempted_now = True
            return EntryQueueResolution(
                preempted=True,
                queue_occupied=queue_occupied,
                slot_items=slot_items,
                bldg_in_progress=cur_in_prog,
                slot1_remaining_s=slot1_remaining_s,
            )
        _credit_dequeued_items(runtime, pre_wait_in_prog, cur_in_prog)
        return EntryQueueResolution(
            preempted=False,
            queue_occupied=queue_occupied,
            slot_items=slot_items,
            bldg_in_progress=cur_in_prog,
            slot1_remaining_s=slot1_remaining_s,
        )

    if (
        entry_cls.classification == "fallback_probe_5s"
        and fac._is_instant_probe_enabled_fac(runtime.ctx)
    ):
        slot1_item = (
            slot_items[0]
            if (slot_items and slot_items[0] is not None)
            else next(iter(cur_in_prog.keys()), "")
        )
        slot1_known_non_instant = bool(slot1_item) and (
            slot1_item in runtime.state.daily.daily_non_instant_items
        )
        pre_wait_in_prog = dict(cur_in_prog)
        if not slot1_known_non_instant:
            drain_res = fac._probe_and_drain_non_empty_slot1_fac(
                runtime.ctx,
                runtime.state,
                frame=navigator.frame,
                templates=templates,
                initial_slot1_item=slot1_item or "",
                initial_queue_occupied=queue_occupied,
                initial_slot_items=slot_items,
                initial_bldg_in_progress=cur_in_prog,
                initial_slot1_remaining_s=slot1_remaining_s,
                effective_instant_items=runtime.effective_instant_items,
                prior_observed=runtime.prior_observed,
                newly_observed_instant=runtime.newly_observed_instant,
            )
            navigator.frame = drain_res.latest_frame
            if drain_res.preempted:
                runtime.preempted_now = True
                return EntryQueueResolution(
                    preempted=True,
                    queue_occupied=drain_res.queue_occupied,
                    slot_items=drain_res.slot_items,
                    bldg_in_progress=dict(drain_res.bldg_in_progress),
                    slot1_remaining_s=drain_res.slot1_remaining_s,
                )
            if drain_res.queue_changed:
                _credit_dequeued_items(
                    runtime, pre_wait_in_prog, drain_res.bldg_in_progress
                )
            return EntryQueueResolution(
                preempted=False,
                queue_occupied=drain_res.queue_occupied,
                slot_items=drain_res.slot_items,
                bldg_in_progress=dict(drain_res.bldg_in_progress),
                slot1_remaining_s=drain_res.slot1_remaining_s,
            )

        (
            preempted_wait,
            queue_occupied,
            slot_items,
            cur_in_prog,
            slot1_remaining_s,
        ) = _poll_wait_queue_drain_5s(
            runtime,
            navigator,
            templates=templates,
            initial_slot_items=slot_items,
            initial_bldg_in_progress=cur_in_prog,
            initial_queue_occupied=queue_occupied,
            initial_slot1_remaining_s=slot1_remaining_s,
        )
        if preempted_wait:
            runtime.preempted_now = True
            return EntryQueueResolution(
                preempted=True,
                queue_occupied=queue_occupied,
                slot_items=slot_items,
                bldg_in_progress=cur_in_prog,
                slot1_remaining_s=slot1_remaining_s,
            )
        _credit_dequeued_items(runtime, pre_wait_in_prog, cur_in_prog)
        return EntryQueueResolution(
            preempted=False,
            queue_occupied=queue_occupied,
            slot_items=slot_items,
            bldg_in_progress=cur_in_prog,
            slot1_remaining_s=slot1_remaining_s,
        )

    # non_empty（或未开启探测的兜底态）-> 0 等待直判非空；
    # 若第 1 槽自身实测倒计时严格 > 5s，顺手 0 等待确认该品为当日非秒产（含误标永久秒产自愈降级）
    if (
        slot1_remaining_s is not None
        and float(slot1_remaining_s) > DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS
    ):
        slot1_head = (
            slot_items[0]
            if (slot_items and slot_items[0] is not None)
            else next(iter(cur_in_prog.keys()), "")
        )
        if slot1_head and slot1_head != "__unknown__":
            fac._confirm_long_non_instant_fac(
                runtime.ctx, runtime.state, slot1_head, None
            )
            runtime.effective_instant_items.discard(slot1_head)

    return EntryQueueResolution(
        preempted=False,
        queue_occupied=queue_occupied,
        slot_items=slot_items,
        bldg_in_progress=cur_in_prog,
        slot1_remaining_s=slot1_remaining_s,
    )
