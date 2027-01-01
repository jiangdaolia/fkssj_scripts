"""基地生产建筑安全点击、选槽、进出厂与环状步进导航（L3，依赖 `layout` / `vision` / `ledger_sync`）。"""

from __future__ import annotations

from collections.abc import Sequence

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import ActionEvidence
from backend.engine.modules.island._supply_helpers import reset_stage1_equip_camera
from backend.engine.modules.island.factory.layout import (
    FACTORY_CLAIMABLE_PT,
    FACTORY_CLAIMABLE_ROI,
    FACTORY_DETAIL_ROI,
    FACTORY_NEXT_ARROW_PT,
    FACTORY_PREV_ARROW_PT,
    FACTORY_RECIPE_SCROLL_FROM_PT,
    FACTORY_RECIPE_SCROLL_TO_PT,
    FACTORY_RECIPE_SLOT_XS,
    FACTORY_RECIPE_SLOT_YS,
    FACTORY_TITLE_RECAPTURE_DELAY_S,
    FACTORY_TITLE_RECAPTURE_MAX_ATTEMPTS,
    FACTORY_TITLE_ROI,
    FALLBACK_START_FACTORY_PT,
    START_FACTORY_PT,
    _DIRECT_ENTRY_MISSED_KEYS,
    _STAGE1_CAMERA_RESET_KEY,
)
from backend.engine.modules.island.factory.ledger_sync import (
    _factory_loop_direction,
    _is_live_rhythm_fac,
    _post_click_settle_s_fac,
)
from backend.engine.modules.island.factory.vision import (
    ordered_recipes_for_building,
    parse_factory_detail_stock,
    parse_factory_title,
    resolve_recipe_slot_index,
)
from backend.engine.recipe_dag import RecipeNode
from backend.engine.shared.modals import is_shortage_modal_open
from backend.engine.shared.navigation import has_red_back_button
from backend.engine.shared.vision_io import (
    RED_BACK_PT,
    SHORTAGE_MODAL_CLOSE_X_PT,
    capture_frame,
    click_verified_modal_control,
    is_clean_hud_frame,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
    safe_drag,
    sleep_interruptible,
)
from backend.vision.pipeline import has_red_back_btn
from backend.vision.ports import CapturedFrame


def _safe_click_fac(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    eff_settle = (
        _post_click_settle_s_fac(ctx) if settle_s is None else max(0.0, float(settle_s))
    )
    safe_click(
        ctx,  # type: ignore[arg-type]
        x,
        y,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=eff_settle,
    )


def _safe_drag_fac(
    ctx: TaskExecutionContext | CycleContext,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    label: str,
    settle_s: float | None = None,
) -> None:
    eff_settle = (
        _post_click_settle_s_fac(ctx) if settle_s is None else max(0.0, float(settle_s))
    )
    safe_drag(
        ctx,  # type: ignore[arg-type]
        x1,
        y1,
        x2,
        y2,
        label=label,
        settle_s=eff_settle,
    )


def _click_verified_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    anchor_name: str,
    expected_pt: tuple[float, float] | None,
    panel_verified: bool,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> bool:
    eff_settle = (
        _post_click_settle_s_fac(ctx) if settle_s is None else max(0.0, float(settle_s))
    )
    return click_verified_modal_control(
        ctx,  # type: ignore[arg-type]
        frame,
        anchor_name=anchor_name,
        expected_pt=expected_pt,
        panel_verified=panel_verified,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=eff_settle,
    )


def _dismiss_shortage_modal_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "stage_shortage_modal_close",
) -> bool:
    if not is_shortage_modal_open(ctx, frame):
        return False
    return _click_verified_fac(
        ctx,
        frame,
        anchor_name="shortage_modal_close_x",
        expected_pt=SHORTAGE_MODAL_CLOSE_X_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
    )


def _frame_has_red_back_fac(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    """判定当前画面是否处于带左下角红色返回键的子面板（绝不在无红返主城误点左下角闯关）。"""
    require_ports(ctx)  # type: ignore[arg-type]
    if has_red_back_button(ctx, frame):
        return True
    return bool(has_red_back_btn(frame.frame_bgr))


def _ensure_stage1_camera_reset_fac(ctx: TaskExecutionContext | CycleContext) -> None:
    if ctx.get_module_output(_STAGE1_CAMERA_RESET_KEY):
        return
    reset_stage1_equip_camera(
        ctx,
        click_fn=_safe_click_fac,
        base_settle=_post_click_settle_s_fac(ctx),
    )


def _is_frame_clean_hud_fac(
    ctx: TaskExecutionContext | CycleContext, frame: CapturedFrame
) -> bool:
    return is_clean_hud_frame(ctx, frame)


def _select_recipe_slot_fac(
    ctx: TaskExecutionContext | CycleContext,
    *,
    official_name: str,
    node: RecipeNode,
    slot_fallback_idx: int,
    is_instant_mode: bool,
    ordered_recipes: Sequence[RecipeNode] | None = None,
    scroll_state: dict[str, bool] | None = None,
    already_selected: bool = False,
) -> None:
    """确保配方格已选中（`already_selected=True` 时跳过重复 `select_recipe` 点击，免冗余滚动与 OCR）。"""
    if already_selected:
        return
    bldg_recipes = (
        list(ordered_recipes)
        if ordered_recipes is not None
        else ordered_recipes_for_building(ctx.recipes, official_name)
    )
    slot_idx = resolve_recipe_slot_index(
        node,
        ordered_recipes=bldg_recipes,
        fallback_idx=slot_fallback_idx,
    )
    state_ref = scroll_state if scroll_state is not None else {"row3": False}
    if slot_idx >= 10:
        if not state_ref.get("row3", False):
            _safe_drag_fac(
                ctx,
                FACTORY_RECIPE_SCROLL_FROM_PT[0],
                FACTORY_RECIPE_SCROLL_FROM_PT[1],
                FACTORY_RECIPE_SCROLL_TO_PT[0],
                FACTORY_RECIPE_SCROLL_TO_PT[1],
                label=f"stage4:scroll_recipe_row3:{official_name}",
            )
            state_ref["row3"] = True
        col = (slot_idx - 10) % len(FACTORY_RECIPE_SLOT_XS)
        slot_pt = (FACTORY_RECIPE_SLOT_XS[col], FACTORY_RECIPE_SLOT_YS[1])
    else:
        if state_ref.get("row3", False) and slot_idx < 5:
            _safe_drag_fac(
                ctx,
                FACTORY_RECIPE_SCROLL_TO_PT[0],
                FACTORY_RECIPE_SCROLL_TO_PT[1],
                FACTORY_RECIPE_SCROLL_FROM_PT[0],
                FACTORY_RECIPE_SCROLL_FROM_PT[1],
                label=f"stage4:scroll_recipe_top:{official_name}",
            )
            state_ref["row3"] = False
        if state_ref.get("row3", False) and 5 <= slot_idx < 10:
            slot_pt = (
                FACTORY_RECIPE_SLOT_XS[slot_idx - 5],
                FACTORY_RECIPE_SLOT_YS[0],
            )
        else:
            col = slot_idx % len(FACTORY_RECIPE_SLOT_XS)
            row = (slot_idx // len(FACTORY_RECIPE_SLOT_XS)) % len(
                FACTORY_RECIPE_SLOT_YS
            )
            slot_pt = (FACTORY_RECIPE_SLOT_XS[col], FACTORY_RECIPE_SLOT_YS[row])

    _safe_click_fac(
        ctx,
        slot_pt[0],
        slot_pt[1],
        label=f"stage4:select_recipe:{official_name}:{node.item}",
        safe_radius_px=4.0,
        settle_s=0.05 if is_instant_mode else None,
    )


def _withdraw_factory_panel_common(
    ctx: TaskExecutionContext,
    *,
    shortage_label: str,
    close_label: str,
) -> None:
    """工厂系列任务共享幂等撤退：已在干净 HUD 直接返回，优先关闭缺料弹窗，否则点击红返关闭工厂面板。"""
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    if ctx.ports is None:
        return
    frame = capture_frame(ctx)  # type: ignore[arg-type]
    if _is_frame_clean_hud_fac(ctx, frame):
        return
    if _dismiss_shortage_modal_fac(ctx, frame, label=shortage_label):
        after = capture_frame(ctx)  # type: ignore[arg-type]
        if _is_frame_clean_hud_fac(ctx, after):
            return
    _safe_click_fac(
        ctx,
        RED_BACK_PT[0],
        RED_BACK_PT[1],
        label=close_label,
    )
    if _is_live_rhythm_fac(ctx):
        # 真机工厂面板关闭动画需 ~0.35~0.5s，确认退回干净 HUD 再交还内核 exit_gate，避免重复点击红返误触发降级
        for _wait_idx in range(5):
            post_close = capture_frame(ctx)  # type: ignore[arg-type]
            if _is_frame_clean_hud_fac(ctx, post_close):
                return
            sleep_interruptible(ctx, 0.15)  # type: ignore[arg-type]
        retry_frame = capture_frame(ctx)  # type: ignore[arg-type]
        if _is_frame_clean_hud_fac(ctx, retry_frame):
            return
        if _dismiss_shortage_modal_fac(ctx, retry_frame, label=shortage_label):
            after_retry = capture_frame(ctx)  # type: ignore[arg-type]
            if _is_frame_clean_hud_fac(ctx, after_retry):
                return
        _safe_click_fac(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label=f"{close_label}_retry",
        )
        for _wait_idx in range(4):
            post_retry = capture_frame(ctx)  # type: ignore[arg-type]
            if _is_frame_clean_hud_fac(ctx, post_retry):
                return
            sleep_interruptible(ctx, 0.15)  # type: ignore[arg-type]


def _step_factory_ring_common(
    ctx: TaskExecutionContext | CycleContext,
    direction: str = "prev",
    *,
    frame: CapturedFrame,
    panel_verified: bool = True,
    stage_prefix: str = "stage1",
) -> bool:
    if direction != "next":
        _safe_click_fac(
            ctx,
            FACTORY_PREV_ARROW_PT[0],
            FACTORY_PREV_ARROW_PT[1],
            label=f"{stage_prefix}:factory_prev_arrow",
            safe_radius_px=6.0,
        )
        # 切厂已移动基地地图视口，退回主界面后不再处于装备厂基准镜头，必须失效复位缓存
        ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
        return True
    stepped = _click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_next_arrow",
        expected_pt=FACTORY_NEXT_ARROW_PT,
        panel_verified=panel_verified,
        label=f"{stage_prefix}:factory_next_arrow",
        safe_radius_px=6.0,
    )
    if stepped:
        ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
    return stepped


def _is_live_title_recapture_allowed_fac(
    ctx: TaskExecutionContext | CycleContext,
) -> bool:
    """仅在实机活跃时钟且非离线固定 `_frames` 夹具时启用标题首帧失败后的复拍兜底。"""
    ports = getattr(ctx, "ports", None)
    if ports is None:
        return False
    if hasattr(ports.window, "_frames"):
        return False
    return not bool(getattr(ports.clock, "is_virtual", False))


def _recapture_factory_title_once_if_needed_fac(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    official_name: str | None,
    level: int | None,
    raw_title: str,
    *,
    shortage_label: str = "stage_shortage_modal_close",
) -> tuple[CapturedFrame, str | None, int | None, str]:
    """标题首帧识别失败且处于实机活跃时钟时，短等复拍待收获浮字飘散。

    - 若读出非空污染文本（典型为上一座工厂收气泡弹出的多条收获横幅叠在标题栏上），
      按 `FACTORY_TITLE_RECAPTURE_DELAY_S`（0.5s）最多轮询 `FACTORY_TITLE_RECAPTURE_MAX_ATTEMPTS`（5）次，
      一旦横幅飘散识别出合法工厂标题即立刻返回；
    - 若首帧标题为空且第 1 次复拍后仍为空（多为面板未打开而非浮字遮挡），仅复拍 1 次即提前返回。
    """
    if official_name is not None or not _is_live_title_recapture_allowed_fac(ctx):
        return frame, official_name, level, raw_title

    cur_frame = frame
    cur_official = official_name
    cur_level = level
    cur_raw = raw_title
    had_contaminated_text = bool(str(cur_raw or "").strip())

    for attempt_idx in range(FACTORY_TITLE_RECAPTURE_MAX_ATTEMPTS):
        sleep_interruptible(ctx, FACTORY_TITLE_RECAPTURE_DELAY_S)  # type: ignore[arg-type]
        cur_frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, cur_frame, label=shortage_label)
        retry_lines = ocr_roi(
            ctx,
            cur_frame,
            FACTORY_TITLE_ROI,
            roi_name="factory_title",  # type: ignore[arg-type]
        )
        cur_official, cur_level, cur_raw = parse_factory_title(retry_lines)
        if cur_official is not None:
            return cur_frame, cur_official, cur_level, cur_raw
        if str(cur_raw or "").strip():
            had_contaminated_text = True
        elif attempt_idx == 0 and not had_contaminated_text:
            break

    return cur_frame, cur_official, cur_level, cur_raw


def _open_start_factory_common(
    ctx: TaskExecutionContext | CycleContext,
    *,
    stage_prefix: str,
) -> tuple[CapturedFrame, str | None, int | None, str]:
    """点击起点金属厂入口进入面板：若首击命中待领成品气泡导致标题为空，自动补点第 2 下；仍未打开则尝试选种厂备选入口。"""
    _safe_click_fac(
        ctx,
        START_FACTORY_PT[0],
        START_FACTORY_PT[1],
        label=f"{stage_prefix}:open_start_factory",
    )
    frame = capture_frame(ctx)  # type: ignore[arg-type]
    _dismiss_shortage_modal_fac(ctx, frame)
    title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")  # type: ignore[arg-type]
    official_name, level, raw_title = parse_factory_title(title_lines)

    if official_name is None and not raw_title:
        _safe_click_fac(
            ctx,
            START_FACTORY_PT[0],
            START_FACTORY_PT[1],
            label=f"{stage_prefix}:open_start_factory_retry",
        )
        frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, frame)
        title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")  # type: ignore[arg-type]
        official_name, level, raw_title = parse_factory_title(title_lines)

    if official_name is None and not raw_title:
        for attempt_idx in range(2):
            suffix = "_retry" if attempt_idx > 0 else ""
            _safe_click_fac(
                ctx,
                FALLBACK_START_FACTORY_PT[0],
                FALLBACK_START_FACTORY_PT[1],
                label=f"{stage_prefix}:open_fallback_factory{suffix}",
            )
            frame = capture_frame(ctx)  # type: ignore[arg-type]
            _dismiss_shortage_modal_fac(ctx, frame)
            title_lines = ocr_roi(
                ctx,
                frame,
                FACTORY_TITLE_ROI,
                roi_name="factory_title",  # type: ignore[arg-type]
            )
            official_name, level, raw_title = parse_factory_title(title_lines)
            if official_name is not None or raw_title:
                break

    if official_name is None:
        frame, official_name, level, raw_title = (
            _recapture_factory_title_once_if_needed_fac(
                ctx, frame, official_name, level, raw_title
            )
        )

    return frame, official_name, level, raw_title


def enter_factory_ring_to_building(
    ctx: TaskExecutionContext | CycleContext,
    target_official_name: str,
    *,
    stage_prefix: str,
    max_ring_steps: int = 15,
    direct_entry_pt: tuple[float, float] | None = None,
    direct_pivot_pt: tuple[float, float] | None = None,
) -> tuple[CapturedFrame | None, int | None, str, str]:
    """从干净主界面进入工厂面板并定位目标单座建筑。

    若提供 `direct_entry_pt`（可选配合 `direct_pivot_pt`，例如先点 1 号田 `(235, 1185)` 居中并收起面板，
    将选种厂完整挪出任务栏与钻石黑名单夹缝，再直点 `(620, 1080)`）且处于实机模式，
    则先直达该建筑（0 次 `<` 箭头绕行全厂环）；若未命中目标建筑则记录本次账号直达失配
    避免同会话重复误点，并自动回退到 `_open_start_factory_common` + `_factory_loop_direction(ctx)`（默认左侧 `<` 箭头）兜底定位。
    """
    _ensure_stage1_camera_reset_fac(ctx)
    ports = getattr(ctx, "ports", None)
    force_direct = bool(ctx.get_module_output("_factory_force_direct_entry"))
    is_live_window = ports is not None and not hasattr(ports.window, "_frames")
    direct_miss_key = (
        (
            int(getattr(ctx, "account_id", 0)),
            str(target_official_name),
            (round(float(direct_entry_pt[0]), 1), round(float(direct_entry_pt[1]), 1)),
        )
        if direct_entry_pt is not None
        else None
    )
    ctx_missed_raw = ctx.get_module_output("_factory_direct_entry_missed_keys")
    ctx_missed: set[tuple[int, str, tuple[float, float]]] = (
        set(ctx_missed_raw)
        if isinstance(ctx_missed_raw, (set, frozenset, list, tuple))
        else set()
    )
    already_missed = (
        direct_miss_key is not None
        and not force_direct
        and (
            direct_miss_key in ctx_missed
            or (is_live_window and direct_miss_key in _DIRECT_ENTRY_MISSED_KEYS)
        )
    )
    use_direct = (
        direct_entry_pt is not None
        and not already_missed
        and (force_direct or is_live_window)
    )
    frame: CapturedFrame | None = None
    official_name: str | None = None
    level: int | None = None
    raw_title = ""

    if use_direct and direct_entry_pt is not None:
        if direct_pivot_pt is not None:
            _safe_click_fac(
                ctx,
                direct_pivot_pt[0],
                direct_pivot_pt[1],
                label=f"{stage_prefix}:direct_pivot",
            )
            _safe_click_fac(
                ctx,
                447.0,
                320.0,
                label=f"{stage_prefix}:direct_pivot_dismiss",
            )
            ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, False)
        _safe_click_fac(
            ctx,
            direct_entry_pt[0],
            direct_entry_pt[1],
            label=f"{stage_prefix}:open_direct_building",
        )
        frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, frame)
        title_lines = ocr_roi(
            ctx,
            frame,
            FACTORY_TITLE_ROI,
            roi_name="factory_title",  # type: ignore[arg-type]
        )
        official_name, level, raw_title = parse_factory_title(title_lines)
        if official_name == target_official_name:
            return frame, level, raw_title, ""
        # 实机建筑布局因账号而异：直达坐标未命中目标建筑时记忆失配，本会话后续直接走标准起始厂避免重复误点
        if direct_miss_key is not None:
            ctx_missed.add(direct_miss_key)
            ctx.set_module_output("_factory_direct_entry_missed_keys", ctx_missed)
            if is_live_window:
                _DIRECT_ENTRY_MISSED_KEYS.add(direct_miss_key)
        if official_name is None:
            # 未进入工厂面板（如误点到空地或农田）：若非干净主界面先安全收起，再复位回装备厂走标准起始厂兜底
            if not _is_frame_clean_hud_fac(ctx, frame):
                hud_res = None
                if ports is not None:
                    try:
                        hud_res = ports.vision.check_clean_hud(frame.frame_bgr)
                    except RuntimeError:
                        hud_res = None
                if hud_res is not None and hud_res.has_red_back_button:
                    _safe_click_fac(
                        ctx,
                        RED_BACK_PT[0],
                        RED_BACK_PT[1],
                        label=f"{stage_prefix}:direct_miss_red_back",
                    )
                else:
                    _safe_click_fac(
                        ctx,
                        447.0,
                        320.0,
                        label=f"{stage_prefix}:direct_miss_dismiss",
                    )
            if direct_pivot_pt is not None:
                _ensure_stage1_camera_reset_fac(ctx)
            frame, official_name, level, raw_title = _open_start_factory_common(
                ctx, stage_prefix=stage_prefix
            )
    else:
        frame, official_name, level, raw_title = _open_start_factory_common(
            ctx, stage_prefix=stage_prefix
        )

    if official_name is None:
        return (
            frame,
            level,
            raw_title,
            f"未能进入起始工厂面板以定位{target_official_name}",
        )
    if official_name == target_official_name:
        return frame, level, raw_title, ""
    loop_direction = _factory_loop_direction(ctx)
    for _ in range(max(0, int(max_ring_steps))):
        if not _step_factory_ring_common(
            ctx,
            loop_direction,
            frame=frame,
            panel_verified=True,
            stage_prefix=stage_prefix,
        ):
            break
        frame = capture_frame(ctx)  # type: ignore[arg-type]
        _dismiss_shortage_modal_fac(ctx, frame)
        title_lines = ocr_roi(ctx, frame, FACTORY_TITLE_ROI, roi_name="factory_title")  # type: ignore[arg-type]
        official_name, level, raw_title = parse_factory_title(title_lines)
        if official_name is None:
            frame, official_name, level, raw_title = (
                _recapture_factory_title_once_if_needed_fac(
                    ctx, frame, official_name, level, raw_title
                )
            )
        if official_name == target_official_name:
            return frame, level, raw_title, ""
        if official_name is None and not raw_title:
            break
    return frame, level, raw_title, f"未定位到{target_official_name}"


def withdraw_factory_panel(
    ctx: TaskExecutionContext | CycleContext,
    *,
    shortage_label: str,
    close_label: str,
) -> None:
    """公共幂等规范撤退回干净主界面。"""
    _withdraw_factory_panel_common(
        ctx,
        shortage_label=shortage_label,
        close_label=close_label,
    )


def click_factory_recipe_slot(
    ctx: TaskExecutionContext | CycleContext,
    col: int,
    row: int,
    *,
    label: str,
) -> None:
    """安全点击工厂面板指定行列的配方槽位。"""
    _safe_click_fac(
        ctx,
        FACTORY_RECIPE_SLOT_XS[col],
        FACTORY_RECIPE_SLOT_YS[row],
        label=label,
        safe_radius_px=4.0,
    )


def claim_factory_claimable_bubble(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str,
    summary: str = "选种厂收取待领种子气泡",
) -> tuple[bool, CapturedFrame, ActionEvidence | None]:
    """检测并安全收取工厂面板右上角待领气泡，附带库存增量正交证据。"""
    claim_lines = ocr_roi(
        ctx, frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable"
    )  # type: ignore[arg-type]
    claim_text = "".join(line.text for line in claim_lines)
    if "可领取" not in claim_text and "领取" not in claim_text:
        return False, frame, None
    pre_detail = parse_factory_detail_stock(
        ocr_roi(ctx, frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
    )
    pre_total = sum(pre_detail.values())
    clicked = _click_verified_fac(
        ctx,
        frame,
        anchor_name="factory_claimable",
        expected_pt=FACTORY_CLAIMABLE_PT,
        panel_verified=True,
        label=label,
        safe_radius_px=4.0,
    )
    if not clicked:
        return False, frame, None
    post_frame = capture_frame(ctx)  # type: ignore[arg-type]
    post_detail = parse_factory_detail_stock(
        ocr_roi(ctx, post_frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")  # type: ignore[arg-type]
    )
    post_total = sum(post_detail.values())
    if post_total > pre_total:
        return (
            True,
            post_frame,
            ActionEvidence(
                kind="factory_claim_stock_delta",
                summary=summary,
                before=pre_total,
                after=post_total,
                delta=post_total - pre_total,
                frame_id=post_frame.frame_id,
            ),
        )
    return False, frame, None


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
