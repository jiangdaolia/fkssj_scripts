"""家园工坊确定性五级进场导航、每级正交验真与幂等规范撤退（ADR-0028，Issue #215）。

进场链路（基地干净主界面 → 家园工坊）：
1. 居民需求复位视口：点击左侧居民需求快捷入口 `(65, 1125)` → 验真进入居民广场 → 点红返回 `(75, 1565)` 回干净主界面；
2. 左下拖移定位指挥中心：安全区向右上拖动 `(240, 1060) → (620, 640)` → OCR 验真检出「指挥中心」；
3. 点击指挥中心 → OCR 验真出现「庇护所」气泡 → 点击安全气泡点 `(360, 1200)` 进入庇护所；
4. 庇护所正交验真（左侧「家装图鉴」/「英雄入住」+ 红返回/「工坊」）→ 点击右下「工坊」安全点 `(860, 1565)`；
5. 工坊双锚点正交验真（左下「仓库」+ 右下「庇护所」且无模态遮挡）并同步发布工坊 Layer A 禁区公告板。

规范撤退（幂等，外层硬中断零点击穿透）：
- 已在基地干净主界面：零点击清理工坊公告板后直接返回；
- 工坊内有模态遮挡：先点安全暗区 `(100, 180)` 收起模态；
- 工坊内：优先经 `homeland_workshop` 强上下文证明点击右下「庇护所」`(798, 1565)`，必要时回退右侧安全点 `(860, 1565)`；
- 庇护所/居民广场（存在红返回）：点击左下红返回 `(75, 1565)` 返回基地干净主界面。
"""

from __future__ import annotations

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.modules.island._homeland_safety import (
    ALL_HOMELAND_MODAL_KINDS,
    clear_homeland_hazards,
    homeland_context_click,
    verify_workshop_frame,
)
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
    safe_drag,
)
from backend.engine.modules.island.resident import RESIDENT_SHORTCUT_PT
from backend.vision.calibration import ContextProofRejectedError
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.world_safety import normalize_ocr_text

# ---------------------------------------------------------------------------
# 实机标定 ROI 与零黑名单导航坐标（894×1674 基准）
# ---------------------------------------------------------------------------

RESIDENT_TITLE_ROI: tuple[int, int, int, int] = (200, 140, 700, 260)
COMMAND_CENTER_SCAN_ROI: tuple[int, int, int, int] = (120, 720, 640, 1280)
COMMAND_CENTER_BUBBLE_ROI: tuple[int, int, int, int] = (110, 1130, 560, 1360)
SHELTER_LEFT_ANCHORS_ROI: tuple[int, int, int, int] = (20, 380, 190, 630)
SHELTER_WORKSHOP_BTN_ROI: tuple[int, int, int, int] = (710, 1500, 885, 1640)

# 向右上拖拽屏幕以令镜头向左下/西南移动露出指挥中心（起终点严格远离 10 类黑名单）
PAN_TO_COMMAND_CENTER_START: tuple[float, float] = (240.0, 1060.0)
PAN_TO_COMMAND_CENTER_END: tuple[float, float] = (620.0, 640.0)
COMMAND_CENTER_DEFAULT_PT: tuple[float, float] = (350.0, 1040.0)
# 指挥中心「庇护所」气泡上半安全圆心（y=1200 < shortage_modal_buy_diamond y1=1215，零黑名单）
COMMAND_CENTER_SHELTER_BUBBLE_PT: tuple[float, float] = (360.0, 1200.0)
# 庇护所右下「工坊」按钮右侧零黑名单安全点（按钮 x=[715..878], y=[1508..1622]；resident_active_refresh x2=845）
SHELTER_ENTER_WORKSHOP_PT: tuple[float, float] = (860.0, 1565.0)
# 工坊右下「庇护所」按钮中心（经强上下文证明点击）及右侧零黑名单回退安全点
HOMELAND_SHELTER_EXIT_PT: tuple[float, float] = (798.0, 1565.0)
HOMELAND_WORKSHOP_EXIT_SAFE_PT: tuple[float, float] = (860.0, 1565.0)
# 工坊模态外安全暗区点击点（避开全部 10 类黑名单与工坊 Layer A 禁区）
HOMELAND_MODAL_OUTSIDE_SAFE_PT: tuple[float, float] = (100.0, 180.0)
# 基地非模态气泡收起安全点
BASE_SAFE_DISMISS_PT: tuple[float, float] = (447.0, 320.0)

_SHELTER_LEFT_KEYWORDS: tuple[str, ...] = ("家装图鉴", "英雄入住")
_RESIDENT_KEYWORDS: tuple[str, ...] = ("居民需求", "居民广场", "满足")
_MAX_PAN_ATTEMPTS: int = 2
_MAX_WITHDRAW_STEPS: int = 6


def _has_red_back(ctx: CycleContext, frame: CapturedFrame) -> bool:
    ports = getattr(ctx, "ports", None)
    if ports is None:
        return False
    try:
        hud = ports.vision.check_clean_hud(frame.frame_bgr)
        return bool(hud.has_red_back_button)
    except RuntimeError:
        return False


def _ocr_has_keyword(lines: list[OcrLine], keywords: tuple[str, ...]) -> tuple[bool, str]:
    joined = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
    norm = normalize_ocr_text(joined)
    hit = any(kw in joined or kw in norm for kw in keywords)
    return hit, joined


def _find_line_center_abs(
    lines: list[OcrLine],
    roi: tuple[int, int, int, int],
    keyword: str,
) -> tuple[float, float] | None:
    rx1, ry1, _, _ = roi
    for ln in lines:
        norm = normalize_ocr_text(ln.text)
        if keyword in ln.text or keyword in norm:
            bx1, by1, bx2, by2 = ln.bbox
            if bx2 > bx1 and by2 > by1:
                return (rx1 + (bx1 + bx2) / 2.0, ry1 + (by1 + by2) / 2.0)
            return ((roi[0] + roi[2]) / 2.0, (roi[1] + roi[3]) / 2.0)
    return None


def is_shelter_home_frame(ctx: CycleContext, frame: CapturedFrame) -> tuple[bool, str]:
    """正交验真当前帧是否处于指挥中心庇护所主界面（非 clean_hud + 左侧家装图鉴/英雄入住 + 红返回或工坊入口）。"""
    if is_clean_hud_frame(ctx, frame):
        return False, "clean_hud"
    left_lines = ocr_roi(
        ctx, frame, SHELTER_LEFT_ANCHORS_ROI, roi_name="homeland_shelter_left_anchors"
    )
    left_ok, left_text = _ocr_has_keyword(left_lines, _SHELTER_LEFT_KEYWORDS)
    if not left_ok:
        return False, left_text
    if _has_red_back(ctx, frame):
        return True, left_text
    ws_lines = ocr_roi(
        ctx, frame, SHELTER_WORKSHOP_BTN_ROI, roi_name="homeland_shelter_workshop_btn"
    )
    ws_ok, ws_text = _ocr_has_keyword(ws_lines, ("工坊",))
    if ws_ok:
        return True, f"{left_text} {ws_text}".strip()
    return False, left_text


def _reset_camera_via_resident(
    ctx: CycleContext,
    *,
    wait_s: float,
) -> tuple[bool, str, CapturedFrame]:
    """Step 1：经左侧居民需求快捷入口复位基地中心视口并验真回到干净主界面。"""
    raise_if_interrupted(ctx)
    safe_click(
        ctx,
        RESIDENT_SHORTCUT_PT[0],
        RESIDENT_SHORTCUT_PT[1],
        label="homeland:nav:resident_reset_open",
        safe_radius_px=6.0,
        settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
    )
    res_frame = capture_frame(ctx)
    if is_clean_hud_frame(ctx, res_frame):
        return False, "点击居民需求后仍停留在干净主界面，视口复位未生效", res_frame

    title_lines = ocr_roi(
        ctx, res_frame, RESIDENT_TITLE_ROI, roi_name="homeland_resident_title"
    )
    res_ok, res_text = _ocr_has_keyword(title_lines, _RESIDENT_KEYWORDS)
    if not res_ok and not _has_red_back(ctx, res_frame):
        return False, f"居民需求视口复位未验真（OCR={res_text!r}）", res_frame

    safe_click(
        ctx,
        RED_BACK_PT[0],
        RED_BACK_PT[1],
        label="homeland:nav:resident_reset_back",
        safe_radius_px=6.0,
        settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
    )
    hud_frame = capture_frame(ctx)
    if not is_clean_hud_frame(ctx, hud_frame):
        return False, "居民需求红返回后未恢复基地干净主界面", hud_frame
    return True, "", hud_frame


def _pan_and_locate_command_center(
    ctx: CycleContext,
    *,
    wait_s: float,
) -> tuple[tuple[float, float] | None, str, CapturedFrame]:
    """Step 2：安全区向右上拖动定位指挥中心并经 OCR 正交验真返回安全点击坐标。"""
    last_frame = capture_frame(ctx)
    last_text = ""
    for attempt in range(_MAX_PAN_ATTEMPTS):
        raise_if_interrupted(ctx)
        safe_drag(
            ctx,
            PAN_TO_COMMAND_CENTER_START[0],
            PAN_TO_COMMAND_CENTER_START[1],
            PAN_TO_COMMAND_CENTER_END[0],
            PAN_TO_COMMAND_CENTER_END[1],
            label=f"homeland:nav:pan_command_center_{attempt + 1}",
            duration_s=0.45 if wait_s > 0.0 else 0.0,
            steps=10,
            settle_s=max(0.5, wait_s) if wait_s > 0.0 else 0.0,
        )
        last_frame = capture_frame(ctx)
        lines = ocr_roi(
            ctx, last_frame, COMMAND_CENTER_SCAN_ROI, roi_name="homeland_command_center"
        )
        hit, last_text = _ocr_has_keyword(lines, ("指挥中心",))
        if hit:
            center = _find_line_center_abs(lines, COMMAND_CENTER_SCAN_ROI, "指挥中心")
            if center is not None:
                # 文字标签在建筑顶部，向下偏移 110px 落于指挥中心建筑主体安全区
                cx = max(230.0, min(520.0, center[0] + 40.0))
                cy = max(920.0, min(1160.0, center[1] + 110.0))
                return (cx, cy), last_text, last_frame
            return COMMAND_CENTER_DEFAULT_PT, last_text, last_frame
    return None, last_text, last_frame


def _open_shelter_from_command_center(
    ctx: CycleContext,
    *,
    cmd_pt: tuple[float, float],
    wait_s: float,
) -> tuple[bool, str, CapturedFrame]:
    """Step 3：点击指挥中心 → 验真出现「庇护所」气泡 → 点击安全气泡点进入庇护所。"""
    raise_if_interrupted(ctx)
    safe_click(
        ctx,
        cmd_pt[0],
        cmd_pt[1],
        label="homeland:nav:click_command_center",
        safe_radius_px=6.0,
        settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
    )
    bubble_frame = capture_frame(ctx)
    bubble_lines = ocr_roi(
        ctx, bubble_frame, COMMAND_CENTER_BUBBLE_ROI, roi_name="homeland_command_bubble"
    )
    has_shelter, bubble_text = _ocr_has_keyword(bubble_lines, ("庇护所",))
    if not has_shelter:
        return False, f"点击指挥中心后未检出庇护所气泡（OCR={bubble_text!r}）", bubble_frame

    shelter_center = _find_line_center_abs(bubble_lines, COMMAND_CENTER_BUBBLE_ROI, "庇护所")
    if shelter_center is not None:
        # 严格将点击 Y 钳制在 <= 1200 以避开 shortage_modal_buy_diamond (y1=1215)
        bx = max(315.0, min(420.0, shelter_center[0]))
        by = max(1165.0, min(1200.0, shelter_center[1] - 95.0))
        bubble_pt = (bx, by)
    else:
        bubble_pt = COMMAND_CENTER_SHELTER_BUBBLE_PT

    safe_click(
        ctx,
        bubble_pt[0],
        bubble_pt[1],
        label="homeland:nav:click_shelter_bubble",
        safe_radius_px=4.0,
        settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
    )
    shelter_frame = capture_frame(ctx)
    shelter_ok, shelter_text = is_shelter_home_frame(ctx, shelter_frame)
    if not shelter_ok:
        return False, f"未通过庇护所主界面正交验真（OCR={shelter_text!r}）", shelter_frame
    return True, shelter_text, shelter_frame


def enter_homeland_workshop(ctx: CycleContext) -> EntryVerificationResult:
    """从基地干净主界面经确定性五级跃迁进入家园工坊并完成双锚点正交验真。"""
    raise_if_interrupted(ctx)
    wait_s = post_click_settle_s(ctx)

    # 快速短路：若当前帧已在工坊双锚点验真通过且无模态遮挡，直接返回成功
    initial_frame = capture_frame(ctx)
    init_ver = verify_workshop_frame(ctx, initial_frame)
    if init_ver.verified:
        return EntryVerificationResult.ok(
            target_name="家园工坊",
            ocr_summary="仓库+庇护所",
            frame_id=initial_frame.frame_id,
            panel_session={"workshop_frame": initial_frame, "verification": init_ver},
        )

    # 若已在庇护所界面，跳过前三级直达 Step 4
    in_shelter, _ = is_shelter_home_frame(ctx, initial_frame)
    if not in_shelter:
        # Step 1：居民需求复位视口
        reset_ok, reset_err, reset_frame = _reset_camera_via_resident(ctx, wait_s=wait_s)
        if not reset_ok:
            return EntryVerificationResult.failed(
                reset_err,
                target_name="家园工坊",
                ocr_summary=reset_err,
                frame_id=reset_frame.frame_id,
            )

        # Step 2：左下拖移定位指挥中心
        cmd_pt, cmd_text, pan_frame = _pan_and_locate_command_center(ctx, wait_s=wait_s)
        if cmd_pt is None:
            return EntryVerificationResult.failed(
                f"拖移基地视口后未定位到指挥中心（OCR={cmd_text!r}）",
                target_name="指挥中心",
                ocr_summary=cmd_text,
                frame_id=pan_frame.frame_id,
            )

        # Step 3：点击指挥中心 → 验真庇护所气泡 → 进入庇护所
        shelter_ok, shelter_err, shelter_frame = _open_shelter_from_command_center(
            ctx, cmd_pt=cmd_pt, wait_s=wait_s
        )
        if not shelter_ok:
            return EntryVerificationResult.failed(
                shelter_err,
                target_name="庇护所",
                ocr_summary=shelter_err,
                frame_id=shelter_frame.frame_id,
            )

    # Step 4：在庇护所点击右下「工坊」安全点
    raise_if_interrupted(ctx)
    safe_click(
        ctx,
        SHELTER_ENTER_WORKSHOP_PT[0],
        SHELTER_ENTER_WORKSHOP_PT[1],
        label="homeland:nav:enter_workshop",
        safe_radius_px=4.0,
        settle_s=max(0.9, wait_s) if wait_s > 0.0 else 0.0,
    )

    # Step 5：工坊双锚点（左下「仓库」+ 右下「庇护所」且无模态遮挡）正交验真
    ws_frame = capture_frame(ctx)
    ver = verify_workshop_frame(ctx, ws_frame)
    if not ver.verified:
        return EntryVerificationResult.failed(
            f"未通过家园工坊双锚点正交验真（reasons={','.join(ver.reasons)}）",
            target_name="家园工坊",
            ocr_summary=",".join(ver.reasons),
            frame_id=ws_frame.frame_id,
        )

    return EntryVerificationResult.ok(
        target_name="家园工坊",
        ocr_summary="仓库+庇护所",
        frame_id=ws_frame.frame_id,
        panel_session={"workshop_frame": ws_frame, "verification": ver},
    )


def withdraw_from_homeland_workshop(ctx: CycleContext) -> None:
    """自内向外幂等规范撤退（模态 → 工坊 → 庇护所 → 基地干净主界面），全程响应硬中断。"""
    if getattr(ctx, "ports", None) is None:
        return
    wait_s = post_click_settle_s(ctx)

    for step_idx in range(_MAX_WITHDRAW_STEPS):
        raise_if_interrupted(ctx)
        frame = capture_frame(ctx)
        if is_clean_hud_frame(ctx, frame):
            # 若基地主界面仍残留指挥中心选中气泡（如进场在 Step 3 失败），先点空白安全区收起一次
            bubble_lines = ocr_roi(
                ctx, frame, COMMAND_CENTER_BUBBLE_ROI, roi_name="homeland_command_bubble"
            )
            has_bubble, _ = _ocr_has_keyword(bubble_lines, ("庇护所", "委任"))
            if has_bubble and step_idx == 0:
                safe_click(
                    ctx,
                    BASE_SAFE_DISMISS_PT[0],
                    BASE_SAFE_DISMISS_PT[1],
                    label=f"homeland:withdraw:dismiss_cmd_bubble_{step_idx}",
                    safe_radius_px=6.0,
                    settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
                )
                continue
            clear_homeland_hazards(ctx, frame_id=frame.frame_id)
            return

        ver = verify_workshop_frame(ctx, frame, allow_modal_kinds=ALL_HOMELAND_MODAL_KINDS)
        if ver.modal_open and (ver.warehouse_anchor_ok or ver.shelter_anchor_ok):
            # 1. 工坊内打开了商店/购买体力/仓库/合成树等模态：先点击安全暗区关窗
            safe_click(
                ctx,
                HOMELAND_MODAL_OUTSIDE_SAFE_PT[0],
                HOMELAND_MODAL_OUTSIDE_SAFE_PT[1],
                label=f"homeland:withdraw:close_modal_{step_idx}",
                safe_radius_px=4.0,
                settle_s=max(0.5, wait_s) if wait_s > 0.0 else 0.0,
            )
            continue

        if ver.verified:
            # 2. 处于干净工坊：优先经强上下文证明点击右下「庇护所」退至庇护所，回退右侧零黑名单安全点
            exited = False
            try:
                exited = homeland_context_click(
                    ctx,
                    frame,
                    HOMELAND_SHELTER_EXIT_PT[0],
                    HOMELAND_SHELTER_EXIT_PT[1],
                    label=f"homeland:withdraw:to_shelter_ctx_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
                    action_word="庇护所",
                )
            except ContextProofRejectedError:
                exited = False
            if not exited:
                safe_click(
                    ctx,
                    HOMELAND_WORKSHOP_EXIT_SAFE_PT[0],
                    HOMELAND_WORKSHOP_EXIT_SAFE_PT[1],
                    label=f"homeland:withdraw:to_shelter_safe_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
                )
            continue

        if ver.warehouse_anchor_ok or ver.shelter_anchor_ok:
            # 3. 疑似仍在工坊内但单侧锚点漏读：直接点按钮右侧零黑名单安全点退回庇护所
            safe_click(
                ctx,
                HOMELAND_WORKSHOP_EXIT_SAFE_PT[0],
                HOMELAND_WORKSHOP_EXIT_SAFE_PT[1],
                label=f"homeland:withdraw:partial_anchor_to_shelter_{step_idx}",
                safe_radius_px=4.0,
                settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
            )
            continue

        if _has_red_back(ctx, frame):
            # 4. 处于庇护所或居民广场：点击左下红返回回基地干净主界面
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"homeland:withdraw:red_back_{step_idx}",
                safe_radius_px=6.0,
                settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
            )
            continue

        # 5. 其他过渡浮层/气泡：点击安全空白区收起
        safe_click(
            ctx,
            BASE_SAFE_DISMISS_PT[0],
            BASE_SAFE_DISMISS_PT[1],
            label=f"homeland:withdraw:dismiss_overlay_{step_idx}",
            safe_radius_px=6.0,
            settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
        )

    clear_homeland_hazards(ctx, frame_id="homeland_withdraw_end")


__all__ = [
    "BASE_SAFE_DISMISS_PT",
    "COMMAND_CENTER_BUBBLE_ROI",
    "COMMAND_CENTER_DEFAULT_PT",
    "COMMAND_CENTER_SCAN_ROI",
    "COMMAND_CENTER_SHELTER_BUBBLE_PT",
    "HOMELAND_MODAL_OUTSIDE_SAFE_PT",
    "HOMELAND_SHELTER_EXIT_PT",
    "HOMELAND_WORKSHOP_EXIT_SAFE_PT",
    "PAN_TO_COMMAND_CENTER_END",
    "PAN_TO_COMMAND_CENTER_START",
    "RESIDENT_TITLE_ROI",
    "SHELTER_ENTER_WORKSHOP_PT",
    "SHELTER_LEFT_ANCHORS_ROI",
    "SHELTER_WORKSHOP_BTN_ROI",
    "enter_homeland_workshop",
    "is_shelter_home_frame",
    "withdraw_from_homeland_workshop",
]
