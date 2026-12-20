"""家园工坊确定性五级进场导航、每级正交验真与幂等规范撤退（ADR-0032，Issue #215）。

进场链路（基地干净主界面 → 家园工坊）：
1. 居民需求复位视口：点击左侧居民需求快捷入口 `(65, 1125)` → 验真进入居民广场（`RESIDENT_TITLE_ROI` + 红返回兜底）→ 点红返回 `(75, 1565)` 回干净主界面；
2. 右上→左下拖移视口：安全区从 `(650, 500)` 拖至 `(250, 1000)`，将位于东北/右上方的指挥中心拉入视口中偏左下区域；
3. 点击指挥中心主体 → 验真「庇护所」气泡：基地建筑未点击前不显示文字标签，依次尝试点击指挥中心安全落点（首选 `(430, 1020)`，备选 `(350, 1040)`；若某场景拖移后已显「指挥中心」标题则优先点其下方建筑；误触其他建筑面板/气泡时先安全恢复至干净基地界面）→ OCR 验真出现「庇护所」气泡 → 点击气泡上半安全点（严格 `y <= 1200`）进入庇护所；
4. 庇护所正交验真（左侧「家装图鉴」/「家裝图鉴」/「英雄入住」+ 红返回/「工坊」）→ 点击右下「工坊」安全点 `(860, 1565)`；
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
    HOMELAND_MODAL_OUTSIDE_SAFE_PT,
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

RESIDENT_TITLE_ROI: tuple[int, int, int, int] = (95, 650, 445, 755)
COMMAND_CENTER_SCAN_ROI: tuple[int, int, int, int] = (120, 620, 640, 1280)
COMMAND_CENTER_BUBBLE_ROI: tuple[int, int, int, int] = (110, 960, 620, 1400)
SHELTER_LEFT_ANCHORS_ROI: tuple[int, int, int, int] = (20, 380, 190, 630)
SHELTER_WORKSHOP_BTN_ROI: tuple[int, int, int, int] = (710, 1500, 885, 1640)

# 手指从右上拖向左下，将位于东北/右上方的指挥中心拉入视口中部安全区（dy=+320 使「庇护所」气泡落在 y<1200 上方且起终点零黑名单）
PAN_TO_COMMAND_CENTER_START: tuple[float, float] = (650.0, 520.0)
PAN_TO_COMMAND_CENTER_END: tuple[float, float] = (260.0, 840.0)
COMMAND_CENTER_DEFAULT_PT: tuple[float, float] = (430.0, 880.0)
# 指挥中心建筑主体候选零黑名单安全落点（覆盖拖移惯性偏高/偏低两档落位）
COMMAND_CENTER_CANDIDATE_PTS: tuple[tuple[float, float], ...] = (
    COMMAND_CENTER_DEFAULT_PT,
    (430.0, 1020.0),
    (350.0, 940.0),
)
# 指挥中心「庇护所」气泡上半安全圆心（y=1200 < shortage_modal_buy_diamond y1=1215，零黑名单）
COMMAND_CENTER_SHELTER_BUBBLE_PT: tuple[float, float] = (360.0, 1200.0)
# 庇护所右下「工坊」按钮右侧零黑名单安全点（按钮 x=[715..878], y=[1508..1622]；resident_active_refresh x2=845）
SHELTER_ENTER_WORKSHOP_PT: tuple[float, float] = (860.0, 1565.0)
# 工坊右下「庇护所」按钮中心（经强上下文证明点击）及右侧零黑名单回退安全点
HOMELAND_SHELTER_EXIT_PT: tuple[float, float] = (798.0, 1565.0)
HOMELAND_WORKSHOP_EXIT_SAFE_PT: tuple[float, float] = (860.0, 1565.0)
# 基地非模态气泡收起安全点
BASE_SAFE_DISMISS_PT: tuple[float, float] = (447.0, 320.0)

_SHELTER_LEFT_KEYWORDS: tuple[str, ...] = ("家装图鉴", "家裝图鉴", "英雄入住")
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
    ports = getattr(ctx, "ports", None)
    is_live_settle = wait_s > 0.0 and ports is not None and not hasattr(ports.window, "_frames")
    safe_click(
        ctx,
        RESIDENT_SHORTCUT_PT[0],
        RESIDENT_SHORTCUT_PT[1],
        label="homeland:nav:resident_reset_open",
        safe_radius_px=6.0,
        settle_s=max(0.8, wait_s) if wait_s > 0.0 else 0.0,
    )
    res_frame = capture_frame(ctx)
    if is_clean_hud_frame(ctx, res_frame) and is_live_settle:
        # 实机首击偶发被未聚焦微信窗口吞掉：同 reset_stage1_equip_camera 补点一次
        safe_click(
            ctx,
            RESIDENT_SHORTCUT_PT[0],
            RESIDENT_SHORTCUT_PT[1],
            label="homeland:nav:resident_reset_open_retry",
            safe_radius_px=6.0,
            settle_s=max(0.9, wait_s),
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


def _collect_command_center_candidates(
    ctx: CycleContext,
    frame: CapturedFrame,
) -> tuple[list[tuple[float, float]], str]:
    """收集指挥中心建筑主体候选点击点；若画面已直接显露「指挥中心」标题则优先点击其下方建筑。"""
    lines = ocr_roi(ctx, frame, COMMAND_CENTER_SCAN_ROI, roi_name="homeland_command_center")
    hit, scan_text = _ocr_has_keyword(lines, ("指挥中心",))
    candidates: list[tuple[float, float]] = []
    if hit:
        center = _find_line_center_abs(lines, COMMAND_CENTER_SCAN_ROI, "指挥中心")
        if center is not None:
            # 文字标签在建筑顶部，向下偏移 110px 落于指挥中心主体安全区（x>=240 避开 factory_slot1_speedup x2=225）
            cx = max(240.0, min(520.0, center[0] + 40.0))
            cy = max(920.0, min(1160.0, center[1] + 110.0))
            candidates.append((cx, cy))
    for pt in COMMAND_CENTER_CANDIDATE_PTS:
        if all(abs(pt[0] - existing[0]) > 12.0 or abs(pt[1] - existing[1]) > 12.0 for existing in candidates):
            candidates.append(pt)
    return candidates, scan_text


def _recover_misclick_to_clean_base(
    ctx: CycleContext,
    frame: CapturedFrame,
    *,
    wait_s: float,
    label_prefix: str,
) -> CapturedFrame:
    """误触非指挥中心建筑面板或无关气泡后，安全退回基地干净主界面以继续尝试备选落点。"""
    raise_if_interrupted(ctx)
    if not is_clean_hud_frame(ctx, frame) and _has_red_back(ctx, frame):
        safe_click(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label=f"{label_prefix}:red_back",
            safe_radius_px=6.0,
            settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
        )
        return capture_frame(ctx)
    safe_click(
        ctx,
        BASE_SAFE_DISMISS_PT[0],
        BASE_SAFE_DISMISS_PT[1],
        label=f"{label_prefix}:dismiss",
        safe_radius_px=6.0,
        settle_s=max(0.45, wait_s) if wait_s > 0.0 else 0.0,
    )
    return capture_frame(ctx)


def _pan_and_open_command_center_bubble(
    ctx: CycleContext,
    *,
    wait_s: float,
) -> tuple[list[OcrLine] | None, str, CapturedFrame]:
    """Step 2 & 3a：右上→左下拖移视口并按候选安全落点点击指挥中心主体，直至检出「庇护所」气泡。"""
    last_frame = capture_frame(ctx)
    last_text = ""
    for attempt in range(_MAX_PAN_ATTEMPTS):
        raise_if_interrupted(ctx)
        if attempt > 0:
            # 二次重试前先经居民需求重新复位视口，杜绝连续两次同向拖移把镜头拖过头进入东北居民帐篷区
            reset_ok, _reset_err, reset_frame = _reset_camera_via_resident(ctx, wait_s=wait_s)
            last_frame = reset_frame
            if not reset_ok:
                break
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
        pan_frame = capture_frame(ctx)
        last_frame = pan_frame

        # 若拖移后指挥中心气泡已处于展开态，直接短路返回
        if not _has_red_back(ctx, pan_frame):
            pre_bubble_lines = ocr_roi(
                ctx, pan_frame, COMMAND_CENTER_BUBBLE_ROI, roi_name="homeland_command_bubble"
            )
            pre_has_shelter, pre_bubble_text = _ocr_has_keyword(pre_bubble_lines, ("庇护所",))
            if pre_has_shelter:
                return pre_bubble_lines, pre_bubble_text, pan_frame

        candidates, scan_text = _collect_command_center_candidates(ctx, pan_frame)
        if scan_text:
            last_text = scan_text

        for cand_idx, cand_pt in enumerate(candidates):
            raise_if_interrupted(ctx)
            safe_click(
                ctx,
                cand_pt[0],
                cand_pt[1],
                label=f"homeland:nav:click_command_center_{attempt + 1}_{cand_idx + 1}",
                safe_radius_px=6.0,
                settle_s=max(0.6, wait_s) if wait_s > 0.0 else 0.0,
            )
            bubble_frame = capture_frame(ctx)
            last_frame = bubble_frame
            if _has_red_back(ctx, bubble_frame):
                last_frame = _recover_misclick_to_clean_base(
                    ctx,
                    bubble_frame,
                    wait_s=wait_s,
                    label_prefix=f"homeland:nav:recover_panel_{attempt + 1}_{cand_idx + 1}",
                )
                continue

            # 无红返回说明仍在基地主图：先读气泡区 OCR 验真「庇护所」，防止选中动效/浮窗造成 clean_hud 单锚微降误消气泡
            bubble_lines = ocr_roi(
                ctx, bubble_frame, COMMAND_CENTER_BUBBLE_ROI, roi_name="homeland_command_bubble"
            )
            has_shelter, bubble_text = _ocr_has_keyword(bubble_lines, ("庇护所",))
            if has_shelter:
                return bubble_lines, bubble_text, bubble_frame

            if not is_clean_hud_frame(ctx, bubble_frame):
                last_frame = _recover_misclick_to_clean_base(
                    ctx,
                    bubble_frame,
                    wait_s=wait_s,
                    label_prefix=f"homeland:nav:recover_panel_{attempt + 1}_{cand_idx + 1}",
                )
                continue

            if bubble_text:
                last_text = bubble_text
                last_frame = _recover_misclick_to_clean_base(
                    ctx,
                    bubble_frame,
                    wait_s=wait_s,
                    label_prefix=f"homeland:nav:dismiss_non_shelter_{attempt + 1}_{cand_idx + 1}",
                )
    return None, last_text, last_frame


def _resolve_shelter_bubble_click_pt(
    shelter_center: tuple[float, float] | None,
) -> tuple[float, float]:
    """依据「庇护所」文字中心推算圆形图标安全点击点（严避 shortage_modal_buy_diamond x=[315..585], y=[1215..1350]）。

    实机几何标定：「庇护所」圆形按钮位于文字中心正上方约 68px、半径约 46px（即 y ∈ [sy-114, sy-22]）。
    - 当按钮圆心位于 y <= 1205 时，直接点击圆心；
    - 当按钮上半缘仍在 y <= 1205 内（sy <= 1315）时，点击按钮上半安全区 (sx, 1200)；
    - 当拖移惯性使按钮落于更低位（如实机 sy=1340、圆心 y=1272），且按钮左侧内域可避开 x1=315 禁区
      （sx - 35 <= 308），点击按钮左内侧安全点 (max(160, min(306, sx - 32)), sy - 68)，绝不盲目钳制到按钮上方空点。
    """
    if shelter_center is None:
        return COMMAND_CENTER_SHELTER_BUBBLE_PT
    sx = max(160.0, min(600.0, shelter_center[0]))
    sy = shelter_center[1]
    icon_cy = sy - 68.0
    if icon_cy <= 1205.0:
        return (sx, max(900.0, icon_cy))
    if sy <= 1315.0:
        return (sx, 1200.0)
    if sx - 35.0 <= 308.0:
        return (max(160.0, min(306.0, sx - 32.0)), min(1335.0, icon_cy))
    return (sx, 1200.0)


def _click_shelter_bubble_and_verify(
    ctx: CycleContext,
    *,
    bubble_lines: list[OcrLine],
    wait_s: float,
) -> tuple[bool, str, CapturedFrame]:
    """Step 3b：点击「庇护所」圆形气泡安全区并正交验真庇护所主界面。"""
    raise_if_interrupted(ctx)
    shelter_center = _find_line_center_abs(bubble_lines, COMMAND_CENTER_BUBBLE_ROI, "庇护所")
    bubble_pt = _resolve_shelter_bubble_click_pt(shelter_center)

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

        # Step 2 & 3a：右上→左下拖移视口并点击指挥中心主体弹出「庇护所」气泡
        bubble_lines, bubble_text, bubble_frame = _pan_and_open_command_center_bubble(
            ctx, wait_s=wait_s
        )
        if bubble_lines is None:
            return EntryVerificationResult.failed(
                f"拖移视口并点击指挥中心后未检出庇护所气泡（OCR={bubble_text!r}）",
                target_name="指挥中心",
                ocr_summary=bubble_text,
                frame_id=bubble_frame.frame_id,
            )

        # Step 3b：点击「庇护所」气泡上半安全区并正交验真庇护所主界面
        shelter_ok, shelter_err, shelter_frame = _click_shelter_bubble_and_verify(
            ctx, bubble_lines=bubble_lines, wait_s=wait_s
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
    "COMMAND_CENTER_CANDIDATE_PTS",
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
