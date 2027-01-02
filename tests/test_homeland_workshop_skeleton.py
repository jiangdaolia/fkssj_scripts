"""家园工坊骨架、强上下文证明/禁区、确定性进出场与 10 小时持久化周期回归测试（Issue #215 / ADR-0032）。"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np
import pytest

from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    STRONG_CONTEXT_KINDS,
    ContextProofRejectedError,
    StrongContextProof,
)
from backend.vision.homeland_safety import (
    HOMELAND_BOTTOM_SELL_DELETE_RECT,
    HOMELAND_SHOP_DAILY_DIAMOND_RECT,
    HOMELAND_SHOP_HOT_SALE_RECT,
    HOMELAND_STAMINA_CASH_PACK_RECT,
    HOMELAND_STAMINA_DIAMOND_ROW_RECT,
    HOMELAND_TOP_DIAMOND_RECT,
    HOMELAND_VIP_AUTO_MERGE_RECT,
    HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT,
)
from backend.vision.ports import ForbiddenClickError, OcrLine, OperationInterruptedError
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports


class _InMemoryContextAuditSink:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record_context_click(self, record: dict[str, Any]) -> None:
        self.records.append(dict(record))


def _make_workshop_frame(
    *,
    modal_dim: bool = False,
) -> np.ndarray:
    """构造 894×1674 合成工坊帧（非 clean_hud；默认明亮无模态遮挡，modal_dim=True 时背景暗化）。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), (185, 168, 145), dtype=np.uint8)
    if modal_dim:
        # 满足 detect_homeland_modal 的暗化特征：top_v < 90 / bot_v < 120
        frame[150:220, 30:120] = (45, 45, 45)
        frame[1510:1565, 250:590] = (55, 55, 55)
    return frame


def _bind_workshop_ocr(
    ocr: Any,
    *,
    frame_id: str = "ws_1",
    warehouse: bool = True,
    shelter: bool = True,
    modal_title: str = "",
    board_lines: tuple[OcrLine, ...] = (),
) -> None:
    if warehouse:
        ocr.register(
            frame_id,
            "homeland_warehouse_anchor",
            [OcrLine(text="仓库", confidence=0.98, bbox=(26, 39, 82, 73))],
        )
    if shelter:
        ocr.register(
            frame_id,
            "homeland_shelter_anchor",
            [OcrLine(text="庇护所", confidence=0.98, bbox=(28, 39, 108, 70))],
        )
    if modal_title:
        ocr.register(
            frame_id,
            "homeland_modal_title",
            [OcrLine(text=modal_title, confidence=0.98, bbox=(190, 20, 320, 75))],
        )
    if board_lines:
        ocr.register(
            frame_id,
            "homeland_board_scan",
            list(board_lines),
        )


# ---------------------------------------------------------------------------
# 切片 1：homeland_workshop 强上下文证明、drag_with_context_proof 与工坊专属 Layer A 禁区
# ---------------------------------------------------------------------------


def test_homeland_workshop_context_proof_allows_safe_board_click_and_drag_and_audits() -> None:
    """工坊双锚点正交验真后，允许经强上下文证明点击/拖拽重叠 Layer B/C 的棋盘格并记录审计。"""
    assert "homeland_workshop" in STRONG_CONTEXT_KINDS

    store = VisionTemplateStore()
    ws_frame = _make_workshop_frame(modal_dim=False)
    audit = _InMemoryContextAuditSink()
    bundle = build_offline_platform_ports(
        frames=[("ws_1", ws_frame)],
        template_store=store,
        context_audit_sink=audit,
    )
    _bind_workshop_ocr(bundle.ocr, frame_id="ws_1")

    ver = bundle.vision.homeland_safety.verify_homeland_workshop(ws_frame, frame_id="ws_1")
    assert ver.verified is True
    assert ver.warehouse_anchor_ok is True
    assert ver.shelter_anchor_ok is True
    assert ver.modal_open is False

    # 1. 普通点击第 6 列棋盘格 (778, 719) 仍被 Layer B/C 黑名单严格拦截（零豁免）
    with pytest.raises(ForbiddenClickError):
        bundle.humanized_input.click(778.0, 719.0, label="raw_board_col6")

    # 2. 凭视觉管线签发的 homeland_workshop 强上下文证明可安全点击第 6 列棋盘格并写入审计
    click_proof = bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
        ws_frame, frame_id="ws_1", target=(778.0, 719.0)
    )
    assert isinstance(click_proof, StrongContextProof)
    assert click_proof.context_kind == "homeland_workshop"
    bundle.humanized_input.click_with_context_proof(click_proof, label="tap_col6_cell")
    assert len(audit.records) == 1
    assert audit.records[-1]["event"] == "context_proof_click"
    assert audit.records[-1]["context_kind"] == "homeland_workshop"

    # 重放同一证明必须被拒绝
    with pytest.raises(ContextProofRejectedError):
        bundle.humanized_input.click_with_context_proof(click_proof, label="replay")

    # 3. 凭拖拽证明把第 6 列 (778, 937) 拖至第 4 行第 0 列 (160, 937)（双端分别重叠 Layer B/C）
    drag_proof = bundle.vision.homeland_safety.issue_homeland_workshop_drag_proof(
        ws_frame, frame_id="ws_1", start=(778.0, 937.0), end=(160.0, 937.0)
    )
    assert drag_proof is not None
    assert drag_proof.end_x == pytest.approx(160.0)
    assert drag_proof.end_y == pytest.approx(937.0)
    bundle.humanized_input.drag_with_context_proof(drag_proof, label="merge_pair")
    assert len(audit.records) == 2
    assert audit.records[-1]["event"] == "context_proof_drag"
    assert bundle.raw_input.is_mouse_pressed is False
    bundle.raw_input.assert_no_forbidden_clicks()

    # 重放/伪造/篡改/超容差拖拽证明一律拒绝
    with pytest.raises(ContextProofRejectedError):
        bundle.humanized_input.drag_with_context_proof(drag_proof, label="replay_drag")
    fresh_drag = bundle.vision.homeland_safety.issue_homeland_workshop_drag_proof(
        ws_frame, frame_id="ws_1", start=(778.0, 937.0), end=(160.0, 937.0)
    )
    assert fresh_drag is not None
    with pytest.raises(ContextProofRejectedError):
        bundle.humanized_input.drag_with_context_proof(
            copy.copy(fresh_drag), label="copied_drag"
        )
    with pytest.raises(ContextProofRejectedError):
        bundle.humanized_input.drag_with_context_proof(
            dataclasses.replace(fresh_drag, end_y=1550.0), label="tampered_drag"
        )
    with pytest.raises(ContextProofRejectedError):
        bundle.humanized_input.drag_with_context_proof(
            fresh_drag,
            start_x=778.0,
            start_y=937.0,
            end_x=160.0 + 25.0,
            end_y=937.0,
            label="out_of_tolerance_drag",
        )


def test_homeland_workshop_permanently_blocks_all_layer_a_hazards() -> None:
    """工坊上下文内永久拒绝底部卖出/删除、顶栏钻石、VIP、商店钻石区、购体100钻与3元礼包、仓库500钻扩格及钻石泡泡。"""
    store = VisionTemplateStore()
    audit = _InMemoryContextAuditSink()

    # A. 干净工坊棋盘：顶栏钻石 / 底部卖出删除 / VIP 自动合成 / 实时钻石泡泡均不可签发且公告板硬阻断
    ws_frame = _make_workshop_frame(modal_dim=False)
    bundle = build_offline_platform_ports(
        frames=[("ws_clean", ws_frame)],
        template_store=store,
        context_audit_sink=audit,
    )
    _bind_workshop_ocr(
        bundle.ocr,
        frame_id="ws_clean",
        board_lines=(
            OcrLine(text="💎30", confidence=0.95, bbox=(280, 360, 360, 410)),
        ),
    )

    def _rect_center(r: tuple[int, int, int, int]) -> tuple[float, float]:
        return ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0)

    # 顶栏钻石、底部卖出/删除、左下 VIP 均拒签发且公告板拦截
    for hazard_rect in (
        HOMELAND_TOP_DIAMOND_RECT,
        HOMELAND_BOTTOM_SELL_DELETE_RECT,
        HOMELAND_VIP_AUTO_MERGE_RECT,
    ):
        pt = _rect_center(hazard_rect)
        assert (
            bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
                ws_frame, frame_id="ws_clean", target=pt
            )
            is None
        )
        assert (
            bundle.vision.homeland_safety.issue_homeland_workshop_drag_proof(
                ws_frame, frame_id="ws_clean", start=(226.5, 609.8), end=pt
            )
            is None
        )
        with pytest.raises(ForbiddenClickError):
            bundle.humanized_input.click(pt[0], pt[1], label="try_hazard")

    # 钻石泡泡位置 (50 + 320 = 370, 430 + 385 = 815) 也进入 Layer A 公告板并拒签发
    bubble_pt = (370.0, 815.0)
    assert (
        bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            ws_frame, frame_id="ws_clean", target=bubble_pt
        )
        is None
    )
    with pytest.raises(ForbiddenClickError):
        bundle.humanized_input.click(bubble_pt[0], bubble_pt[1], label="try_diamond_bubble")

    # B. 商店模态：放行右上免费宝箱 (700, 713)，永久拦截每日特惠左/中钻石列与热卖区
    shop_frame = _make_workshop_frame(modal_dim=True)
    _bind_workshop_ocr(bundle.ocr, frame_id="ws_shop", modal_title="商店")
    assert (
        bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            shop_frame,
            frame_id="ws_shop",
            target=_rect_center(HOMELAND_SHOP_DAILY_DIAMOND_RECT),
            allow_modal_kinds=("shop",),
        )
        is None
    )
    assert (
        bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            shop_frame,
            frame_id="ws_shop",
            target=_rect_center(HOMELAND_SHOP_HOT_SALE_RECT),
            allow_modal_kinds=("shop",),
        )
        is None
    )
    free_chest_proof = bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
        shop_frame,
        frame_id="ws_shop",
        target=(700.0, 713.0),
        allow_modal_kinds=("shop",),
    )
    assert free_chest_proof is not None
    bundle.humanized_input.click_with_context_proof(free_chest_proof, label="shop_free_chest")

    # C. 购买体力模态：放行上方免费 +100 (657, 812)，永久拦截 100 钻行与 3 元现金礼包横幅
    stamina_frame = _make_workshop_frame(modal_dim=True)
    _bind_workshop_ocr(bundle.ocr, frame_id="ws_stamina", modal_title="购买体力")
    for forbidden_rect in (HOMELAND_STAMINA_DIAMOND_ROW_RECT, HOMELAND_STAMINA_CASH_PACK_RECT):
        fpt = _rect_center(forbidden_rect)
        assert (
            bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
                stamina_frame,
                frame_id="ws_stamina",
                target=fpt,
                allow_modal_kinds=("buy_stamina",),
            )
            is None
        )
        with pytest.raises(ForbiddenClickError):
            bundle.humanized_input.click(fpt[0], fpt[1], label="try_stamina_paid")
    free_stamina_proof = bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
        stamina_frame,
        frame_id="ws_stamina",
        target=(657.0, 812.0),
        allow_modal_kinds=("buy_stamina",),
    )
    assert free_stamina_proof is not None
    bundle.humanized_input.click_with_context_proof(free_stamina_proof, label="free_stamina_100")

    # D. 仓库模态：永久拦截 500 钻扩格区
    wh_frame = _make_workshop_frame(modal_dim=True)
    _bind_workshop_ocr(bundle.ocr, frame_id="ws_wh", modal_title="仓库")
    wh_pt = _rect_center(HOMELAND_WAREHOUSE_EXPAND_DIAMOND_RECT)
    assert (
        bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            wh_frame,
            frame_id="ws_wh",
            target=wh_pt,
            allow_modal_kinds=("warehouse",),
        )
        is None
    )
    with pytest.raises(ForbiddenClickError):
        bundle.humanized_input.click(wh_pt[0], wh_pt[1], label="try_warehouse_500_diamond")


def test_drag_with_context_proof_releases_mouse_up_on_mid_drag_interrupt() -> None:
    """拖拽中途收到急停/人工退让中断时，必须 100% 自动补发 mouse_up 并穿透 OperationInterruptedError。"""
    store = VisionTemplateStore()
    ws_frame = _make_workshop_frame(modal_dim=False)
    audit = _InMemoryContextAuditSink()
    bundle = build_offline_platform_ports(
        frames=[("ws_int", ws_frame)],
        template_store=store,
        jitter_scale=1.0,
        context_audit_sink=audit,
    )
    _bind_workshop_ocr(bundle.ocr, frame_id="ws_int")
    proof = bundle.vision.homeland_safety.issue_homeland_workshop_drag_proof(
        ws_frame, frame_id="ws_int", start=(778.0, 937.0), end=(226.5, 937.0)
    )
    assert proof is not None

    moves_seen = 0
    orig_move = bundle.raw_input.mouse_move

    def _interrupt_on_second_move(x: float, y: float) -> None:
        nonlocal moves_seen
        orig_move(x, y)
        moves_seen += 1
        if moves_seen >= 2:
            bundle.activity_monitor.trigger_emergency_stop()

    bundle.raw_input.mouse_move = _interrupt_on_second_move  # type: ignore[method-assign]
    with pytest.raises(OperationInterruptedError):
        bundle.humanized_input.drag_with_context_proof(
            proof, duration_s=0.1, steps=6, label="interrupted_drag"
        )

    assert bundle.raw_input.is_mouse_pressed is False
    assert any(a.kind == "mouse_up" for a in bundle.raw_input.actions)
    assert DEFAULT_FORBIDDEN_CLICK_ZONES  # 保持标定引用完整


# ---------------------------------------------------------------------------
# 切片 2：确定性进出场导航、每级正交验真与幂等规范撤退
# ---------------------------------------------------------------------------


def _make_red_back_frame(base_bgr: tuple[int, int, int] = (140, 150, 165)) -> np.ndarray:
    """构造含左下角红色返回箭头像素的非 clean_hud 子界面合成帧。"""
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), base_bgr, dtype=np.uint8)
    # 在 RED_BACK_BUTTON_ROI (20, 1515, 130, 1615) 内绘制高饱和红色方块使 has_red_back_btn=True
    frame[1530:1600, 35:115] = (20, 20, 235)
    return frame


def _build_homeland_nav_simulator(
    *,
    fail_stage: str | None = None,
    initial_screen: str = "hud",
    workshop_modal_on_enter: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """构造多阶段家园工坊导航离线状态机仿真器（居民复位 -> 拖移 -> 指挥中心 -> 庇护所 -> 工坊）。"""
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.homeland.nav import (
        HOMELAND_MODAL_OUTSIDE_SAFE_PT,
        HOMELAND_SHELTER_EXIT_PT,
        HOMELAND_WORKSHOP_EXIT_SAFE_PT,
        SHELTER_ENTER_WORKSHOP_PT,
    )
    from backend.engine.shared.vision_io import RED_BACK_PT
    from backend.engine.modules.island.resident import RESIDENT_SHORTCUT_PT
    from tests.helpers.task_contract_matrix import (
        build_contract_offline_context,
        synthesize_clean_hud_frame,
    )

    store = VisionTemplateStore()
    clean_hud = synthesize_clean_hud_frame(store)
    resident_frame = _make_red_back_frame((150, 160, 170))
    cmd_pan_frame = synthesize_clean_hud_frame(store)
    cmd_bubble_frame = synthesize_clean_hud_frame(store)
    shelter_frame = _make_red_back_frame((165, 155, 145))
    workshop_clean = _make_workshop_frame(modal_dim=False)
    workshop_modal = _make_workshop_frame(modal_dim=True)

    state: dict[str, Any] = {
        "screen": initial_screen,
        "panned": False,
        "frame_seq": 0,
        "transitions": [],
    }

    harness = build_contract_offline_context(
        frames=[("hud_0", clean_hud)],
        registry=ModuleRegistry([]),
        template_store=store,
    )
    audit = _InMemoryContextAuditSink()
    harness.bundle.ports.input_driver.set_context_click_audit_sink(audit)
    state["audit"] = audit

    def _ocr_resolver(
        _roi_bgr: np.ndarray,
        frame_id: str | None,
        roi_name: str | None,
        _roi_bbox: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        scr = state["screen"]
        if scr == "resident" and roi_name == "homeland_resident_title":
            return [OcrLine(text="居民需求", confidence=0.98, bbox=(120, 20, 280, 60))]
        if scr == "hud_panned" and roi_name == "homeland_command_center":
            # 实机基地建筑未点击前不显示「指挥中心」文字标签
            return []
        if scr == "cmd_bubble" and roi_name == "homeland_command_center":
            return [OcrLine(text="指挥中心", confidence=0.98, bbox=(80, 180, 240, 235))]
        if scr == "cmd_bubble" and roi_name == "homeland_command_bubble":
            from backend.engine.modules.island.homeland.nav import COMMAND_CENTER_BUBBLE_ROI

            bx1, by1, _, _ = COMMAND_CENTER_BUBBLE_ROI
            if fail_stage == "bubble_missing_shelter":
                return [OcrLine(text="委任", confidence=0.97, bbox=(187 - bx1, 1287 - by1, 258 - bx1, 1324 - by1))]
            return [
                OcrLine(text="委任", confidence=0.97, bbox=(187 - bx1, 1287 - by1, 258 - bx1, 1324 - by1)),
                OcrLine(text="庇护所", confidence=0.98, bbox=(306 - bx1, 1287 - by1, 418 - bx1, 1321 - by1)),
            ]
        if scr == "shelter":
            if fail_stage == "shelter_unverified":
                return []
            if roi_name == "homeland_shelter_left_anchors":
                return [
                    OcrLine(text="家装图鉴", confidence=0.98, bbox=(14, 21, 131, 56)),
                    OcrLine(text="英雄入住", confidence=0.98, bbox=(11, 177, 133, 212)),
                ]
            if roi_name == "homeland_shelter_workshop_btn":
                return [OcrLine(text="工坊", confidence=0.98, bbox=(40, 40, 110, 80))]
        if scr in ("workshop", "workshop_modal"):
            if fail_stage == "workshop_missing_anchor" and roi_name == "homeland_shelter_anchor":
                return []
            if roi_name == "homeland_warehouse_anchor":
                return [OcrLine(text="仓库", confidence=0.98, bbox=(26, 39, 82, 73))]
            if roi_name == "homeland_shelter_anchor":
                return [OcrLine(text="庇护所", confidence=0.98, bbox=(28, 39, 108, 70))]
            if scr == "workshop_modal" and roi_name == "homeland_modal_title":
                return [OcrLine(text="商店", confidence=0.98, bbox=(190, 20, 320, 75))]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver

    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click
    orig_up = harness.bundle.raw_input.mouse_up
    drag_start: list[tuple[float, float]] = []
    orig_down = harness.bundle.raw_input.mouse_down

    def _cap() -> Any:
        base = orig_cap()
        state["frame_seq"] += 1
        scr = state["screen"]
        fid = f"{scr}_{state['frame_seq']}"
        mapping = {
            "hud": clean_hud,
            "resident": resident_frame,
            "hud_panned": cmd_pan_frame,
            "cmd_bubble": cmd_bubble_frame,
            "shelter": shelter_frame,
            "workshop": workshop_clean,
            "workshop_modal": workshop_modal,
        }
        img = mapping[scr].copy()
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _down(x: float, y: float) -> None:
        orig_down(x, y)
        drag_start.clear()
        drag_start.append((x, y))

    def _up(x: float, y: float) -> None:
        orig_up(x, y)
        if state["screen"] == "hud" and drag_start:
            sx, sy = drag_start[0]
            if (sx - x) > 150.0 and (y - sy) > 150.0:
                if fail_stage != "pan_missing_cmd":
                    state["screen"] = "hud_panned"
                    state["panned"] = True
                    state["transitions"].append("pan_to_cmd")

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        scr = state["screen"]
        if scr == "hud" and abs(x - RESIDENT_SHORTCUT_PT[0]) <= 30 and abs(y - RESIDENT_SHORTCUT_PT[1]) <= 30:
            if fail_stage != "resident_open_fail":
                state["screen"] = "resident"
                state["transitions"].append("open_resident")
            return
        if scr == "resident" and abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
            state["screen"] = "hud"
            state["transitions"].append("resident_reset_back")
            return
        if scr == "hud_panned" and 200.0 <= x <= 520.0 and 880.0 <= y <= 1180.0:
            state["screen"] = "cmd_bubble"
            state["transitions"].append("open_cmd_bubble")
            return
        if scr == "cmd_bubble":
            if 280.0 <= x <= 440.0 and 1140.0 <= y <= 1220.0:
                state["screen"] = "shelter"
                state["transitions"].append("enter_shelter")
                return
            if abs(x - 447.0) <= 60.0 and abs(y - 320.0) <= 60.0:
                state["screen"] = "hud"
                state["transitions"].append("dismiss_cmd_bubble")
                return
        if scr == "shelter":
            if abs(x - SHELTER_ENTER_WORKSHOP_PT[0]) <= 60 and abs(y - SHELTER_ENTER_WORKSHOP_PT[1]) <= 40:
                state["screen"] = "workshop_modal" if workshop_modal_on_enter else "workshop"
                state["transitions"].append("enter_workshop")
                return
            if abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
                state["screen"] = "hud"
                state["transitions"].append("shelter_back_hud")
                return
        if scr == "workshop_modal":
            if (
                abs(x - HOMELAND_MODAL_OUTSIDE_SAFE_PT[0]) <= 50
                and abs(y - HOMELAND_MODAL_OUTSIDE_SAFE_PT[1]) <= 50
            ):
                if fail_stage != "workshop_modal_stuck":
                    state["screen"] = "workshop"
                    state["transitions"].append("close_workshop_modal")
                return
        if scr == "workshop":
            if (
                (abs(x - HOMELAND_SHELTER_EXIT_PT[0]) <= 75 and abs(y - HOMELAND_SHELTER_EXIT_PT[1]) <= 45)
                or (abs(x - HOMELAND_WORKSHOP_EXIT_SAFE_PT[0]) <= 45 and abs(y - HOMELAND_WORKSHOP_EXIT_SAFE_PT[1]) <= 45)
            ):
                state["screen"] = "shelter"
                state["transitions"].append("workshop_to_shelter")
                return

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_down = _down  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]

    return (harness, harness.ctx), state


def test_homeland_deterministic_entry_and_idempotent_withdrawal() -> None:
    """验证确定性五级进场链、工坊双锚点验真、规范撤退回干净 HUD 以及在干净 HUD 上撤退零点击。"""
    from backend.engine.modules.island.homeland.nav import (
        enter_homeland_workshop,
        withdraw_from_homeland_workshop,
    )

    (harness, ctx), state = _build_homeland_nav_simulator()
    entry = enter_homeland_workshop(ctx)
    assert entry.verified is True
    assert state["screen"] == "workshop"
    assert state["transitions"] == [
        "open_resident",
        "resident_reset_back",
        "pan_to_cmd",
        "open_cmd_bubble",
        "enter_shelter",
        "enter_workshop",
    ]
    assert len(harness.bundle.hazard_board.snapshot()) >= 3

    # 撤退回基地干净主界面，并自动清理工坊专属 Layer A 公告板
    withdraw_from_homeland_workshop(ctx)
    assert state["screen"] == "hud"
    assert state["transitions"][-2:] == ["workshop_to_shelter", "shelter_back_hud"]
    assert not any(
        h.kind.startswith("homeland_") for h in harness.bundle.hazard_board.snapshot()
    )
    harness.bundle.raw_input.assert_no_forbidden_clicks()

    # 幂等性：已在基地干净主界面时再次调用撤退严格零点击
    clicks_before = len(harness.bundle.raw_input.clicks)
    withdraw_from_homeland_workshop(ctx)
    assert len(harness.bundle.raw_input.clicks) == clicks_before


@pytest.mark.parametrize(
    "fail_stage",
    [
        "resident_open_fail",
        "pan_missing_cmd",
        "bubble_missing_shelter",
        "shelter_unverified",
        "workshop_missing_anchor",
    ],
)
def test_homeland_entry_fails_safely_at_any_stage_and_withdraws_cleanly(
    fail_stage: str,
) -> None:
    """任意一级跃迁未通过正交验真时必须返回失败并能幂等撤退回干净主界面且零黑名单命中。"""
    from backend.engine.modules.island.homeland.nav import (
        enter_homeland_workshop,
        withdraw_from_homeland_workshop,
    )

    (harness, ctx), state = _build_homeland_nav_simulator(fail_stage=fail_stage)
    entry = enter_homeland_workshop(ctx)
    assert entry.verified is False
    withdraw_from_homeland_workshop(ctx)
    if fail_stage == "shelter_unverified":
        # 即使庇护所 OCR 失配，红返回仍能带回干净主界面
        assert state["screen"] == "hud"
    else:
        assert state["screen"] in ("hud", "hud_panned")
    harness.bundle.raw_input.assert_no_forbidden_clicks()


def test_homeland_withdraw_closes_modal_then_returns_clean_hud() -> None:
    """工坊内若存在模态遮挡，规范撤退先关模态再退庇护所并回干净主界面。"""
    from backend.engine.modules.island.homeland.nav import withdraw_from_homeland_workshop

    (harness, ctx), state = _build_homeland_nav_simulator(initial_screen="workshop_modal")
    withdraw_from_homeland_workshop(ctx)
    assert state["screen"] == "hud"
    assert state["transitions"] == [
        "close_workshop_modal",
        "workshop_to_shelter",
        "shelter_back_hud",
    ]
    harness.bundle.raw_input.assert_no_forbidden_clicks()


def test_homeland_nav_real_semantics_pan_sw_no_preclick_label_traditional_shelter() -> None:
    """实机语义回归：右上→左下拖移、拖移后无「指挥中心」字样先点主体 (430,1020)、繁体「家裝图鉴」与零黑名单。"""
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.homeland.nav import (
        BASE_SAFE_DISMISS_PT,
        COMMAND_CENTER_BUBBLE_ROI,
        COMMAND_CENTER_DEFAULT_PT,
        COMMAND_CENTER_SHELTER_BUBBLE_PT,
        PAN_TO_COMMAND_CENTER_END,
        PAN_TO_COMMAND_CENTER_START,
        RESIDENT_TITLE_ROI,
        SHELTER_ENTER_WORKSHOP_PT,
        enter_homeland_workshop,
        withdraw_from_homeland_workshop,
    )
    from backend.engine.shared.vision_io import RED_BACK_PT
    from backend.engine.modules.island.resident import RESIDENT_SHORTCUT_PT
    from backend.vision.calibration import VisionCalibration
    from tests.helpers.homeland_fixtures import (
        load_homeland_live_fixtures,
        resolve_homeland_live_fixture_dir,
    )
    from tests.helpers.task_contract_matrix import (
        build_contract_offline_context,
        synthesize_clean_hud_frame,
    )

    # 1. 静态坐标必须符合真实拖移向量（右上 -> 左下）且零黑名单命中，RESIDENT_TITLE_ROI 覆盖实机「今日满足需求:」
    assert PAN_TO_COMMAND_CENTER_START[0] > PAN_TO_COMMAND_CENTER_END[0]
    assert PAN_TO_COMMAND_CENTER_START[1] < PAN_TO_COMMAND_CENTER_END[1]
    assert COMMAND_CENTER_DEFAULT_PT == (430.0, 880.0)
    rx1, ry1, rx2, ry2 = RESIDENT_TITLE_ROI
    assert rx1 <= 111 and ry1 <= 670 and rx2 >= 321 and ry2 >= 711
    cal = VisionCalibration()
    for pt_x, pt_y in (
        PAN_TO_COMMAND_CENTER_START,
        PAN_TO_COMMAND_CENTER_END,
        COMMAND_CENTER_DEFAULT_PT,
        COMMAND_CENTER_SHELTER_BUBBLE_PT,
        SHELTER_ENTER_WORKSHOP_PT,
        BASE_SAFE_DISMISS_PT,
    ):
        assert cal.zones_containing(pt_x, pt_y) == ()

    # 2. 本地存在脱敏夹具时直接复用实机帧，CI 无夹具时无缝回退同构合成帧（零 skip）
    store = VisionTemplateStore()
    if resolve_homeland_live_fixture_dir() is not None:
        live_frames, _ = load_homeland_live_fixtures()
        clean_hud = live_frames["base_resident_exit"]
        cmd_pan_frame = live_frames["base_resident_exit"]
        cmd_bubble_frame = live_frames["base_command_center"]
        shelter_frame = live_frames.get("shelter_entry_alt", live_frames["shelter_home"])
        workshop_clean = live_frames.get("workshop_clean_52", live_frames["workshop_clean_19"])
    else:
        clean_hud = synthesize_clean_hud_frame(store)
        cmd_pan_frame = synthesize_clean_hud_frame(store)
        cmd_bubble_frame = synthesize_clean_hud_frame(store)
        shelter_frame = _make_red_back_frame((165, 155, 145))
        workshop_clean = _make_workshop_frame(modal_dim=False)
    resident_frame = _make_red_back_frame((150, 160, 170))
    museum_frame = synthesize_clean_hud_frame(store)

    state: dict[str, Any] = {
        "screen": "hud",
        "frame_seq": 0,
        "drags": [],
        "shelter_bubble_clicks": [],
        "transitions": [],
    }
    harness = build_contract_offline_context(
        frames=[("hud_0", clean_hud)],
        registry=ModuleRegistry([]),
        template_store=store,
    )
    audit = _InMemoryContextAuditSink()
    harness.bundle.ports.input_driver.set_context_click_audit_sink(audit)

    def _ocr_resolver(
        _roi_bgr: np.ndarray,
        _frame_id: str | None,
        roi_name: str | None,
        _roi_bbox: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        scr = state["screen"]
        if scr == "resident" and roi_name == "homeland_resident_title":
            return [OcrLine(text="今日满足需求:", confidence=0.95, bbox=(16, 20, 226, 61))]
        if scr == "museum" and roi_name in ("homeland_command_center", "homeland_command_bubble"):
            return [OcrLine(text="UFEN musen", confidence=0.65, bbox=(80, 100, 260, 145))]
        if scr == "hud_panned" and roi_name == "homeland_command_center":
            # 实机 16_pan_bl / 49_pan：未点击指挥中心前仅有船舷涂装 SIATEN，绝对没有「指挥中心」字样
            return [OcrLine(text="SIATEN", confidence=0.30, bbox=(325, 421, 368, 441))]
        if scr == "cmd_bubble":
            if roi_name == "homeland_command_center":
                return [OcrLine(text="指挥中心", confidence=1.0, bbox=(94, 195, 242, 237))]
            if roi_name == "homeland_command_bubble":
                bx1, by1, _, _ = COMMAND_CENTER_BUBBLE_ROI
                return [
                    OcrLine(text="委任", confidence=1.0, bbox=(187 - bx1, 1287 - by1, 258 - bx1, 1324 - by1)),
                    OcrLine(text="庇护所", confidence=0.95, bbox=(306 - bx1, 1287 - by1, 418 - bx1, 1321 - by1)),
                ]
        if scr == "shelter" and roi_name == "homeland_shelter_left_anchors":
            # 实机 51_shelter_ocr.json：Apple Vision 将「家装图鉴」识别为繁体「家裝图鉴」
            return [OcrLine(text="家裝图鉴", confidence=0.35, bbox=(14, 21, 131, 56))]
        if scr == "workshop":
            if roi_name == "homeland_warehouse_anchor":
                return [OcrLine(text="仓库", confidence=0.95, bbox=(26, 39, 82, 73))]
            if roi_name == "homeland_shelter_anchor":
                return [OcrLine(text="庇护所", confidence=1.0, bbox=(28, 39, 108, 70))]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click
    orig_down = harness.bundle.raw_input.mouse_down
    orig_up = harness.bundle.raw_input.mouse_up
    drag_start: list[tuple[float, float]] = []

    def _cap() -> Any:
        base = orig_cap()
        state["frame_seq"] += 1
        scr = state["screen"]
        mapping = {
            "hud": clean_hud,
            "resident": resident_frame,
            "museum": museum_frame,
            "hud_panned": cmd_pan_frame,
            "cmd_bubble": cmd_bubble_frame,
            "shelter": shelter_frame,
            "workshop": workshop_clean,
        }
        return type(base)(
            frame_bgr=mapping[scr].copy(),
            timestamp_s=base.timestamp_s,
            frame_id=f"real_{scr}_{state['frame_seq']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _down(x: float, y: float) -> None:
        orig_down(x, y)
        drag_start.clear()
        drag_start.append((x, y))

    def _up(x: float, y: float) -> None:
        orig_up(x, y)
        if state["screen"] == "hud" and drag_start:
            sx, sy = drag_start[0]
            state["drags"].append(((sx, sy), (x, y)))
            if (sx - x) > 200.0 and (y - sy) > 200.0:
                state["screen"] = "hud_panned"
                state["transitions"].append("pan_sw_to_cmd")
            elif (x - sx) > 150.0 and (sy - y) > 150.0:
                state["screen"] = "museum"
                state["transitions"].append("pan_wrong_to_museum")

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        scr = state["screen"]
        if scr == "hud" and abs(x - RESIDENT_SHORTCUT_PT[0]) <= 30 and abs(y - RESIDENT_SHORTCUT_PT[1]) <= 30:
            state["screen"] = "resident"
            state["transitions"].append("open_resident")
        elif scr == "resident" and abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
            state["screen"] = "hud"
            state["transitions"].append("resident_reset_back")
        elif scr == "hud_panned" and abs(x - 430.0) <= 35.0 and abs(y - 880.0) <= 35.0:
            state["screen"] = "cmd_bubble"
            state["transitions"].append("tap_cmd_body")
        elif scr == "cmd_bubble" and 300.0 <= x <= 425.0 and 1140.0 <= y <= 1205.0:
            state["shelter_bubble_clicks"].append((x, y))
            state["screen"] = "shelter"
            state["transitions"].append("enter_shelter")
        elif scr == "shelter":
            if abs(x - SHELTER_ENTER_WORKSHOP_PT[0]) <= 30 and abs(y - SHELTER_ENTER_WORKSHOP_PT[1]) <= 35:
                state["screen"] = "workshop"
                state["transitions"].append("enter_workshop")
            elif abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
                state["screen"] = "hud"
                state["transitions"].append("shelter_back_hud")
        elif scr == "workshop" and (abs(x - 798.0) <= 75 and abs(y - 1565.0) <= 45):
            state["screen"] = "shelter"
            state["transitions"].append("workshop_to_shelter")

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_down = _down  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]

    entry = enter_homeland_workshop(harness.ctx)
    assert entry.verified is True, f"期望实机语义进场成功，实际失败：{entry.reason}"
    assert state["screen"] == "workshop"
    assert state["transitions"] == [
        "open_resident",
        "resident_reset_back",
        "pan_sw_to_cmd",
        "tap_cmd_body",
        "enter_shelter",
        "enter_workshop",
    ]
    assert len(state["shelter_bubble_clicks"]) == 1
    assert state["shelter_bubble_clicks"][0][1] <= 1200.0
    withdraw_from_homeland_workshop(harness.ctx)
    assert state["screen"] == "hud"
    harness.bundle.raw_input.assert_no_forbidden_clicks()


def test_homeland_nav_fallback_candidate_recovers_from_misclick_other_building() -> None:
    """首个指挥中心候选点误触其他建筑面板/气泡时，安全退回干净基地后再点备选点 (350,1040) 成功进场。"""
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.homeland.nav import (
        BASE_SAFE_DISMISS_PT,
        COMMAND_CENTER_BUBBLE_ROI,
        SHELTER_ENTER_WORKSHOP_PT,
        enter_homeland_workshop,
    )
    from backend.engine.shared.vision_io import RED_BACK_PT
    from backend.engine.modules.island.resident import RESIDENT_SHORTCUT_PT
    from tests.helpers.task_contract_matrix import (
        build_contract_offline_context,
        synthesize_clean_hud_frame,
    )

    store = VisionTemplateStore()
    clean_hud = synthesize_clean_hud_frame(store)
    resident_frame = _make_red_back_frame((150, 160, 170))
    other_panel_frame = _make_red_back_frame((130, 140, 155))
    shelter_frame = _make_red_back_frame((165, 155, 145))
    workshop_clean = _make_workshop_frame(modal_dim=False)

    state: dict[str, Any] = {"screen": "hud", "frame_seq": 0, "transitions": []}
    harness = build_contract_offline_context(
        frames=[("hud_0", clean_hud)],
        registry=ModuleRegistry([]),
        template_store=store,
    )

    def _ocr_resolver(
        _roi_bgr: np.ndarray,
        _frame_id: str | None,
        roi_name: str | None,
        _roi_bbox: tuple[int, int, int, int] | None,
    ) -> list[OcrLine]:
        scr = state["screen"]
        if scr == "resident" and roi_name == "homeland_resident_title":
            return [OcrLine(text="今日满足需求:", confidence=0.95, bbox=(16, 20, 226, 61))]
        if scr == "cmd_bubble" and roi_name == "homeland_command_bubble":
            bx1, by1, _, _ = COMMAND_CENTER_BUBBLE_ROI
            return [
                OcrLine(text="委任", confidence=0.98, bbox=(187 - bx1, 1287 - by1, 258 - bx1, 1324 - by1)),
                OcrLine(text="庇护所", confidence=0.98, bbox=(306 - bx1, 1287 - by1, 418 - bx1, 1321 - by1)),
            ]
        if scr == "shelter" and roi_name == "homeland_shelter_left_anchors":
            return [OcrLine(text="家裝图鉴", confidence=0.90, bbox=(14, 21, 131, 56))]
        if scr == "workshop":
            if roi_name == "homeland_warehouse_anchor":
                return [OcrLine(text="仓库", confidence=0.98, bbox=(26, 39, 82, 73))]
            if roi_name == "homeland_shelter_anchor":
                return [OcrLine(text="庇护所", confidence=0.98, bbox=(28, 39, 108, 70))]
        return []

    harness.bundle.ocr._resolver = _ocr_resolver
    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click
    orig_down = harness.bundle.raw_input.mouse_down
    orig_up = harness.bundle.raw_input.mouse_up
    drag_start: list[tuple[float, float]] = []

    def _cap() -> Any:
        base = orig_cap()
        state["frame_seq"] += 1
        scr = state["screen"]
        mapping = {
            "hud": clean_hud,
            "resident": resident_frame,
            "hud_panned": clean_hud,
            "other_panel": other_panel_frame,
            "cmd_bubble": clean_hud,
            "shelter": shelter_frame,
            "workshop": workshop_clean,
        }
        return type(base)(
            frame_bgr=mapping[scr].copy(),
            timestamp_s=base.timestamp_s,
            frame_id=f"fb_{scr}_{state['frame_seq']}",
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _down(x: float, y: float) -> None:
        orig_down(x, y)
        drag_start.clear()
        drag_start.append((x, y))

    def _up(x: float, y: float) -> None:
        orig_up(x, y)
        if state["screen"] == "hud" and drag_start:
            sx, sy = drag_start[0]
            if (sx - x) > 200.0 and (y - sy) > 200.0:
                state["screen"] = "hud_panned"
                state["transitions"].append("pan_sw_to_cmd")

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        scr = state["screen"]
        if scr == "hud" and abs(x - RESIDENT_SHORTCUT_PT[0]) <= 30 and abs(y - RESIDENT_SHORTCUT_PT[1]) <= 30:
            state["screen"] = "resident"
            state["transitions"].append("open_resident")
        elif scr == "resident" and abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35:
            state["screen"] = "hud"
            state["transitions"].append("resident_reset_back")
        elif scr == "hud_panned":
            if abs(x - 430.0) <= 30.0 and abs(y - 880.0) <= 30.0:
                # 模拟首选点误触其他建筑面板
                state["screen"] = "other_panel"
                state["transitions"].append("misclick_other_panel")
            elif abs(x - 430.0) <= 30.0 and abs(y - 1020.0) <= 30.0:
                state["screen"] = "cmd_bubble"
                state["transitions"].append("tap_fallback_cmd")
        elif scr == "other_panel":
            if (abs(x - RED_BACK_PT[0]) <= 35 and abs(y - RED_BACK_PT[1]) <= 35) or (
                abs(x - BASE_SAFE_DISMISS_PT[0]) <= 60 and abs(y - BASE_SAFE_DISMISS_PT[1]) <= 60
            ):
                state["screen"] = "hud_panned"
                state["transitions"].append("recover_from_other_panel")
        elif scr == "cmd_bubble" and 300.0 <= x <= 425.0 and 1140.0 <= y <= 1205.0:
            state["screen"] = "shelter"
            state["transitions"].append("enter_shelter")
        elif scr == "shelter" and abs(x - SHELTER_ENTER_WORKSHOP_PT[0]) <= 30 and abs(y - SHELTER_ENTER_WORKSHOP_PT[1]) <= 35:
            state["screen"] = "workshop"
            state["transitions"].append("enter_workshop")

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_down = _down  # type: ignore[method-assign]
    harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]

    entry = enter_homeland_workshop(harness.ctx)
    assert entry.verified is True, f"期望备选落点兜底进场成功，实际失败：{entry.reason}"
    assert state["transitions"] == [
        "open_resident",
        "resident_reset_back",
        "pan_sw_to_cmd",
        "misclick_other_panel",
        "recover_from_other_panel",
        "tap_fallback_cmd",
        "enter_shelter",
        "enter_workshop",
    ]
    harness.bundle.raw_input.assert_no_forbidden_clicks()


# ---------------------------------------------------------------------------
# 切片 3：IslandHomelandModule、10 小时持久化周期（SQLite 跨重启/退让保留）与生命周期钩子
# ---------------------------------------------------------------------------


def _make_homeland_desired_config(
    *,
    enabled: bool = True,
    workshop_enabled: bool = True,
    auto_compose: bool = True,
    submit_orders: bool = True,
    buy_free: bool = True,
    buy_diamonds: bool = False,
    stamina_reserve: int = 10,
) -> dict[str, Any]:
    return {
        "island": {
            "homeland": {
                "enabled": enabled,
                "workshop": {
                    "enabled": workshop_enabled,
                    "autoCompose": auto_compose,
                    "staminaReserve": stamina_reserve,
                    "submitOrders": submit_orders,
                    "useStaminaBottles": False,
                    "bottleLevel": 5,
                    "useCoins": False,
                    "coinLevel": 5,
                    "buyFree": buy_free,
                    "buyDiamonds": buy_diamonds,
                },
            }
        }
    }


def test_homeland_module_descriptor_config_gate_and_card_projection() -> None:
    """校验 island.homeland 模块元数据（partial、无 demand_source、复用既有建筑卡片）与配置门禁。"""
    from backend.engine.core.contracts import EligibilityView, TaskEligibilityStatus, TaskRole
    from backend.engine.modules.island.homeland import (
        HOMELAND_MODULE_ID,
        HOMELAND_TARGET_CARD,
        HOMELAND_WORKSHOP_TASK_ID,
        IslandHomelandModule,
        resolve_homeland_workshop_settings,
    )

    mod = IslandHomelandModule()
    assert mod.descriptor.module_id == HOMELAND_MODULE_ID
    assert mod.descriptor.capability_status == "partial"
    assert mod.descriptor.demand_source is None
    assert mod.descriptor.establishes_reservation is False
    assert mod.descriptor.target_card == HOMELAND_TARGET_CARD == "建筑"

    assert len(mod.units) == 1
    task = mod.units[0]
    assert task.descriptor.task_id == HOMELAND_WORKSHOP_TASK_ID
    assert task.descriptor.role is TaskRole.STANDALONE
    assert task.descriptor.leaves_clean_hud is True
    assert task.descriptor.preemptible is True

    # 期望配置解析（严禁消费 buyDiamonds）
    cfg_on = _make_homeland_desired_config(buy_diamonds=True, stamina_reserve=25)
    settings = resolve_homeland_workshop_settings(cfg_on)
    assert settings.enabled is True
    assert settings.stamina_reserve == 25
    assert settings.auto_compose is True
    assert settings.buy_free is True

    # 缺省 staminaReserve 应默认为 10，且 schema.json 默认值同步为 10
    import json
    from pathlib import Path

    cfg_default = {"island": {"homeland": {"enabled": True, "workshop": {"enabled": True}}}}
    assert resolve_homeland_workshop_settings(cfg_default).stamina_reserve == 10
    schema_data = json.loads(Path("backend/assets/schema.json").read_text(encoding="utf-8"))
    assert schema_data["defaults"]["island"]["homeland"]["workshop"]["staminaReserve"] == 10

    # 开关关闭 -> DISABLED
    for cfg in (
        _make_homeland_desired_config(enabled=False, workshop_enabled=True),
        _make_homeland_desired_config(enabled=True, workshop_enabled=False),
    ):
        view = EligibilityView(
            account_id=1,
            day_key="2026-12-20",
            now_ms=1_766_200_000_000,
            desired_config=cfg,
        )
        elig = task.evaluate_eligibility(view)
        assert elig.status is TaskEligibilityStatus.DISABLED

    # 首次运行（无冷却记录）-> RUNNABLE
    view_first = EligibilityView(
        account_id=1,
        day_key="2026-12-20",
        now_ms=1_766_200_000_000,
        desired_config=cfg_on,
    )
    assert task.evaluate_eligibility(view_first).status is TaskEligibilityStatus.RUNNABLE


def test_homeland_10h_persistent_cooldown_survives_restart_yield_and_blocks_partial_interrupt(
    tmp_path: Any,
) -> None:
    """10 小时固定周期持久化至 SQLite cooldowns_json，跨重启/退让保留，中途打断绝不提前计时。"""
    import asyncio

    from backend.engine.core.contracts import (
        ActionEvidence,
        EligibilityView,
        TaskEligibilityStatus,
        TaskOutcomeStatus,
    )
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.runner import StandaloneTaskRunner
    from backend.engine.modules.island.homeland import (
        HOMELAND_MODULE_ID,
        HOMELAND_WORKSHOP_COOLDOWN_KEY,
        HOMELAND_WORKSHOP_INTERVAL_MS,
        HomelandPhaseOutcome,
        IslandHomelandModule,
        IslandHomelandWorkshopTask,
    )
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    db_path = tmp_path / "homeland_cycle.db"
    store_db = StateStore(db_path)
    cfg = _make_homeland_desired_config()
    acct = store_db.create_account(
        nickname="工坊测试角色",
        channel="wechat",
        server_name="S1",
        server_no="1",
        account_code="homeland-test-1",
        sort_order=1,
        engine_binding={"type": "wechat_vision"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    aid = int(acct["id"])
    sink = EngineSink(store_db)

    # 场景 A：中途被软抢占（未完整收尾）-> 严禁写入 10 小时冷却
    async def _preempting_batch_hook(*_args: Any, **_kwargs: Any) -> HomelandPhaseOutcome:
        return HomelandPhaseOutcome(
            made_progress=True,
            evidences=(
                ActionEvidence(
                    kind="homeland_merge_batch",
                    summary="中途合成 1 对后遭遇软抢占",
                    before="2_items",
                    after="1_merged",
                    delta=1,
                    frame_id="ws_partial",
                ),
            ),
            preempted=True,
            completed_cleanly=False,
        )

    (harness_preempt, _), _state_p = _build_homeland_nav_simulator()
    harness_preempt.ctx.account_id = aid
    harness_preempt.ctx.sink = sink
    harness_preempt.ctx.desired_config = cfg
    task_preempt = IslandHomelandWorkshopTask(workshop_batch_hook=_preempting_batch_hook)
    mod_preempt = IslandHomelandModule(workshop_task=task_preempt)
    runner_p = StandaloneTaskRunner(registry=ModuleRegistry([mod_preempt]))
    rep_p = asyncio.run(runner_p.run_task_unit(task_preempt, harness_preempt.ctx))
    assert rep_p.pipeline_report is not None
    assert rep_p.pipeline_report.outcome.status is TaskOutcomeStatus.PREEMPTED
    assert store_db.get_module_cooldowns(aid, HOMELAND_MODULE_ID) == {}

    # 场景 B：完整收尾 -> 写入 completed_at + 10h 到 SQLite cooldowns_json
    async def _completing_batch_hook(*_args: Any, **_kwargs: Any) -> HomelandPhaseOutcome:
        return HomelandPhaseOutcome(
            made_progress=True,
            evidences=(
                ActionEvidence(
                    kind="homeland_workshop_cycle",
                    summary="工坊本轮合成并交付完成",
                    before="stamina_150",
                    after="stamina_10",
                    delta=140,
                    frame_id="ws_done",
                ),
            ),
            completed_cleanly=True,
            summary="本轮完整收尾",
        )

    (harness_done, _), _state_d = _build_homeland_nav_simulator()
    harness_done.ctx.account_id = aid
    harness_done.ctx.sink = sink
    harness_done.ctx.desired_config = cfg
    start_ms = harness_done.bundle.clock.now_ms()
    task_done = IslandHomelandWorkshopTask(workshop_batch_hook=_completing_batch_hook)
    mod_done = IslandHomelandModule(workshop_task=task_done)
    runner_d = StandaloneTaskRunner(registry=ModuleRegistry([mod_done]))
    rep_d = asyncio.run(runner_d.run_task_unit(task_done, harness_done.ctx))
    assert rep_d.ok is True
    assert rep_d.pipeline_report is not None
    assert rep_d.pipeline_report.outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE

    # 模拟进程重启：重新打开 SQLite StateStore 并加载持久化运行时状态
    reopened_store = StateStore(db_path)
    persisted_cds = reopened_store.get_module_cooldowns(aid, HOMELAND_MODULE_ID)
    assert HOMELAND_WORKSHOP_COOLDOWN_KEY in persisted_cds
    expected_due = int(persisted_cds[HOMELAND_WORKSHOP_COOLDOWN_KEY])
    assert expected_due >= start_ms + HOMELAND_WORKSHOP_INTERVAL_MS
    assert expected_due <= harness_done.bundle.clock.now_ms() + HOMELAND_WORKSHOP_INTERVAL_MS

    # 重启 / 人工退让 / 手动暂停恢复后未满 10 小时 -> WAITING_SCHEDULE(persistent=True) 静默等待
    rt_state_after_restart = {
        "cooldowns": {
            f"{HOMELAND_MODULE_ID}:{HOMELAND_WORKSHOP_COOLDOWN_KEY}": expected_due,
        }
    }
    view_before_10h = EligibilityView(
        account_id=aid,
        day_key="2026-12-20",
        now_ms=expected_due - 60_000,
        desired_config=cfg,
        runtime_state=rt_state_after_restart,
    )
    elig_wait = task_done.evaluate_eligibility(view_before_10h)
    assert elig_wait.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_wait.persistent_schedule is True
    assert elig_wait.wake_at_ms == expected_due

    # 满 10 小时 -> 立即 RUNNABLE
    view_at_10h = EligibilityView(
        account_id=aid,
        day_key="2026-12-20",
        now_ms=expected_due,
        desired_config=cfg,
        runtime_state=rt_state_after_restart,
    )
    assert task_done.evaluate_eligibility(view_at_10h).status is TaskEligibilityStatus.RUNNABLE

    # 通用卡片投影验证
    card = mod_done.build_card(harness_done.ctx)
    assert card is not None
    assert card.card_name == "建筑"
    assert any("家园工坊" in str(sec) for sec in card.sections)


# ---------------------------------------------------------------------------
# 切片 4：默认注册表、单模块独立循环白名单、能力自动投影 partial 与唤醒汇聚 min(...)
# ---------------------------------------------------------------------------


def test_homeland_registry_capability_projection_app_whitelist_and_wakeup_min(
    tmp_path: Any,
) -> None:
    """验证默认注册表显式注册、island.homeland 自动投影 partial、app 默认白名单与唤醒 min(...) 汇聚。"""
    from backend.app import create_app
    from backend.engine.capabilities import resolve_account_capabilities
    from backend.engine.core.contracts import (
        WakeupCandidate,
        WakeupQueryView,
        select_earliest_wakeup,
    )
    from backend.engine.core.loop_policy import HOMELAND_ALLOWED_MODULE_IDS
    from backend.engine.assembly import build_default_module_registry
    from backend.engine.modules.island.homeland import IslandHomelandModule
    from backend.engine.real_engine import RealSchedulerConfig
    from backend.schema.assets import load_static_asset_bundle

    reg = build_default_module_registry()
    assert "island.homeland" in reg.module_ids
    assert {t.task_id for t in reg.all_tasks()} >= {"island.homeland:workshop"}

    caps = reg.derive_capabilities()
    assert caps["island.homeland"] == "partial"
    assets = load_static_asset_bundle()
    resolved = resolve_account_capabilities(assets, caps, "wechat_vision")
    assert resolved["sections"]["island:家园"] == "partial"
    # 严守 25 卡与 681 字段硬约束
    assert assets.health_summary["schema"]["fieldCount"] == 683
    assert len(resolved["logCards"]) == 25

    # 单模块独立循环策略与 create_app 默认装配放行 island.homeland
    sched_cfg = RealSchedulerConfig.for_single_module_loop()
    assert sched_cfg.cycle_loop_policy is not None
    assert sched_cfg.cycle_loop_policy.is_module_allowed("island.homeland") is True
    assert HOMELAND_ALLOWED_MODULE_IDS == ("island.homeland",)

    app = create_app(db_path=tmp_path / "app.db", enable_mock_background_loop=False)
    real_engine = app.state.engines["wechat_vision"]
    assert real_engine._scheduler_config.cycle_loop_policy.is_module_allowed("island.homeland") is True

    # 唤醒汇聚 min(...)：若工坊冷却到期早于工厂/博物馆，必须取更早的 homeland_workshop_due
    now_ms = 1_766_200_000_000
    homeland_due = now_ms + 300_000
    rt_state = {"cooldowns": {"island.homeland:workshop_next_due_at": homeland_due}}
    cfg_on = _make_homeland_desired_config(enabled=True, workshop_enabled=True)
    cfg_off = _make_homeland_desired_config(enabled=True, workshop_enabled=False)

    homeland_mod = IslandHomelandModule()
    cand_on = homeland_mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=now_ms, desired_config=cfg_on, runtime_state=rt_state)
    )
    assert cand_on is not None and cand_on.wake_at_ms == homeland_due
    assert (
        homeland_mod.resolve_next_wakeup(
            WakeupQueryView(now_ms=now_ms, desired_config=cfg_off, runtime_state=rt_state)
        )
        is None
    )

    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=now_ms + 1_200_000, source="factory_shortest"),
            WakeupCandidate(wake_at_ms=now_ms + 2_400_000, source="museum_due"),
            cand_on,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == homeland_due
    assert winner.source == "homeland_workshop_due"


# ---------------------------------------------------------------------------
# 切片 5：ADR-0014 全部 6 项自治任务离线契约测试矩阵与可恢复异常局部降级
# ---------------------------------------------------------------------------


def _build_homeland_contract_harness(
    *,
    mode: str,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """按契约模式构造 `island.homeland:workshop` 离线回放夹具（零 skip / 零真机）。"""
    from backend.engine.core.contracts import ActionEvidence
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.homeland.safety import (
        homeland_context_click,
        homeland_context_drag,
    )
    from backend.engine.modules.island.homeland import (
        HomelandPhaseOutcome,
        IslandHomelandModule,
        IslandHomelandWorkshopTask,
    )

    fail_stage = "workshop_missing_anchor" if mode == "false_positive_unverified" else None
    (harness, _), state = _build_homeland_nav_simulator(fail_stage=fail_stage)
    harness.ctx.desired_config = _make_homeland_desired_config()

    async def _normal_batch_hook(
        ctx: Any,
        frame: Any,
        _settings: Any,
        _session: Any,
    ) -> HomelandPhaseOutcome:
        # 实测使用强上下文点击/拖拽重叠 Layer B/C 的棋盘格，验证端到端安全放行与零黑名单命中
        clicked = homeland_context_click(
            ctx,
            frame,
            778.0,
            719.0,
            label="homeland:contract:tap_generator",
        )
        dragged = homeland_context_drag(
            ctx,
            frame,
            778.0,
            937.0,
            160.0,
            937.0,
            label="homeland:contract:merge_pair",
        )
        assert clicked is True and dragged is True
        return HomelandPhaseOutcome(
            made_progress=True,
            evidences=(
                ActionEvidence(
                    kind="homeland_workshop_batch",
                    summary="工坊强上下文连点生成器并拖拽合并 1 对",
                    before="board_2_lv1",
                    after="board_1_lv2",
                    delta=1,
                    frame_id=frame.frame_id,
                ),
            ),
            completed_cleanly=True,
            summary="本轮合成并交付完成",
            latest_frame=frame,
        )

    async def _preempt_batch_hook(
        ctx: Any,
        frame: Any,
        _settings: Any,
        _session: Any,
    ) -> HomelandPhaseOutcome:
        return HomelandPhaseOutcome(
            made_progress=True,
            evidences=(
                ActionEvidence(
                    kind="homeland_partial_merge",
                    summary="软抢占前已完成 1 次安全合并",
                    before="2_items",
                    after="1_merged",
                    delta=1,
                    frame_id=frame.frame_id,
                ),
            ),
            preempted=True,
            completed_cleanly=False,
            latest_frame=frame,
        )

    async def _degraded_batch_hook(
        ctx: Any,
        frame: Any,
        _settings: Any,
        _session: Any,
    ) -> HomelandPhaseOutcome:
        return HomelandPhaseOutcome(
            made_progress=False,
            degraded_reason="棋盘满盘死锁且无合法可合对（严禁卖出/删除，已触发局部任务降级）",
            completed_cleanly=False,
            latest_frame=frame,
        )

    if mode == "normal":
        batch_hook = _normal_batch_hook
    elif mode == "preempt":
        batch_hook = _preempt_batch_hook
    elif mode == "degraded":
        batch_hook = _degraded_batch_hook
    else:
        batch_hook = None

    task = IslandHomelandWorkshopTask(workshop_batch_hook=batch_hook)
    mod = IslandHomelandModule(workshop_task=task)
    reg = ModuleRegistry([mod])
    return task, reg, harness, state


def _build_homeland_workshop_scenario() -> Any:
    """构造 `island.homeland:workshop` 的 ADR-0014 6 项离线契约测试矩阵场景。"""
    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.modules.island.homeland import HOMELAND_WORKSHOP_TASK_ID
    from tests.helpers.task_contract_matrix import ContractCaseSetup, TaskContractScenario

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _state = _build_homeland_contract_harness(mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _state = _build_homeland_contract_harness(mode="noop")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _state = _build_homeland_contract_harness(mode="false_positive_unverified")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_homeland_contract_harness(mode="preempt")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
            expected_post_withdraw_check=lambda harness_arg, _rep: (
                "island.homeland:workshop_next_due_at"
                not in (harness_arg.ctx.runtime_state.get("cooldowns") or {})
            ),
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_homeland_contract_harness(mode="normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=HOMELAND_WORKSHOP_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize(
    "case_id",
    (
        "1_normal_flow",
        "2_verified_noop",
        "3_false_positive",
        "4_missing_facts",
        "5_soft_preempt_and_recovery",
        "6_hard_interrupt",
    ),
)
def test_homeland_workshop_6_item_contract_matrix(case_id: str) -> None:
    """`island.homeland:workshop` 完整通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    from tests.helpers.task_contract_matrix import run_contract_matrix_case

    scenario = _build_homeland_workshop_scenario()
    run_contract_matrix_case(scenario, case_id)


def test_homeland_workshop_recoverable_anomaly_degrades_locally_without_advancing_10h() -> None:
    """可恢复异常触发局部任务降级、卡片投射告警、幂等退场且绝不提前推进 10 小时冷却。"""
    import asyncio

    from backend.engine.core.contracts import TaskOutcomeStatus
    from backend.engine.core.runner import StandaloneTaskRunner

    unit, reg, harness, state = _build_homeland_contract_harness(mode="degraded")
    runner = StandaloneTaskRunner(registry=reg)
    report = asyncio.run(runner.run_task_unit(unit, harness.ctx))
    assert report.pipeline_report is not None
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert report.pipeline_report.outcome.made_progress is False
    assert state["screen"] == "hud"
    assert (
        "island.homeland:workshop_next_due_at"
        not in (harness.ctx.runtime_state.get("cooldowns") or {})
    )
    mod = reg.get("island.homeland")
    card = mod.build_card(harness.ctx)
    assert card is not None and card.alert is not None
    assert "死锁" in card.alert["text"]


def test_resolve_shelter_bubble_click_pt_avoids_shortage_diamond_across_heights() -> None:
    """实机标定回归：高/中/低三种庇护所气泡落位均命中黄色按钮内域且严格避开 shortage_modal_buy_diamond。"""
    from backend.engine.modules.island.homeland.nav import _resolve_shelter_bubble_click_pt
    from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES

    cases = [
        ("high_landing", (350.0, 1180.0), (310.0, 390.0), (1080.0, 1150.0)),
        ("mid_landing", (362.0, 1304.0), (320.0, 400.0), (1185.0, 1205.0)),
        ("low_inertia_landing", (333.0, 1340.0), (288.0, 310.0), (1230.0, 1310.0)),
    ]
    for name, center, x_range, y_range in cases:
        bx, by = _resolve_shelter_bubble_click_pt(center)
        assert x_range[0] <= bx <= x_range[1], f"{name}: bx={bx} out of {x_range}"
        assert y_range[0] <= by <= y_range[1], f"{name}: by={by} out of {y_range}"
        for dx, dy in ((0.0, 0.0), (4.0, 4.0), (-4.0, -4.0), (4.0, -4.0), (-4.0, 4.0)):
            hits = [z.name for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.contains(bx + dx, by + dy)]
            assert not hits, f"{name}: ({bx + dx}, {by + dy}) hit forbidden {hits}"


def test_homeland_nav_reads_shelter_bubble_even_when_clean_hud_anchor_dips_without_red_back() -> None:
    """回归：点指挥中心弹出气泡且无红返回时，即使单锚点微降致 is_clean_hud=False 也先验真「庇护所」气泡而不误消。"""
    from backend.engine.modules.island.homeland.nav import enter_homeland_workshop

    (harness, ctx), state = _build_homeland_nav_simulator()
    orig_check_hud = harness.bundle.vision.check_clean_hud

    def _dip_hud_on_cmd_bubble(frame_bgr: np.ndarray) -> Any:
        res = orig_check_hud(frame_bgr)
        if state["screen"] == "cmd_bubble":
            return type(res)(
                is_clean_hud=False,
                matched_anchors=res.matched_anchors[:-1],
                missing_anchors=("hud_task_clipboard",),
                has_red_back_button=False,
                anchor_scores=res.anchor_scores,
            )
        return res

    harness.bundle.vision.check_clean_hud = _dip_hud_on_cmd_bubble  # type: ignore[method-assign]
    entry = enter_homeland_workshop(ctx)
    assert entry.verified is True
    assert state["screen"] == "workshop"


@pytest.mark.parametrize(
    ("shelter_ocr", "expected_ok"),
    [
        ("庇护所", True),
        ("鹿护所", True),
        ("庇護所", True),
        ("护所", True),
        ("庇护", True),
        ("工坊", False),
        ("世界", False),
        ("Xロ", False),
        ("", False),
    ],
)
def test_verify_homeland_workshop_tolerates_shelter_ocr_variants_and_rejects_non_shelter(
    shelter_ocr: str,
    expected_ok: bool,
) -> None:
    """回归：实机 Apple Vision 常将「庇护所」识为「鹿护所」/繁体「庇護所」，须通过双锚点且严拒非庇护所词。"""
    store = VisionTemplateStore()
    ws_frame = np.full((REF_WIN_H, REF_WIN_W, 3), 210, dtype=np.uint8)
    bundle = build_offline_platform_ports(
        frames=[("ws_ocr_var", ws_frame)],
        template_store=store,
        jitter_scale=0.0,
    )
    bundle.ocr.register(
        "ws_ocr_var",
        "homeland_warehouse_anchor",
        [OcrLine("仓库", 0.96, (26, 39, 82, 73))],
    )
    bundle.ocr.register(
        "ws_ocr_var",
        "homeland_shelter_anchor",
        [OcrLine(shelter_ocr, 0.92, (28, 39, 108, 70))] if shelter_ocr else [],
    )
    ver = bundle.vision.homeland_safety.verify_homeland_workshop(ws_frame, frame_id="ws_ocr_var")
    assert ver.warehouse_anchor_ok is True
    assert ver.shelter_anchor_ok is expected_ok
    assert ver.verified is expected_ok
    if not expected_ok:
        assert "shelter_anchor_missing" in ver.reasons


def test_homeland_same_frame_cache_deduplicates_burst_ocr_and_never_reuses_across_frames() -> None:
    """性能回归：同帧连续签发 10 次点击/拖拽证明与 ocr_roi 只跑 1 次底层 OCR，换新帧立即重验不跨帧。"""
    store = VisionTemplateStore()
    f1 = np.full((REF_WIN_H, REF_WIN_W, 3), 210, dtype=np.uint8)
    f2 = np.full((REF_WIN_H, REF_WIN_W, 3), 211, dtype=np.uint8)
    bundle = build_offline_platform_ports(
        frames=[("f1", f1), ("f2", f2)],
        template_store=store,
        jitter_scale=0.0,
    )
    for fid in ("f1", "f2"):
        bundle.ocr.register(fid, "homeland_warehouse_anchor", [OcrLine("仓库", 0.98, (26, 39, 82, 73))])
        bundle.ocr.register(fid, "homeland_shelter_anchor", [OcrLine("庇护所", 0.98, (28, 39, 108, 70))])

    # 统计底层 ocr.recognize 调用次数（保持 _resolver 为 None 以覆盖真实引擎缓存路径）
    call_count = 0
    orig_recognize = bundle.ocr.recognize

    def _counting_recognize(*args: Any, **kwargs: Any) -> list[OcrLine]:
        nonlocal call_count
        call_count += 1
        return orig_recognize(*args, **kwargs)

    bundle.ocr.recognize = _counting_recognize  # type: ignore[method-assign]

    # 同一帧 f1：1 次验真 + 10 次点击证明 + 6 次拖拽证明 -> 全部复用同帧缓存，不增加额外 OCR
    ver1 = bundle.vision.homeland_safety.verify_homeland_workshop(f1, frame_id="f1")
    assert ver1.verified is True
    calls_after_first_ver = call_count
    assert calls_after_first_ver >= 3

    for _ in range(10):
        proof = bundle.vision.homeland_safety.issue_homeland_workshop_click_proof(
            f1, frame_id="f1", target=(200.0, 600.0), action_word="产出"
        )
        assert proof is not None
    for _ in range(6):
        dproof = bundle.vision.homeland_safety.issue_homeland_workshop_drag_proof(
            f1, frame_id="f1", start=(200.0, 600.0), end=(310.0, 600.0), action_word="drag_merge"
        )
        assert dproof is not None
    assert call_count == calls_after_first_ver

    # 换新帧 f2：必须重新验真（绝不跨帧复用）
    ver2 = bundle.vision.homeland_safety.verify_homeland_workshop(f2, frame_id="f2")
    assert ver2.verified is True
    assert call_count > calls_after_first_ver


def test_detect_ready_order_button_short_circuits_ocr_when_no_green_pixels() -> None:
    """性能回归：顶部订单栏无绿色按钮像素时直接短路跳过 OCR，存在绿按钮时正常识别。"""
    from backend.engine.modules.island.homeland.vision import (
        WORKSHOP_READY_ORDER_ROI,
        detect_ready_order_button,
    )

    ocr_calls = 0

    def _ocr_fn(_img: np.ndarray, _roi: tuple[int, int, int, int], _name: str) -> list[OcrLine]:
        nonlocal ocr_calls
        ocr_calls += 1
        return [OcrLine("完成", 0.99, (66, 20, 124, 52))]

    # 1. 无绿色按钮像素 -> 短路，0 次 OCR
    plain = np.full((REF_WIN_H, REF_WIN_W, 3), 200, dtype=np.uint8)
    assert detect_ready_order_button(plain, ocr_roi_fn=_ocr_fn) is None
    assert ocr_calls == 0

    # 2. 在按钮区涂绿色按钮像素 -> 正常触发 OCR 并返回坐标
    with_green = plain.copy()
    rx1, ry1, _, _ = WORKSHOP_READY_ORDER_ROI
    cx, cy = rx1 + 95, ry1 + 36
    with_green[cy - 20 : cy + 20, cx - 45 : cx + 45] = (40, 210, 40)  # BGR 鲜绿
    pt = detect_ready_order_button(with_green, ocr_roi_fn=_ocr_fn)
    assert pt is not None
    assert ocr_calls == 1


@pytest.mark.parametrize(
    ("latest_stamina", "expected_wait_minutes"),
    [
        (None, 600),  # 未读出体力回退 10h
        (0, 600),     # 0 -> 150: 150 * 4min = 10h
        (10, 560),    # 留 10 体力 -> 150: 140 * 4min = 9h20m
        (50, 400),    # 50 -> 150: 100 * 4min = 6h40m
        (148, 15),    # 仅差 2 点(8min) < 保底 15min -> 15min
        (150, 15),    # 已达 150 点 -> 保底 15min 防空转
        (180, 15),    # 超 150 点 -> 保底 15min 防空转
    ],
)
def test_compute_homeland_workshop_next_due_ms_targets_150_stamina(
    latest_stamina: int | None,
    expected_wait_minutes: int,
) -> None:
    """回归：家园工坊按收尾实测体力（4 分钟/点）计算下次涨回 150 体力的精准唤醒时间。"""
    from backend.engine.modules.island.homeland import compute_homeland_workshop_next_due_ms

    base_ms = 1_797_900_000_000
    due_ms = compute_homeland_workshop_next_due_ms(base_ms, latest_stamina=latest_stamina)
    assert due_ms == base_ms + expected_wait_minutes * 60 * 1000


def test_detect_order_bonus_reward_is_item_agnostic_and_zero_false_positive() -> None:
    """物品无关多报酬胶囊检测：暖金棕胶囊零 OCR 命中、异色胶囊 OCR 兜底命中、单报酬零误报。"""
    from backend.engine.modules.island.homeland.vision import (
        ORDER_TRAY_SPECS,
        detect_order_bonus_reward,
    )

    # 1. 冷蓝灰工坊背景（单报酬负样本）-> 零 OCR 且 False
    bg = np.full((REF_WIN_H, REF_WIN_W, 3), (185, 145, 115), dtype=np.uint8)
    # 轻微渐变避免触发纯色测试帧分支
    bg[:, :, 0] = np.clip(bg[:, :, 0].astype(np.int16) + (np.arange(REF_WIN_W) % 25), 0, 255).astype(np.uint8)
    ocr_calls = 0

    def _ocr_none(_img: np.ndarray, _roi: tuple[int, int, int, int], _name: str) -> list[OcrLine]:
        nonlocal ocr_calls
        ocr_calls += 1
        return []

    spec0 = ORDER_TRAY_SPECS[0]
    assert detect_order_bonus_reward(bg, spec0, ocr_roi_fn=_ocr_none) is False
    assert ocr_calls == 0

    # 2. 金币胶囊正上方绘暖金棕色第二行报酬胶囊（完全不限左侧是什么物品）-> 零 OCR 直接 True
    warm_frame = bg.copy()
    bx1, by1, bx2, by2 = spec0.bonus_reward_roi
    # BGR=(35, 95, 160) -> HSV 约 H=16, S=199, V=160（暖金棕胶囊）
    warm_frame[by1 + 4 : by2 - 4, bx1 + 2 : bx2 - 2] = (35, 95, 160)
    assert detect_order_bonus_reward(warm_frame, spec0, ocr_roi_fn=_ocr_none) is True
    assert ocr_calls == 0

    # 3. 未来活动若使用紫色等非金棕色胶囊 + 白色 '+1' -> 触发局部 OCR 兜底并命中 True
    purple_frame = bg.copy()
    purple_frame[by1 + 4 : by2 - 4, bx1 + 2 : bx2 - 2] = (170, 40, 150)  # 高饱和紫底
    purple_frame[by1 + 12 : by1 + 28, bx1 + 42 : bx1 + 56] = (250, 250, 250)  # 白色 '+1' 区域

    def _ocr_plus(_img: np.ndarray, _roi: tuple[int, int, int, int], _name: str) -> list[OcrLine]:
        nonlocal ocr_calls
        ocr_calls += 1
        return [OcrLine("+1", 0.96, (30, 8, 65, 30))]

    assert detect_order_bonus_reward(purple_frame, spec0, ocr_roi_fn=_ocr_plus) is True
    assert ocr_calls == 1


def test_resolve_visible_order_tray_specs_tracks_scrolled_phase_and_falls_back_on_blank() -> None:
    """订单栏自由滑动后基于 287.5px 蓝币周期动态对齐托盘坐标，纯色合成帧安全回退默认表。"""
    from backend.engine.modules.island.homeland.vision import (
        ORDER_BASE_COIN_X,
        ORDER_TRAY_PITCH,
        ORDER_TRAY_SPECS,
        resolve_visible_order_tray_specs,
    )

    # 1. 纯色帧直接回退静态默认表
    blank = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    assert resolve_visible_order_tray_specs(blank) == ORDER_TRAY_SPECS

    # 2. 合成向右滑动停靠在 +54px 相位的 3 枚亮蓝家园币 + 右侧深黑胶囊
    scrolled = np.full((REF_WIN_H, REF_WIN_W, 3), (185, 145, 115), dtype=np.uint8)
    offset = 54
    expected_cxs = [int(round(ORDER_BASE_COIN_X + k * ORDER_TRAY_PITCH + offset)) for k in range(3)]
    for cx in expected_cxs:
        # 亮蓝色圆币 (BGR=(245, 140, 20) -> H≈104, S≈234, V≈245)
        scrolled[276:308, cx - 16 : cx + 16] = (245, 140, 20)
        # 右侧深黑胶囊背景 (V=45)
        scrolled[276:308, cx + 18 : min(REF_WIN_W, cx + 88)] = (45, 45, 45)

    specs = resolve_visible_order_tray_specs(scrolled)
    assert len(specs) == 3
    for spec, exp_cx in zip(specs, expected_cxs):
        assert abs(spec.reward_roi[0] - (exp_cx - 1)) <= 2
        assert abs(spec.x1 - (exp_cx - 156)) <= 2


def test_solver_prioritizes_multi_reward_orders_above_cheaper_coin_only_orders() -> None:
    """求解器优先级：多种报酬订单严格优先于低成本普通单报酬订单，冷却时顺延不卡死，就绪时优先交多报酬单。"""
    from backend.engine.modules.island.homeland.solver import (
        BoardCell,
        OrderItem,
        WorkshopBoardState,
        WorkshopOrder,
        WorkshopSolverConfig,
        plan_next_action,
    )

    cells = {
        (0, 0): BoardCell(0, 0, "PRODUCER", name="渔网", level=5, has_lightning=True),
        (0, 1): BoardCell(0, 1, "PRODUCER", name="缝纫机", level=5, has_lightning=True),
        (0, 2): BoardCell(0, 2, "EMPTY"),
        (0, 3): BoardCell(0, 3, "EMPTY"),
        (0, 4): BoardCell(0, 4, "EMPTY"),
    }
    cfg = WorkshopSolverConfig(auto_compose=True, submit_orders=True, stamina_reserve=10)

    # 1. 槽位 0 是极便宜的单报酬订单(lv2 鱼片, 缺口2)；槽位 2 是高成本的多报酬订单(lv4 鱼类, 缺口8) -> 必须优先生产槽位 2！
    #    槽位 0 用缝纫机(cloth)，槽位 2 用渔网(fish)，便于直接区分选了哪个生成器
    state = WorkshopBoardState(
        cells=cells,
        orders=(
            WorkshopOrder(
                tray_index=0,
                items=(OrderItem(name="碎布", level=2, checked=False),),
                reward=66,
                has_bonus_reward=False,
            ),
            WorkshopOrder(
                tray_index=2,
                items=(OrderItem(name="鱼丸", level=4, checked=False),),
                reward=10,
                has_bonus_reward=True,
            ),
        ),
        stamina=60,
    )
    plan = plan_next_action(state, cfg)
    assert plan.kind == "burst_tap" and plan.burst_tap is not None
    assert plan.burst_tap.producer_name == "渔网"

    # 2. 当多报酬订单的生成器（渔网）冷却时，自动顺延到普通订单（缝纫机）绝不卡死
    cells_cd = dict(cells)
    cells_cd[(0, 0)] = BoardCell(0, 0, "PRODUCER", name="渔网", level=5, has_lightning=True, on_cooldown=True)
    plan_cd = plan_next_action(
        WorkshopBoardState(cells=cells_cd, orders=state.orders, stamina=60),
        cfg,
    )
    assert plan_cd.kind == "burst_tap" and plan_cd.burst_tap is not None
    assert plan_cd.burst_tap.producer_name == "缝纫机"

    # 3. 两个订单同时就绪时，优先提交多报酬订单（tray 2）
    ready_state = WorkshopBoardState(
        cells=cells,
        orders=(
            WorkshopOrder(tray_index=0, reward=66, ready=True, has_bonus_reward=False),
            WorkshopOrder(tray_index=2, reward=10, ready=True, has_bonus_reward=True),
        ),
        stamina=60,
    )
    plan_ready = plan_next_action(ready_state, cfg)
    assert plan_ready.kind == "submit_order" and plan_ready.submit_order is not None
    assert plan_ready.submit_order.tray_index == 2


def test_order_bar_scroll_discovers_hidden_bonus_order_and_stays_on_scrolled_view() -> None:
    """订单栏右滑探测：左侧 3 单均为单报酬时安全沿 y=345 左拖发现右侧多报酬订单并留在右侧处理；无则滑回左侧。"""
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.modules.island.homeland.batch_learning import (
        scan_right_orders_for_priority_if_needed as _scan_right_orders_for_priority_if_needed,
    )
    from backend.engine.modules.island.homeland.batch_state import (
        BatchRunState as _BatchRunState,
        HomelandBatchTimings,
    )
    from backend.engine.modules.island.homeland.solver import WorkshopSolverConfig
    from backend.engine.modules.island.homeland.templates import HomelandIconStore
    from backend.engine.modules.island.homeland.vision import (
        ORDER_BAR_SCROLL_Y,
        ORDER_TRAY_SPECS,
        WorkshopFrameSnapshot,
        WorkshopModalState,
        WorkshopOrder,
    )
    from backend.vision.ports import CapturedFrame
    from tests.helpers.task_contract_matrix import build_contract_offline_context

    def _make_textured_ws_frame(seed_offset: int, *, bonus_slot: int | None) -> np.ndarray:
        frame = _make_workshop_frame(modal_dim=False)
        # 给订单条带注入确定性纹理（std >= 5.0）且两屏间 strip_diff >= 4.0
        rng = np.random.default_rng(100 + seed_offset)
        frame[220:395, 20:875] = rng.integers(90, 170, size=(175, 855, 3), dtype=np.uint8)
        if bonus_slot is not None:
            bx1, by1, bx2, by2 = ORDER_TRAY_SPECS[bonus_slot].bonus_reward_roi
            frame[by1 + 4 : by2 - 4, bx1 + 2 : bx2 - 2] = (35, 95, 160)
        return frame

    left_frame = _make_textured_ws_frame(1, bonus_slot=None)
    right_frame_with_bonus = _make_textured_ws_frame(2, bonus_slot=1)
    right_frame_no_bonus = _make_textured_ws_frame(3, bonus_slot=None)

    def _run_scroll_case(right_img: np.ndarray) -> tuple[bool, list[Any], tuple[WorkshopOrder, ...]]:
        pos = {"idx": 0, "seq": 0}
        harness = build_contract_offline_context(
            frames=[("ws_left", left_frame)],
            registry=ModuleRegistry([]),
        )
        harness.bundle.ports.input_driver.set_context_click_audit_sink(
            type("_AuditSink", (), {"record_context_click": lambda *a, **kw: None})()
        )

        def _ocr_resolver(
            _roi_bgr: np.ndarray,
            _fid: str | None,
            roi_name: str | None,
            _bbox: tuple[int, int, int, int] | None,
        ) -> list[OcrLine]:
            if roi_name == "homeland_warehouse_anchor":
                return [OcrLine("仓库", 0.99, (20, 20, 80, 60))]
            if roi_name == "homeland_shelter_anchor":
                return [OcrLine("庇护所", 0.99, (20, 20, 100, 60))]
            return []

        harness.bundle.ocr._resolver = _ocr_resolver
        orig_cap = harness.bundle.window.capture_frame
        orig_down = harness.bundle.raw_input.mouse_down
        orig_up = harness.bundle.raw_input.mouse_up
        start_pt: list[tuple[float, float]] = []
        scroll_drags: list[tuple[float, float, float, float]] = []

        def _down(x: float, y: float) -> None:
            orig_down(x, y)
            start_pt[:] = [(x, y)]

        def _up(x: float, y: float) -> None:
            orig_up(x, y)
            if start_pt:
                sx, sy = start_pt[0]
                scroll_drags.append((sx, sy, x, y))
                if sx - x > 200.0:
                    pos["idx"] = min(1, pos["idx"] + 1)
                elif x - sx > 200.0:
                    pos["idx"] = max(0, pos["idx"] - 1)

        def _cap() -> Any:
            base = orig_cap()
            pos["seq"] += 1
            img = left_frame if pos["idx"] == 0 else right_img
            return CapturedFrame(
                frame_bgr=img.copy(),
                timestamp_s=base.timestamp_s,
                frame_id=f"scroll_f_{pos['seq']}",
                geometry=base.geometry,
            )

        harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
        harness.bundle.raw_input.mouse_down = _down  # type: ignore[method-assign]
        harness.bundle.raw_input.mouse_up = _up  # type: ignore[method-assign]

        init_cap = _cap()
        state = _BatchRunState(cur_frame=init_cap)
        snap = WorkshopFrameSnapshot(
            in_workshop=True,
            has_warehouse_anchor=True,
            has_shelter_anchor=True,
            stamina=80,
            coins=100,
            ready_order_button=None,
            flying_coins_active=False,
            modal=WorkshopModalState(is_open=False, kind="none", top_v=180.0, bot_v=180.0),
            board=None,
            orders=(
                WorkshopOrder(tray_index=0, reward=20, items=(), has_bonus_reward=False),
                WorkshopOrder(tray_index=1, reward=30, items=(), has_bonus_reward=False),
                WorkshopOrder(tray_index=2, reward=40, items=(), has_bonus_reward=False),
            ),
        )
        preempted = _scan_right_orders_for_priority_if_needed(
            harness.ctx,
            snap,
            state,
            icon_store=HomelandIconStore(),
            solver_cfg=WorkshopSolverConfig(auto_compose=True, submit_orders=True),
            timings=HomelandBatchTimings(max_order_bar_scroll_steps=2, order_scroll_settle_s=0.01),
        )
        assert not preempted
        assert state.order_bar_scanned_right is True
        harness.bundle.raw_input.assert_no_forbidden_clicks()
        return (pos["idx"] == 1), scroll_drags, snap.orders

    # 场景 1：右侧存在多报酬订单 -> 左拖一次发现后直接停在右侧视野
    stayed_right, drags1, orders1 = _run_scroll_case(right_frame_with_bonus)
    assert stayed_right is True
    assert len(drags1) == 1
    assert abs(drags1[0][1] - ORDER_BAR_SCROLL_Y) < 10.0
    assert any(o.has_bonus_reward for o in orders1)

    # 场景 2：右侧无多报酬订单 -> 探测到底后自动滑回最左侧初始位
    stayed_right2, drags2, orders2 = _run_scroll_case(right_frame_no_bonus)
    assert stayed_right2 is False
    assert len(drags2) >= 2  # 至少左拖探测 + 右拖滑回
    assert not any(o.has_bonus_reward for o in orders2)






