"""公共接缝测试（Ticket #35 Slice 1 + PR #40 加固）：基于当前帧正向证明的模态关闭控件放行与 8 类付费按钮绝对红线。"""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.templates import VisionTemplateStore


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, anchor_name: str) -> None:
    anchor = store.get_ui_anchor(anchor_name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    frame[cy - th // 2 : cy - th // 2 + th, cx - tw // 2 : cx - tw // 2 + tw] = anchor.image_bgr


def test_verified_anchor_click_allows_shadowed_background_zone_but_never_paid_buttons() -> None:
    """由 OpenCVVisionPipeline 基于非 clean_hud 当前帧签发的 VerifiedAnchorProof 允许点击覆盖背景列的关闭 ✕，但绝不放行任何直接付费区或伪造调用。"""
    from backend.vision.ports import ForbiddenClickError
    from backend.vision.testing import build_offline_platform_ports

    store = VisionTemplateStore()
    modal_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (35, 35, 45), dtype=np.uint8)
    _paste_anchor(modal_frame, store, "shortage_modal_close_x")

    bundle = build_offline_platform_ports(
        frames=[("modal_0", modal_frame)],
        template_store=store,
        jitter_scale=0.0,
    )
    driver = bundle.humanized_input

    # 1. 普通未验证点击落在右侧商城列 -> 依然 100% 拦截
    with pytest.raises(ForbiddenClickError) as normal_exc:
        driver.click(787.0, 427.0, label="unverified_right_click")
    assert normal_exc.value.zone_name == "right_shop_and_packs_col"
    assert bundle.raw_input.clicks == ()

    # 2. 由 OpenCVVisionPipeline 基于当前实时模态帧正向匹配签发证明 -> 允许点击且不触发黑名单告警
    proof = bundle.vision.issue_modal_control_proof(
        modal_frame,
        frame_id="modal_0",
        anchor_name="shortage_modal_close_x",
    )
    assert proof is not None
    driver.click_verified_anchor(proof, label="p0:close_shortage")
    assert len(bundle.raw_input.clicks) == 1
    assert bundle.raw_input.clicks[0].x == pytest.approx(proof.x)
    assert bundle.raw_input.clicks[0].y == pytest.approx(proof.y)
    bundle.raw_input.assert_no_forbidden_clicks(bundle.template_store.calibration)

    # 3. 试图直接传入非 VerifiedAnchorProof 对象（例如原始字符串/坐标）-> 立即拒绝
    with pytest.raises(TypeError):
        driver.click_verified_anchor("shortage_modal_close_x", label="spoofed")  # type: ignore[arg-type]

    # 4. 试图在 8 类直接付费区签发证明 -> 返回 None；普通点击 8 类直接付费区 -> 100% 硬阻断
    diamond_proof = bundle.vision.issue_modal_control_proof(
        modal_frame,
        frame_id="modal_0",
        anchor_name="modal_close_x",
        expected_pt=(450.0, 1280.0),
        panel_verified=True,
    )
    assert diamond_proof is None
    with pytest.raises(ForbiddenClickError) as diamond_exc:
        driver.click(450.0, 1280.0, label="evil_diamond_buy")
    assert diamond_exc.value.zone_name == "shortage_modal_buy_diamond"

    # 5. factory_auto_produce_vip (240..480, 1515..1620) 永远 100% 绝对零豁免
    with pytest.raises(ForbiddenClickError) as vip_exc:
        driver.click(339.0, 1610.0, label="vip_auto_produce")
    assert vip_exc.value.zone_name == "factory_auto_produce_vip"
