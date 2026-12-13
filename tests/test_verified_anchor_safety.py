"""公共接缝测试（Ticket #35 Slice 1）：已验证模态关闭锚点对背景禁区的受控豁免与付费按钮绝对红线。"""

from __future__ import annotations

import pytest


def test_verified_anchor_click_allows_shadowed_background_zone_but_never_paid_buttons() -> None:
    """模板验证的模态关闭 ✕ 允许越过被遮挡的右侧商城列，但绝不放行任何钻石/付费按钮或未验证点击。"""
    from backend.vision.ports import ForbiddenClickError
    from backend.vision.testing import build_offline_platform_ports

    bundle = build_offline_platform_ports(frames=[], jitter_scale=0.0)
    driver = bundle.humanized_input

    # 1. 普通未验证点击落在右侧商城列 -> 依然 100% 拦截
    with pytest.raises(ForbiddenClickError) as normal_exc:
        driver.click(787.0, 427.0, label="unverified_right_click")
    assert normal_exc.value.zone_name == "right_shop_and_packs_col"
    assert bundle.raw_input.clicks == ()

    # 2. 已验证的 shortage_modal_close_x 坐标 (787, 427) -> 允许执行且不触发 raw_input 黑名单告警
    driver.click_verified_anchor(
        787.0,
        427.0,
        anchor_name="shortage_modal_close_x",
        label="p0:close_shortage",
    )
    assert len(bundle.raw_input.clicks) == 1
    assert bundle.raw_input.clicks[0].x == pytest.approx(787.0)
    assert bundle.raw_input.clicks[0].y == pytest.approx(427.0)
    bundle.raw_input.assert_no_forbidden_clicks(bundle.template_store.calibration)

    # 3. 即使声明了 shortage_modal_close_x，落点命中缺货弹窗购买钻石按钮仍 100% 硬阻断
    with pytest.raises(ForbiddenClickError) as diamond_exc:
        driver.click_verified_anchor(
            450.0,
            1280.0,
            anchor_name="shortage_modal_close_x",
            label="evil_diamond_buy",
        )
    assert diamond_exc.value.zone_name == "shortage_modal_buy_diamond"

    # 4. 即使声明了 verified anchor，未知锚点名也不享有任何豁免
    with pytest.raises(ForbiddenClickError) as unknown_exc:
        driver.click_verified_anchor(
            787.0,
            427.0,
            anchor_name="unknown_anchor",
            label="bad_anchor",
        )
    assert unknown_exc.value.zone_name == "right_shop_and_packs_col"

    # 5. 已验证的 cross_day_no_popup_checkbox 允许点击今日不再弹出复选框 (339, 1610)，但绝不放行钻石区
    driver.click_verified_anchor(
        339.0,
        1610.0,
        anchor_name="cross_day_no_popup_checkbox",
        label="p2:check_no_popup_today",
    )
    assert len(bundle.raw_input.clicks) == 2
    bundle.raw_input.assert_no_forbidden_clicks(bundle.template_store.calibration)
