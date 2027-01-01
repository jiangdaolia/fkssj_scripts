"""公共接缝测试（Issue #102 / ADR-0013）：10 类防误充禁区三层分级、强上下文证明单帧单次消费与 JSONL 审计。

接缝：
1. `VisionCalibration` / `forbidden_zone_layer` —— Layer A/B/C 分级真值；
2. `HumanizedInputDriver` —— 普通点击/拖拽零豁免与 `click_with_context_proof` 强上下文点击；
3. `OpenCVVisionPipeline` —— `radar_fullscreen_map` / `world_target_cta` 证明签发与 Layer A 在场付费区识别。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REQUIRED_FORBIDDEN_ZONE_NAMES,
    forbidden_zone_layer,
)
from backend.vision.ports import ForbiddenClickError, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import OfflinePlatformBundle, build_offline_platform_ports
from tests.helpers.world_safety_frames import make_radar_map_frame


def _radar_bundle(
    tmp_path: Path,
    *,
    frame_id: str = "radar_0",
    with_audit: bool = True,
    **frame_kwargs: bool,
) -> tuple[OfflinePlatformBundle, str]:
    from backend.vision.artifacts import JsonlContextClickAuditLog

    store = VisionTemplateStore()
    frame = make_radar_map_frame(store, **frame_kwargs)
    bundle = build_offline_platform_ports(frames=[(frame_id, frame)], template_store=store, jitter_scale=0.0)
    # 同一画面以不同 frame_id 重复签发时也需命中 OCR 标注
    bundle.ocr.register(None, "radar_title", [OcrLine("联盟情报7级", 0.99)])
    bundle.ocr.register(None, "radar_refresh_top", [OcrLine("下次刷新时间 00:40:30", 0.99)])
    if with_audit:
        bundle.humanized_input.set_context_click_audit_sink(
            JsonlContextClickAuditLog(tmp_path / "context_clicks.jsonl")
        )
    return bundle, frame_id


def _audit_records(tmp_path: Path) -> list[dict]:
    path = tmp_path / "context_clicks.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _zone_center(name: str) -> tuple[float, float]:
    zone = next(z for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.name == name)
    return ((zone.x1 + zone.x2) / 2.0, (zone.y1 + zone.y2) / 2.0)


def test_ten_forbidden_zones_are_split_into_three_layers() -> None:
    """顶栏钻石栏为 Layer A 全局永不豁免；右侧商城列为 Layer B；其余 8 个他屏局部付费区为 Layer C。"""
    layers = {name: forbidden_zone_layer(name) for name in REQUIRED_FORBIDDEN_ZONE_NAMES}

    assert layers["top_diamond_bar"] == "A"
    assert layers["right_shop_and_packs_col"] == "B"
    assert sorted(name for name, layer in layers.items() if layer == "C") == sorted(
        [
            "shortage_modal_buy_diamond",
            "factory_slot1_speedup",
            "factory_auto_produce_vip",
            "farm_auto_plant_vip",
            "resident_active_refresh",
            "trial_sweep_diamond_btn",
            "material_selectable_pack_use",
            "resource_storage_fill_all",
        ]
    )
    # 标定 YAML 中未知的自定义禁区一律按 Layer A 处理（永不豁免）
    assert forbidden_zone_layer("some_future_paid_zone") == "A"


@pytest.mark.parametrize("zone_name", REQUIRED_FORBIDDEN_ZONE_NAMES)
def test_plain_click_and_drag_into_any_of_ten_zones_are_always_blocked(zone_name: str) -> None:
    """普通点击、按压与拖拽起终点落在任意 10 类硬黑名单内均 100% 拦截，且零事件下发。"""
    bundle = build_offline_platform_ports(frames=[], jitter_scale=0.0)
    driver = bundle.humanized_input
    cx, cy = _zone_center(zone_name)

    covering = {z.name for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.contains(cx, cy)}

    with pytest.raises(ForbiddenClickError) as click_exc:
        driver.click(cx, cy, label="plain")
    assert zone_name in covering
    assert click_exc.value.zone_name in covering

    with pytest.raises(ForbiddenClickError):
        driver.drag(150.0, 1150.0, cx, cy, label="drag_into_zone")
    with pytest.raises(ForbiddenClickError):
        driver.drag(cx, cy, 150.0, 1150.0, label="drag_from_zone")
    with pytest.raises(ForbiddenClickError):
        driver.mouse_down(cx, cy)

    assert bundle.raw_input.actions == []


@pytest.mark.parametrize(
    ("pin", "expected_zones"),
    [
        ((792.0, 520.0), {"right_shop_and_packs_col"}),
        ((668.0, 955.0), {"material_selectable_pack_use"}),
    ],
)
def test_radar_proof_lets_pin_inside_layer_b_or_c_be_clicked_once_with_jsonl_audit(
    tmp_path: Path, pin: tuple[float, float], expected_zones: set[str]
) -> None:
    """全屏海图强上下文证明放行右侧禁区 / 他屏局部禁区重叠位图钉，且普通点击同点仍 100% 拦截。"""
    bundle, frame_id = _radar_bundle(tmp_path)
    frame = bundle.window.capture_frame()
    driver = bundle.humanized_input

    with pytest.raises(ForbiddenClickError):
        driver.click(*pin, label="plain_pin")

    proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(
        frame.frame_bgr, frame_id=frame_id, target=pin
    )
    assert proof is not None
    assert proof.context_kind == "radar_fullscreen_map"
    assert set(proof.exempted_zones) == expected_zones

    driver.click_with_context_proof(proof, label="radar_pin")

    assert [(c.x, c.y) for c in bundle.raw_input.clicks] == [pin]
    bundle.raw_input.assert_no_forbidden_clicks(bundle.template_store.calibration)

    records = _audit_records(tmp_path)
    assert len(records) == 1
    record = records[0]
    assert record["context_kind"] == "radar_fullscreen_map"
    assert record["frame_id"] == frame_id
    assert set(record["exempted_zones"]) == expected_zones
    assert record["target"] == {"x": pin[0], "y": pin[1]}
    assert record["click"] == {"x": pin[0], "y": pin[1]}
    assert {"title", "refresh_countdown", "red_back_btn"} <= set(record["anchor_scores"])
    assert all(0.0 < score <= 1.0 for score in record["anchor_scores"].values())


def test_context_proof_cannot_be_hand_built_or_tampered_or_replayed(tmp_path: Path) -> None:
    """业务代码无法手工构造证明；篡改副本、重放与跨帧旧证明在核销处稳定拒绝且零点击下发。"""
    import copy
    import dataclasses

    from backend.vision.calibration import ContextProofRejectedError, StrongContextProof

    bundle, frame_id = _radar_bundle(tmp_path)
    frame = bundle.window.capture_frame()
    driver = bundle.humanized_input

    with pytest.raises(PermissionError):
        StrongContextProof(
            context_kind="radar_fullscreen_map",
            frame_id=frame_id,
            x=792.0,
            y=520.0,
            anchor_scores={"title": 1.0},
            exempted_zones=frozenset({"right_shop_and_packs_col"}),
            nonce="forged",
        )

    proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id=frame_id, target=(792.0, 520.0))
    assert proof is not None
    moved = dataclasses.replace(proof, x=800.0, y=980.0)
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(moved, label="tampered")
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(copy.copy(proof), label="copied")
    with pytest.raises(TypeError):
        driver.click_with_context_proof((792.0, 520.0), label="raw_tuple")  # type: ignore[arg-type]

    driver.click_with_context_proof(proof, label="first_use")
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(proof, label="replay")

    # 同帧多枚证明：任一被消费后同帧其余证明一并作废（单帧单次消费）
    p1 = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id="radar_1", target=(792.0, 520.0))
    p2 = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id="radar_1", target=(668.0, 955.0))
    assert p1 is not None and p2 is not None
    driver.click_with_context_proof(p1, label="radar_1_first")
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(p2, label="radar_1_sibling")

    # 新帧签发即作废旧帧未消费证明（单帧绑定）
    stale = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id="radar_2", target=(792.0, 520.0))
    fresh = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id="radar_3", target=(792.0, 520.0))
    assert stale is not None and fresh is not None
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(stale, label="stale_frame")

    assert [(c.x, c.y) for c in bundle.raw_input.clicks] == [(792.0, 520.0), (792.0, 520.0)]
    assert len(_audit_records(tmp_path)) == 2


def test_context_proof_rejects_out_of_tolerance_target_and_missing_audit_sink(tmp_path: Path) -> None:
    """点击目标偏离证明锚点 > 16px 或未绑定 JSONL 审计接收端时一律拒绝且零点击。"""
    from backend.vision.calibration import ContextProofRejectedError

    bundle, frame_id = _radar_bundle(tmp_path)
    frame = bundle.window.capture_frame()
    driver = bundle.humanized_input

    proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id=frame_id, target=(792.0, 520.0))
    assert proof is not None
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(proof, x=792.0, y=537.0, label="too_far")

    within = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id="radar_b", target=(792.0, 520.0))
    assert within is not None
    driver.click_with_context_proof(within, x=800.0, y=530.0, label="within_16px")
    assert [(c.x, c.y) for c in bundle.raw_input.clicks] == [(800.0, 530.0)]

    driver.set_context_click_audit_sink(None)
    unaudited = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id="radar_c", target=(792.0, 520.0))
    assert unaudited is not None
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(unaudited, label="no_audit")
    assert len(bundle.raw_input.clicks) == 1


def test_context_proof_click_jitter_stays_inside_16px_and_never_leaves_exempted_zones(tmp_path: Path) -> None:
    """拟人化抖动开启时强上下文点击落点仍收敛在证明锚点 16px 容差圆内。"""
    from backend.vision.artifacts import JsonlContextClickAuditLog

    store = VisionTemplateStore()
    frame = make_radar_map_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("jitter", frame)],
        template_store=store,
        jitter_scale=1.0,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "context_clicks.jsonl"),
    )
    bundle.ocr.register(None, "radar_title", [OcrLine("联盟情报7级", 0.99)])
    bundle.ocr.register(None, "radar_refresh_top", [OcrLine("下次刷新时间 00:40:30", 0.99)])
    for idx in range(20):
        proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame, frame_id=f"jitter_{idx}", target=(668.0, 955.0))
        assert proof is not None
        bundle.humanized_input.click_with_context_proof(proof, safe_radius_px=40.0, label="jitter")
    for click in bundle.raw_input.clicks:
        assert ((click.x - 668.0) ** 2 + (click.y - 955.0) ** 2) ** 0.5 <= 16.0
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


def test_context_proof_jitter_near_unexempted_zone_boundary_resamples_safely(tmp_path: Path) -> None:
    """实机事故回归：图钉 (670, 656) 紧邻他屏禁区 trial_sweep_diamond_btn 左边界 (x=675)，
    随机抖动不得将其推入未豁免禁区触发误熔断，须安全重采样并保持落点合法。"""
    from backend.vision.artifacts import JsonlContextClickAuditLog

    store = VisionTemplateStore()
    frame = make_radar_map_frame(store)
    bundle = build_offline_platform_ports(
        frames=[("edge_jitter", frame)],
        template_store=store,
        jitter_scale=1.0,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "context_clicks.jsonl"),
    )
    bundle.ocr.register(None, "radar_title", [OcrLine("联盟情报9级", 0.99)])
    bundle.ocr.register(None, "radar_refresh_top", [OcrLine("下次刷新时间 00:40:30", 0.99)])
    for idx in range(50):
        proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(
            frame, frame_id=f"edge_jitter_{idx}", target=(670.0, 656.0)
        )
        assert proof is not None
        assert proof.exempted_zones == frozenset()
        bundle.humanized_input.click_with_context_proof(proof, safe_radius_px=16.0, label="edge_pin")
    assert len(bundle.raw_input.clicks) == 50
    for click in bundle.raw_input.clicks:
        assert ((click.x - 670.0) ** 2 + (click.y - 656.0) ** 2) ** 0.5 <= 16.0
        assert click.x < 675.0
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)


@pytest.mark.parametrize(
    ("case", "target"),
    [
        ("clean_hud", (792.0, 520.0)),
        ("shortage_modal", (792.0, 520.0)),
        ("no_title", (792.0, 520.0)),
        ("no_strong_anchor", (792.0, 520.0)),
        ("rules_card_open", (792.0, 520.0)),
        ("target_above_pin_zone", (410.0, 190.0)),
        ("target_below_pin_zone", (500.0, 1400.0)),
    ],
)
def test_radar_proof_is_refused_on_non_matching_frames_or_targets(
    tmp_path: Path, case: str, target: tuple[float, float]
) -> None:
    """非全屏海图帧、缺失锚点、缺货弹窗、规则卡遮挡或目标点越出图钉区时稳定拒签。"""
    from tests.helpers.world_safety_frames import make_clean_hud_frame

    store = VisionTemplateStore()
    if case == "clean_hud":
        frame = make_clean_hud_frame(store)
    elif case == "no_strong_anchor":
        frame = make_radar_map_frame(store, red_back=False)
    elif case == "rules_card_open":
        frame = make_radar_map_frame(store, rules_card=True)
    else:
        frame = make_radar_map_frame(store)
    bundle = build_offline_platform_ports(frames=[(case, frame)], template_store=store, jitter_scale=0.0)
    if case != "no_title":
        bundle.ocr.register(case, "radar_title", [OcrLine("联盟情报7级", 0.99)])
    if case != "no_strong_anchor":
        bundle.ocr.register(case, "radar_refresh_top", [OcrLine("下次刷新时间 00:40:30", 0.99)])
    if case == "shortage_modal":
        bundle.ocr.register(case, "shortage_modal_title", [OcrLine("所需产品不足", 0.99)])

    assert bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame, frame_id=case, target=target) is None


# ---------------------------------------------------------------------------
# world_target_cta：大地图目标弹窗动态动作按钮
# ---------------------------------------------------------------------------

SCAN_ROI = (90, 180, 860, 1460)


def _world_bundle(
    tmp_path: Path,
    frame,
    frame_id: str,
    scan_lines: list[tuple[str, tuple[int, int, int, int]]],
) -> OfflinePlatformBundle:
    from backend.vision.artifacts import JsonlContextClickAuditLog
    from tests.helpers.world_safety_frames import ocr_line

    bundle = build_offline_platform_ports(
        frames=[(frame_id, frame)],
        jitter_scale=0.0,
        context_audit_sink=JsonlContextClickAuditLog(tmp_path / "context_clicks.jsonl"),
    )
    bundle.ocr.register(
        None, "world_popup_scan", [ocr_line(text, SCAN_ROI, bbox) for text, bbox in scan_lines]
    )
    return bundle


def test_world_cta_proof_targets_blue_action_button_and_is_audited(tmp_path: Path) -> None:
    """大地图目标弹窗：同帧验明浅紫卡片 + 蓝色动作按钮 + 白名单动作词 `打捞`，签发按钮中心单次证明。"""
    from tests.helpers.world_safety_frames import make_world_popup_frame

    frame = make_world_popup_frame(card=(125, 400, 770, 915), button=(318, 770, 570, 862))
    bundle = _world_bundle(
        tmp_path,
        frame,
        "salvage",
        [("打捞资源", (148, 425, 290, 465)), ("打捞奖励", (148, 505, 250, 535)), ("打捞", (400, 790, 490, 840))],
    )

    proof = bundle.vision.world_safety.issue_world_target_cta_proof(frame, frame_id="salvage")
    assert proof is not None
    assert proof.context_kind == "world_target_cta"
    assert proof.action_word == "打捞"
    assert proof.x == pytest.approx(444.0, abs=2.0)
    assert proof.y == pytest.approx(816.0, abs=2.0)
    assert proof.exempted_zones == frozenset()

    bundle.humanized_input.click_with_context_proof(proof, label="salvage_cta")
    assert len(bundle.raw_input.clicks) == 1
    records = _audit_records(tmp_path)
    assert records[0]["context_kind"] == "world_target_cta"
    assert records[0]["action_word"] == "打捞"
    assert {"target_popup_card", "cta_button", "cta_ocr"} <= set(records[0]["anchor_scores"])


def test_world_cta_proof_lets_dynamic_button_inside_layer_c_through_once(tmp_path: Path) -> None:
    """动态锚定的 `占领` 按钮下沉到 Layer C（缺货弹窗购买钻石投影区）时：普通点击拦截，强证明单次放行并审计禁区名。"""
    from tests.helpers.world_safety_frames import make_world_popup_frame

    frame = make_world_popup_frame(card=(140, 760, 752, 1330), button=(330, 1205, 560, 1290))
    bundle = _world_bundle(
        tmp_path,
        frame,
        "occupy_low",
        [("占领宝藏", (380, 775, 516, 815)), ("占领", (405, 1225, 492, 1272))],
    )
    with pytest.raises(ForbiddenClickError) as plain:
        bundle.humanized_input.click(445.0, 1247.0, label="plain_cta")
    assert plain.value.zone_name == "shortage_modal_buy_diamond"

    proof = bundle.vision.world_safety.issue_world_target_cta_proof(frame, frame_id="occupy_low")
    assert proof is not None
    assert proof.exempted_zones == frozenset({"shortage_modal_buy_diamond"})
    bundle.humanized_input.click_with_context_proof(proof, label="occupy_cta")
    assert len(bundle.raw_input.clicks) == 1
    assert _audit_records(tmp_path)[0]["exempted_zones"] == ["shortage_modal_buy_diamond"]
    bundle.raw_input.assert_no_forbidden_clicks()


@pytest.mark.parametrize(
    ("case", "expected_reason"),
    [
        ("paid_buy_diamond_subcard", "paid_feature"),
        ("non_whitelisted_attack_word", "cta_missing"),
        ("title_only_without_button", "cta_missing"),
        ("fleet_select_modal", "fleet_select_modal"),
        ("button_inside_top_diamond_bar", None),
        ("clean_hud", "clean_hud"),
    ],
)
def test_world_cta_proof_is_refused_for_paid_or_non_matching_popups(
    tmp_path: Path, case: str, expected_reason: str | None
) -> None:
    """含 `购买`/`💎` 付费特征、非白名单动作词、无蓝钮、选择舰队弹窗、Layer A 落点或基地主界面时稳定拒签。"""
    from tests.helpers.world_safety_frames import (
        RED_BUTTON_BGR,
        make_clean_hud_frame,
        make_world_popup_frame,
    )

    lines: list[tuple[str, tuple[int, int, int, int]]]
    if case == "paid_buy_diamond_subcard":
        frame = make_world_popup_frame(
            card=(125, 205, 770, 1010), button=(318, 858, 570, 958), buy_button=(212, 872, 422, 960)
        )
        lines = [("解救难民", (150, 226, 290, 264)), ("解救", (390, 882, 492, 932)), ("购买", (283, 881, 346, 918))]
    elif case == "non_whitelisted_attack_word":
        frame = make_world_popup_frame(card=(125, 260, 770, 940), button=(318, 845, 570, 930), button_bgr=RED_BUTTON_BGR)
        lines = [("16级 海盗先锋", (168, 276, 399, 322)), ("进攻", (403, 863, 500, 913))]
    elif case == "title_only_without_button":
        frame = make_world_popup_frame(card=(125, 205, 770, 1010), button=None)
        lines = [("解救难民", (150, 226, 290, 264)), ("解救", (390, 882, 492, 932))]
    elif case == "fleet_select_modal":
        frame = make_world_popup_frame(card=(18, 412, 880, 1432), button=(497, 1272, 748, 1366))
        lines = [("选择舰队", (352, 334, 539, 386)), ("维修", (760, 461, 827, 498)), ("征收", (576, 1291, 670, 1342))]
    elif case == "button_inside_top_diamond_bar":
        frame = make_world_popup_frame(card=(125, 125, 770, 600), button=(330, 150, 500, 225))
        lines = [("占领", (370, 165, 460, 210))]
    else:
        frame = make_clean_hud_frame(VisionTemplateStore())
        lines = [("打捞", (400, 790, 490, 840))]
    bundle = _world_bundle(tmp_path, frame, case, lines)

    assert bundle.vision.world_safety.issue_world_target_cta_proof(frame, frame_id=case) is None
    verification = bundle.vision.world_safety.locate_world_target_cta(frame, frame_id=case)
    if expected_reason is None:
        # 弹窗本身验真通过，但动作钮落在 Layer A（顶栏钻石栏）内 -> 任何证明永不豁免
        assert verification.verified is True
    else:
        assert expected_reason in verification.reasons
    assert bundle.raw_input.clicks == ()


def test_live_layer_a_hazards_block_every_click_even_where_no_static_zone_exists(tmp_path: Path) -> None:
    """视觉管线识别到 `购买 💎` 子卡 / 行军圆环 `加速` 后，任何普通点击落入其上均被动态硬阻断；新帧清除后恢复。"""
    from tests.helpers.world_safety_frames import (
        make_clean_hud_frame,
        make_world_map_idle_frame,
        make_world_popup_frame,
    )

    store = VisionTemplateStore()
    hazard_frame = make_world_popup_frame(
        card=(125, 205, 770, 1010), button=None, buy_button=(212, 872, 422, 960)
    )
    bundle = _world_bundle(
        tmp_path,
        hazard_frame,
        "hazard",
        [("购买", (283, 881, 346, 918)), ("前往获取", (525, 897, 650, 934)), ("加速", (472, 971, 521, 999))],
    )
    hazards = bundle.vision.world_safety.detect_layer_a_hazards(hazard_frame, frame_id="hazard")
    kinds = {h.kind for h in hazards}
    assert kinds == {"refugee_item_diamond_buy", "march_ring_speedup"}

    for pt in ((316.0, 915.0), (497.0, 945.0)):
        assert bundle.template_store.calibration.check_forbidden_click(*pt) is None  # 无任何静态禁区
        with pytest.raises(ForbiddenClickError) as exc:
            bundle.humanized_input.click(*pt, label="plain_on_live_hazard")
        assert exc.value.zone_name.startswith("layer_a:")
    assert bundle.raw_input.clicks == ()

    idle = make_world_map_idle_frame(store)
    bundle.ocr.register("idle", "world_popup_scan", [])
    assert bundle.vision.world_safety.detect_layer_a_hazards(idle, frame_id="idle") == ()
    bundle.humanized_input.click(316.0, 915.0, label="after_clear")
    assert len(bundle.raw_input.clicks) == 1

    # 回到基地干净主界面（四锚点正向验真）同样使世界场景在场付费区公告失效，绝不误伤基地点击
    bundle.vision.world_safety.detect_layer_a_hazards(hazard_frame, frame_id="hazard_again")
    with pytest.raises(ForbiddenClickError):
        bundle.humanized_input.click(316.0, 915.0, label="hazard_again")
    assert bundle.vision.check_clean_hud(make_clean_hud_frame(store)).is_clean_hud is True
    bundle.humanized_input.click(316.0, 915.0, label="after_clean_hud")
    assert len(bundle.raw_input.clicks) == 2


def test_context_click_audit_can_be_merged_into_account_rolling_trajectory(tmp_path: Path) -> None:
    """真实引擎装配：强上下文点击审计并入账号 7 天滚动 JSONL 轨迹（stage=safety.context_proof）。"""
    from backend.vision.artifacts import RollingJsonlTrajectoryLogger, TrajectoryContextClickAuditSink

    bundle, frame_id = _radar_bundle(tmp_path, with_audit=False)
    logger = RollingJsonlTrajectoryLogger(artifacts_root=tmp_path / "artifacts", clock=bundle.clock)
    bundle.humanized_input.set_context_click_audit_sink(
        TrajectoryContextClickAuditSink(logger, account_id=7, epoch="ep-1")
    )
    frame = bundle.window.capture_frame()
    proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame.frame_bgr, frame_id=frame_id, target=(792.0, 520.0))
    assert proof is not None
    bundle.humanized_input.click_with_context_proof(proof, label="radar_pin")

    files = sorted((tmp_path / "artifacts" / "trajectories" / "7").glob("*.jsonl"))
    assert len(files) == 1
    record = json.loads(files[0].read_text(encoding="utf-8").splitlines()[-1])
    assert record["stage"] == "safety.context_proof"
    assert record["action"] == "context_click:radar_fullscreen_map"
    assert record["meta"]["exempted_zones"] == ["right_shop_and_packs_col"]
    assert record["meta"]["target"] == {"x": 792.0, "y": 520.0}
    assert "title" in record["meta"]["anchor_scores"]


def test_reward_overlay_with_garbled_title_and_diamond_card_not_flagged_as_paid_hazard(tmp_path: Path) -> None:
    """实机校准回归：`茄喜获得` 奖励结算遮罩中含 `钻石 60` 奖励卡时，`classify_world_overlay` 绝不误判为付费子卡。"""
    from tests.helpers.world_safety_frames import make_world_popup_frame

    frame = make_world_popup_frame(card=(125, 200, 770, 960), button=None, buy_button=(280, 500, 420, 650))
    bundle = _world_bundle(
        tmp_path,
        frame,
        "reward_diamond",
        [
            ("茄喜获得", (274, 259, 628, 361)),
            ("钻石", (316, 676, 368, 702)),
            ("60", (376, 614, 418, 648)),
            ("购买", (310, 520, 390, 560)),
        ],
    )
    overlay = bundle.vision.world_safety.classify_world_overlay(frame, frame_id="reward_diamond")
    assert overlay is None or overlay.kind != "paid_hazard_subcard"


def test_orange_reward_card_on_radar_bottom_card_does_not_spoof_red_back_button(tmp_path: Path) -> None:
    """实机事故回归：橙色打捞宝箱展开底卡时，左下首张橙色奖励卡片落入红返回检测区（H≈10~12），
    绝不可误判为 `red_back_visible=True` 而吞掉 `bottom_card_open=True`。"""
    import cv2
    import numpy as np

    bundle, frame_id = _radar_bundle(tmp_path, bottom_card=True)
    frame = bundle.window.capture_frame().frame_bgr.copy()
    # 在左下角绘制与实机橙色品质卡片一致的橙色（HSV H=11, S=210, V=220）覆盖 _RED_BACK_ROI 大部区域
    orange_bgr = cv2.cvtColor(np.uint8([[[11, 210, 220]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    cv2.rectangle(frame, (52, 1512), (168, 1632), tuple(int(c) for c in orange_bgr), thickness=-1)
    ver = bundle.vision.world_safety.verify_radar_fullscreen_map(frame, frame_id=frame_id)
    assert ver.verified is True
    assert ver.bottom_card_open is True
    assert ver.red_back_visible is False


def test_world_cta_tight_button_ocr_recovers_garbled_full_scan_and_rejects_paid(tmp_path: Path) -> None:
    """实机事故回归（2026-12-28 08:29）：大图全 ROI 将蓝色「打捞」按钮误识为「丁按」时，
    按按钮纯色连通域紧裁重读 `world_popup_cta_btn` 应同时恢复 `issue_world_target_cta_proof`
    与 `classify_world_overlay`；若紧裁命中付费词（如「购买」）则严禁放行。"""
    from backend.vision.ports import OcrLine
    from tests.helpers.world_safety_frames import make_world_popup_frame

    frame = make_world_popup_frame(card=(126, 688, 775, 1252), button=(320, 1076, 569, 1165))
    bundle = _world_bundle(
        tmp_path,
        frame,
        "salvage_garbled",
        [
            ("打捞资源", (144, 730, 292, 772)),
            ("打捞奖励", (146, 814, 250, 842)),
            ("丁按", (412, 1104, 476, 1138)),
        ],
    )
    bundle.ocr.register(
        "salvage_garbled",
        "world_popup_cta_btn",
        [OcrLine("打捞", 1.0, (90, 24, 165, 68))],
    )

    proof = bundle.vision.world_safety.issue_world_target_cta_proof(frame, frame_id="salvage_garbled")
    assert proof is not None
    assert proof.action_word == "打捞"
    assert proof.x == pytest.approx(444.5, abs=2.0)
    assert proof.y == pytest.approx(1120.5, abs=2.0)

    overlay = bundle.vision.world_safety.classify_world_overlay(frame, frame_id="salvage_garbled")
    assert overlay is not None
    assert overlay.kind == "world_target_popup"
    assert overlay.dismiss_pt is not None

    # 负向守卫：紧裁按钮命中付费词时必须拒签
    bundle_paid = _world_bundle(
        tmp_path,
        frame,
        "salvage_paid_btn",
        [("打捞资源", (144, 730, 292, 772)), ("丁按", (412, 1104, 476, 1138))],
    )
    bundle_paid.ocr.register(
        "salvage_paid_btn",
        "world_popup_cta_btn",
        [OcrLine("购买", 0.99, (90, 24, 165, 68))],
    )
    assert bundle_paid.vision.world_safety.issue_world_target_cta_proof(frame, frame_id="salvage_paid_btn") is None
    assert bundle_paid.vision.world_safety.classify_world_overlay(frame, frame_id="salvage_paid_btn") is None


def test_radar_title_roi_covers_two_digit_level_without_clipping_progress_bar(tmp_path: Path) -> None:
    """实机事故回归（2026-12-31 16:22）：联盟情报升至两位数等级（如 12 级）时，
    标题「联盟情报 12级」含描边右缘延伸至 x=266（进度条左边框始于 x=274）。
    `RADAR_TITLE_ROI` 右边界须完整覆盖两位数等级且不切入进度条边框，避免末尾「级」字被裁断误识为「包」触发 title_missing。"""
    from backend.vision.world_safety import RADAR_TITLE_ROI

    x1, y1, x2, y2 = RADAR_TITLE_ROI
    assert x1 <= 12
    assert y1 <= 120 and y2 >= 175
    assert 268 <= x2 <= 273

    bundle, frame_id = _radar_bundle(tmp_path)
    bundle.ocr.register(None, "radar_title", [OcrLine("联盟情报12级", 0.5)])
    frame = bundle.window.capture_frame().frame_bgr

    ver = bundle.vision.world_safety.verify_radar_fullscreen_map(frame, frame_id=frame_id)
    assert ver.verified is True
    assert ver.level == 12
    assert ver.reasons == ()
    proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame, frame_id=frame_id, target=(420.0, 620.0))
    assert proof is not None
