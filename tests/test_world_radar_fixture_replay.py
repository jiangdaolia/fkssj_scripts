"""41 帧实机脱敏夹具离线回放（Issue #102 / ADR-0013）：`world_radar_probe_85`（19 帧）+ `world_radar_probe_86`（22 帧）。

夹具图片被 `.gitignore` 忽略：本机工作树优先读 `<REPO_ROOT>/data/runtime-artifacts/fixtures`，否则回退至
`git rev-parse --git-common-dir` 父目录；Linux CI 无夹具时整模块跳过（核心契约由合成帧测试在 CI 覆盖）。
OCR 由逐 ROI 录制的 Apple Vision 转录回放（`tests/fixtures/world_radar_probe_ocr_transcripts.json`）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    ContextProofRejectedError,
    forbidden_zone_layer,
)
from backend.vision.ports import ForbiddenClickError
from backend.vision.testing import OfflinePlatformBundle, build_offline_platform_ports
from tests.helpers.world_radar_fixtures import (
    EXPECTED_FRAME_COUNT,
    load_world_radar_frames,
    register_recorded_ocr,
    requires_world_radar_fixtures,
)

pytestmark = requires_world_radar_fixtures

RIGHT_COL_PIN = (792.0, 520.0)  # 右侧禁区内图钉（Layer B）
LAYER_C_OVERLAP_PIN = (668.0, 955.0)  # 与 material_selectable_pack_use 重叠的图钉（Layer C）

RADAR_FRAMES: frozenset[str] = frozenset(
    {
        "02_radar_idle_8pins",
        "03_radar_pin_box_selected",
        "04_radar_pin_blue_horn_selected",
        "05_radar_pin_orange_horn_selected",
        "06_radar_pin_right_refugee_selected",
        "14_radar_pin_in_progress_unselected",
        "15_radar_pin_in_progress_selected",
        "17_radar_pin_claimable_badge",
        "19_radar_after_claim_progress_up",
        "15_radar_empty_zero_pins_center_timer",
        "16_radar_midnight_refresh_8pins_new_types",
        "17_radar_pin_repel_pirates_selected",
        "18_radar_pin_levy_tech_selected",
        "22_radar_repel_pirates_claimable",
    }
)

# 世界大地图目标弹窗白名单动作钮：frame_id -> (动作词, 参考点击中心)
CTA_FRAMES: dict[str, tuple[str, tuple[float, float]]] = {
    "08_world_popup_salvage_box": ("打捞", (444.0, 817.0)),
    "09_world_popup_occupy_treasure": ("占领", (448.0, 1148.0)),
    "10_world_popup_scout_enemy_city": ("探查", (574.0, 1045.0)),
    "11_refugee_blue_world_popup": ("解救", (444.0, 908.0)),
    "13_refugee_orange_world_popup": ("解救", (444.0, 908.0)),
    "19_radar_levy_seeds_world_popup": ("征收", (448.0, 806.0)),
    "20_radar_repel_pirates_world_popup": ("攻击", (446.0, 835.0)),
}

# HudGate 世界/海图浮层分类真值（未列出的帧应为 None）
OVERLAY_FRAMES: dict[str, str] = {
    "03_radar_pin_box_selected": "radar_bottom_card",
    "04_radar_pin_blue_horn_selected": "radar_bottom_card",
    "05_radar_pin_orange_horn_selected": "radar_bottom_card",
    "06_radar_pin_right_refugee_selected": "radar_bottom_card",
    "15_radar_pin_in_progress_selected": "radar_bottom_card",
    "17_radar_pin_repel_pirates_selected": "radar_bottom_card",
    "18_radar_pin_levy_tech_selected": "radar_bottom_card",
    "07_radar_info_rules_modal": "radar_rules_card",
    "08_world_popup_salvage_box": "world_target_popup",
    "09_world_popup_occupy_treasure": "world_target_popup",
    "10_world_popup_scout_enemy_city": "world_target_popup",
    "08_world_wild_pirate_popup": "world_target_popup",
    "11_refugee_blue_world_popup": "world_target_popup",
    "13_refugee_orange_world_popup": "world_target_popup",
    "19_radar_levy_seeds_world_popup": "world_target_popup",
    "20_radar_repel_pirates_world_popup": "world_target_popup",
    "11_fleet_select_single_default": "fleet_select",
    "12_fleet_select_multi_checked": "fleet_select",
    "06_fleet_select_one_busy_marching": "fleet_select",
    "09_wild_pirate_fleet_select_single": "fleet_select",
    "10_wild_pirate_fleet_select_multi": "fleet_select",
    "14_refugee_after_click_enters_fleet_select": "fleet_select",
    "21_radar_repel_pirates_fleet_select": "fleet_select",
    "03_world_fleet1_detail_modal": "fleet_detail",
    "12_refugee_item_detail_diamond_hazard": "paid_hazard_subcard",
}

# Layer A 在场付费区真值（frame_id -> 必须检出的 hazard kind 集合）
HAZARD_FRAMES: dict[str, set[str]] = {
    "12_refugee_item_detail_diamond_hazard": {"refugee_item_diamond_buy"},
    "04_world_marching_fleet_and_speedup_ring": {"march_ring_speedup"},
    "11_fleet_select_single_default": {"fleet_select_repair_speedup"},
    "06_fleet_select_one_busy_marching": {"fleet_select_repair_speedup"},
    "21_radar_repel_pirates_fleet_select": {"fleet_select_repair_speedup"},
    "03_world_fleet1_detail_modal": {"fleet_repair_button"},
}


def _bundle(frames: list[str], tmp_path: Path | None = None) -> OfflinePlatformBundle:
    from backend.vision.artifacts import JsonlContextClickAuditLog

    all_frames = load_world_radar_frames()
    sink = JsonlContextClickAuditLog(tmp_path / "context_clicks.jsonl") if tmp_path is not None else None
    bundle = build_offline_platform_ports(
        frames=[(fid, all_frames[fid]) for fid in frames], jitter_scale=0.0, context_audit_sink=sink
    )
    register_recorded_ocr(bundle.ocr)
    return bundle


def test_fixture_set_contains_all_41_frames() -> None:
    frames = load_world_radar_frames()
    assert len(frames) == EXPECTED_FRAME_COUNT
    assert all(img.shape == (1674, 894, 3) for img in frames.values())
    assert RADAR_FRAMES | set(CTA_FRAMES) | set(OVERLAY_FRAMES) | set(HAZARD_FRAMES) <= set(frames)


def _all_frame_ids() -> list[str]:
    from tests.helpers.world_radar_fixtures import resolve_world_radar_fixture_root

    if resolve_world_radar_fixture_root() is None:
        return []
    return list(load_world_radar_frames().keys())


@pytest.mark.parametrize("frame_id", _all_frame_ids())
def test_every_fixture_frame_issues_exactly_the_expected_proofs_and_overlay_class(frame_id: str) -> None:
    """逐帧回放：仅海图帧签发 radar 证明、仅白名单动作钮弹窗签发 CTA 证明，浮层分类与 Layer A 在场付费区识别全对。"""
    bundle = _bundle([frame_id])
    frame = load_world_radar_frames()[frame_id]
    vision = bundle.vision

    # 1. radar_fullscreen_map：海图帧对右侧禁区与他屏禁区重叠图钉签发，其余帧一律拒签
    for pin in (RIGHT_COL_PIN, LAYER_C_OVERLAP_PIN):
        proof = vision.world_safety.issue_radar_fullscreen_map_proof(frame, frame_id=frame_id, target=pin)
        if frame_id in RADAR_FRAMES:
            assert proof is not None, vision.world_safety.verify_radar_fullscreen_map(frame, frame_id=frame_id)
            assert proof.exempted_zones <= {"right_shop_and_packs_col", "material_selectable_pack_use"}
            assert all(forbidden_zone_layer(z) in {"B", "C"} for z in proof.exempted_zones)
        else:
            assert proof is None

    # 2. world_target_cta：仅白名单动作钮弹窗签发，落点在参考中心 16px 内
    cta = vision.world_safety.issue_world_target_cta_proof(frame, frame_id=frame_id)
    if frame_id in CTA_FRAMES:
        word, (rx, ry) = CTA_FRAMES[frame_id]
        assert cta is not None, vision.world_safety.locate_world_target_cta(frame, frame_id=frame_id)
        assert cta.action_word == word
        assert math.hypot(cta.x - rx, cta.y - ry) <= 16.0, (cta.x, cta.y)
        assert all(forbidden_zone_layer(z) != "A" for z in cta.exempted_zones)
    else:
        assert cta is None

    # 3. HudGate 浮层白名单分类
    overlay = vision.world_safety.classify_world_overlay(frame, frame_id=frame_id)
    expected_overlay = OVERLAY_FRAMES.get(frame_id)
    assert (overlay.kind if overlay is not None else None) == expected_overlay
    if overlay is not None and overlay.dismiss_pt is not None:
        dx, dy = overlay.dismiss_pt
        assert bundle.template_store.calibration.check_forbidden_click(dx, dy) is None

    # 4. Layer A 在场付费区识别
    hazards = {h.kind for h in vision.world_safety.detect_layer_a_hazards(frame, frame_id=frame_id)}
    assert HAZARD_FRAMES.get(frame_id, set()) <= hazards
    if frame_id in RADAR_FRAMES or frame_id in CTA_FRAMES:
        assert hazards == set()


def test_fixture_radar_pins_in_layer_b_and_c_are_clicked_once_with_audit_and_plain_clicks_stay_blocked(
    tmp_path: Path,
) -> None:
    """实机海图帧：普通点击右侧禁区 / 他屏禁区重叠图钉 100% 拦截；强证明单次放行并写入 JSONL 审计。"""
    frame_id = "02_radar_idle_8pins"
    bundle = _bundle([frame_id], tmp_path)
    frame = load_world_radar_frames()[frame_id]
    driver = bundle.humanized_input

    for pin, zone in ((RIGHT_COL_PIN, "right_shop_and_packs_col"), (LAYER_C_OVERLAP_PIN, "material_selectable_pack_use")):
        with pytest.raises(ForbiddenClickError) as exc:
            driver.click(*pin, label="plain_pin")
        assert exc.value.zone_name == zone

    for pin in (RIGHT_COL_PIN, LAYER_C_OVERLAP_PIN):
        proof = bundle.vision.world_safety.issue_radar_fullscreen_map_proof(frame, frame_id=frame_id, target=pin)
        assert proof is not None
        driver.click_with_context_proof(proof, label="fixture_pin")

    assert [(c.x, c.y) for c in bundle.raw_input.clicks] == [RIGHT_COL_PIN, LAYER_C_OVERLAP_PIN]
    bundle.raw_input.assert_no_forbidden_clicks()
    records = [json.loads(line) for line in (tmp_path / "context_clicks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["exempted_zones"] for r in records] == [["right_shop_and_packs_col"], ["material_selectable_pack_use"]]
    assert all(r["context_kind"] == "radar_fullscreen_map" and r["frame_id"] == frame_id for r in records)
    assert all({"title_band", "title", "red_back_btn", "refresh_countdown"} <= set(r["anchor_scores"]) for r in records)


def test_fixture_proofs_reject_replay_tamper_out_of_tolerance_and_wrong_frames(tmp_path: Path) -> None:
    """实机帧：重放、篡改副本、超 16px 容差与跨界面帧证明稳定拒绝，且零点击下发。"""
    import dataclasses

    frames = load_world_radar_frames()
    bundle = _bundle(["08_world_popup_salvage_box"], tmp_path)
    driver = bundle.humanized_input

    cta = bundle.vision.world_safety.issue_world_target_cta_proof(frames["08_world_popup_salvage_box"], frame_id="08_world_popup_salvage_box")
    assert cta is not None
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(dataclasses.replace(cta, y=cta.y + 400.0), label="tampered")
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(cta, x=cta.x + 17.0, y=cta.y, label="out_of_tolerance")
    with pytest.raises(ContextProofRejectedError):
        driver.click_with_context_proof(cta, label="replay_after_burn")

    # 海图证明拿到大地图弹窗帧 / 大地图 CTA 证明拿到海图帧：均拒签
    assert bundle.vision.world_safety.issue_radar_fullscreen_map_proof(
        frames["08_world_popup_salvage_box"], frame_id="08_world_popup_salvage_box", target=RIGHT_COL_PIN
    ) is None
    assert bundle.vision.world_safety.issue_world_target_cta_proof(
        frames["03_radar_pin_box_selected"], frame_id="03_radar_pin_box_selected"
    ) is None
    assert bundle.raw_input.clicks == ()


def test_fixture_buy_diamond_subcard_is_absolutely_blocked_for_every_click_path(tmp_path: Path) -> None:
    """实机 `购买 💎` 子卡：CTA 证明拒签、普通点击其按钮被 Layer A 在场付费区动态硬阻断、HudGate 零点击熔断。"""
    from backend.vision.hud_gate import FaultCode, HudGate

    frame_id = "12_refugee_item_detail_diamond_hazard"
    bundle = _bundle([frame_id], tmp_path)
    frame = load_world_radar_frames()[frame_id]

    assert bundle.vision.world_safety.issue_world_target_cta_proof(frame, frame_id=frame_id) is None
    hazards = bundle.vision.world_safety.detect_layer_a_hazards(frame, frame_id=frame_id)
    buy = next(h for h in hazards if h.kind == "refugee_item_diamond_buy")
    assert buy.contains(316.0, 915.0)
    with pytest.raises(ForbiddenClickError) as exc:
        bundle.humanized_input.click(316.0, 915.0, label="buy_diamond")
    assert exc.value.zone_name == "layer_a:refugee_item_diamond_buy"

    res = HudGate(bundle.ports).ensure_clean_hud()
    assert res.requires_circuit_breaker is True
    assert res.fault_code is FaultCode.PAID_HAZARD_SUBCARD
    assert bundle.raw_input.clicks == ()


@pytest.mark.parametrize(
    ("sequence", "expected_actions"),
    [
        (
            ["03_radar_pin_box_selected", "02_radar_idle_8pins", "01_base_clean_hud"],
            ["dismiss_world_overlay:radar_bottom_card", "click_red_back_btn"],
        ),
        (
            ["07_radar_info_rules_modal", "02_radar_idle_8pins", "01_base_clean_hud"],
            ["dismiss_world_overlay:radar_rules_card", "click_red_back_btn"],
        ),
        (
            ["09_world_popup_occupy_treasure", "01_world_map_idle_fleets", "01_base_clean_hud"],
            ["dismiss_world_overlay:world_target_popup", "click_return_to_base"],
        ),
        (
            ["21_radar_repel_pirates_fleet_select", "20_radar_repel_pirates_world_popup", "01_world_map_idle_fleets", "01_base_clean_hud"],
            ["dismiss_world_overlay:fleet_select", "dismiss_world_overlay:world_target_popup", "click_return_to_base"],
        ),
        (
            [
                "03_world_fleet1_detail_modal",
                "11_fleet_select_single_default",
                "10_world_popup_scout_enemy_city",
                "07_radar_info_rules_modal",
                "04_radar_pin_blue_horn_selected",
                "14_radar_pin_in_progress_unselected",
                "01_base_clean_hud",
            ],
            [
                "dismiss_world_overlay:fleet_detail",
                "dismiss_world_overlay:fleet_select",
                "dismiss_world_overlay:world_target_popup",
                "dismiss_world_overlay:radar_rules_card",
                "dismiss_world_overlay:radar_bottom_card",
                "click_red_back_btn",
            ],
        ),
    ],
)
def test_fixture_hud_gate_clears_world_overlays_to_clean_hud_within_six_steps(
    sequence: list[str], expected_actions: list[str]
) -> None:
    """实机帧序列：5 类零付费世界/海图浮层按已实证安全点逐层清场，6 步内收敛回基地干净 HUD 且零禁区命中。"""
    from backend.vision.hud_gate import HudGate

    bundle = _bundle(sequence)
    res = HudGate(bundle.ports).ensure_clean_hud()

    assert res.passed is True, res.reason
    assert res.steps_taken <= 6
    assert [a.action for a in res.actions] == expected_actions
    bundle.raw_input.assert_no_forbidden_clicks()
    for action in res.actions:
        for x, y in action.coords:
            hits = [z.name for z in DEFAULT_FORBIDDEN_CLICK_ZONES if z.contains(x, y)]
            assert hits == [], (action.action, x, y, hits)
