"""居民订单免费刷新强上下文证明 `resident_free_refresh` 安全门禁回归测试（ADR-0013 / ADR-0038 / #326）。

测试接缝：
1. `OpenCVVisionPipeline.verify_resident_free_refresh` 多锚点同帧验真签发/拒签；
2. `HumanizedInputDriver.click` vs `click_with_context_proof`（Layer C `resident_active_refresh` 默认 100% 拦截、
   强上下文单帧单次放行、跨帧/重放拦截与 JSONL 审计落盘）；
3. 21 帧脱敏实机样本与入库 OCR 转录全量回放（本地实机与 CI 合成环境均 0 skipped）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.modules.island.resident.vision import (
    RESIDENT_COOLDOWN_HINT_ROI,
    RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
    RESIDENT_COOLDOWN_TIMER_ROI,
    RESIDENT_HEADER_ROI,
    RESIDENT_PROGRESS_TITLE_ROI,
    RESIDENT_REFRESH_BTN_PT,
    RESIDENT_REFRESH_LABEL_ROI,
)
from backend.vision.artifacts import JsonlContextClickAuditLog
from backend.vision.calibration import (
    LAYER_C_LOCAL_PAID_ZONES,
    STRONG_CONTEXT_KINDS,
    ContextProofRejectedError,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import ForbiddenClickError, OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import FixtureOcrBackend, build_offline_platform_ports
from tests.helpers.resident_fixtures import (
    build_synthetic_resident_calibration_frame,
    load_resident_live_fixtures,
    load_resident_ocr_transcripts,
    resolve_resident_live_fixture_dir,
)
from tests.helpers.task_contract_matrix import synthesize_clean_hud_frame


def _paste_anchor(frame: np.ndarray, store: VisionTemplateStore, name: str) -> None:
    anchor = store.get_ui_anchor(name)
    th, tw = anchor.image_bgr.shape[:2]
    cx, cy = anchor.roi.center
    x1 = cx - tw // 2
    y1 = cy - th // 2
    frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr


def _build_normal_plaza_frame(
    store: VisionTemplateStore,
    *,
    mode: str = "normal_green",
    active_tab: int = 0,
) -> np.ndarray:
    frame = build_synthetic_resident_calibration_frame(
        mode=mode,  # type: ignore[arg-type]
        active_tab=active_tab,
    )
    _paste_anchor(frame, store, "red_back_btn")
    return frame


def _register_normal_free_refresh_ocr(
    ocr: FixtureOcrBackend,
    *,
    frame_id: str = "f_free",
    progress_text: str = "今日满足需求: 12/40",
    header_text: str = "居民需求",
    refresh_label: str = "刷新",
    cooldown_hint: str = "奖励:",
    cooldown_timer: str = "居民需求",
    cooldown_speedup: str = "满足TA",
) -> None:
    ocr.register(frame_id, "resident_plaza_title", [OcrLine(progress_text, 0.98)])
    ocr.register(frame_id, "resident_order_header", [OcrLine(header_text, 0.98)])
    ocr.register(frame_id, "resident_refresh_label", [OcrLine(refresh_label, 0.98)])
    ocr.register(
        frame_id,
        "resident_cooldown_hint",
        [OcrLine(cooldown_hint, 0.95)] if cooldown_hint else [],
    )
    ocr.register(
        frame_id,
        "resident_cooldown_timer",
        [OcrLine(cooldown_timer, 0.95)] if cooldown_timer else [],
    )
    ocr.register(
        frame_id,
        "resident_cooldown_speedup",
        [OcrLine(cooldown_speedup, 0.95)] if cooldown_speedup else [],
    )


def test_resident_free_refresh_proof_issues_once_audits_jsonl_and_blocks_ordinary_and_replay(
    tmp_path: Path,
) -> None:
    """Layer C 默认 100% 拦截；仅免费可刷态签发强证明、单次放行、落盘 JSONL 审计且拒绝重放/跨帧。"""
    assert "resident_active_refresh" in LAYER_C_LOCAL_PAID_ZONES
    assert "resident_free_refresh" in STRONG_CONTEXT_KINDS

    store = VisionTemplateStore()
    frame = _build_normal_plaza_frame(store, mode="normal_blue", active_tab=0)
    audit_path = tmp_path / "context_audit.jsonl"
    audit_log = JsonlContextClickAuditLog(audit_path)

    bundle = build_offline_platform_ports(
        frames=[("f_free", frame)],
        template_store=store,
        jitter_scale=0.0,
        context_audit_sink=audit_log,
    )
    _register_normal_free_refresh_ocr(bundle.ocr, frame_id="f_free")

    # 1. 普通点击 resident_active_refresh 维持 100% 绝对拦截
    with pytest.raises(ForbiddenClickError):
        bundle.ports.input_driver.click(
            RESIDENT_REFRESH_BTN_PT[0],
            RESIDENT_REFRESH_BTN_PT[1],
            label="ordinary_refresh_click",
        )
    assert len(bundle.raw_input.clicks) == 0

    # 2. 同帧多锚点验真签发 resident_free_refresh 强上下文证明
    proof = bundle.vision.resident_safety.verify_resident_free_refresh(frame, frame_id="f_free")
    assert proof is not None
    assert proof.context_kind == "resident_free_refresh"
    assert proof.frame_id == "f_free"
    assert proof.exempted_zones == frozenset({"resident_active_refresh"})
    assert proof.action_word == "刷新"

    # 3. 单次核销放行 + JSONL 审计落盘
    bundle.ports.input_driver.click_with_context_proof(
        proof, label="resident:free_refresh_tab_0"
    )
    assert len(bundle.raw_input.clicks) == 1
    assert bundle.raw_input.clicks[0].context_proof is proof
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)

    audit_lines = [
        json.loads(line)
        for line in audit_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(audit_lines) == 1
    assert audit_lines[0]["context_kind"] == "resident_free_refresh"
    assert audit_lines[0]["frame_id"] == "f_free"
    assert audit_lines[0]["exempted_zones"] == ["resident_active_refresh"]
    assert audit_lines[0]["action_word"] == "刷新"

    # 4. 同证明二次重放必须被拒签拦截
    with pytest.raises(ContextProofRejectedError):
        bundle.ports.input_driver.click_with_context_proof(proof, label="replay_click")
    assert len(bundle.raw_input.clicks) == 1

    # 5. 跨帧作废：新帧签发证明后，旧帧未消费证明立即失效
    _register_normal_free_refresh_ocr(bundle.ocr, frame_id="f_old")
    _register_normal_free_refresh_ocr(bundle.ocr, frame_id="f_new")
    proof_old = bundle.vision.resident_safety.verify_resident_free_refresh(frame, frame_id="f_old")
    proof_new = bundle.vision.resident_safety.verify_resident_free_refresh(frame, frame_id="f_new")
    assert proof_old is not None and proof_new is not None
    with pytest.raises(ContextProofRejectedError):
        bundle.ports.input_driver.click_with_context_proof(
            proof_old, label="stale_frame_click"
        )
    bundle.ports.input_driver.click_with_context_proof(
        proof_new, label="fresh_frame_click"
    )
    assert len(bundle.raw_input.clicks) == 2


def test_resident_free_refresh_rejects_clean_hud_cooldown_paid_ad_and_popup_frames() -> None:
    """负例全覆盖：干净主界面、冷却态、橙黄加速按钮、钻石/广告文案、倒计时、物品详情浮层一律拒签。"""
    store = VisionTemplateStore()
    ocr = FixtureOcrBackend()
    vis = OpenCVVisionPipeline(template_store=store, ocr_backend=ocr)

    # 1. 干净主界面
    f_hud = synthesize_clean_hud_frame(store)
    assert vis.resident_safety.verify_resident_free_refresh(f_hud, frame_id="neg_hud") is None

    # 2. 冷却态帧（无亮蓝刷新按钮 + 橙黄立即完成 + 协商倒计时）
    f_cd = _build_normal_plaza_frame(store, mode="cooldown", active_tab=0)
    ocr.register("neg_cd", "resident_plaza_title", [OcrLine("今日满足需求 30/40", 0.98)])
    ocr.register("neg_cd", "resident_cooldown_hint", [OcrLine("正在与居民协商改变需求,倒计时:", 0.98)])
    ocr.register("neg_cd", "resident_cooldown_timer", [OcrLine("2分17秒", 0.98)])
    ocr.register("neg_cd", "resident_cooldown_speedup", [OcrLine("立即完成", 0.98)])
    assert vis.resident_safety.verify_resident_free_refresh(f_cd, frame_id="neg_cd") is None

    # 3. 含钻石或激励广告字样的刷新按钮（即使外观仍呈蓝色也必须拒签）
    f_norm = _build_normal_plaza_frame(store, mode="normal_green", active_tab=1)
    for fid, bad_refresh_label in (
        ("neg_diamond", "50钻石刷新"),
        ("neg_ad", "广告刷新"),
        ("neg_video", "观看视频刷新"),
        ("neg_timer", "刷新 09:59"),
        ("neg_empty", ""),
    ):
        _register_normal_free_refresh_ocr(
            ocr, frame_id=fid, refresh_label=bad_refresh_label
        )
        assert vis.resident_safety.verify_resident_free_refresh(f_norm, frame_id=fid) is None, (
            f"Expected rejection for refresh_label={bad_refresh_label!r}"
        )

    # 4. 即使刷新标签正常，只要出现倒计时/加速/购买提示也必须拒签
    _register_normal_free_refresh_ocr(
        ocr, frame_id="neg_cd_hint", cooldown_hint="正在与居民协商改变需求,倒计时:"
    )
    assert vis.resident_safety.verify_resident_free_refresh(f_norm, frame_id="neg_cd_hint") is None

    _register_normal_free_refresh_ocr(
        ocr, frame_id="neg_cd_timer", cooldown_timer="7分21秒"
    )
    assert vis.resident_safety.verify_resident_free_refresh(f_norm, frame_id="neg_cd_timer") is None

    _register_normal_free_refresh_ocr(
        ocr, frame_id="neg_speedup_txt", cooldown_speedup="立即完成"
    )
    assert vis.resident_safety.verify_resident_free_refresh(f_norm, frame_id="neg_speedup_txt") is None

    # 5. 物品详情浮层遮挡态（含黄色购买按钮禁区）必须拒签
    f_popup = _build_normal_plaza_frame(store, mode="popup", active_tab=0)
    _register_normal_free_refresh_ocr(ocr, frame_id="neg_popup")
    assert vis.resident_safety.verify_resident_free_refresh(f_popup, frame_id="neg_popup") is None


def test_resident_free_refresh_and_popup_detector_share_025_threshold_no_blind_spot() -> None:
    """浮层黄色购买按钮占比处于 [0.25, 0.40) 时，浮层检测与免费刷新安全门禁统一拒签，零盲区。"""
    from backend.engine.modules.island.resident.item_learner import (
        RESIDENT_POPUP_BUY_ORANGE_THRESHOLD,
        is_resident_item_popup_open,
    )
    from backend.engine.modules.island.resident.vision import (
        RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI,
    )

    assert RESIDENT_POPUP_BUY_ORANGE_THRESHOLD == pytest.approx(0.25)

    store = VisionTemplateStore()
    ocr = FixtureOcrBackend()
    vis = OpenCVVisionPipeline(template_store=store, ocr_backend=ocr)

    # 构造正常免费刷新帧，并在浮层黄色购买按钮 ROI 内填充约 30% 橙黄色像素（落入旧 [0.25, 0.40) 盲区）
    f_borderline = _build_normal_plaza_frame(store, mode="normal_green", active_tab=0)
    x1, y1, x2, y2 = RESIDENT_ITEM_POPUP_BUY_DIAMOND_FORBIDDEN_ROI
    w = x2 - x1
    h = y2 - y1
    fill_h = int(round(h * 0.30))
    f_borderline[y1 : y1 + fill_h, x1 : x1 + w] = (30, 200, 245)  # 高饱和橙黄

    _register_normal_free_refresh_ocr(ocr, frame_id="neg_popup_030")
    assert is_resident_item_popup_open(f_borderline) is True
    assert vis.resident_safety.verify_resident_free_refresh(f_borderline, frame_id="neg_popup_030") is None
    assert (
        vis.resident_safety.get_last_resident_free_refresh_diagnostics().get("reason")
        == "item_popup_buy_hazard"
    )


def test_resident_free_refresh_live_21_frame_replay_zero_skipped() -> None:
    """基于 21 帧脱敏实机夹具 + 入库 OCR 转录全量回放（无实机 PNG 的 CI 走合成等价回放，0 skipped）。"""
    store = VisionTemplateStore()
    transcripts = load_resident_ocr_transcripts()["frames"]
    fixture_dir = resolve_resident_live_fixture_dir()

    roi_name_to_transcript_key = {
        "resident_plaza_title": "progress_title",
        "resident_order_header": "order_header",
        "resident_refresh_label": "refresh_label",
        "resident_cooldown_hint": "cooldown_hint",
        "resident_cooldown_timer": "cooldown_timer",
        "resident_cooldown_speedup": "cooldown_speedup",
    }

    positive_ids = {
        "05_normal_tab0_3item_shortage",
        "06_normal_tab1_2item_below_threshold",
        "07_normal_tab2_2item_boundary_eq10",
        "08_normal_tab3_2item_abundant",
        "14_after_popup_close",
        "15_after_free_refresh_jump_tab1",
        "17_progress_34_40_normal",
    }

    if fixture_dir is not None:
        frames, _meta = load_resident_live_fixtures()
    else:
        # CI 合成等价帧回放（保持 0 skipped）
        frames = {}
        for fid in transcripts:
            if "clean_hud" in fid:
                frames[fid] = synthesize_clean_hud_frame(store)
            elif "cooldown" in fid:
                frames[fid] = _build_normal_plaza_frame(store, mode="cooldown")
            elif "popup" in fid and fid != "14_after_popup_close":
                frames[fid] = _build_normal_plaza_frame(store, mode="popup")
            else:
                mode = "normal_blue" if "shortage" in fid or fid == "14_after_popup_close" else "normal_green"
                frames[fid] = _build_normal_plaza_frame(store, mode=mode)

    def _resolver(
        _roi_bgr: Any, frame_id: str | None, roi_name: str | None, _bbox: Any
    ) -> list[OcrLine]:
        per_frame = transcripts.get(str(frame_id or ""), {})
        t_key = roi_name_to_transcript_key.get(str(roi_name or ""))
        if not t_key:
            return []
        return [
            OcrLine(str(row[0]), float(row[1]), tuple(row[2]))
            for row in per_frame.get(t_key, [])
        ]

    ocr = FixtureOcrBackend(resolver=_resolver)
    vis = OpenCVVisionPipeline(template_store=store, ocr_backend=ocr)

    # 仅校验 ROI 常量引用完整（避免未使用导入）
    assert all(
        len(roi) == 4
        for roi in (
            RESIDENT_PROGRESS_TITLE_ROI,
            RESIDENT_HEADER_ROI,
            RESIDENT_REFRESH_LABEL_ROI,
            RESIDENT_COOLDOWN_HINT_ROI,
            RESIDENT_COOLDOWN_TIMER_ROI,
            RESIDENT_COOLDOWN_SPEEDUP_FORBIDDEN_ROI,
        )
    )

    for fid, img in frames.items():
        proof = vis.resident_safety.verify_resident_free_refresh(img, frame_id=fid)
        if fid in positive_ids:
            assert proof is not None, (
                f"Expected proof for positive frame {fid}, diag={vis.resident_safety.get_last_resident_free_refresh_diagnostics()}"
            )
            assert proof.context_kind == "resident_free_refresh"
            assert proof.exempted_zones == frozenset({"resident_active_refresh"})
        else:
            assert proof is None, (
                f"Expected NO proof for negative frame {fid}, got {proof}"
            )
