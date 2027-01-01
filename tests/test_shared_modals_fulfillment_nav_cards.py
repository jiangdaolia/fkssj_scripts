"""Unit tests for backend.engine.shared.{modals, fulfillment, navigation, card_builder}."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from backend.engine.core.contracts import CardContribution, TaskOutcomeStatus
from backend.engine.core.demand_table import ModuleDemandTable
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.shared import card_builder, fulfillment, modals, navigation
from backend.vision.ports import CapturedFrame, OcrLine

_CST = timezone(timedelta(hours=8))


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=_CST).timestamp() * 1000)


def _dummy_frame(frame_id: str = "f1") -> CapturedFrame:
    return CapturedFrame(
        frame_bgr=np.zeros((100, 100, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id=frame_id,
    )


def _make_vision_ctx(
    *,
    frames: list[CapturedFrame] | None = None,
    clean_hud_seq: list[bool] | None = None,
    red_back_seq: list[bool] | None = None,
    anchor_matched: bool = False,
    ocr_by_roi: dict[str, list[OcrLine]] | None = None,
    shortage_open: bool = False,
    proof_ok: bool = True,
) -> SimpleNamespace:
    frame_iter = iter(frames or [_dummy_frame()])
    clean_iter = iter(clean_hud_seq or [False])
    red_iter = iter(red_back_seq or [False])
    last_clean = (clean_hud_seq or [False])[-1]
    last_red = (red_back_seq or [False])[-1]
    ocr_map = dict(ocr_by_roi or {})

    def _capture() -> CapturedFrame:
        return next(frame_iter, _dummy_frame("fallback"))

    def _check_clean_hud(_bgr: np.ndarray) -> SimpleNamespace:
        nonlocal last_clean, last_red
        c = next(clean_iter, last_clean)
        r = next(red_iter, last_red)
        last_clean, last_red = c, r
        return SimpleNamespace(is_clean_hud=c, has_red_back_button=r)

    def _ocr_roi(_bgr: np.ndarray, _roi, *, frame_id: str, roi_name: str) -> list[OcrLine]:
        return list(ocr_map.get(roi_name, ()))

    def _issue_proof(_bgr, *, frame_id: str, anchor_name: str, expected_pt, panel_verified: bool):
        if not proof_ok:
            return None
        return SimpleNamespace(
            x=expected_pt[0],
            y=expected_pt[1],
            anchor_name=anchor_name,
            frame_id=frame_id,
        )

    clock = SimpleNamespace(
        now_ms=lambda: 1_700_000_000_000,
        sleep_interruptible=MagicMock(),
    )
    input_driver = MagicMock()
    input_driver.record_verified_click = MagicMock()
    vision = SimpleNamespace(
        ocr_backend=SimpleNamespace(_resolver=lambda *_a, **_k: []),
        get_frame_ocr_cache=None,
        ocr_roi=_ocr_roi,
        check_clean_hud=_check_clean_hud,
        match_ui_anchor=lambda _bgr, _name: SimpleNamespace(matched=anchor_matched),
        detect_shortage_modal=lambda _bgr, *, frame_id: (shortage_open, "所需产品不足"),
        issue_modal_control_proof=_issue_proof,
    )
    ports = SimpleNamespace(
        clock=clock,
        input_driver=input_driver,
        window=SimpleNamespace(capture_frame=_capture),
        vision=vision,
    )
    return SimpleNamespace(
        ports=ports,
        safety=SimpleNamespace(check_interrupt=lambda: None),
        tuning=SimpleNamespace(post_click_settle_s=0.0),
        post_click_settle_s=0.0,
        dry_run=False,
    )


# ---------------------------------------------------------------------------
# modals seams
# ---------------------------------------------------------------------------


def test_parse_shortage_modal_deficits_handles_inline_multiline_trad_and_invalid() -> None:
    lines = [
        OcrLine(text="所需产品不足", confidence=0.99, bbox=(0, 10, 100, 30)),
        OcrLine(text="面包还需: 2", confidence=0.95, bbox=(0, 100, 100, 120)),
        OcrLine(text="魚皮風箏还需:", confidence=0.92, bbox=(0, 200, 100, 220)),
        OcrLine(text="、3", confidence=0.90, bbox=(0, 250, 50, 270)),
        OcrLine(text="未知奇物还需: 5", confidence=0.90, bbox=(0, 320, 100, 340)),
        OcrLine(text="钻石购买", confidence=0.90, bbox=(0, 400, 100, 420)),
        OcrLine(text="木板还需:", confidence=0.90, bbox=(0, 500, 100, 520)),
    ]
    deficits, invalid = modals.parse_shortage_modal_deficits(
        lines,
        valid_items={"面包", "鱼皮风筝", "木板"},
    )
    assert deficits == {"面包": 2, "鱼皮风筝": 3}
    assert any("未知奇物还需: 5" in entry for entry in invalid)
    assert any("木板还需:<缺失数字>" in entry for entry in invalid)
    assert "魚皮風箏".translate(modals.SHORTAGE_TRAD_TO_SIMP) == "鱼皮风筝"


def test_dismiss_shortage_and_congrats_modals() -> None:
    ctx_shortage = _make_vision_ctx(shortage_open=True, proof_ok=True)
    frame = _dummy_frame("shortage_1")
    assert modals.is_shortage_modal_open(ctx_shortage, frame) is True  # type: ignore[arg-type]
    assert modals.dismiss_shortage_modal_if_present(ctx_shortage, frame) is True  # type: ignore[arg-type]
    ctx_shortage.ports.input_driver.record_verified_click.assert_called_once()

    ctx_congrats = _make_vision_ctx(
        frames=[_dummy_frame("after_dismiss")],
        clean_hud_seq=[True],
        ocr_by_roi={
            "congrats_title": [OcrLine(text="恭喜获得", confidence=0.98, bbox=(0, 0, 100, 40))]
        },
    )
    assert modals.is_congrats_modal(ctx_congrats, frame) is True  # type: ignore[arg-type]
    dismissed, after = modals.dismiss_congrats_modal_if_present(
        ctx_congrats, frame, return_anchor_name="panel_anchor"  # type: ignore[arg-type]
    )
    assert dismissed is True
    assert after.frame_id == "after_dismiss"
    ctx_congrats.ports.input_driver.click.assert_called_once()


# ---------------------------------------------------------------------------
# fulfillment seams
# ---------------------------------------------------------------------------


def test_resolve_demand_recheck_cooldown_ms_clamps_and_falls_back() -> None:
    assert fulfillment.resolve_demand_recheck_cooldown_ms(None) == 300_000
    assert fulfillment.resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": True}}) == 300_000
    assert fulfillment.resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": -10}}) == 300_000
    assert fulfillment.resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 10_000}}) == 60_000
    assert (
        fulfillment.resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 99_999_999}})
        == 59_940_000
    )
    assert fulfillment.resolve_demand_recheck_cooldown_ms({"basic": {"reconnectInterval": 420_000}}) == 420_000


def test_build_modal_table_demands_and_waiting_draft_min_wakeup() -> None:
    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(stock={"面包": 4, "绳子": 0})
    now_ms = 1_700_000_000_000
    ctx = SimpleNamespace(
        ledger=ledger,
        ports=SimpleNamespace(clock=SimpleNamespace(now_ms=lambda: now_ms)),
        desired_config={"basic": {"reconnectInterval": 600_000}},
        now_ms=lambda: now_ms,
    )

    totals = fulfillment.build_modal_table_demands(ctx, {"面包": 3, "绳子": 2, "无效": 0, "": 5})  # type: ignore[arg-type]
    assert totals == {"面包": 7, "绳子": 2}

    # earliest_wake_at_ms earlier than cooldown must win via min(...)
    draft = fulfillment.build_demand_recheck_waiting_draft(
        ctx,  # type: ignore[arg-type]
        subject_prefix="货轮",
        earliest_wake_at_ms=now_ms + 120_000,
    )
    assert draft.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert draft.wake_at_ms == now_ms + 120_000
    assert "货轮" in draft.wait_summary


def test_consumer_demand_table_roundtrip_and_stock_spend() -> None:
    table = ModuleDemandTable()
    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(stock={"木板": 10})
    outputs: dict[str, object] = {}
    ctx = SimpleNamespace(
        demand_table=table,
        ledger=ledger,
        desired_config={"island": {"factory": {"demandPriority": ["trade", "guild", "resident"]}}},
        projection=None,
        degradation=None,
        recipes=None,
        get_output=lambda k: outputs.get(k),
        set_output=lambda k, v: outputs.__setitem__(k, v),
    )

    assert fulfillment.set_consumer_demands(
        ctx, "island.cargo:berth_1", {"木板": 5}, demand_source="trade", module_id="island.cargo"  # type: ignore[arg-type]
    )
    higher = fulfillment.find_higher_priority_active_demand_sources(
        ctx, demand_source="resident", source_id="island.resident:deliver"  # type: ignore[arg-type]
    )
    assert higher == ("trade",)

    forbidden = fulfillment.compute_consumer_forbidden_items(
        ctx, demand_source="resident", source_id="island.resident:deliver"  # type: ignore[arg-type]
    )
    assert "木板" in forbidden

    spent = fulfillment.record_consumer_stock_spent(ctx, "trade", "木板", 3)  # type: ignore[arg-type]
    assert spent == 3
    assert ledger.stock["木板"] == 7
    assert outputs["_consumed_inventory_by_source"] == {"trade": {"木板": 3}}

    assert fulfillment.clear_consumer_demands(ctx, "island.cargo:berth_1") is True  # type: ignore[arg-type]
    assert fulfillment.find_higher_priority_active_demand_sources(
        ctx, demand_source="resident", source_id="island.resident:deliver"  # type: ignore[arg-type]
    ) == ()


# ---------------------------------------------------------------------------
# navigation seams
# ---------------------------------------------------------------------------


def test_navigation_red_back_withdraw_and_dismiss_loops() -> None:
    # Already clean HUD -> zero clicks
    ctx_clean = _make_vision_ctx(clean_hud_seq=[True], red_back_seq=[False])
    reached, _ = navigation.withdraw_via_red_back_to_clean_hud(
        ctx_clean, label_prefix="test:withdraw"  # type: ignore[arg-type]
    )
    assert reached is True
    ctx_clean.ports.input_driver.click.assert_not_called()

    # Non-clean -> clicks red back once -> clean HUD
    ctx_back = _make_vision_ctx(
        frames=[_dummy_frame("f1"), _dummy_frame("f2")],
        clean_hud_seq=[False, True],
        red_back_seq=[True, False],
    )
    assert navigation.has_red_back_button(ctx_back, _dummy_frame("probe")) is True  # type: ignore[arg-type]
    ctx_back2 = _make_vision_ctx(
        frames=[_dummy_frame("f1"), _dummy_frame("f2")],
        clean_hud_seq=[False, True],
        red_back_seq=[True, False],
    )
    reached2, last_frame = navigation.withdraw_via_red_back_to_clean_hud(
        ctx_back2, label_prefix="test:withdraw", require_red_back=True  # type: ignore[arg-type]
    )
    assert reached2 is True
    assert last_frame is not None and last_frame.frame_id == "f2"
    ctx_back2.ports.input_driver.click.assert_called_once()

    # Dismiss overlay first (no red back), then red back, then clean HUD
    ctx_mixed = _make_vision_ctx(
        frames=[_dummy_frame("modal"), _dummy_frame("panel"), _dummy_frame("hud")],
        clean_hud_seq=[False, False, True],
        red_back_seq=[False, True, False],
    )
    reached3, _ = navigation.dismiss_and_withdraw_to_clean_hud(
        ctx_mixed, label_prefix="test:mixed"  # type: ignore[arg-type]
    )
    assert reached3 is True
    assert ctx_mixed.ports.input_driver.click.call_count == 2

    # Custom label suffixes, 1-based indexing, and verify_final_frame=False
    ctx_custom = _make_vision_ctx(
        frames=[_dummy_frame("modal"), _dummy_frame("panel")],
        clean_hud_seq=[False, False],
        red_back_seq=[False, True],
    )
    reached4, last4 = navigation.dismiss_and_withdraw_to_clean_hud(
        ctx_custom,  # type: ignore[arg-type]
        label_prefix="equip:withdraw",
        max_steps=2,
        safe_radius_px=None,
        back_label_suffix="red_back",
        dismiss_label_suffix="dismiss",
        step_index_base=1,
        verify_final_frame=False,
    )
    assert reached4 is False
    assert last4 is not None and last4.frame_id == "panel"
    labels = [call.kwargs["label"] for call in ctx_custom.ports.input_driver.click.call_args_list]
    assert labels == ["equip:withdraw_dismiss_1", "equip:withdraw_red_back_2"]


def test_navigation_red_back_supports_non_clean_handler_label_fn_and_initial_frame() -> None:
    handled_steps: list[tuple[str, int]] = []

    def _handle_inner_modal(frame: CapturedFrame, step_idx: int) -> bool:
        if frame.frame_id == "inner_modal":
            handled_steps.append((frame.frame_id, step_idx))
            return True
        return False

    ctx_layered = _make_vision_ctx(
        frames=[_dummy_frame("inner_modal"), _dummy_frame("panel"), _dummy_frame("hud")],
        clean_hud_seq=[False, False, True],
        red_back_seq=[False, True, False],
    )
    reached, last_frame = navigation.withdraw_via_red_back_to_clean_hud(
        ctx_layered,  # type: ignore[arg-type]
        label_prefix="guild",
        max_steps=4,
        on_non_clean_frame=_handle_inner_modal,
        label_fn=lambda idx: f"guild:exit_{idx}" if idx > 0 else "guild:exit",
        verify_final_frame=False,
    )
    assert reached is True
    assert last_frame is not None and last_frame.frame_id == "hud"
    assert handled_steps == [("inner_modal", 0)]
    assert ctx_layered.ports.input_driver.click.call_count == 1
    assert ctx_layered.ports.input_driver.click.call_args.kwargs["label"] == "guild:exit_1"

    # initial_frame already clean -> zero capture_frame & zero clicks
    ctx_init_clean = _make_vision_ctx(clean_hud_seq=[True], red_back_seq=[False])
    init_frame = _dummy_frame("already_clean")
    reached_init, out_frame = navigation.dismiss_and_withdraw_to_clean_hud(
        ctx_init_clean,  # type: ignore[arg-type]
        label_prefix="bldg",
        initial_frame=init_frame,
    )
    assert reached_init is True
    assert out_frame is init_frame
    ctx_init_clean.ports.input_driver.click.assert_not_called()


# ---------------------------------------------------------------------------
# card_builder seams
# ---------------------------------------------------------------------------


def test_card_builder_composes_and_extends_existing_card_without_mutation() -> None:
    now_ms = _ts_ms(2026, 12, 27, 12, 0, 0)
    wake_ms = _ts_ms(2026, 12, 27, 14, 30, 0)

    base = (
        card_builder.CardBuilder("英雄", module_id="hero.recruit", updated_at=now_ms)
        .latest("waiting", "英雄免费招募冷却中", "等待下次免费")
        .add_header_stat("下次免费", "14:30:00", color="blue")
        .add_countdown_kv("下次免费", wake_ms, now_ms=now_ms)
        .set_meta("mode", "free")
        .build()
    )
    assert isinstance(base, CardContribution)
    assert base.card_name == "英雄"
    assert base.latest is not None and base.latest["ts"] == now_ms
    assert base.header_stats == [{"label": "下次免费", "value": "14:30:00", "color": "blue"}]
    assert base.kv_list == [{"label": "下次免费", "value": "14:30:00（剩余 02:30:00）"}]

    extended = (
        card_builder.CardBuilder.from_existing(base, updated_at=now_ms + 1000)
        .add_header_stat("招募卡余额", "120 张", color="green")
        .add_kv("招募卡批量抽", "已启用")
        .set_alert("warning", "模拟提示")
        .build()
    )
    assert len(base.header_stats) == 1  # original untouched
    assert len(extended.header_stats) == 2
    assert len(extended.kv_list) == 2
    assert extended.alert == {"level": "warning", "message": "模拟提示"}


def test_card_builder_supports_raw_layout_and_custom_alert_text_key() -> None:
    now_ms = _ts_ms(2026, 12, 27, 13, 0, 0)
    raw_layout = {"schemaVersion": 2, "projection": {"world": {"schemaVersion": 1}}}
    card = (
        card_builder.CardBuilder("世界", module_id="world.radar", updated_at=now_ms)
        .latest("info", "联盟情报", "待巡检")
        .set_raw_layout(raw_layout)
        .set_alert("warning", "家园工坊：局部降级", text_key="text")
        .build()
    )
    assert card.raw_layout == raw_layout
    assert card.raw_layout is not raw_layout  # deep-copied
    assert card.alert == {"level": "warning", "text": "家园工坊：局部降级"}


def test_card_builder_supports_batch_setters_and_overview_kind() -> None:
    now_ms = _ts_ms(2026, 12, 27, 14, 0, 0)
    card = (
        card_builder.CardBuilder("联盟", module_id="guild.order", updated_at=now_ms)
        .set_latest({"ts": now_ms, "status": "running", "title": "联盟募兵", "desc": "运行中"})
        .set_overview_kind("guild")
        .set_header_stats([{"label": "今日募兵", "value": "1/5"}])
        .set_kv_list([{"label": "状态", "value": "进行中"}])
        .set_sections([{"title": "联盟募兵", "status": "running"}])
        .set_tables([{"title": "明细", "rows": []}])
        .set_alert_dict({"level": "info", "message": "提示"})
        .build()
    )
    assert card.overview_kind == "guild"
    assert card.header_stats == [{"label": "今日募兵", "value": "1/5"}]
    assert card.kv_list == [{"label": "状态", "value": "进行中"}]
    assert card.sections == [{"title": "联盟募兵", "status": "running"}]
    assert card.tables == [{"title": "明细", "rows": []}]
    assert card.alert == {"level": "info", "message": "提示"}


def test_business_domain_card_builders_reuse_shared_card_builder() -> None:
    """至少 5 个同构业务域卡片构建器直接复用 `backend.engine.shared.card_builder.CardBuilder`。"""
    from tests.helpers.ast_architecture import REPO_ROOT, iter_import_records, module_name_for_path

    expected_card_modules = (
        "backend/engine/modules/world/radar/card.py",
        "backend/engine/modules/world/treasure_loot/card.py",
        "backend/engine/modules/island/cargo/card.py",
        "backend/engine/modules/island/homeland/card.py",
        "backend/engine/modules/activity/_week_order_card.py",
    )
    missing_reuse: list[str] = []
    for rel in expected_card_modules:
        py_path = REPO_ROOT / rel
        records = iter_import_records(
            py_path.read_text(encoding="utf-8"),
            module_name=module_name_for_path(py_path),
            is_package_init=False,
            filename=rel,
        )
        uses_builder = any(
            target == "backend.engine.shared.card_builder" and sym == "CardBuilder"
            for _lineno, _scope, target, sym in records
        )
        if not uses_builder:
            missing_reuse.append(rel)
    assert missing_reuse == [], (
        "以下业务域卡片构建器尚未复用 shared.card_builder.CardBuilder：\n"
        + "\n".join(missing_reuse)
    )
