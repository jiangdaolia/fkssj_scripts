"""周五装备锻造「活动日门控」端到端回归测试（零点击抑制、品质顺序覆盖、估算积分达标刹车、持久化重启恢复与卡片投影）。"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    EligibilityView,
    TaskEligibilityStatus,
    TaskState,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.core.scheduler import TaskScheduler, detect_changed_task_targets
from backend.engine.mock_engine import SHANGHAI_TZ, format_shanghai_day
from backend.engine.shared.weekly_policy import WEEKLY_LEDGER_MODULE_ID
from backend.engine.modules.island._equip_card import (
    EQUIP_RUNTIME_SNAPSHOT_KEY,
    build_equip_card,
)
from backend.engine.modules.island._equip_vision import (
    EQUIP_COOLDOWN_KEY,
    EQUIP_SHORTCUT_BADGE_ROI,
    EquipMaterialSlot,
    choose_equip_forge_candidate,
    resolve_ordered_equip_qualities,
)
from backend.engine.modules.island.equip import (
    EQUIP_FORGE_TASK_ID,
    EQUIP_MODULE_ID,
    IslandEquipForgeTask,
    IslandEquipModule,
)
from backend.engine.protocol import EngineSink
from backend.engine.core.contracts import (
    WakeupCandidate,
    WakeupQueryView,
    select_earliest_wakeup,
)
from backend.store.database import StateStore
from backend.vision.ports import CapturedFrame, OcrLine
from tests.helpers.task_contract_matrix import (
    build_contract_offline_context,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


def _shanghai_ms(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0
) -> int:
    dt = datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ)
    return int(dt.timestamp() * 1000)


def _make_cfg(
    *,
    equip_enabled: bool = True,
    equip_collect: bool = True,
    equip_make: bool = True,
    make_types: list[str] | None = None,
    make_qualities: list[str] | None = None,
    universal: bool = False,
    weekly_enabled: bool = True,
    weekly_equip_enabled: bool = True,
    quality_order: str = "desc",
    time_range: dict[str, str] | None = None,
    stop_condition: str = "score",
    score_target: str = "16000",
    custom_score: int | None = None,
) -> dict[str, Any]:
    return {
        "island": {
            "equip": {
                "enabled": equip_enabled,
                "collect": equip_collect,
                "make": equip_make,
                "makeTypes": make_types if make_types is not None else [],
                "makeQualities": make_qualities if make_qualities is not None else [],
                "universal": universal,
            }
        },
        "activity": {
            "weekly": {
                "enabled": weekly_enabled,
                "equipment": {
                    "enabled": weekly_equip_enabled,
                    "qualityOrder": quality_order,
                    "timeRange": time_range or {"start": "08:00", "end": "22:00"},
                    "stopCondition": stop_condition,
                    "scoreTarget": score_target,
                    "customScore": custom_score,
                },
            }
        },
    }


def _line(text: str, x1: float, y1: float, x2: float, y2: float) -> OcrLine:
    return OcrLine(text=text, bbox=(x1, y1, x2, y2), confidence=0.98)


def _panel_ocr_multi_quality(
    *,
    equip_type: str,
    active_quality: str,
    blue_stock: int = 80,
    purple_stock: int = 0,
    orange_stock: int = 450,
    gold_text: str = "166.60万",
    forging_timer: str | None = None,
    exp_text: str = "200/3200",
) -> list[OcrLine]:
    q_meta = {
        "BLUE": ("稀有", blue_stock, 40, "2000", "0:30:00"),
        "PURPLE": ("史诗", purple_stock, 160, "10000", "2:00:00"),
        "ORANGE": ("传说", orange_stock, 400, "10万", "6:00:00"),
    }
    q_label, stock, need, gold_cost, dur_text = q_meta[active_quality]
    lines: list[OcrLine] = [
        _line("装备厂", 390, 625, 505, 665),
        _line(f"锻造等级:10 ({exp_text})", 95, 725, 540, 765),
        _line(gold_text, 175, 185, 290, 210),
        _line("枪械", 140, 825, 200, 855),
        _line("防具", 415, 825, 480, 855),
        _line("兵刃", 695, 825, 760, 855),
        _line(f"{blue_stock}/40", 275, 1010, 340, 1040),
        _line(f"{purple_stock}/160", 435, 1010, 505, 1040),
        _line(f"{orange_stock}/400", 600, 1010, 670, 1040),
        _line(f"{q_label}{equip_type}材料", 180, 1348, 360, 1380),
        _line(str(stock), 125, 1398, 175, 1428),
        _line(f"{stock}/{need}", 395, 1398, 495, 1430),
    ]
    if forging_timer is not None:
        lines.extend(
            [
                _line(forging_timer, 615, 1348, 790, 1386),
                _line("加速", 410, 1555, 485, 1600),
            ]
        )
    else:
        lines.extend(
            [
                _line("0", 740, 1365, 800, 1398),
                _line(dur_text, 430, 1476, 545, 1506),
                _line(gold_cost, 395, 1545, 495, 1575),
                _line("开始锻造", 390, 1578, 505, 1612),
            ]
        )
    return lines


def test_equip_quality_order_override_prevents_low_quality_shadowing() -> None:
    """周五周活动 qualityOrder=desc 时高阶品质优先于跨类型低阶品质，且遵循 makeQualities 子集。"""
    assert resolve_ordered_equip_qualities((), quality_order="desc") == (
        "RED",
        "ORANGE",
        "PURPLE",
        "BLUE",
    )
    assert resolve_ordered_equip_qualities(
        ["BLUE", "ORANGE"], quality_order="desc"
    ) == ("ORANGE", "BLUE")

    slots: dict[tuple[str, str], EquipMaterialSlot] = {
        ("枪械", "BLUE"): EquipMaterialSlot(
            "枪械", "BLUE", material_stock=120, material_need=40, gold_cost=2_000
        ),
        ("枪械", "ORANGE"): EquipMaterialSlot(
            "枪械", "ORANGE", material_stock=100, material_need=400, gold_cost=100_000
        ),
        ("防具", "ORANGE"): EquipMaterialSlot(
            "防具", "ORANGE", material_stock=450, material_need=400, gold_cost=100_000
        ),
    }

    # desc 覆盖下，尽管枪械有蓝色可造，仍应优先选中防具传说（9600 分）而非枪械稀有（60 分）
    cand_desc = choose_equip_forge_candidate(
        slots,
        make_types=(),
        make_qualities=(),
        allow_universal=False,
        gold=500_000,
        last_forged_type=None,
        quality_order="desc",
    )
    assert cand_desc is not None
    assert (cand_desc.equip_type, cand_desc.quality_code) == ("防具", "ORANGE")

    # asc 覆盖下，优先选中最低品质蓝色
    cand_asc = choose_equip_forge_candidate(
        slots,
        make_types=(),
        make_qualities=(),
        allow_universal=False,
        gold=500_000,
        last_forged_type=None,
        quality_order="asc",
    )
    assert cand_asc is not None
    assert (cand_asc.equip_type, cand_asc.quality_code) == ("枪械", "BLUE")


def test_equip_disabled_master_switch_is_never_overridden_by_weekly_event() -> None:
    """当 island.equip.enabled=False 时，即使周五窗口内开启周活动也绝不越权拉起。"""
    fri_ms = _shanghai_ms(2026, 12, 25, 10, 0)
    cfg = _make_cfg(equip_enabled=False, weekly_enabled=True, weekly_equip_enabled=True)
    task = IslandEquipForgeTask()
    elig = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key=format_shanghai_day(fri_ms),
            now_ms=fri_ms,
            desired_config=cfg,
            runtime_state={},
            daily_ledger={},
        )
    )
    assert elig.status is TaskEligibilityStatus.DISABLED
    assert (
        IslandEquipModule().resolve_next_wakeup(
            WakeupQueryView(now_ms=fri_ms, runtime_state={}, desired_config=cfg)
        )
        is None
    )


def test_non_friday_and_after_window_zero_click_suppression_and_persistent_alignment(
    tmp_path: Path,
) -> None:
    """非周五（含已完工绿勾）与越过周五 timeRange.end 时零点击抑制，且持久化冷却精准对齐下个周五起点。"""
    db_path = tmp_path / "equip_suppress.db"
    store = StateStore(db_path)
    acc = store.create_account(
        nickname="装备抑制号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="equip_sup_01",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )
    acc_id = int(acc["id"])
    sink = EngineSink(store)

    thu_ms = _shanghai_ms(2026, 12, 24, 18, 0)
    expected_fri_start = _shanghai_ms(2026, 12, 25, 8, 30)
    cfg = _make_cfg(
        equip_enabled=True,
        equip_collect=True,
        equip_make=True,
        weekly_enabled=True,
        weekly_equip_enabled=True,
        time_range={"start": "08:30", "end": "22:00"},
    )

    # 1. 调度资格评估直接返回 WAITING_SCHEDULE 并对齐次日周五 08:30
    task = IslandEquipForgeTask()
    elig_thu = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(thu_ms),
            now_ms=thu_ms,
            desired_config=cfg,
            runtime_state={},
            daily_ledger={},
        )
    )
    assert elig_thu.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_thu.wake_at_ms == expected_fri_start
    assert elig_thu.persistent_schedule is True

    # 2. 即使带完工绿勾直接调用 enter/execute，也严格零点击且持久化冷却对齐次日周五 08:30
    ready_hud = synthesize_clean_hud_frame()
    bx1, by1, bx2, by2 = EQUIP_SHORTCUT_BADGE_ROI
    ready_hud[by1 + 5 : by2 - 5, bx1 + 5 : bx2 - 5] = (40, 220, 60)

    mod = IslandEquipModule()
    reg = ModuleRegistry([mod])
    h = build_contract_offline_context(
        frames=[ready_hud],
        registry=reg,
        desired_config=cfg,
        runtime_state={},
        start_wall_ms=thu_ms,
        account_id=acc_id,
        sink=sink,
    )
    entry = asyncio.run(task.enter(h.ctx))
    assert entry.verified
    draft = asyncio.run(task.execute(h.ctx, entry=entry))
    assert draft.wake_at_ms == expected_fri_start
    assert draft.verified_noop is True
    assert len(h.bundle.raw_input.clicks) == 0  # 零点击不领也不造！

    persisted_cd = store.get_module_cooldowns(acc_id, EQUIP_MODULE_ID)
    assert persisted_cd.get(EQUIP_COOLDOWN_KEY) == expected_fri_start

    # 3. 越过周五 timeRange.end（22:05）-> 立即恢复零点击抑制并对齐下周五 08:30
    fri_after_ms = _shanghai_ms(2026, 12, 25, 22, 5)
    expected_next_fri = _shanghai_ms(2027, 1, 1, 8, 30)
    elig_after = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(fri_after_ms),
            now_ms=fri_after_ms,
            desired_config=cfg,
            runtime_state=store.get_real_engine_runtime_state(acc_id),
            daily_ledger=store.get_real_engine_daily_ledger(acc_id, now_ms=fri_after_ms),
        )
    )
    assert elig_after.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_after.wake_at_ms == expected_next_fri
    cand_after = mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=fri_after_ms,
            runtime_state=store.get_real_engine_runtime_state(acc_id),
            desired_config=cfg,
        )
    )
    assert cand_after is not None and cand_after.wake_at_ms == expected_next_fri


def test_friday_window_desc_forging_score_ledger_cutoff_restart_and_card_projection(
    tmp_path: Path,
) -> None:
    """周五窗口内按 qualityOrder=desc 优先造橙装、累加估算积分、达标即切回抑制并持久化至重启与卡片投影。"""
    db_path = tmp_path / "equip_friday.db"
    store = StateStore(db_path)
    acc = store.create_account(
        nickname="周五装备冲分号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="equip_fri_01",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )
    acc_id = int(acc["id"])
    sink = EngineSink(store)

    fri_ms = _shanghai_ms(2026, 12, 25, 10, 0)
    expected_next_fri = _shanghai_ms(2027, 1, 1, 8, 0)
    cfg = _make_cfg(
        equip_enabled=True,
        equip_collect=True,
        equip_make=True,
        make_types=["枪械"],
        make_qualities=[],
        weekly_enabled=True,
        weekly_equip_enabled=True,
        quality_order="desc",
        time_range={"start": "08:00", "end": "23:00"},
        stop_condition="score",
        score_target="16000",
    )

    def _run_forge_wave(
        wave_now_ms: int,
        *,
        runtime_state: dict[str, Any],
        daily_ledger: dict[str, Any],
        has_reward_popup_first: bool = False,
    ) -> tuple[Any, Any, list[Any]]:
        mod = IslandEquipModule()
        unit = mod.units[0]
        assert isinstance(unit, IslandEquipForgeTask)
        reg = ModuleRegistry([mod])
        h = build_contract_offline_context(
            frames=[synthesize_clean_hud_frame()],
            registry=reg,
            desired_config=cfg,
            runtime_state=runtime_state,
            daily_ledger=daily_ledger,
            start_wall_ms=wave_now_ms,
            account_id=acc_id,
            sink=sink,
        )
        hud_img = synthesize_clean_hud_frame()
        panel_img = synthesize_non_hud_frame(with_red_back=True)
        reward_img = synthesize_non_hud_frame(with_red_back=False)
        state: dict[str, Any] = {
            "screen": "hud",
            "quality": "BLUE",
            "forging": False,
            "reward_pending": has_reward_popup_first,
        }
        orig_click = h.bundle.ports.input_driver.click

        def _capture() -> CapturedFrame:
            if state["screen"] == "hud":
                img = hud_img
            elif state["screen"] == "reward":
                img = reward_img
            else:
                img = panel_img
            return CapturedFrame(
                frame_bgr=img.copy(),
                timestamp_s=h.bundle.ports.clock.now_ms() / 1000.0,
                geometry=h.bundle.ports.window.locate_window(),
            )

        def _ocr_roi(
            frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **_kwargs: Any
        ) -> list[OcrLine]:
            _ = frame_bgr
            if state["screen"] != "panel":
                return []
            lines = _panel_ocr_multi_quality(
                equip_type="枪械",
                active_quality=state["quality"],
                blue_stock=120,
                purple_stock=0,
                orange_stock=450,
                forging_timer="06:00:00" if state["forging"] else None,
                exp_text="240/3200" if state["forging"] else "200/3200",
            )
            rx1, ry1, rx2, ry2 = roi
            return [
                OcrLine(
                    text=ln.text,
                    confidence=ln.confidence,
                    bbox=(
                        ln.bbox[0] - rx1,
                        ln.bbox[1] - ry1,
                        ln.bbox[2] - rx1,
                        ln.bbox[3] - ry1,
                    ),
                )
                for ln in lines
                if rx1 <= (ln.bbox[0] + ln.bbox[2]) * 0.5 <= rx2
                and ry1 <= (ln.bbox[1] + ln.bbox[3]) * 0.5 <= ry2
            ]

        def _click(x: float, y: float, **kwargs: Any) -> Any:
            label = str(kwargs.get("label") or "")
            res = orig_click(x, y, **kwargs)
            if label.startswith("equip:open_shortcut"):
                if state["reward_pending"]:
                    state["screen"] = "reward"
                    state["reward_pending"] = False
                else:
                    state["screen"] = "panel"
            elif label.startswith("equip:dismiss_reward"):
                state["screen"] = "hud"
            elif label.startswith("equip:select_card_") or label.startswith("equip:card_"):
                state["quality"] = label.rsplit("_", 1)[-1]
            elif label.startswith("equip:start_forge_"):
                state["forging"] = True
            elif label.startswith("equip:withdraw_red_back"):
                state["screen"] = "hud"
            return res

        h.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
        h.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
        h.bundle.ports.input_driver.click = _click  # type: ignore[method-assign]

        entry = asyncio.run(unit.enter(h.ctx))
        assert entry.verified
        draft = asyncio.run(unit.execute(h.ctx, entry=entry))
        return draft, h.ctx, list(h.bundle.raw_input.clicks)

    # Wave 1 (Fri 10:00): 蓝装与橙装都材料充足，qualityOrder=desc 优先选中橙装 (+9600 < 16000)
    draft1, ctx1, clicks1 = _run_forge_wave(
        fri_ms,
        runtime_state={},
        daily_ledger=store.get_real_engine_daily_ledger(acc_id, now_ms=fri_ms),
    )
    assert draft1.claimed_made_progress is True
    assert any("equip:start_forge_枪械_ORANGE" == c.label for c in clicks1)
    ledger1 = store.get_real_engine_daily_ledger(acc_id, now_ms=fri_ms)
    assert (
        ledger1["moduleStates"][WEEKLY_LEDGER_MODULE_ID]["equipment"]["estimatedScore"]
        == 9_600
    )
    # 完工倒计时仍在周五窗口内（16:00:03 < 23:00），冷却为 6h 完工点
    cd1 = store.get_module_cooldowns(acc_id, EQUIP_MODULE_ID)[EQUIP_COOLDOWN_KEY]
    assert fri_ms + 21_600_000 <= cd1 <= fri_ms + 21_620_000

    # Wave 2 (Fri 16:05): 领取第 1 件橙装（已计过分，不重复加分），再造第 2 件橙装 (+9600 -> 19200 >= 16000)
    wave2_ms = _shanghai_ms(2026, 12, 25, 16, 5)
    rt_before_w2 = dict(ctx1.runtime_state)
    draft2, ctx2, clicks2 = _run_forge_wave(
        wave2_ms,
        runtime_state=rt_before_w2,
        daily_ledger=ledger1,
        has_reward_popup_first=True,
    )
    assert draft2.claimed_made_progress is True
    assert any("equip:start_forge_枪械_ORANGE" == c.label for c in clicks2)
    ledger2 = store.get_real_engine_daily_ledger(acc_id, now_ms=wave2_ms)
    assert (
        ledger2["moduleStates"][WEEKLY_LEDGER_MODULE_ID]["equipment"]["estimatedScore"]
        == 19_200
    )
    # 达标后立即切回抑制态，持久化冷却精准对齐下周五 08:00
    cd2 = store.get_module_cooldowns(acc_id, EQUIP_MODULE_ID)[EQUIP_COOLDOWN_KEY]
    assert cd2 == expected_next_fri

    # 模拟重启：重新打开 SQLite，周五剩余时间直接零点击抑制
    restarted_store = StateStore(db_path)
    fri_later_ms = _shanghai_ms(2026, 12, 25, 17, 0)
    restarted_ledger = restarted_store.get_real_engine_daily_ledger(
        acc_id, now_ms=fri_later_ms
    )
    restarted_rt = restarted_store.get_real_engine_runtime_state(acc_id)
    elig_restarted = IslandEquipForgeTask().evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(fri_later_ms),
            now_ms=fri_later_ms,
            desired_config=cfg,
            runtime_state=restarted_rt,
            daily_ledger=restarted_ledger,
        )
    )
    assert elig_restarted.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_restarted.wake_at_ms == expected_next_fri
    assert elig_restarted.reason == "weekly_equipment_score_reached"

    # 卡片投影明确展示周活动门控态与「估算积分」
    card = build_equip_card(
        ctx2.as_legacy_cycle_context() or ctx2,
        module_id=EQUIP_MODULE_ID,
        result=None,
        enabled=True,
        now_ms=fri_later_ms,
    )
    all_labels_values = " ".join(
        f"{item.get('label', '')}:{item.get('value', '')}"
        for item in (*card.header_stats, *card.kv_list)
    )
    assert "估算积分" in all_labels_values
    assert "19200" in all_labels_values
    assert "16000" in all_labels_values


def test_friday_collecting_preforged_red_reaches_target_and_stops_before_forging(
    tmp_path: Path,
) -> None:
    """周四预造好的超凡红装在周五领取即计 +72000 达标，立刻停手不再开造新装备并对齐下周五起点。"""
    store = StateStore(tmp_path / "equip_preforged.db")
    acc = store.create_account(
        nickname="预造红装号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="equip_red_01",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )
    acc_id = int(acc["id"])
    sink = EngineSink(store)
    fri_ms = _shanghai_ms(2026, 12, 25, 8, 5)
    expected_next_fri = _shanghai_ms(2027, 1, 1, 8, 0)
    cfg = _make_cfg(
        equip_enabled=True,
        equip_collect=True,
        equip_make=True,
        weekly_enabled=True,
        weekly_equip_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
        stop_condition="score",
        score_target="24000",
    )

    mod = IslandEquipModule()
    unit = mod.units[0]
    assert isinstance(unit, IslandEquipForgeTask)
    reg = ModuleRegistry([mod])
    pre_rt = {
        EQUIP_RUNTIME_SNAPSHOT_KEY: {
            "panelState": "forging",
            "activeForgingType": "枪械",
            "activeForgingQuality": "RED",
            "activeForgingScored": False,
        }
    }
    h = build_contract_offline_context(
        frames=[synthesize_clean_hud_frame()],
        registry=reg,
        desired_config=cfg,
        runtime_state=pre_rt,
        daily_ledger=store.get_real_engine_daily_ledger(acc_id, now_ms=fri_ms),
        start_wall_ms=fri_ms,
        account_id=acc_id,
        sink=sink,
    )
    hud_img = synthesize_clean_hud_frame()
    reward_img = synthesize_non_hud_frame(with_red_back=False)
    panel_img = synthesize_non_hud_frame(with_red_back=True)
    state = {"screen": "hud", "reward_pending": True}
    orig_click = h.bundle.ports.input_driver.click

    def _capture() -> CapturedFrame:
        img = (
            hud_img
            if state["screen"] == "hud"
            else (reward_img if state["screen"] == "reward" else panel_img)
        )
        return CapturedFrame(
            frame_bgr=img.copy(),
            timestamp_s=h.bundle.ports.clock.now_ms() / 1000.0,
            geometry=h.bundle.ports.window.locate_window(),
        )

    def _ocr_roi(
        frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **_kwargs: Any
    ) -> list[OcrLine]:
        _ = frame_bgr
        if state["screen"] != "panel":
            return []
        lines = _panel_ocr_multi_quality(
            equip_type="枪械", active_quality="BLUE", blue_stock=120, orange_stock=450
        )
        rx1, ry1, rx2, ry2 = roi
        return [
            ln
            for ln in lines
            if rx1 <= (ln.bbox[0] + ln.bbox[2]) * 0.5 <= rx2
            and ry1 <= (ln.bbox[1] + ln.bbox[3]) * 0.5 <= ry2
        ]

    def _click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        res = orig_click(x, y, **kwargs)
        if label.startswith("equip:open_shortcut"):
            if state["reward_pending"]:
                state["screen"] = "reward"
                state["reward_pending"] = False
            else:
                state["screen"] = "panel"
        elif label.startswith("equip:dismiss_reward"):
            state["screen"] = "hud"
        return res

    h.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _click  # type: ignore[method-assign]

    entry = asyncio.run(unit.enter(h.ctx))
    assert entry.verified
    draft = asyncio.run(unit.execute(h.ctx, entry=entry))
    assert draft.claimed_made_progress is True
    # 绝未点击开始锻造
    assert not any(
        c.label.startswith("equip:start_forge_")
        for c in h.bundle.raw_input.clicks
    )
    ledger = store.get_real_engine_daily_ledger(acc_id, now_ms=fri_ms)
    assert (
        ledger["moduleStates"][WEEKLY_LEDGER_MODULE_ID]["equipment"]["estimatedScore"]
        == 72_000
    )
    assert (
        store.get_module_cooldowns(acc_id, EQUIP_MODULE_ID)[EQUIP_COOLDOWN_KEY]
        == expected_next_fri
    )


def test_weekly_config_hot_reload_reactivates_suppressed_equip_in_scheduler() -> None:
    """修改 activity.weekly.enabled 或 timeRange 后，扁平调度器按 watched_config_paths 即时唤醒休眠中的装备厂。"""
    mod = IslandEquipModule()
    reg = ModuleRegistry([mod])
    thu_ms = _shanghai_ms(2026, 12, 24, 15, 0)
    cfg_gated = _make_cfg(
        equip_enabled=True, weekly_enabled=True, weekly_equip_enabled=True
    )
    cfg_ungated = _make_cfg(
        equip_enabled=True, weekly_enabled=False, weekly_equip_enabled=True
    )

    changed = detect_changed_task_targets(cfg_gated, cfg_ungated, registry=reg)
    assert EQUIP_FORGE_TASK_ID in changed

    scheduler = TaskScheduler(registry=reg)
    cycle_ctx = CycleContext(
        account_id=1,
        epoch="ep-weekly-hot",
        desired_config=cfg_gated,
        projection=None,  # type: ignore[arg-type]
        sink=None,  # type: ignore[arg-type]
        day_key=format_shanghai_day(thu_ms),
        daily_ledger={},
        runtime_state={
            "cooldowns": {
                f"{EQUIP_MODULE_ID}:{EQUIP_COOLDOWN_KEY}": _shanghai_ms(
                    2026, 12, 25, 8, 0
                )
            },
            EQUIP_RUNTIME_SNAPSHOT_KEY: {
                "weeklyGatingAlignedDueAt": _shanghai_ms(2026, 12, 25, 8, 0),
            },
        },
        clock_fn=lambda: thu_ms,
    )

    async def _run() -> None:
        await scheduler.hydrate(cycle_ctx)
        view1 = scheduler.get_task_view(EQUIP_FORGE_TASK_ID, now_ms=thu_ms)
        assert view1.state is TaskState.WAITING
        assert view1.wake_at_ms == _shanghai_ms(2026, 12, 25, 8, 0)

        # 关闭周活动总开关 -> 装备厂立刻解除活动日抑制，转为 READY！
        await scheduler.apply_config_update(cycle_ctx, desired_config=cfg_ungated)
        view2 = scheduler.get_task_view(EQUIP_FORGE_TASK_ID, now_ms=thu_ms)
        assert view2.state is TaskState.READY

    asyncio.run(_run())


def test_equip_wake_resolver_aligns_weekly_window_and_preserves_multi_source_min() -> None:
    """唤醒汇总在非周五/越窗时对齐下周五起点，且多等待源合并严格取 min(...) 不遮蔽更早任务。"""
    thu_ms = _shanghai_ms(2026, 12, 24, 18, 0)
    fri_start_ms = _shanghai_ms(2026, 12, 25, 8, 30)
    next_fri_start_ms = _shanghai_ms(2027, 1, 1, 8, 30)
    cfg = _make_cfg(
        equip_enabled=True,
        weekly_enabled=True,
        weekly_equip_enabled=True,
        time_range={"start": "08:30", "end": "22:00"},
    )

    equip_mod = IslandEquipModule()
    # 1. 非周五即使残留较早的周中冷却，仍对齐次日周五 08:30
    stale_rt = {
        "cooldowns": {
            f"{EQUIP_MODULE_ID}:{EQUIP_COOLDOWN_KEY}": thu_ms + 300_000,
        }
    }
    cand_thu = equip_mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=thu_ms, runtime_state=stale_rt, desired_config=cfg)
    )
    assert cand_thu is not None and cand_thu.wake_at_ms == fri_start_ms

    # 2. 多等待源取 min(...)：工厂 10 分钟后到期不会被次日周五的装备厂唤醒覆盖
    earlier_factory_ms = thu_ms + 600_000
    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=earlier_factory_ms, source="factory_shortest"),
            cand_thu,
        ]
    )
    assert winner is not None
    assert (winner.wake_at_ms, winner.source) == (earlier_factory_ms, "factory_shortest")

    # 3. 周五窗内锻造预计 02:00（越过 22:00 终点）完工 -> 直接对齐下周五 08:30
    fri_late_ms = _shanghai_ms(2026, 12, 25, 20, 0)
    overrun_rt = {
        "cooldowns": {
            f"{EQUIP_MODULE_ID}:{EQUIP_COOLDOWN_KEY}": _shanghai_ms(2026, 12, 26, 2, 0),
        }
    }
    cand_overrun = equip_mod.resolve_next_wakeup(
        WakeupQueryView(now_ms=fri_late_ms, runtime_state=overrun_rt, desired_config=cfg)
    )
    assert cand_overrun is not None and cand_overrun.wake_at_ms == next_fri_start_ms

    # 4. 关闭周活动后，此前周活动写入的对齐冷却不再阻塞平日唤醒
    cfg_off = _make_cfg(
        equip_enabled=True, weekly_enabled=False, weekly_equip_enabled=True
    )
    aligned_rt = {
        "cooldowns": {
            f"{EQUIP_MODULE_ID}:{EQUIP_COOLDOWN_KEY}": fri_start_ms,
            f"{EQUIP_MODULE_ID}:weekly_aligned_due_at": fri_start_ms,
        }
    }
    assert (
        equip_mod.resolve_next_wakeup(
            WakeupQueryView(now_ms=thu_ms, runtime_state=aligned_rt, desired_config=cfg_off)
        )
        is None
    )

