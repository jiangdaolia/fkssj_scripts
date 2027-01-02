"""周二海兽培育「活动日门控」与非周二禁点一键全领保护端到端回归测试（#319 / ADR-0035）。"""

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
from backend.engine.shared.weekly_policy import (
    WEEKLY_LEDGER_MODULE_ID,
    read_weekly_score_record,
    record_weekly_estimated_score,
    record_weekly_verified_score,
)
from backend.engine.modules.island.pet_breed.vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY,
    PET_CLAIM_CARD_SAFE_PT,
    PET_SHORTCUT_BADGE_ROI,
    PET_SLOT_SPECS,
    PET_START_BREED_SAFE_PT,
    PetBreedResult,
    PetGeneStockSlot,
    choose_pet_breed_candidate,
    resolve_allowed_pet_qualities,
)
from backend.engine.modules.island.pet_breed.card import (
    PET_CARD_NAME,
    build_pet_breed_card,
)
from backend.engine.modules.island.pet_breed import (
    PET_BREED_MODULE_ID,
    PET_BREED_TASK_ID,
    IslandPetBreedModule,
    IslandPetBreedTask,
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
    pet_enabled: bool = True,
    pet_claim: bool = True,
    pet_breed: bool = True,
    daily_breed: bool = True,
    breed_species: list[str] | None = None,
    breed_min_quality: str = "传说",
    universal: bool = False,
    weekly_enabled: bool = True,
    weekly_pet_enabled: bool = True,
    quality_order: str = "desc",
    time_range: dict[str, str] | None = None,
    stop_condition: str = "score",
    score_target: str = "16000",
    custom_score: int | None = None,
) -> dict[str, Any]:
    return {
        "island": {
            "pet": {
                "enabled": pet_enabled,
                "claim": pet_claim,
                "breed": pet_breed,
                "dailyBreed": daily_breed,
                "breedSpecies": (
                    breed_species
                    if breed_species is not None
                    else ["声波海豚", "机械章鱼"]
                ),
                "breedMinQuality": breed_min_quality,
                "universal": universal,
            }
        },
        "activity": {
            "weekly": {
                "enabled": weekly_enabled,
                "pet": {
                    "enabled": weekly_pet_enabled,
                    "qualityOrder": quality_order,
                    "timeRange": time_range or {"start": "08:00", "end": "22:00"},
                    "stopCondition": stop_condition,
                    "scoreTarget": score_target,
                    "customScore": custom_score,
                },
            }
        },
        "basic": {"reconnectInterval": 15},
    }


def test_pet_quality_order_override_and_daily_only_blue_guard() -> None:
    """周二 qualityOrder=desc 时优先高阶品质且不被跨品种低阶遮蔽；daily_only 始终锁定最低品质蓝档。"""
    assert resolve_allowed_pet_qualities("传说", quality_order="asc") == (
        "BLUE",
        "PURPLE",
        "ORANGE",
    )
    assert resolve_allowed_pet_qualities("传说", quality_order="desc") == (
        "ORANGE",
        "PURPLE",
        "BLUE",
    )
    assert resolve_allowed_pet_qualities("超凡", quality_order="desc") == (
        "RED",
        "ORANGE",
        "PURPLE",
        "BLUE",
    )
    assert resolve_allowed_pet_qualities("", quality_order="desc") == ()

    slots: dict[tuple[str, str], PetGeneStockSlot] = {
        ("声波海豚", "BLUE"): PetGeneStockSlot(
            species="声波海豚",
            quality_code="BLUE",
            material_stock=300,
            material_need=80,
            gold_cost=4_000,
        ),
        ("声波海豚", "ORANGE"): PetGeneStockSlot(
            species="声波海豚",
            quality_code="ORANGE",
            material_stock=100,
            material_need=800,
            gold_cost=250_000,
        ),
        ("机械章鱼", "ORANGE"): PetGeneStockSlot(
            species="机械章鱼",
            quality_code="ORANGE",
            material_stock=900,
            material_need=800,
            gold_cost=250_000,
        ),
    }

    # desc 覆盖：即使声波海豚蓝档够料，仍优先选中机械章鱼传说（16,000 分）
    cand_desc = choose_pet_breed_candidate(
        slots,
        configured_species=["声波海豚", "机械章鱼"],
        breed_min_quality="传说",
        allow_universal=False,
        current_gold=1_000_000,
        quality_order="desc",
    )
    assert cand_desc is not None
    assert (cand_desc.species, cand_desc.quality_code) == ("机械章鱼", "ORANGE")

    # asc 覆盖：优先选中最低品质蓝档
    cand_asc = choose_pet_breed_candidate(
        slots,
        configured_species=["声波海豚", "机械章鱼"],
        breed_min_quality="传说",
        allow_universal=False,
        current_gold=1_000_000,
        quality_order="asc",
    )
    assert cand_asc is not None
    assert (cand_asc.species, cand_asc.quality_code) == ("声波海豚", "BLUE")

    # daily_only=True 即使误传 quality_order="desc" 也严守最低品质蓝档、绝不升档
    cand_daily = choose_pet_breed_candidate(
        slots,
        configured_species=["声波海豚", "机械章鱼"],
        breed_min_quality="传说",
        allow_universal=False,
        current_gold=1_000_000,
        daily_only=True,
        quality_order="desc",
    )
    assert cand_daily is not None
    assert (cand_daily.species, cand_daily.quality_code) == ("声波海豚", "BLUE")


# ---------------------------------------------------------------------------
# 离线海兽培育室互动仿真夹具
# ---------------------------------------------------------------------------


def _create_account_and_sink(tmp_path: Path, name: str) -> tuple[StateStore, int, EngineSink]:
    store = StateStore(tmp_path / f"{name}.db")
    acc = store.create_account(
        nickname=f"海兽门控-{name}",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code=f"pet_weekly_{name}",
        sort_order=1,
        default_desired_config={},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )
    return store, int(acc["id"]), EngineSink(store)


def _line(text: str, x1: float, y1: float, x2: float, y2: float) -> OcrLine:
    return OcrLine(text=text, bbox=(x1, y1, x2, y2), confidence=0.99)


def _build_interactive_pet_harness(
    *,
    cfg: dict[str, Any],
    now_ms: int,
    account_id: int,
    sink: EngineSink,
    state: dict[str, Any],
    runtime_state: dict[str, Any] | None = None,
    daily_ledger: dict[str, Any] | None = None,
) -> tuple[IslandPetBreedModule, IslandPetBreedTask, Any]:
    mod = IslandPetBreedModule()
    task = mod.units[0]
    assert isinstance(task, IslandPetBreedTask)
    reg = ModuleRegistry([mod])
    h = build_contract_offline_context(
        frames=[synthesize_clean_hud_frame()],
        registry=reg,
        desired_config=cfg,
        runtime_state=dict(runtime_state or {}),
        daily_ledger=dict(daily_ledger or {}),
        start_wall_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )

    hud_img = synthesize_clean_hud_frame()
    if state.get("has_claimable"):
        bx1, by1, bx2, by2 = PET_SHORTCUT_BADGE_ROI
        hud_img[by1 + 5 : by2 - 5, bx1 + 5 : bx2 - 5] = (40, 220, 60)

    tab_hitboxes: tuple[tuple[str, float, float], ...] = (
        ("装甲鳌蟹", 35.0, 245.0),
        ("机械章鱼", 245.0, 447.0),
        ("铁炮鲨鱼", 447.0, 650.0),
        ("声波海豚", 650.0, 860.0),
    )
    card_hitboxes: tuple[tuple[str, float, float], ...] = (
        ("BLUE", 180.0, 360.0),
        ("PURPLE", 360.0, 540.0),
        ("ORANGE", 540.0, 720.0),
    )
    q_meta = {
        "BLUE": ("稀有", 80, "4000", "04:00:00", 14_400),
        "PURPLE": ("史诗", 400, "20000", "12:00:00", 43_200),
        "ORANGE": ("传说", 800, "250000", "36:00:00", 129_600),
    }

    orig_click = h.bundle.ports.input_driver.click

    def _capture() -> CapturedFrame:
        if state["screen"] == "hud":
            img = hud_img.copy()
        elif state["screen"] == "congrats":
            img = synthesize_non_hud_frame(with_red_back=False)
        else:
            img = synthesize_non_hud_frame(with_red_back=True)
            for idx, st in enumerate(state["slots"]):
                sx1, sy1, sx2, sy2 = PET_SLOT_SPECS[idx]["icon_roi"]
                if st == "empty":
                    img[sy1 + 25 : sy2 - 25, sx1 + 45 : sx2 - 45] = (250, 250, 250)
                elif st == "locked":
                    img[sy1:sy2, sx1:sx2] = (30, 30, 30)
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=h.bundle.ports.clock.now_ms() / 1000.0,
            geometry=h.bundle.ports.window.locate_window(),
        )

    def _ocr_roi(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **_kwargs: Any,
    ) -> list[OcrLine]:
        _ = frame_bgr
        if state["screen"] == "hud":
            return []
        if state["screen"] == "congrats":
            lines = [
                _line("恭喜获得", 360, 300, 540, 360),
                _line("点击空白区域关闭", 320, 1510, 580, 1550),
            ]
        else:
            sel_idx = int(state["selected_slot"]) - 1
            breeding_view = state["slots"][sel_idx] == "breeding"
            sp = str(state["species"])
            q_code = str(state["quality"])
            q_label, q_need, q_gold, q_dur, _ = q_meta[q_code]
            short = sp[-2:]
            stocks = state["stocks"][sp]
            lines = [
                _line("海兽培育室 2级", 323, 625, 563, 665),
                _line("培育等级17", 75, 708, 235, 740),
                _line("860/2100", 413, 708, 543, 738),
                _line(state.get("gold_text", "200.00万"), 185, 185, 280, 209),
            ]
            if state.get("has_claimable"):
                lines.append(_line("可领取", 740, 560, 845, 610))
            for idx, st in enumerate(state["slots"]):
                if st == "breeding":
                    rem_s = int(state["slot_rems"][idx] or 14_400)
                    hh, rem = divmod(rem_s, 3600)
                    mm, ss = divmod(rem, 60)
                    tx1, ty1, tx2, ty2 = PET_SLOT_SPECS[idx]["timer_roi"]
                    lines.append(
                        _line(f"{hh:02d}:{mm:02d}:{ss:02d}", tx1 + 15, ty1 + 6, tx2 - 15, ty2 - 6)
                    )
            if breeding_view:
                rem_s = int(state["slot_rems"][sel_idx] or 14_400)
                hh, rem = divmod(rem_s, 3600)
                mm, ss = divmod(rem, 60)
                lines.extend(
                    [
                        _line("所需食物", 386, 1031, 508, 1064),
                        _line(f"培育时间 {hh:02d}:{mm:02d}:{ss:02d}", 515, 1324, 773, 1355),
                        _line("喂养TA", 369, 1547, 525, 1601),
                    ]
                )
            else:
                cur_stock = int(stocks.get(q_code, 0))
                lines.extend(
                    [
                        _line("装甲鳌蟹", 65, 1007, 201, 1043),
                        _line("机械章鱼", 273, 1007, 407, 1043),
                        _line("铁炮鲨鱼", 480, 1007, 616, 1043),
                        _line("声波海豚", 682, 1007, 830, 1045),
                        _line(f"{int(stocks.get('BLUE', 0))}/80", 220, 1200, 325, 1233),
                        _line(f"{int(stocks.get('PURPLE', 0))}/400", 406, 1200, 492, 1233),
                        _line(f"{int(stocks.get('ORANGE', 0))}/800", 549, 1196, 663, 1234),
                        _line(f"{q_label}{short}基因", 206, 1338, 391, 1370),
                        _line(str(cur_stock), 134, 1392, 189, 1414),
                        _line(f"{cur_stock}/{q_need}", 386, 1389, 501, 1417),
                        _line("0", 743, 1360, 797, 1382),
                        _line(q_dur, 403, 1474, 537, 1510),
                        _line("培育", 406, 1533, 483, 1574),
                        _line(q_gold, 432, 1588, 505, 1621),
                    ]
                )
        rx1, ry1, rx2, ry2 = roi
        out: list[OcrLine] = []
        for line in lines:
            cx = (line.bbox[0] + line.bbox[2]) * 0.5
            cy = (line.bbox[1] + line.bbox[3]) * 0.5
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                out.append(
                    OcrLine(
                        text=line.text,
                        confidence=line.confidence,
                        bbox=(
                            int(line.bbox[0] - rx1),
                            int(line.bbox[1] - ry1),
                            int(line.bbox[2] - rx1),
                            int(line.bbox[3] - ry1),
                        ),
                    )
                )
        return out

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        res = orig_click(x, y, **kwargs)
        if label.startswith("pet_breed:open_shortcut_"):
            state["screen"] = "panel"
        elif (x, y) == PET_CLAIM_CARD_SAFE_PT:
            state["claim_clicks"] = int(state.get("claim_clicks", 0)) + 1
            state["has_claimable"] = False
            state["screen"] = "congrats"
        elif "dismiss" in label:
            state["screen"] = "panel"
        elif 780.0 <= y <= 968.0:
            for spec in PET_SLOT_SPECS:
                sx1, _sy1, sx2, _sy2 = spec["roi"]
                if sx1 <= x <= sx2:
                    state["selected_slot"] = int(spec["index"])
                    break
        elif 985.0 <= y <= 1065.0:
            for sp, tx1, tx2 in tab_hitboxes:
                if tx1 <= x <= tx2:
                    state["species"] = sp
                    break
        elif 1110.0 <= y <= 1250.0:
            for q_code, cx1, cx2 in card_hitboxes:
                if cx1 <= x <= cx2:
                    state["quality"] = q_code
                    break
        elif (x, y) == PET_START_BREED_SAFE_PT:
            sel_idx = int(state["selected_slot"]) - 1
            if state["slots"][sel_idx] == "empty":
                sp = str(state["species"])
                q_code = str(state["quality"])
                _, q_need, _, _, q_dur_s = q_meta[q_code]
                state["slots"][sel_idx] = "breeding"
                state["slot_rems"][sel_idx] = q_dur_s
                state["stocks"][sp][q_code] = max(
                    0, int(state["stocks"][sp].get(q_code, 0)) - q_need
                )
        elif label.startswith("pet_breed:withdraw_red_back_"):
            state["screen"] = "hud"
        return res

    h.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    return mod, task, h


def test_pet_disabled_master_switch_is_never_overridden_by_weekly_event() -> None:
    """当 island.pet.enabled=False 时，即使周二活动窗口内开启周活动也绝不越权拉起。"""
    tue_ms = _shanghai_ms(2026, 12, 29, 10, 0)  # 2026-12-29 is Tuesday
    cfg = _make_cfg(pet_enabled=False, weekly_enabled=True, weekly_pet_enabled=True)
    task = IslandPetBreedTask()
    elig = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key=format_shanghai_day(tue_ms),
            now_ms=tue_ms,
            desired_config=cfg,
            runtime_state={},
            daily_ledger={},
        )
    )
    assert elig.status is TaskEligibilityStatus.DISABLED
    assert (
        IslandPetBreedModule().resolve_next_wakeup(
            WakeupQueryView(now_ms=tue_ms, runtime_state={}, desired_config=cfg)
        )
        is None
    )


def test_non_tuesday_daily_breed_disabled_zero_click_suppression(tmp_path: Path) -> None:
    """非周二且关闭 dailyBreed 时，即使存在可领取角标也严格零点击抑制，并精准对齐下周二起点。"""
    _store, acc_id, sink = _create_account_and_sink(tmp_path, "non_tue_no_daily")
    wed_ms = _shanghai_ms(2026, 12, 30, 10, 0)  # Wednesday
    expected_next_tue = _shanghai_ms(2027, 1, 5, 8, 30)  # Next Tuesday 08:30
    cfg = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=True,
        daily_breed=False,
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:30", "end": "22:00"},
    )

    task = IslandPetBreedTask()
    elig = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(wed_ms),
            now_ms=wed_ms,
            desired_config=cfg,
            runtime_state={},
            daily_ledger={},
        )
    )
    assert elig.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig.wake_at_ms == expected_next_tue
    assert elig.persistent_schedule is True
    cand_wed = IslandPetBreedModule().resolve_next_wakeup(
        WakeupQueryView(now_ms=wed_ms, runtime_state={}, desired_config=cfg)
    )
    assert cand_wed is not None and cand_wed.wake_at_ms == expected_next_tue

    # 即使直接调用 enter/execute（含可领取绿勾）也绝不产生任何点击
    state: dict[str, Any] = {
        "screen": "hud",
        "has_claimable": True,
        "slots": ["empty", "empty", "locked"],
        "slot_rems": [None, None, None],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "BLUE",
        "stocks": {
            "声波海豚": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1000},
            "机械章鱼": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1000},
        },
    }
    _mod, task2, h = _build_interactive_pet_harness(
        cfg=cfg, now_ms=wed_ms, account_id=acc_id, sink=sink, state=state
    )
    entry = asyncio.run(task2.enter(h.ctx))
    assert entry.verified is True
    draft = asyncio.run(task2.execute(h.ctx, entry=entry))
    assert draft.wake_at_ms == expected_next_tue
    assert draft.verified_noop is True
    assert len(h.bundle.raw_input.clicks) == 0


def test_non_tuesday_never_clicks_claim_and_breeds_only_one_blue_with_restart_recovery(
    tmp_path: Path,
) -> None:
    """非周二有可领取且有 2 个空槽 + dailyBreed 未完成：严禁点击「可领取」、仅养 1 只最低品质蓝海兽、落盘后重启零点击休眠至次日。"""
    store, acc_id, sink = _create_account_and_sink(tmp_path, "non_tue_daily_one_blue")
    wed_ms = _shanghai_ms(2026, 12, 30, 10, 0)  # Wednesday 10:00
    expected_thu_midnight = _shanghai_ms(2026, 12, 31, 0, 0, 5)
    cfg = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=True,
        daily_breed=True,
        breed_species=["声波海豚", "机械章鱼"],
        breed_min_quality="传说",
        quality_order="desc",
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
    )
    state: dict[str, Any] = {
        "screen": "hud",
        "has_claimable": True,
        "slots": ["empty", "empty", "locked"],
        "slot_rems": [None, None, None],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "ORANGE",
        "stocks": {
            "声波海豚": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1200},
            "机械章鱼": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1200},
        },
    }
    _mod, task, h = _build_interactive_pet_harness(
        cfg=cfg, now_ms=wed_ms, account_id=acc_id, sink=sink, state=state
    )

    # 1. 执行前可运行（为了完成今日每日养一只）
    elig_before = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(wed_ms),
            now_ms=wed_ms,
            desired_config=cfg,
            runtime_state={},
            daily_ledger={},
        )
    )
    assert elig_before.status is TaskEligibilityStatus.RUNNABLE

    # 2. 进场并执行
    entry = asyncio.run(task.enter(h.ctx))
    assert entry.verified is True
    draft = asyncio.run(task.execute(h.ctx, entry=entry))
    assert draft.status.value == "completed"
    assert draft.claimed_made_progress is True

    # 红线：绝对不能点击「可领取」
    assert state.get("claim_clicks", 0) == 0
    assert state["has_claimable"] is True
    assert not any(
        (c.x, c.y) == PET_CLAIM_CARD_SAFE_PT for c in h.bundle.raw_input.clicks
    )

    # 仅养 1 只最低品质蓝海兽（不填第 2 个空槽、不升档紫/橙）
    res = h.ctx.get_module_output("island.pet.breed:breed")
    assert isinstance(res, PetBreedResult)
    assert res.claimed_count == 0
    assert res.bred_count == 1
    assert res.daily_breed_done is True
    assert res.daily_breed_triggered is True
    assert len(res.bred_entries) == 1
    assert res.bred_entries[0]["qualityCode"] == "BLUE"
    assert state["slots"] == ["breeding", "empty", "locked"]

    # 非周二不累加周活动估算积分
    score_rec = read_weekly_score_record(
        "pet", day_key=format_shanghai_day(wed_ms), ctx=h.ctx
    )
    assert score_rec.estimated_score == 0

    # 完成后精准休眠至 min(次日 00:00:05, 下周二 08:00) == 次日 00:00:05
    assert res.next_due_at_ms == expected_thu_midnight

    # 3. 模拟进程重启（空 runtime_state，仅从 SQLite 恢复 daily_ledger）
    wed_later_ms = _shanghai_ms(2026, 12, 30, 15, 0)
    restarted_ledger = asyncio.run(
        sink.get_daily_ledger(
            acc_id, day_key=format_shanghai_day(wed_later_ms), now_ms=wed_later_ms
        )
    )
    assert restarted_ledger["moduleStates"][PET_BREED_MODULE_ID]["dailyBreedDone"] is True

    elig_after_restart = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(wed_later_ms),
            now_ms=wed_later_ms,
            desired_config=cfg,
            runtime_state={},  # 重启后内存快照丢失，仅凭 SQLite daily_ledger 恢复
            daily_ledger=restarted_ledger,
        )
    )
    assert elig_after_restart.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_after_restart.wake_at_ms == expected_thu_midnight

    # IslandPetBreedModule.resolve_next_wakeup 在重启上下文中也精确给出次日 00:00:05
    restart_cycle = CycleContext(
        account_id=acc_id,
        epoch="restart-ep",
        day_key=format_shanghai_day(wed_later_ms),
        desired_config=cfg,
        projection=None,
        runtime_state={},
        sink=sink,
        daily_ledger=restarted_ledger,
        now_ms_override=wed_later_ms,
    )
    cand_restart = IslandPetBreedModule().resolve_next_wakeup(
        WakeupQueryView.from_context(
            restart_cycle,
            now_ms=wed_later_ms,
            runtime_state={},
            desired_config=cfg,
        )
    )
    assert cand_restart is not None and cand_restart.wake_at_ms == expected_thu_midnight


def test_non_tuesday_all_slots_occupied_skips_claim_and_breed_with_min_wake(
    tmp_path: Path,
) -> None:
    """非周二无已解锁空槽（全在培育中）且有可领取：严禁点「可领取」与「培育」，多等待源取 min 休眠。"""
    _store, acc_id, sink = _create_account_and_sink(tmp_path, "non_tue_full_slots")
    cfg = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=True,
        daily_breed=True,
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
    )

    # 场景 A：2 个槽都在培育 36h 橙兽（明天之后才熟）-> 精准休眠至次日 00:00:05
    wed_ms = _shanghai_ms(2026, 12, 30, 10, 0)
    expected_thu_midnight = _shanghai_ms(2026, 12, 31, 0, 0, 5)
    state_long: dict[str, Any] = {
        "screen": "hud",
        "has_claimable": True,
        "slots": ["breeding", "breeding", "locked"],
        "slot_rems": [129_600, 129_600, None],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "BLUE",
        "stocks": {
            "声波海豚": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1200},
            "机械章鱼": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1200},
        },
    }
    _mod, task_a, h_a = _build_interactive_pet_harness(
        cfg=cfg, now_ms=wed_ms, account_id=acc_id, sink=sink, state=state_long
    )
    entry_a = asyncio.run(task_a.enter(h_a.ctx))
    assert entry_a.verified is True
    draft_a = asyncio.run(task_a.execute(h_a.ctx, entry=entry_a))
    assert draft_a.status.value == "waiting_schedule"
    assert draft_a.verified_noop is True
    assert draft_a.wake_at_ms == expected_thu_midnight
    assert state_long.get("claim_clicks", 0) == 0
    assert not any(
        (c.x, c.y) in (PET_CLAIM_CARD_SAFE_PT, PET_START_BREED_SAFE_PT)
        for c in h_a.bundle.raw_input.clicks
    )

    # 场景 B：槽 1 还剩 10 分钟成熟，但非周二抑制态严禁点击「可领取」，成熟不会腾出空槽 -> 绝不按 10 分钟唤醒，直接对齐次日/周二
    state_short: dict[str, Any] = {
        "screen": "hud",
        "has_claimable": True,
        "slots": ["breeding", "breeding", "locked"],
        "slot_rems": [600, 43_200, None],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "BLUE",
        "stocks": {
            "声波海豚": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1200},
            "机械章鱼": {"BLUE": 500, "PURPLE": 500, "ORANGE": 1200},
        },
    }
    _mod, task_b, h_b = _build_interactive_pet_harness(
        cfg=cfg, now_ms=wed_ms, account_id=acc_id, sink=sink, state=state_short
    )
    entry_b = asyncio.run(task_b.enter(h_b.ctx))
    assert entry_b.verified is True
    draft_b = asyncio.run(task_b.execute(h_b.ctx, entry=entry_b))
    assert draft_b.status.value == "waiting_schedule"
    assert draft_b.wake_at_ms == expected_thu_midnight
    assert state_short.get("claim_clicks", 0) == 0
    assert not any(
        (c.x, c.y) in (PET_CLAIM_CARD_SAFE_PT, PET_START_BREED_SAFE_PT)
        for c in h_b.bundle.raw_input.clicks
    )


def test_tuesday_active_window_claims_breeds_by_quality_order_and_cuts_back_on_score_target(
    tmp_path: Path,
) -> None:
    """周二窗口内放行领取与按 qualityOrder=desc 培育橙海兽，达 16,000 分后立刻切回抑制态、不填剩余空槽且重启后仍抑制。"""
    _store, acc_id, sink = _create_account_and_sink(tmp_path, "tue_score_brake")
    tue_ms = _shanghai_ms(2026, 12, 29, 10, 0)  # Tuesday 10:00
    expected_wed_midnight = _shanghai_ms(2026, 12, 30, 0, 0, 5)
    expected_next_tue = _shanghai_ms(2027, 1, 5, 8, 0)

    cfg = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=True,
        daily_breed=True,
        breed_species=["声波海豚", "机械章鱼"],
        breed_min_quality="传说",
        quality_order="desc",
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
        stop_condition="score",
        score_target="16000",
    )
    state: dict[str, Any] = {
        "screen": "hud",
        "has_claimable": True,
        "slots": ["empty", "empty", "locked"],
        "slot_rems": [None, None, None],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "BLUE",
        "stocks": {
            "声波海豚": {"BLUE": 500, "PURPLE": 600, "ORANGE": 1800},
            "机械章鱼": {"BLUE": 500, "PURPLE": 600, "ORANGE": 1800},
        },
    }
    _mod, task, h = _build_interactive_pet_harness(
        cfg=cfg, now_ms=tue_ms, account_id=acc_id, sink=sink, state=state
    )

    entry = asyncio.run(task.enter(h.ctx))
    assert entry.verified is True
    draft = asyncio.run(task.execute(h.ctx, entry=entry))
    assert draft.status.value == "completed"
    assert draft.claimed_made_progress is True

    # 周二窗口内正常点击「可领取」
    assert state.get("claim_clicks", 0) == 1
    assert state["has_claimable"] is False

    # 仅培育 1 只传说海兽即达 16,000 分并立刻刹车，第 2 个空槽保持空闲不浪费高阶基因
    res = h.ctx.get_module_output("island.pet.breed:breed")
    assert isinstance(res, PetBreedResult)
    assert res.claimed_count == 1
    assert res.bred_count == 1
    assert res.bred_entries[0]["qualityCode"] == "ORANGE"
    assert res.weekly_score_delta == 16_000
    assert res.weekly_suppressed is True
    assert state["slots"] == ["breeding", "empty", "locked"]
    assert res.daily_breed_done is True
    assert res.next_due_at_ms == expected_wed_midnight

    # 任务事件摘要标注周活动估算积分
    ev = task.build_event(h.ctx, draft)
    assert ev is not None
    assert "估算积分" in ev.desc
    assert ev.meta["weeklyScoreDelta"] == 16_000
    assert ev.meta["weeklyScoreSource"] == "estimated"

    # SQLite 当日台账已持久化 16,000 估算积分
    tue_later_ms = _shanghai_ms(2026, 12, 29, 15, 0)
    persisted_ledger = asyncio.run(
        sink.get_daily_ledger(
            acc_id, day_key=format_shanghai_day(tue_later_ms), now_ms=tue_later_ms
        )
    )
    assert persisted_ledger["moduleStates"][WEEKLY_LEDGER_MODULE_ID]["pet"]["estimatedScore"] == 16_000

    # 当日剩余时段即使重启（runtime_state={}）且又有新可领取海兽，也立刻零点击抑制、严禁点击「可领取」
    elig_later = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(tue_later_ms),
            now_ms=tue_later_ms,
            desired_config=cfg,
            runtime_state={},
            daily_ledger=persisted_ledger,
        )
    )
    assert elig_later.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_later.reason == "weekly_pet_score_reached"
    assert elig_later.wake_at_ms == expected_wed_midnight

    # 若关闭 dailyBreed，达标后直接对齐下周二起点
    cfg_no_daily = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=True,
        daily_breed=False,
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
        stop_condition="score",
        score_target="16000",
    )
    elig_no_daily = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(tue_later_ms),
            now_ms=tue_later_ms,
            desired_config=cfg_no_daily,
            runtime_state={},
            daily_ledger=persisted_ledger,
        )
    )
    assert elig_no_daily.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_no_daily.wake_at_ms == expected_next_tue

    # 二次兜底：直接调 enter/execute（即使面板有可领取）也是 0 点击
    state_later = dict(state)
    state_later["screen"] = "hud"
    state_later["has_claimable"] = True
    state_later["claim_clicks"] = 0
    _mod2, task2, h2 = _build_interactive_pet_harness(
        cfg=cfg,
        now_ms=tue_later_ms,
        account_id=acc_id,
        sink=sink,
        state=state_later,
        runtime_state={},
        daily_ledger=persisted_ledger,
    )
    entry2 = asyncio.run(task2.enter(h2.ctx))
    assert entry2.verified is True
    draft2 = asyncio.run(task2.execute(h2.ctx, entry=entry2))
    assert draft2.verified_noop is True
    assert draft2.wake_at_ms == expected_wed_midnight
    assert len(h2.bundle.raw_input.clicks) == 0


def test_tuesday_stop_condition_time_fills_all_empty_slots_and_after_window_suppresses(
    tmp_path: Path,
) -> None:
    """周二按时间段（stopCondition=time, qualityOrder=asc）可填满多空槽并累计估算积分；越窗后立即恢复抑制。"""
    _store, acc_id, sink = _create_account_and_sink(tmp_path, "tue_time_mode")
    tue_ms = _shanghai_ms(2026, 12, 29, 10, 0)
    cfg = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=True,
        daily_breed=False,
        breed_species=["声波海豚", "机械章鱼"],
        breed_min_quality="传说",
        quality_order="asc",
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
        stop_condition="time",
    )
    state: dict[str, Any] = {
        "screen": "hud",
        "has_claimable": False,
        "slots": ["empty", "empty", "locked"],
        "slot_rems": [None, None, None],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "ORANGE",
        "stocks": {
            "声波海豚": {"BLUE": 500, "PURPLE": 600, "ORANGE": 1800},
            "机械章鱼": {"BLUE": 500, "PURPLE": 600, "ORANGE": 1800},
        },
    }
    _mod, task, h = _build_interactive_pet_harness(
        cfg=cfg, now_ms=tue_ms, account_id=acc_id, sink=sink, state=state
    )
    entry = asyncio.run(task.enter(h.ctx))
    assert entry.verified is True
    draft = asyncio.run(task.execute(h.ctx, entry=entry))
    assert draft.status.value == "completed"

    res = h.ctx.get_module_output("island.pet.breed:breed")
    assert isinstance(res, PetBreedResult)
    assert res.bred_count == 2
    assert [e["qualityCode"] for e in res.bred_entries] == ["BLUE", "BLUE"]
    assert res.weekly_score_delta == 200
    assert state["slots"] == ["breeding", "breeding", "locked"]

    # 越出周二 22:00 窗口后立即切回抑制态并对齐下周二 08:00
    tue_after_ms = _shanghai_ms(2026, 12, 29, 22, 5)
    elig_after = task.evaluate_eligibility(
        EligibilityView(
            account_id=acc_id,
            day_key=format_shanghai_day(tue_after_ms),
            now_ms=tue_after_ms,
            desired_config=cfg,
            runtime_state={},
            daily_ledger={},
        )
    )
    assert elig_after.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_after.reason == "weekly_pet_after_window"
    assert elig_after.wake_at_ms == _shanghai_ms(2027, 1, 5, 8, 0)


def test_config_hot_reload_and_multi_wait_source_min_wake() -> None:
    """配置热更新自动唤醒、关闭门控/开启 dailyBreed 立即解除旧对齐冷却，以及多等待源严格取 min。"""
    mod = IslandPetBreedModule()
    task = mod.units[0]
    assert isinstance(task, IslandPetBreedTask)
    reg = ModuleRegistry([mod])

    # 1. 所有 activity.weekly.pet.* 与 activity.weekly.enabled 均触发热更新定位至 island.pet.breed:breed
    base_cfg = _make_cfg(weekly_enabled=True, weekly_pet_enabled=True)
    for mutated in (
        _make_cfg(weekly_enabled=False, weekly_pet_enabled=True),
        _make_cfg(weekly_enabled=True, weekly_pet_enabled=False),
        _make_cfg(quality_order="asc"),
        _make_cfg(time_range={"start": "09:00", "end": "21:00"}),
        _make_cfg(stop_condition="time"),
        _make_cfg(score_target="20000"),
        _make_cfg(score_target="custom", custom_score=5000),
    ):
        changed = detect_changed_task_targets(base_cfg, mutated, registry=reg)
        assert PET_BREED_TASK_ID in changed

    # 1b. 扁平调度器热更新：周三关闭周活动总开关后，休眠中的海兽任务立刻转 READY
    wed_ms = _shanghai_ms(2026, 12, 30, 10, 0)
    next_tue = _shanghai_ms(2027, 1, 5, 8, 0)
    aligned_rt = {
        "cooldowns": {
            f"{PET_BREED_MODULE_ID}:{PET_BREED_COOLDOWN_KEY}": next_tue,
            f"{PET_BREED_MODULE_ID}:{PET_BREED_WEEKLY_ALIGNED_COOLDOWN_KEY}": next_tue,
        },
        "petBreedSnapshot": {
            "weeklyGatingAlignedDueAt": next_tue,
            "weeklyAlignedMode": "suppressed_idle",
        },
    }
    cfg_gated_no_daily = _make_cfg(weekly_enabled=True, weekly_pet_enabled=True, daily_breed=False)
    cfg_disabled_weekly = _make_cfg(weekly_enabled=False, daily_breed=False)
    scheduler = TaskScheduler(registry=reg)
    cycle_ctx = CycleContext(
        account_id=1,
        epoch="ep-pet-weekly-hot",
        desired_config=cfg_gated_no_daily,
        projection=None,  # type: ignore[arg-type]
        sink=None,  # type: ignore[arg-type]
        day_key=format_shanghai_day(wed_ms),
        daily_ledger={},
        runtime_state=dict(aligned_rt),
        clock_fn=lambda: wed_ms,
    )

    async def _run_hot_reload() -> None:
        await scheduler.hydrate(cycle_ctx)
        v1 = scheduler.get_task_view(PET_BREED_TASK_ID, now_ms=wed_ms)
        assert v1.state is TaskState.WAITING
        assert v1.wake_at_ms == next_tue

        await scheduler.apply_config_update(cycle_ctx, desired_config=cfg_disabled_weekly)
        v2 = scheduler.get_task_view(PET_BREED_TASK_ID, now_ms=wed_ms)
        assert v2.state is TaskState.READY

    asyncio.run(_run_hot_reload())

    # 2. 关闭周活动门控后，旧 weekly_aligned_due_at 冷却立即解除
    elig_unblocked = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key=format_shanghai_day(wed_ms),
            now_ms=wed_ms,
            desired_config=cfg_disabled_weekly,
            runtime_state=aligned_rt,
            daily_ledger={},
        )
    )
    pet_mod = IslandPetBreedModule()
    assert elig_unblocked.status is TaskEligibilityStatus.RUNNABLE
    assert (
        pet_mod.resolve_next_wakeup(
            WakeupQueryView(now_ms=wed_ms, runtime_state=aligned_rt, desired_config=cfg_disabled_weekly)
        )
        is None
    )

    # 3. 原本 suppressed_idle 休眠至下周二，周三临时开启 dailyBreed=True -> 立即解除休眠去养今日蓝海兽
    cfg_enable_daily = _make_cfg(weekly_enabled=True, weekly_pet_enabled=True, daily_breed=True)
    elig_daily_wakeup = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key=format_shanghai_day(wed_ms),
            now_ms=wed_ms,
            desired_config=cfg_enable_daily,
            runtime_state=aligned_rt,
            daily_ledger={},
        )
    )
    assert elig_daily_wakeup.status is TaskEligibilityStatus.RUNNABLE
    assert (
        pet_mod.resolve_next_wakeup(
            WakeupQueryView(now_ms=wed_ms, runtime_state=aligned_rt, desired_config=cfg_enable_daily)
        )
        is None
    )

    # 4. 周一完成 dailyBreed 且周二窗口起点为 00:00 -> min(次日 00:00:05, 周二 00:00:00) == 周二 00:00:00
    mon_ms = _shanghai_ms(2026, 12, 28, 10, 0)  # Monday
    tue_0000 = _shanghai_ms(2026, 12, 29, 0, 0, 0)
    cfg_mon = _make_cfg(
        daily_breed=True,
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "00:00", "end": "24:00"},
    )
    mon_done_ledger = {
        "dayKey": format_shanghai_day(mon_ms),
        "moduleStates": {
            PET_BREED_MODULE_ID: {
                "dailyBreedDate": format_shanghai_day(mon_ms),
                "dailyBreedDone": True,
            }
        },
    }
    elig_mon = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key=format_shanghai_day(mon_ms),
            now_ms=mon_ms,
            desired_config=cfg_mon,
            runtime_state={},
            daily_ledger=mon_done_ledger,
        )
    )
    assert elig_mon.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_mon.wake_at_ms == tue_0000

    # 5. 全局队列静止唤醒汇总取 min(...)
    pet_mon_cand = pet_mod.resolve_next_wakeup(
        WakeupQueryView(
            now_ms=mon_ms,
            runtime_state={},
            desired_config=cfg_mon,
            daily_ledger=mon_done_ledger,
        )
    )
    assert pet_mon_cand is not None and pet_mon_cand.wake_at_ms == tue_0000
    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=mon_ms + 24 * 3600 * 1000, source="factory_shortest"),
            pet_mon_cand,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == tue_0000
    assert winner.source == "pet_breed_due"


def test_pet_card_displays_weekly_gating_estimated_and_panel_truth_scores(
    tmp_path: Path,
) -> None:
    """海兽卡片清晰展示活动日门控态、估算积分与重启后的 dailyBreedDone，二期真值注入自动切换为「面板积分」。"""
    _store, acc_id, sink = _create_account_and_sink(tmp_path, "pet_card_weekly")

    # 1. 非周二抑制态（含 SQLite 重启恢复 dailyBreedDone=True）
    wed_ms = _shanghai_ms(2026, 12, 30, 14, 0)
    cfg_wed = _make_cfg(
        daily_breed=True,
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
    )
    wed_ledger = {
        "dayKey": format_shanghai_day(wed_ms),
        "moduleStates": {
            PET_BREED_MODULE_ID: {
                "dailyBreedDate": format_shanghai_day(wed_ms),
                "dailyBreedDone": True,
            }
        },
    }
    cycle_wed = CycleContext(
        account_id=acc_id,
        epoch="card-wed",
        day_key=format_shanghai_day(wed_ms),
        desired_config=cfg_wed,
        projection=None,  # type: ignore[arg-type]
        sink=sink,
        runtime_state={},
        daily_ledger=wed_ledger,
        now_ms_override=wed_ms,
    )
    card_wed = build_pet_breed_card(
        cycle_wed,
        module_id=PET_BREED_MODULE_ID,
        result=None,
        enabled=True,
        now_ms=wed_ms,
    )
    assert card_wed.card_name == PET_CARD_NAME
    assert card_wed.meta["dailyBreedDone"] is True
    assert card_wed.meta["weeklyGatingActive"] is True
    assert card_wed.meta["weeklyPhase"] == "non_event_day"
    assert card_wed.meta["weeklyScoreSource"] == "estimated"
    wed_stat_map = {s["label"]: s["value"] for s in card_wed.header_stats}
    assert wed_stat_map["活动日门控"] == "活动日抑制中"
    assert wed_stat_map["周活动估算积分"] == "0/16000"
    wed_kv_map = {k["label"]: k["value"] for k in card_wed.kv_list}
    assert "非周二" in wed_kv_map["活动日门控"]
    assert "估算积分" in wed_kv_map["周活动积分"]

    # 2. 周二达标态（16,000/16,000 估算积分）
    tue_ms = _shanghai_ms(2026, 12, 29, 10, 0)
    cfg_tue = _make_cfg(
        daily_breed=True,
        weekly_enabled=True,
        weekly_pet_enabled=True,
        stop_condition="score",
        score_target="16000",
    )
    cycle_tue = CycleContext(
        account_id=acc_id,
        epoch="card-tue",
        day_key=format_shanghai_day(tue_ms),
        desired_config=cfg_tue,
        projection=None,  # type: ignore[arg-type]
        sink=sink,
        runtime_state={},
        daily_ledger={},
        now_ms_override=tue_ms,
    )
    asyncio.run(
        record_weekly_estimated_score(
            cycle_tue, "pet", delta=16_000, now_ms=tue_ms, category="breed_ORANGE"
        )
    )
    card_est = build_pet_breed_card(
        cycle_tue,
        module_id=PET_BREED_MODULE_ID,
        result=None,
        enabled=True,
        now_ms=tue_ms,
    )
    assert card_est.meta["weeklyPhase"] == "score_reached"
    assert card_est.meta["weeklyScoreSource"] == "estimated"
    est_stat_map = {s["label"]: s["value"] for s in card_est.header_stats}
    assert est_stat_map["活动日门控"] == "周活动已达标"
    assert est_stat_map["周活动估算积分"] == "16000/16000"
    est_kv_map = {k["label"]: k["value"] for k in card_est.kv_list}
    assert "估算积分" in est_kv_map["周活动积分"]
    assert "已达标" in est_kv_map["周活动积分"]
    assert card_est.latest is not None
    assert "已达标" in card_est.latest["title"]

    # 3. 二期面板真值积分注入 -> 自动切换展示为「面板积分」
    asyncio.run(
        record_weekly_verified_score(
            cycle_tue, "pet", verified_score=20_000, now_ms=tue_ms + 60_000
        )
    )
    card_truth = build_pet_breed_card(
        cycle_tue,
        module_id=PET_BREED_MODULE_ID,
        result=None,
        enabled=True,
        now_ms=tue_ms + 60_000,
    )
    assert card_truth.meta["weeklyScoreSource"] == "panel_truth"
    assert card_truth.meta["weeklyScore"] == 20_000
    truth_stat_map = {s["label"]: s["value"] for s in card_truth.header_stats}
    assert truth_stat_map["周活动面板积分"] == "20000/16000"
    truth_kv_map = {k["label"]: k["value"] for k in card_truth.kv_list}
    assert "面板积分" in truth_kv_map["周活动积分"]


def test_tuesday_claim_preheld_orange_pet_scores_16000_and_brakes_without_new_breeding(
    tmp_path: Path,
) -> None:
    """Spec #3（#319 / ADR-0035）：前日预憋 1 只橙海兽（16,000 分），周二窗口领取后立即计入估算积分并达标刹车、跳过 Step 2 零新增培育；当日已计分开育海兽领取不重复双倍计分。"""
    _store, acc_id, sink = _create_account_and_sink(tmp_path, "tue_preheld_claim_brake")
    tue_ms = _shanghai_ms(2026, 12, 29, 10, 0)  # Tuesday 10:00
    expected_wed_midnight = _shanghai_ms(2026, 12, 30, 0, 0, 5)
    cfg = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=True,
        daily_breed=True,
        breed_species=["声波海豚", "机械章鱼"],
        breed_min_quality="传说",
        quality_order="desc",
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
        stop_condition="score",
        score_target="16000",
    )
    preheld_runtime_state: dict[str, Any] = {
        "petBreedSnapshot": {
            "pendingClaimPets": [
                {
                    "species": "声波海豚",
                    "qualityCode": "ORANGE",
                    "bredDate": "2026-12-28",
                    "scoredOnBreed": False,
                }
            ]
        }
    }
    state: dict[str, Any] = {
        "screen": "hud",
        "has_claimable": True,
        "slots": ["empty", "empty", "locked"],
        "slot_rems": [None, None, None],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "BLUE",
        "stocks": {
            "声波海豚": {"BLUE": 500, "PURPLE": 600, "ORANGE": 1800},
            "机械章鱼": {"BLUE": 500, "PURPLE": 600, "ORANGE": 1800},
        },
    }
    _mod, task, h = _build_interactive_pet_harness(
        cfg=cfg,
        now_ms=tue_ms,
        account_id=acc_id,
        sink=sink,
        state=state,
        runtime_state=preheld_runtime_state,
    )

    entry = asyncio.run(task.enter(h.ctx))
    assert entry.verified is True
    draft = asyncio.run(task.execute(h.ctx, entry=entry))
    assert draft.status.value == "completed"
    assert draft.claimed_made_progress is True

    # 领取预憋橙海兽 -> +16,000 分达标立即切回抑制态，跳过 Step 2 零新增培育
    res = h.ctx.get_module_output("island.pet.breed:breed")
    assert isinstance(res, PetBreedResult)
    assert res.claimed_count == 1
    assert res.bred_count == 0
    assert res.weekly_score_delta == 16_000
    assert res.weekly_suppressed is True
    assert state["slots"] == ["empty", "empty", "locked"]
    assert res.next_due_at_ms == expected_wed_midnight
    assert not any((c.x, c.y) == PET_START_BREED_SAFE_PT for c in h.bundle.raw_input.clicks)

    score_rec = read_weekly_score_record("pet", day_key=format_shanghai_day(tue_ms), ctx=h.ctx)
    assert score_rec.estimated_score == 16_000

    # 防重复双倍计分验证：当日周二已开育计分的紫海兽（scoredOnBreed=True）在同日领取时不得重复累加 +2,000
    _store2, acc_id2, sink2 = _create_account_and_sink(tmp_path, "tue_no_double_score")
    cfg_20k = _make_cfg(
        pet_enabled=True,
        pet_claim=True,
        pet_breed=False,
        daily_breed=False,
        weekly_enabled=True,
        weekly_pet_enabled=True,
        time_range={"start": "08:00", "end": "22:00"},
        stop_condition="score",
        score_target="20000",
    )
    same_day_rt = {
        "petBreedSnapshot": {
            "pendingClaimPets": [
                {
                    "species": "声波海豚",
                    "qualityCode": "PURPLE",
                    "bredDate": "2026-12-29",
                    "scoredOnBreed": True,
                }
            ]
        }
    }
    state2 = dict(state)
    state2["has_claimable"] = True
    state2["claim_clicks"] = 0
    _mod2, task2, h2 = _build_interactive_pet_harness(
        cfg=cfg_20k,
        now_ms=tue_ms,
        account_id=acc_id2,
        sink=sink2,
        state=state2,
        runtime_state=same_day_rt,
    )
    entry2 = asyncio.run(task2.enter(h2.ctx))
    assert entry2.verified is True
    asyncio.run(task2.execute(h2.ctx, entry=entry2))
    res2 = h2.ctx.get_module_output("island.pet.breed:breed")
    assert isinstance(res2, PetBreedResult)
    assert res2.claimed_count == 1
    assert res2.weekly_score_delta == 0
    assert read_weekly_score_record("pet", day_key="2026-12-29", ctx=h2.ctx).estimated_score == 0

