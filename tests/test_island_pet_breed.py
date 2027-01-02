"""海兽培育室一期自治任务、每日养一只账本、冷却持久化与卡片投射测试（#281）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    TaskOutcomeStatus,
    WithdrawReason,
)
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.island.pet_breed.vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_FINISH_BUFFER_MS,
    PET_CLAIM_CARD_SAFE_PT,
    PET_SHORTCUT_PT,
    PET_SLOT_SPECS,
    PET_START_BREED_SAFE_PT,
    PET_UNIVERSAL_CHECKBOX_PT,
    PetBreedPanelObservation,
    PetBreedResult,
    PetBreedSlotState,
)
from backend.engine.modules.island.pet_breed.card import (
    PET_CARD_NAME,
    build_pet_breed_card,
)
from backend.engine.modules.island.pet_breed.state import (
    persist_pet_breed_state as _persist_pet_breed_state,
)
from backend.engine.modules.island.pet_breed import (
    PET_BREED_MODULE_ID,
    PET_BREED_TASK_ID,
    IslandPetBreedModule,
    IslandPetBreedTask,
    is_pet_breed_enabled,
)
from backend.vision.ports import CapturedFrame, HudAnchorCheckResult, OcrLine
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    ContractTestHarness,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
    synthesize_clean_hud_frame,
    synthesize_non_hud_frame,
)


class _FakeClock:
    def __init__(self, now_ms: int = 1_766_736_000_000) -> None:
        self._now_ms = now_ms

    def monotonic(self) -> float:
        return self._now_ms / 1000.0

    def now_ms(self) -> int:
        return self._now_ms

    def time_ms(self) -> int:
        return self._now_ms

    def sleep_interruptible(self, duration_s: float, *, interrupt_check: Any = None, slice_s: float = 0.05) -> None:
        _ = (duration_s, interrupt_check, slice_s)


class _FakeSink:
    def __init__(self) -> None:
        self.cooldown_calls: list[tuple[str, dict[str, int]]] = []
        self.daily_calls: list[tuple[int, str, dict[str, Any]]] = []

    async def update_module_cooldowns(
        self,
        account_id: int,
        module_id: str,
        cooldowns: dict[str, int],
        *,
        now_ms: int = 0,
        replace: bool = False,
    ) -> dict[str, int]:
        _ = (account_id, now_ms, replace)
        self.cooldown_calls.append((module_id, dict(cooldowns)))
        return dict(cooldowns)

    async def update_module_daily_state(
        self,
        account_id: int,
        module_id: str,
        payload: dict[str, Any],
        *,
        now_ms: int,
    ) -> None:
        _ = now_ms
        self.daily_calls.append((account_id, module_id, dict(payload)))

    async def get_runtime_state(self, account_id: int) -> dict[str, Any]:
        _ = account_id
        cds: dict[str, int] = {}
        for mod_id, patch in self.cooldown_calls:
            for k, v in patch.items():
                cds[f"{mod_id}:{k}"] = v
        return {"cooldowns": cds}


class _FakeInputDriver:
    def __init__(self, on_click: Any = None) -> None:
        self.clicks: list[tuple[float, float, str]] = []
        self._on_click = on_click

    def click(self, x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        _ = safe_radius_px
        self.clicks.append((float(x), float(y), str(label)))
        if self._on_click is not None:
            self._on_click(float(x), float(y), str(label))


def _make_blank_frame() -> CapturedFrame:
    return CapturedFrame(
        frame_bgr=np.zeros((1674, 894, 3), dtype=np.uint8),
        timestamp_s=1.0,
        frame_id="fake",
    )


def _make_ctx(
    *,
    pet_cfg: dict[str, Any],
    runtime_state: dict[str, Any] | None = None,
    sink: _FakeSink | None = None,
    now_ms: int = 1_766_736_000_000,
    on_click: Any = None,
    clean_hud_seq: list[bool] | None = None,
) -> tuple[TaskExecutionContext, _FakeInputDriver, _FakeSink]:
    sink_obj = sink or _FakeSink()
    driver = _FakeInputDriver(on_click=on_click)
    hud_flags = list(clean_hud_seq or [False, True])

    class _FakeVision:
        def check_clean_hud(self, frame_bgr: np.ndarray) -> HudAnchorCheckResult:
            _ = frame_bgr
            is_clean = hud_flags.pop(0) if hud_flags else True
            return HudAnchorCheckResult(
                is_clean_hud=is_clean,
                matched_anchors=(),
                missing_anchors=(),
                has_red_back_button=not is_clean,
                anchor_scores={},
            )

        def ocr_roi(self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **kwargs: Any) -> list[OcrLine]:
            _ = (frame_bgr, roi, kwargs)
            return []

    class _FakeWindow:
        def capture_frame(self) -> CapturedFrame:
            return _make_blank_frame()

    ports = SimpleNamespace(
        window=_FakeWindow(),
        vision=_FakeVision(),
        input_driver=driver,
        clock=_FakeClock(now_ms=now_ms),
    )
    desired = {"island": {"pet": pet_cfg}, "basic": {"reconnectInterval": 15}}
    cycle = CycleContext(
        account_id=2,
        epoch="test-epoch",
        day_key="2026-12-26",
        desired_config=desired,
        projection=SimpleNamespace(),
        runtime_state=dict(runtime_state or {}),
        ports=ports,
        sink=sink_obj,
        now_ms_override=now_ms,
    )
    ctx = TaskExecutionContext.from_cycle_context(cycle)
    return ctx, driver, sink_obj


def test_pet_breed_eligibility_switch_and_cooldown() -> None:
    task = IslandPetBreedTask()

    # 总开关关闭 -> disabled
    v_off = EligibilityView(
        account_id=2,
        day_key="2026-12-26",
        now_ms=10_000,
        desired_config={"island": {"pet": {"enabled": False, "claim": True}}},
        runtime_state={},
    )
    assert not is_pet_breed_enabled(v_off)
    assert task.evaluate_eligibility(v_off).status.value == "disabled"

    # 冷却未到期 -> waiting_schedule(persistent=True)
    v_cool = EligibilityView(
        account_id=2,
        day_key="2026-12-26",
        now_ms=10_000,
        desired_config={"island": {"pet": {"enabled": True, "claim": True}}},
        runtime_state={"cooldowns": {f"{PET_BREED_MODULE_ID}:{PET_BREED_COOLDOWN_KEY}": 50_000}},
    )
    elig = task.evaluate_eligibility(v_cool)
    assert elig.status.value == "waiting_schedule"
    assert elig.wake_at_ms == 50_000

    # 到期 -> runnable
    v_due = EligibilityView(
        account_id=2,
        day_key="2026-12-26",
        now_ms=50_000,
        desired_config={"island": {"pet": {"enabled": True, "dailyBreed": True, "claim": False, "breed": False}}},
        runtime_state={"cooldowns": {f"{PET_BREED_MODULE_ID}:{PET_BREED_COOLDOWN_KEY}": 50_000}},
    )
    assert is_pet_breed_enabled(v_due)
    assert task.evaluate_eligibility(v_due).status.value == "runnable"


def test_pet_breed_claim_and_daily_breed_and_cooldown_persistence(monkeypatch: Any) -> None:
    """验证完整闭环：进场 -> 领取可领取海兽 -> 每日养一只（含冷却落盘与每日账本）-> 规范撤退。"""
    now_ms = 1_766_736_000_000
    state: dict[str, Any] = {
        "has_claimable": True,
        "congrats": False,
        "slot1": "empty",
        "slot2": "breeding",
        "slot2_rem": 3600,
        "slot1_rem": None,
        "species": "声波海豚",
        "quality": "BLUE",
        "universal_checked": False,
    }

    def _on_click(x: float, y: float, label: str) -> None:
        if (x, y) == PET_CLAIM_CARD_SAFE_PT:
            state["congrats"] = True
            state["has_claimable"] = False
        elif "dismiss" in label:
            state["congrats"] = False
        elif (x, y) == PET_UNIVERSAL_CHECKBOX_PT:
            state["universal_checked"] = not state["universal_checked"]
        elif (x, y) == PET_START_BREED_SAFE_PT:
            state["slot1"] = "breeding"
            state["slot1_rem"] = 14_400

    def _fake_observe(ctx: Any, frame: Any) -> PetBreedPanelObservation:
        _ = (ctx, frame)
        if state["congrats"]:
            return PetBreedPanelObservation(is_pet_breed_panel=False)
        slots = (
            PetBreedSlotState(1, state["slot1"], state["slot1_rem"], (155.0, 868.0)),
            PetBreedSlotState(2, state["slot2"], state["slot2_rem"], (348.0, 868.0)),
            PetBreedSlotState(3, "locked", None, (541.0, 868.0)),
        )
        return PetBreedPanelObservation(
            is_pet_breed_panel=True,
            has_claimable=state["has_claimable"],
            view_mode="empty_slot" if state["slot1"] == "empty" else "breeding_slot",
            breed_level=16,
            breed_exp_current=400,
            breed_exp_total=2100,
            gold=1_656_000,
            slots=slots,
            visible_species_tabs={"声波海豚": (710.0, 1025.0)},
            active_species=state["species"],
            active_quality=state["quality"],
            material_name="稀有海豚基因",
            dedicated_stock=200,
            progress_stock=200,
            material_need=80,
            universal_stock=500,
            universal_checked=state["universal_checked"],
            gold_cost=4_000,
            duration_text="04:00:00",
            selected_remaining_s=state["slot1_rem"] if state["slot1"] == "breeding" else None,
        )

    monkeypatch.setattr(
        "backend.engine.modules.island.pet_breed.task.observe_pet_breed_panel",
        _fake_observe,
    )
    monkeypatch.setattr(
        "backend.engine.modules.island.pet_breed.task._check_congrats_overlay",
        lambda ctx, frame: bool(state["congrats"]),
    )

    ctx, driver, sink = _make_ctx(
        pet_cfg={
            "enabled": True,
            "claim": True,
            "breed": False,
            "dailyBreed": True,
            "breedSpecies": ["声波海豚"],
            "breedMinQuality": "史诗",
            "universal": False,
        },
        now_ms=now_ms,
        on_click=_on_click,
    )
    mod = IslandPetBreedModule()
    task = mod.units[0]
    assert isinstance(task, IslandPetBreedTask)

    entry = asyncio.run(task.enter(ctx))
    assert entry.verified is True
    assert driver.clicks[0][:2] == PET_SHORTCUT_PT

    draft = asyncio.run(task.execute(ctx))
    assert draft.status.value == "completed"
    assert draft.claimed_made_progress is True

    # 最短倒计时应取槽2的 3600s（而非槽1的 14400s），严格满足多等待源取 min
    expected_due = now_ms + 3600 * 1000 + PET_BREED_FINISH_BUFFER_MS
    assert sink.cooldown_calls == [(PET_BREED_MODULE_ID, {PET_BREED_COOLDOWN_KEY: expected_due})]
    assert len(sink.daily_calls) == 1
    assert sink.daily_calls[0][2]["dailyBreedDone"] is True
    assert sink.daily_calls[0][2]["lastBredSpecies"] == "声波海豚"

    # 事件与卡片验证
    ev = task.build_event(ctx, draft)
    assert ev is not None
    assert ev.module == PET_CARD_NAME
    assert "领取 1 次" in ev.title and "声波海豚" in ev.title and "每日养一只" in ev.title

    card = mod.build_card(ctx)
    assert card is not None
    assert card.card_name == PET_CARD_NAME
    assert card.latest is not None and card.latest["status"] == "ok"
    assert card.meta["dailyBreedDone"] is True

    # 规范撤退
    asyncio.run(task.withdraw(ctx, reason=WithdrawReason.COMPLETED))


def test_pet_breed_card_disabled_fallback() -> None:
    ctx, _, _ = _make_ctx(pet_cfg={"enabled": False})
    card = build_pet_breed_card(
        ctx,
        module_id=PET_BREED_MODULE_ID,
        result=None,
        enabled=False,
        now_ms=1_766_736_000_000,
    )
    assert card.card_name == PET_CARD_NAME
    assert card.latest is not None and card.latest["status"] == "idle"
    assert "未启用" in card.latest["title"]


def test_pet_breed_result_dataclass_sanity() -> None:
    r = PetBreedResult(verified=True, panel_state="idle", claimed_count=0, bred_count=0)
    assert r.verified and r.panel_state == "idle"


# ---------------------------------------------------------------------------
# ADR-0014 6 项离线契约测试矩阵与实仓 EngineSink 落盘回归
# ---------------------------------------------------------------------------


def _synthesize_pet_panel_frame(*, slot1_empty: bool) -> np.ndarray:
    img = synthesize_non_hud_frame(with_red_back=True)
    # 槽1：空闲白十字或培育中无白十字；槽2/槽3：暗色锁位
    if slot1_empty:
        sx1, sy1, sx2, sy2 = PET_SLOT_SPECS[0]["icon_roi"]
        img[sy1 + 25 : sy2 - 25, sx1 + 45 : sx2 - 45] = (250, 250, 250)
    for idx in (1, 2):
        lx1, ly1, lx2, ly2 = PET_SLOT_SPECS[idx]["icon_roi"]
        img[ly1:ly2, lx1:lx2] = (30, 30, 30)
    return img


def _build_pet_panel_ocr_lines(*, breeding: bool, species: str = "声波海豚") -> list[OcrLine]:
    short = species[-2:]
    lines = [
        OcrLine(text="海兽培育室 2级", confidence=1.0, bbox=(323, 625, 563, 665)),
        OcrLine(text="培育等级16", confidence=1.0, bbox=(75, 708, 235, 740)),
        OcrLine(text="320/2100", confidence=1.0, bbox=(413, 708, 543, 738)),
        OcrLine(text="165.60万", confidence=1.0, bbox=(185, 185, 280, 209)),
    ]
    if breeding:
        lines.extend(
            [
                OcrLine(text="03:36:24", confidence=1.0, bbox=(114, 934, 202, 958)),
                OcrLine(text="所需食物", confidence=1.0, bbox=(386, 1031, 508, 1064)),
                OcrLine(text="培育时间 03:36:24", confidence=1.0, bbox=(515, 1324, 773, 1355)),
                OcrLine(text="喂养TA", confidence=1.0, bbox=(369, 1547, 525, 1601)),
            ]
        )
    else:
        lines.extend(
            [
                OcrLine(text="装甲鳌蟹", confidence=1.0, bbox=(66, 1007, 199, 1042)),
                OcrLine(text="机械章鱼", confidence=1.0, bbox=(265, 1005, 413, 1047)),
                OcrLine(text="铁炮鲨鱼", confidence=1.0, bbox=(481, 1007, 612, 1041)),
                OcrLine(text="声波海豚", confidence=1.0, bbox=(685, 1006, 824, 1045)),
                OcrLine(text="2273/80", confidence=1.0, bbox=(223, 1202, 326, 1231)),
                OcrLine(text=f"稀有{short}基因", confidence=1.0, bbox=(206, 1338, 391, 1370)),
                OcrLine(text="2273", confidence=1.0, bbox=(134, 1392, 189, 1414)),
                OcrLine(text="2273/80", confidence=1.0, bbox=(386, 1389, 501, 1417)),
                OcrLine(text="1225", confidence=1.0, bbox=(743, 1360, 797, 1382)),
                OcrLine(text="04:00:00", confidence=1.0, bbox=(403, 1474, 537, 1510)),
                OcrLine(text="培育", confidence=1.0, bbox=(406, 1533, 483, 1574)),
                OcrLine(text="4000", confidence=1.0, bbox=(432, 1588, 505, 1621)),
            ]
        )
    return lines


def _build_pet_contract_harness(
    *,
    mode: str = "breed_normal",
    preempt_after_scan: bool = False,
    now_ms: int = 1_781_500_000_000,
) -> tuple[IslandPetBreedTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    mod = IslandPetBreedModule()
    unit = mod.units[0]
    assert isinstance(unit, IslandPetBreedTask)
    reg = ModuleRegistry([mod])
    preempt_flag = [False]
    cfg = {
        "island": {
            "pet": {
                "enabled": True,
                "claim": True,
                "breed": True,
                "breedSpecies": ["声波海豚", "机械章鱼"],
                "breedMinQuality": "稀有",
                "universal": False,
                "dailyBreed": False,
            }
        }
    }
    h = build_contract_offline_context(
        frames=[synthesize_clean_hud_frame()],
        registry=reg,
        desired_config=cfg,
        runtime_state={},
        start_wall_ms=now_ms,
        account_id=1,
        preempt_check_fn=(lambda: preempt_flag[0]) if preempt_after_scan else None,
    )

    state: dict[str, Any] = {
        "screen": "hud",
        "breeding": mode == "noop_breeding",
        "species": "装甲鳌蟹",
    }
    hud_img = synthesize_clean_hud_frame()
    panel_empty_img = _synthesize_pet_panel_frame(slot1_empty=True)
    panel_breed_img = _synthesize_pet_panel_frame(slot1_empty=False)
    orig_click = h.bundle.ports.input_driver.click

    def _capture() -> CapturedFrame:
        if state["screen"] == "hud":
            img = hud_img
        else:
            img = panel_breed_img if state["breeding"] else panel_empty_img
        return CapturedFrame(
            frame_bgr=img.copy(),
            timestamp_s=h.bundle.ports.clock.now_ms() / 1000.0,
            geometry=h.bundle.ports.window.locate_window(),
        )

    def _ocr_roi(
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **_kwargs: Any,
    ) -> list[OcrLine]:
        _ = frame_bgr
        if state["screen"] != "panel" or mode == "false_positive":
            return []
        lines = _build_pet_panel_ocr_lines(
            breeding=bool(state["breeding"]),
            species=str(state["species"]),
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
        elif label.startswith("pet_breed:scan_species_") or label.startswith(
            "pet_breed:select_species_"
        ):
            state["species"] = label.rsplit("_", 1)[-1]
            if preempt_after_scan:
                preempt_flag[0] = True
        elif label.startswith("pet_breed:start_"):
            state["breeding"] = True
        elif label.startswith("pet_breed:withdraw_red_back_"):
            state["screen"] = "hud"
        return res

    h.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    return unit, reg, h, state


def _build_pet_breed_scenario() -> TaskContractScenario:
    """构造 `island.pet.breed:breed` 的 ADR-0014 6 项离线契约测试矩阵场景。"""

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _state = _build_pet_contract_harness(mode="breed_normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=True,
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _state = _build_pet_contract_harness(mode="noop_breeding")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _state = _build_pet_contract_harness(mode="false_positive")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_pet_contract_harness(
            mode="breed_normal",
            preempt_after_scan=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_pet_contract_harness(mode="breed_normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=PET_BREED_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_pet_breed_6_item_contract_matrix(case_id: str) -> None:
    """`island.pet.breed:breed` 完整通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    scenario = _build_pet_breed_scenario()
    run_contract_matrix_case(scenario, case_id)


def test_pet_breed_persist_state_works_against_real_engine_sink(tmp_path: Path) -> None:
    """回归：实机 `EngineSink(StateStore)` 持久化海兽培育冷却与每日养一只账本绝不触发异常。"""
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "pet_sink.db")
    acc = store.create_account(
        nickname="海兽实仓落盘测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="pet_breed_test_01",
        sort_order=1,
        default_desired_config={"island": {"pet": {"enabled": True}}},
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
    )
    acc_id = int(acc["id"])
    sink = EngineSink(store)
    now_ms = 1_766_736_000_000
    due_ms = now_ms + 3_600_000

    cycle = CycleContext(
        account_id=acc_id,
        epoch="ep-pet-sink",
        day_key="2026-12-26",
        desired_config={"island": {"pet": {"enabled": True}}},
        projection=SimpleNamespace(),
        runtime_state={},
        ports=None,
        sink=sink,
        now_ms_override=now_ms,
    )
    ctx = TaskExecutionContext.from_cycle_context(cycle)

    asyncio.run(
        _persist_pet_breed_state(
            ctx,
            module_id=PET_BREED_MODULE_ID,
            next_due_at_ms=due_ms,
            now_ms=now_ms,
            snapshot_payload={"dailyBreedDate": "2026-12-26", "dailyBreedDone": True},
            daily_breed_done=True,
            last_bred_species="声波海豚",
        )
    )
    rt = asyncio.run(sink.get_runtime_state(acc_id))
    assert rt["cooldowns"][f"{PET_BREED_MODULE_ID}:{PET_BREED_COOLDOWN_KEY}"] == due_ms
    ds = asyncio.run(sink.get_module_daily_state(acc_id, PET_BREED_MODULE_ID, now_ms=now_ms))
    assert ds["dailyBreedDone"] is True
    assert ds["lastBredSpecies"] == "声波海豚"


def test_pet_breed_multi_wait_sources_take_min_when_empty_slot_unfilled(monkeypatch: Any) -> None:
    """回归（Rule 5）：槽1培育中 12h 且槽2空闲因缺料未育时，唤醒时刻须取 min(12h, retry=15m)=15m。"""
    now_ms = 1_766_736_000_000

    def _fake_observe(ctx: Any, frame: Any) -> PetBreedPanelObservation:
        _ = (ctx, frame)
        return PetBreedPanelObservation(
            is_pet_breed_panel=True,
            has_claimable=False,
            view_mode="empty_slot",
            gold=100_000,
            slots=(
                PetBreedSlotState(1, "breeding", 43_200, (155.0, 868.0)),
                PetBreedSlotState(2, "empty", None, (348.0, 868.0)),
                PetBreedSlotState(3, "locked", None, (541.0, 868.0)),
            ),
            visible_species_tabs={"声波海豚": (710.0, 1025.0)},
            active_species="声波海豚",
            active_quality="BLUE",
            dedicated_stock=10,
            progress_stock=10,
            material_need=80,
            universal_stock=0,
            universal_checked=False,
            gold_cost=4_000,
        )

    monkeypatch.setattr(
        "backend.engine.modules.island.pet_breed.task.observe_pet_breed_panel",
        _fake_observe,
    )
    ctx, _driver, sink = _make_ctx(
        pet_cfg={
            "enabled": True,
            "claim": True,
            "breed": True,
            "breedSpecies": ["声波海豚"],
            "breedMinQuality": "稀有",
            "universal": False,
        },
        now_ms=now_ms,
    )
    task = IslandPetBreedTask()
    asyncio.run(task.enter(ctx))
    draft = asyncio.run(task.execute(ctx))
    assert draft.status.value == "waiting_schedule"
    expected_retry_due = now_ms + 15 * 60 * 1000
    assert draft.wake_at_ms == expected_retry_due
    assert sink.cooldown_calls == [(PET_BREED_MODULE_ID, {PET_BREED_COOLDOWN_KEY: expected_retry_due})]


def test_pet_breed_aborts_when_selected_species_or_quality_mismatch(monkeypatch: Any) -> None:
    """回归（Spec）：切换品种/品质卡未生效（当前仍停留非目标品种或更高品质）时严禁点击培育按钮。"""
    now_ms = 1_766_736_000_000

    def _fake_observe(ctx: Any, frame: Any) -> PetBreedPanelObservation:
        _ = (ctx, frame)
        # 始终停留在装甲鳌蟹史诗档，同时卡面显示蓝档够料，模拟切换品种/品质卡点击被吞
        return PetBreedPanelObservation(
            is_pet_breed_panel=True,
            has_claimable=False,
            view_mode="empty_slot",
            gold=1_000_000,
            slots=(
                PetBreedSlotState(1, "empty", None, (155.0, 868.0)),
                PetBreedSlotState(2, "locked", None, (348.0, 868.0)),
                PetBreedSlotState(3, "locked", None, (541.0, 868.0)),
            ),
            visible_species_tabs={"声波海豚": (710.0, 1025.0), "装甲鳌蟹": (135.0, 1025.0)},
            active_species="装甲鳌蟹",
            active_quality="PURPLE",
            card_fractions={"BLUE": (200, 80, (275.0, 1175.0))},
            dedicated_stock=200,
            progress_stock=200,
            material_need=400,
            universal_stock=0,
            universal_checked=False,
            gold_cost=20_000,
        )

    monkeypatch.setattr(
        "backend.engine.modules.island.pet_breed.task.observe_pet_breed_panel",
        _fake_observe,
    )
    ctx, driver, _sink = _make_ctx(
        pet_cfg={
            "enabled": True,
            "claim": True,
            "breed": True,
            "breedSpecies": ["装甲鳌蟹"],
            "breedMinQuality": "稀有",
            "universal": False,
        },
        now_ms=now_ms,
    )
    task = IslandPetBreedTask()
    asyncio.run(task.enter(ctx))
    draft = asyncio.run(task.execute(ctx))
    assert draft.status.value == "waiting_schedule"
    assert not any((x, y) == PET_START_BREED_SAFE_PT for x, y, _ in driver.clicks)


def test_pet_breed_card_resets_cached_daily_breed_across_shanghai_midnight() -> None:
    """回归：跨 Asia/Shanghai 零点后缓存昨日 dailyBreedDone 自动归零，不误报今日已完成。"""
    ctx, _, _ = _make_ctx(
        pet_cfg={"enabled": True, "dailyBreed": True},
        runtime_state={
            "petBreedSnapshot": {
                "dailyBreedDate": "2026-12-25",
                "dailyBreedDone": True,
            }
        },
        now_ms=1_798_243_200_000,  # 2026-12-26 08:00:00+08:00
    )
    card = build_pet_breed_card(
        ctx,
        module_id=PET_BREED_MODULE_ID,
        result=None,
        enabled=True,
        now_ms=1_798_243_200_000,
    )
    assert card.meta["dailyBreedDone"] is False


def test_pet_breed_fills_all_three_slots_by_clicking_real_tab_hitboxes() -> None:
    """回归：3 槽均空、轮换 4 品种时，点击坐标按真实屏幕热区路由，必须连续育满 3 槽（不再因坐标右偏只养 1 只）。"""
    now_ms = 1_766_736_000_000
    tab_hitboxes: tuple[tuple[str, float, float], ...] = (
        ("装甲鳌蟹", 35.0, 245.0),
        ("机械章鱼", 245.0, 447.0),
        ("铁炮鲨鱼", 447.0, 650.0),
        ("声波海豚", 650.0, 860.0),
    )
    stocks: dict[str, int] = {
        "声波海豚": 1800,
        "机械章鱼": 1400,
        "铁炮鲨鱼": 900,
        "装甲鳌蟹": 0,
    }
    state: dict[str, Any] = {
        "slots": ["empty", "empty", "empty"],
        "selected_slot": 1,
        "species": "声波海豚",
        "quality": "BLUE",
    }

    def _on_click(x: float, y: float, label: str) -> None:
        if 780.0 <= y <= 968.0:
            for spec in PET_SLOT_SPECS:
                sx1, _sy1, sx2, _sy2 = spec["roi"]
                if sx1 <= x <= sx2:
                    state["selected_slot"] = int(spec["index"])
                    return
        elif 985.0 <= y <= 1065.0:
            for sp, tx1, tx2 in tab_hitboxes:
                if tx1 <= x <= tx2:
                    state["species"] = sp
                    return
        elif (x, y) == PET_START_BREED_SAFE_PT:
            idx = int(state["selected_slot"]) - 1
            if state["slots"][idx] == "empty":
                state["slots"][idx] = "breeding"
                stocks[state["species"]] = max(0, stocks[state["species"]] - 80)

    def _build_frame() -> CapturedFrame:
        img = synthesize_non_hud_frame(with_red_back=True)
        for spec in PET_SLOT_SPECS:
            idx = int(spec["index"]) - 1
            if state["slots"][idx] == "empty":
                sx1, sy1, sx2, sy2 = spec["icon_roi"]
                img[sy1 + 25 : sy2 - 25, sx1 + 45 : sx2 - 45] = (250, 250, 250)
        return CapturedFrame(frame_bgr=img, timestamp_s=1.0, frame_id="multi_slot")

    def _ocr_roi(frame_bgr: np.ndarray, roi: tuple[int, int, int, int], **_kw: Any) -> list[OcrLine]:
        _ = frame_bgr
        sel_idx = int(state["selected_slot"]) - 1
        breeding_view = state["slots"][sel_idx] == "breeding"
        sp = str(state["species"])
        short = sp[-2:]
        stock = stocks[sp]
        lines = [
            OcrLine("海兽培育室 2级", 1.0, (323, 625, 563, 665)),
            OcrLine("培育等级17", 1.0, (75, 708, 235, 740)),
            OcrLine("860/2100", 1.0, (413, 708, 543, 738)),
            OcrLine("193.05万", 1.0, (185, 185, 280, 209)),
        ]
        for spec in PET_SLOT_SPECS:
            idx = int(spec["index"]) - 1
            if state["slots"][idx] == "breeding":
                tx1, ty1, tx2, ty2 = spec["timer_roi"]
                lines.append(OcrLine("04:00:00", 1.0, (tx1 + 20, ty1 + 8, tx2 - 20, ty2 - 8)))
        if breeding_view:
            lines.extend(
                [
                    OcrLine("所需食物", 1.0, (386, 1031, 508, 1064)),
                    OcrLine("培育时间 04:00:00", 1.0, (515, 1324, 773, 1355)),
                    OcrLine("喂养TA", 1.0, (369, 1547, 525, 1601)),
                ]
            )
        else:
            lines.extend(
                [
                    OcrLine("装甲鳌蟹", 1.0, (65, 1007, 201, 1043)),
                    OcrLine("机械章鱼", 1.0, (273, 1007, 407, 1043)),
                    OcrLine("铁炮鲨鱼", 1.0, (480, 1007, 616, 1043)),
                    OcrLine("声波海豚", 1.0, (682, 1007, 830, 1045)),
                    OcrLine(f"{stock}/80", 1.0, (220, 1200, 325, 1233)),
                    OcrLine("166/400", 1.0, (406, 1200, 492, 1233)),
                    OcrLine("110/800", 1.0, (549, 1196, 663, 1234)),
                    OcrLine(f"稀有{short}基因", 1.0, (206, 1338, 391, 1370)),
                    OcrLine(str(stock), 1.0, (134, 1392, 189, 1414)),
                    OcrLine(f"{stock}/80", 1.0, (386, 1389, 501, 1417)),
                    OcrLine("04:00:00", 1.0, (403, 1474, 537, 1510)),
                    OcrLine("培育", 1.0, (406, 1533, 483, 1574)),
                    OcrLine("4000", 1.0, (432, 1588, 505, 1621)),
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

    ctx, _driver, _sink = _make_ctx(
        pet_cfg={
            "enabled": True,
            "claim": True,
            "breed": True,
            "dailyBreed": True,
            "breedSpecies": ["声波海豚", "机械章鱼", "铁炮鲨鱼", "装甲鳌蟹"],
            "breedMinQuality": "PURPLE",
            "universal": False,
        },
        now_ms=now_ms,
        on_click=_on_click,
    )
    ctx.ports.window.capture_frame = _build_frame  # type: ignore[attr-defined]
    ctx.ports.vision.ocr_roi = _ocr_roi  # type: ignore[attr-defined]

    task = IslandPetBreedTask()
    entry = asyncio.run(task.enter(ctx))
    assert entry.verified is True
    draft = asyncio.run(task.execute(ctx))
    assert draft.status.value == "completed"
    assert state["slots"] == ["breeding", "breeding", "breeding"]
    res = ctx.get_module_output("island.pet.breed:breed")
    assert isinstance(res, PetBreedResult)
    assert res.bred_count == 3
    assert [e["species"] for e in res.bred_entries] == ["声波海豚", "机械章鱼", "铁炮鲨鱼"]
