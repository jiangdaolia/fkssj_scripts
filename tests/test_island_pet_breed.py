"""海兽培育室一期自治任务、每日养一只账本、冷却持久化与卡片投射测试（#281）。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import EligibilityView, WithdrawReason
from backend.engine.modules.island._pet_breed_vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_FINISH_BUFFER_MS,
    PET_CLAIM_CARD_SAFE_PT,
    PET_SHORTCUT_PT,
    PET_START_BREED_SAFE_PT,
    PET_UNIVERSAL_CHECKBOX_PT,
    PetBreedPanelObservation,
    PetBreedResult,
    PetBreedSlotState,
)
from backend.engine.modules.island._pet_card import (
    PET_CARD_NAME,
    build_pet_breed_card,
)
from backend.engine.modules.island.pet_breed import (
    PET_BREED_MODULE_ID,
    IslandPetBreedModule,
    IslandPetBreedTask,
    is_pet_breed_enabled,
)
from backend.vision.ports import CapturedFrame, HudAnchorCheckResult, OcrLine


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
        "backend.engine.modules.island.pet_breed.observe_pet_breed_panel",
        _fake_observe,
    )
    monkeypatch.setattr(
        "backend.engine.modules.island.pet_breed._check_congrats_overlay",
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

    card = mod.build_card(ctx.as_legacy_cycle_context())
    assert card is not None
    assert card.card_name == PET_CARD_NAME
    assert card.latest is not None and card.latest["status"] == "ok"
    assert card.meta["dailyBreedDone"] is True

    # 规范撤退
    asyncio.run(task.withdraw(ctx, reason=WithdrawReason.COMPLETED))


def test_pet_breed_card_disabled_fallback() -> None:
    ctx, _, _ = _make_ctx(pet_cfg={"enabled": False})
    card = build_pet_breed_card(
        ctx.as_legacy_cycle_context(),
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
