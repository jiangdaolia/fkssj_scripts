"""装备厂自动领取与自动打造（`island.equip:forge`）单元、合成帧、实机夹具与编排回归测试。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import (
    EligibilityView,
    FinishScope,
    TaskOutcomeStatus,
    WithdrawReason,
)
from backend.engine.core.registry import ModuleRegistry, build_default_module_registry
from backend.engine.modules.island._equip_card import (
    EQUIP_CARD_NAME,
    EQUIP_RUNTIME_SNAPSHOT_KEY,
    build_equip_card,
)
from backend.engine.modules.island._equip_vision import (
    EQUIP_COOLDOWN_KEY,
    EQUIP_FORGE_FINISH_BUFFER_MS,
    EQUIP_SHORTCUT_BADGE_ROI,
    EQUIP_START_FORGE_SAFE_PT,
    EQUIP_UNIVERSAL_CHECKBOX_ROI,
    EquipForgeResult,
    EquipMaterialSlot,
    choose_equip_forge_candidate,
    has_equip_shortcut_ready_badge,
    is_universal_checkbox_checked,
    parse_equip_countdown_s,
    parse_equip_gold,
    parse_equip_material_label,
)
from backend.engine.modules.island.equip import (
    EQUIP_FORGE_TASK_ID,
    EQUIP_MODULE_ID,
    IslandEquipForgeTask,
    IslandEquipModule,
)
from backend.engine.real_engine import RealSchedulerConfig
from backend.engine.three_module_loop import (
    compute_shortest_production_wake_at_ms,
    resolve_earliest_equip_due_ms,
)
from backend.vision.calibration import DEFAULT_FORBIDDEN_CLICK_ZONES
from backend.vision.ports import (
    CapturedFrame,
    HudAnchorCheckResult,
    OcrLine,
)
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
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)


def _find_equip_fixture_dir() -> Path | None:
    for root in (REPO_ROOT / FIXTURE_RELATIVE_DIR, _git_common_dir_fixture_root()):
        if root is None:
            continue
        candidate = root / "equip_factory_live"
        if candidate.is_dir():
            return candidate
    return None


# ---------------------------------------------------------------------------
# 1. 纯解析与选单逻辑测试
# ---------------------------------------------------------------------------


def test_parse_equip_gold_and_countdown_and_labels() -> None:
    assert parse_equip_gold("166.60万") == 1_666_000
    assert parse_equip_gold("10万") == 100_000
    assert parse_equip_gold("50万") == 500_000
    assert parse_equip_gold("2000") == 2_000
    assert parse_equip_gold("108,958") == 108_958
    assert parse_equip_gold("") is None

    assert parse_equip_countdown_s("00:08:54") == 534
    assert parse_equip_countdown_s("00 30:00") == 1800
    assert parse_equip_countdown_s("02：00：00") == 7200
    assert parse_equip_countdown_s("08:54") == 534
    assert parse_equip_countdown_s("无倒计时") is None

    assert parse_equip_material_label("稀有枪械材料") == ("枪械", "BLUE")
    assert parse_equip_material_label("史诗防具材料") == ("防具", "PURPLE")
    assert parse_equip_material_label("传说兵刃材料") == ("兵刃", "ORANGE")
    assert parse_equip_material_label("超凡防弹纤维") == ("防具", "RED")


def test_equip_start_forge_safe_point_avoids_all_forbidden_zones() -> None:
    sx, sy = EQUIP_START_FORGE_SAFE_PT
    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        assert not zone.contains(sx, sy), (
            f"EQUIP_START_FORGE_SAFE_PT {EQUIP_START_FORGE_SAFE_PT} "
            f"hit forbidden zone {zone.name}"
        )


def test_choose_equip_forge_candidate_rotation_quality_universal_and_gold() -> None:
    slots: dict[tuple[str, str], EquipMaterialSlot] = {
        ("枪械", "BLUE"): EquipMaterialSlot(
            "枪械",
            "BLUE",
            material_stock=80,
            material_need=40,
            universal_stock=500,
            gold_cost=2_000,
        ),
        ("防具", "BLUE"): EquipMaterialSlot(
            "防具",
            "BLUE",
            material_stock=10,
            material_need=40,
            universal_stock=500,
            gold_cost=2_000,
        ),
        ("防具", "PURPLE"): EquipMaterialSlot(
            "防具",
            "PURPLE",
            material_stock=200,
            material_need=160,
            universal_stock=100,
            gold_cost=10_000,
        ),
        ("兵刃", "BLUE"): EquipMaterialSlot(
            "兵刃",
            "BLUE",
            material_stock=120,
            material_need=40,
            universal_stock=500,
            gold_cost=2_000,
        ),
    }

    # 上轮造了枪械，不选 makeTypes 时轮到防具；不开万能图纸跳过防具蓝，选中防具紫
    cand = choose_equip_forge_candidate(
        slots,
        make_types=(),
        make_qualities=(),
        allow_universal=False,
        gold=50_000,
        last_forged_type="枪械",
    )
    assert cand is not None
    assert (cand.equip_type, cand.quality_code, cand.needs_universal) == (
        "防具",
        "PURPLE",
        False,
    )

    # 开启万能图纸时，防具蓝可由万能图纸补齐（低品质优先）
    cand_univ = choose_equip_forge_candidate(
        slots,
        make_types=(),
        make_qualities=(),
        allow_universal=True,
        gold=50_000,
        last_forged_type="枪械",
    )
    assert cand_univ is not None
    assert (
        cand_univ.equip_type,
        cand_univ.quality_code,
        cand_univ.needs_universal,
    ) == ("防具", "BLUE", True)

    # 金币不足 10_000 时，关闭万能图纸会跳过防具紫，顺延至兵刃蓝（2_000 金币）
    cand_low_gold = choose_equip_forge_candidate(
        slots,
        make_types=(),
        make_qualities=(),
        allow_universal=False,
        gold=5_000,
        last_forged_type="枪械",
    )
    assert cand_low_gold is not None
    assert (cand_low_gold.equip_type, cand_low_gold.quality_code) == ("兵刃", "BLUE")


def test_green_badge_and_universal_checkbox_detectors_on_synthetic_and_live_fixtures() -> (
    None
):
    blank = np.zeros((1674, 894, 3), dtype=np.uint8)
    assert not is_universal_checkbox_checked(blank)
    assert not has_equip_shortcut_ready_badge(blank)

    # 在复选框与快捷栏角标绘制亮绿对勾块
    checked = blank.copy()
    x1, y1, x2, y2 = EQUIP_UNIVERSAL_CHECKBOX_ROI
    checked[y1 + 5 : y2 - 5, x1 + 5 : x2 - 5] = (40, 220, 60)
    assert is_universal_checkbox_checked(checked)

    ready_hud = blank.copy()
    bx1, by1, bx2, by2 = EQUIP_SHORTCUT_BADGE_ROI
    ready_hud[by1 + 5 : by2 - 5, bx1 + 5 : bx2 - 5] = (40, 220, 60)
    assert has_equip_shortcut_ready_badge(ready_hud)

    # 本地存在实机抓帧夹具时同步校验真实截图零误判
    fixture_dir = _find_equip_fixture_dir()
    if fixture_dir is not None and (fixture_dir / "07_universal_checked.png").exists():
        img_unchecked = cv2.imread(str(fixture_dir / "02_after_shortcut.png"))
        img_checked = cv2.imread(str(fixture_dir / "07_universal_checked.png"))
        img_hud = cv2.imread(str(fixture_dir / "09_hud_while_forging.png"))
        assert img_unchecked is not None and not is_universal_checkbox_checked(
            img_unchecked
        )
        assert img_checked is not None and is_universal_checkbox_checked(img_checked)
        assert img_hud is not None and not has_equip_shortcut_ready_badge(img_hud)


# ---------------------------------------------------------------------------
# 2. 端到端合成帧任务状态机测试
# ---------------------------------------------------------------------------


class _FakeClock:
    def __init__(self, now_ms: int = 1_750_000_000_000) -> None:
        self._now_ms = now_ms

    def now_ms(self) -> int:
        return self._now_ms

    def sleep(self, seconds: float) -> None:
        self._now_ms += int(round(max(0.0, seconds) * 1000.0))


class _FakeInputDriver:
    def __init__(self) -> None:
        self.clicks: list[tuple[float, float, str]] = []

    def click(
        self,
        x: float,
        y: float,
        *,
        label: str = "",
        **_kwargs: Any,
    ) -> None:
        self.clicks.append((float(x), float(y), label))

    def sleep_interruptible(self, seconds: float) -> None:
        _ = seconds


class _FakeVision:
    def __init__(
        self,
        hud_flags: dict[int, tuple[bool, bool]],
        ocr_by_tag: dict[int, list[OcrLine]],
    ) -> None:
        self._hud_flags = hud_flags
        self._ocr_by_tag = ocr_by_tag

    def _tag(self, frame_bgr: np.ndarray) -> int:
        return int(frame_bgr[0, 0, 0])

    def check_clean_hud(self, frame_bgr: np.ndarray) -> HudAnchorCheckResult:
        is_clean, has_back = self._hud_flags.get(self._tag(frame_bgr), (True, False))
        return HudAnchorCheckResult(
            is_clean_hud=is_clean,
            has_red_back_button=has_back,
            matched_anchors=("bottom_bar",) if is_clean else (),
            missing_anchors=(),
            anchor_scores={},
        )

    def ocr_roi(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        **_kwargs: Any,
    ) -> list[OcrLine]:
        rx1, ry1, rx2, ry2 = roi
        out: list[OcrLine] = []
        for line in self._ocr_by_tag.get(self._tag(frame_bgr), ()):
            lx1, ly1, lx2, ly2 = line.bbox
            cx = (lx1 + lx2) * 0.5
            cy = (ly1 + ly2) * 0.5
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                out.append(line)
        return out


def _tagged_frame(
    tag: int, *, universal_checked: bool = False, ready_badge: bool = False
) -> np.ndarray:
    img = np.zeros((1674, 894, 3), dtype=np.uint8)
    img[0, 0, 0] = tag
    if universal_checked:
        x1, y1, x2, y2 = EQUIP_UNIVERSAL_CHECKBOX_ROI
        img[y1 + 5 : y2 - 5, x1 + 5 : x2 - 5] = (40, 220, 60)
    if ready_badge:
        bx1, by1, bx2, by2 = EQUIP_SHORTCUT_BADGE_ROI
        img[by1 + 5 : by2 - 5, bx1 + 5 : bx2 - 5] = (40, 220, 60)
    return img


def _build_panel_ocr(
    *,
    equip_type: str,
    quality_label: str,
    stock: int,
    need: int,
    universal_stock: int = 1000,
    gold_text: str = "166.60万",
    gold_cost: str = "2000",
    duration_text: str = "00:30:00",
    forging_timer: str | None = None,
    exp_text: str = "200/3200",
) -> list[OcrLine]:
    lines = [
        OcrLine(text=gold_text, confidence=0.99, bbox=(180.0, 185.0, 275.0, 210.0)),
        OcrLine(text="装备厂", confidence=0.99, bbox=(394.0, 625.0, 493.0, 667.0)),
        OcrLine(text="锻造等级21", confidence=0.99, bbox=(75.0, 726.0, 229.0, 760.0)),
        OcrLine(text=exp_text, confidence=0.99, bbox=(398.0, 728.0, 530.0, 757.0)),
        OcrLine(text="枪械材料", confidence=0.99, bbox=(90.0, 818.0, 245.0, 859.0)),
        OcrLine(text="防具材料", confidence=0.99, bbox=(376.0, 817.0, 518.0, 857.0)),
        OcrLine(text="兵刃材料", confidence=0.99, bbox=(653.0, 817.0, 797.0, 857.0)),
        OcrLine(
            text=f"{stock}/40" if need == 40 else "10/40",
            confidence=0.98,
            bbox=(262.0, 1006.0, 350.0, 1036.0),
        ),
        OcrLine(
            text=f"{stock}/160" if need == 160 else "48/160",
            confidence=0.98,
            bbox=(428.0, 1007.0, 510.0, 1034.0),
        ),
        OcrLine(
            text=f"{stock}/400" if need == 400 else "43/400",
            confidence=0.98,
            bbox=(595.0, 1007.0, 671.0, 1034.0),
        ),
        OcrLine(
            text=f"{quality_label}{equip_type}材料",
            confidence=0.99,
            bbox=(206.0, 1348.0, 394.0, 1382.0),
        ),
    ]
    if forging_timer is not None:
        lines.extend(
            [
                OcrLine(
                    text=forging_timer,
                    confidence=0.99,
                    bbox=(636.0, 1347.0, 775.0, 1383.0),
                ),
                OcrLine(
                    text="加速", confidence=0.99, bbox=(396.0, 1540.0, 496.0, 1594.0)
                ),
            ]
        )
    else:
        lines.extend(
            [
                OcrLine(
                    text=str(stock),
                    confidence=0.99,
                    bbox=(146.0, 1399.0, 194.0, 1423.0),
                ),
                OcrLine(
                    text=f"{stock}/{need}",
                    confidence=0.99,
                    bbox=(396.0, 1399.0, 493.0, 1428.0),
                ),
                OcrLine(
                    text=str(universal_stock),
                    confidence=0.99,
                    bbox=(739.0, 1367.0, 800.0, 1394.0),
                ),
                OcrLine(
                    text=duration_text,
                    confidence=0.99,
                    bbox=(401.0, 1474.0, 537.0, 1509.0),
                ),
                OcrLine(
                    text="开始锻造",
                    confidence=0.99,
                    bbox=(369.0, 1530.0, 518.0, 1574.0),
                ),
                OcrLine(
                    text=gold_cost, confidence=0.99, bbox=(432.0, 1588.0, 508.0, 1623.0)
                ),
            ]
        )
    return lines


def _make_ctx(
    frames: list[np.ndarray],
    *,
    hud_flags: dict[int, tuple[bool, bool]],
    ocr_by_tag: dict[int, list[OcrLine]],
    equip_cfg: dict[str, Any],
    runtime_state: dict[str, Any] | None = None,
    now_ms: int = 1_750_000_000_000,
) -> tuple[TaskExecutionContext, _FakeInputDriver]:
    mod = IslandEquipModule()
    reg = ModuleRegistry([mod])
    h = build_contract_offline_context(
        frames=frames,
        registry=reg,
        desired_config={"island": {"equip": equip_cfg}},
        runtime_state=runtime_state if runtime_state is not None else {},
        start_wall_ms=now_ms,
        account_id=2,
    )
    driver = _FakeInputDriver()
    vision = _FakeVision(hud_flags=hud_flags, ocr_by_tag=ocr_by_tag)
    h.bundle.ports.vision = vision  # type: ignore[assignment]
    h.bundle.ports.input_driver = driver  # type: ignore[assignment]
    return h.ctx, driver


def test_equip_task_collects_reward_rotates_type_and_starts_forge_with_exact_timer() -> (
    None
):
    now_ms = 1_750_000_000_000
    # Frame sequence:
    # 1: clean HUD (ready badge)
    # 2: reward overlay ("恭喜获得", not clean hud, no red back)
    # 3: clean HUD after dismiss -> re-click shortcut
    # 4: equip panel idle on 枪械 (entry verified)
    # 5: tab 防具 idle (80/40)
    # 6: tab 兵刃 idle (120/40)
    # 7: navigate back to 防具 (because lastForgedType == 枪械!)
    # 8: after clicking 开始锻造 -> forging with 00:08:54 timer!
    # 9: withdraw clean HUD
    frames = [
        _tagged_frame(1, ready_badge=True),
        _tagged_frame(2),
        _tagged_frame(3),
        _tagged_frame(4),
        _tagged_frame(5),
        _tagged_frame(6),
        _tagged_frame(7),
        _tagged_frame(8),
        _tagged_frame(9),
    ]
    hud_flags = {
        1: (True, False),
        2: (False, False),
        3: (True, False),
        4: (False, True),
        5: (False, True),
        6: (False, True),
        7: (False, True),
        8: (False, True),
        9: (True, False),
    }
    ocr_by_tag = {
        4: _build_panel_ocr(
            equip_type="枪械",
            quality_label="稀有",
            stock=758,
            need=40,
            universal_stock=3815,
        ),
        5: _build_panel_ocr(
            equip_type="防具",
            quality_label="稀有",
            stock=823,
            need=40,
            universal_stock=3815,
        ),
        6: _build_panel_ocr(
            equip_type="兵刃",
            quality_label="稀有",
            stock=860,
            need=40,
            universal_stock=3815,
        ),
        7: _build_panel_ocr(
            equip_type="防具",
            quality_label="稀有",
            stock=823,
            need=40,
            universal_stock=3815,
        ),
        8: _build_panel_ocr(
            equip_type="防具",
            quality_label="稀有",
            stock=783,
            need=40,
            forging_timer="00:08:54",
            exp_text="240/3200",
        ),
    }
    rt_state: dict[str, Any] = {
        EQUIP_RUNTIME_SNAPSHOT_KEY: {"lastForgedType": "枪械"},
    }
    ctx, driver = _make_ctx(
        frames,
        hud_flags=hud_flags,
        ocr_by_tag=ocr_by_tag,
        equip_cfg={
            "enabled": True,
            "collect": True,
            "make": True,
            "makeTypes": [],
            "makeQualities": [],
            "universal": False,
        },
        runtime_state=rt_state,
        now_ms=now_ms,
    )
    task = IslandEquipForgeTask()
    entry = asyncio.run(task.enter(ctx))
    assert entry.verified
    draft = asyncio.run(task.execute(ctx, entry=entry))
    assert draft.finish_scope == FinishScope.CYCLE
    assert draft.claimed_made_progress is True

    result = ctx.get_module_output(EQUIP_FORGE_TASK_ID)
    assert isinstance(result, EquipForgeResult)
    assert result.collected_count == 1
    assert result.forged_count == 1
    assert result.forged_type == "防具"
    assert result.forged_quality == "BLUE"
    assert result.used_universal is False
    assert result.remaining_s == 534
    assert result.next_due_at_ms is not None
    expected_min_due = now_ms + 534 * 1000 + EQUIP_FORGE_FINISH_BUFFER_MS
    assert expected_min_due <= result.next_due_at_ms <= expected_min_due + 10_000

    # 校验安全点击点 (525, 1575) 命中且绝未点过「加速」
    forge_clicks = [c for c in driver.clicks if c[2].startswith("equip:start_forge_")]
    assert len(forge_clicks) == 1
    assert forge_clicks[0][:2] == EQUIP_START_FORGE_SAFE_PT

    # 校验卡片输出满足 material-matrix 契约
    card = build_equip_card(
        ctx,
        module_id=EQUIP_MODULE_ID,
        result=result,
        enabled=True,
        now_ms=now_ms,
    )
    assert card.card_name == EQUIP_CARD_NAME
    assert card.tables[0]["kind"] == "material-matrix"
    assert len(card.tables[0]["rows"]) == 12
    assert card.grid is not None
    assert card.grid["items"][0]["status"] == "busy"

    asyncio.run(task.withdraw(ctx, reason=WithdrawReason.COMPLETED))


def test_equip_task_collect_disabled_with_ready_badge_does_zero_clicks() -> None:
    now_ms = 1_750_000_000_000
    frames = [_tagged_frame(1, ready_badge=True)]
    ctx, driver = _make_ctx(
        frames,
        hud_flags={1: (True, False)},
        ocr_by_tag={},
        equip_cfg={"enabled": True, "collect": False, "make": True},
        now_ms=now_ms,
    )
    task = IslandEquipForgeTask()
    entry = asyncio.run(task.enter(ctx))
    assert entry.verified
    draft = asyncio.run(task.execute(ctx, entry=entry))
    assert driver.clicks == []
    assert draft.wake_at_ms is not None and draft.wake_at_ms > now_ms


def test_equip_task_forging_in_progress_schedules_exact_countdown_without_clicking_speedup() -> (
    None
):
    now_ms = 1_750_000_000_000
    frames = [_tagged_frame(1), _tagged_frame(2)]
    hud_flags = {1: (True, False), 2: (False, True)}
    ocr_by_tag = {
        2: _build_panel_ocr(
            equip_type="枪械",
            quality_label="稀有",
            stock=718,
            need=40,
            forging_timer="00:08:54",
            exp_text="240/3200",
        )
    }
    ctx, driver = _make_ctx(
        frames,
        hud_flags=hud_flags,
        ocr_by_tag=ocr_by_tag,
        equip_cfg={"enabled": True, "collect": True, "make": True},
        now_ms=now_ms,
    )
    task = IslandEquipForgeTask()
    entry = asyncio.run(task.enter(ctx))
    assert entry.verified
    draft = asyncio.run(task.execute(ctx, entry=entry))
    assert draft.wake_at_ms is not None
    expected_min_due = now_ms + 534 * 1000 + EQUIP_FORGE_FINISH_BUFFER_MS
    assert expected_min_due <= draft.wake_at_ms <= expected_min_due + 5_000
    assert not any("start_forge" in c[2] or "speed" in c[2] for c in driver.clicks)


def test_equip_registry_single_module_loop_and_wake_resolver() -> None:
    reg = build_default_module_registry()
    assert reg.get(EQUIP_MODULE_ID) is not None
    assert reg.get_task(EQUIP_FORGE_TASK_ID) is not None

    cfg = RealSchedulerConfig.for_single_module_loop(include_equip=True)
    assert cfg.cycle_loop_policy is not None
    assert cfg.cycle_loop_policy.is_module_allowed(EQUIP_MODULE_ID)

    now_ms = 1_750_000_000_000
    due_ms = now_ms + 420_000
    rt = {"cooldowns": {f"{EQUIP_MODULE_ID}:{EQUIP_COOLDOWN_KEY}": due_ms}}
    desired = {"island": {"equip": {"enabled": True, "collect": True, "make": True}}}
    assert (
        resolve_earliest_equip_due_ms(
            None, runtime_state=rt, desired_config=desired, now_ms=now_ms
        )
        == due_ms
    )
    assert (
        resolve_earliest_equip_due_ms(
            None,
            runtime_state=rt,
            desired_config={"island": {"equip": {"enabled": False}}},
            now_ms=now_ms,
        )
        is None
    )

    wake_ms, tag = compute_shortest_production_wake_at_ms(
        now_ms=now_ms,
        earliest_production_ms=None,
        earliest_equip_ms=due_ms,
    )
    assert (wake_ms, tag) == (due_ms, "equip_due")

    # 资格检查在冷却内返回 waiting_schedule
    task = IslandEquipForgeTask()
    elig = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-26",
            now_ms=now_ms,
            desired_config=desired,
            runtime_state=rt,
            daily_ledger={},
        )
    )
    assert elig.wake_at_ms == due_ms
    assert isinstance(IslandEquipModule(), IslandEquipModule)


# ---------------------------------------------------------------------------
# 3. ADR-0014 6 项离线契约测试矩阵（全量 33 任务契约闭环）
# ---------------------------------------------------------------------------


def _build_equip_contract_harness(
    *,
    mode: str = "forge_normal",
    preempt_after_tab: bool = False,
    now_ms: int = 1_781_500_000_000,
) -> tuple[IslandEquipForgeTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    mod = IslandEquipModule()
    unit = mod.units[0]
    assert isinstance(unit, IslandEquipForgeTask)
    reg = ModuleRegistry([mod])
    preempt_flag = [False]
    cfg = {
        "island": {
            "equip": {
                "enabled": True,
                "collect": True,
                "make": True,
                "makeTypes": [],
                "makeQualities": [],
                "universal": False,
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
        preempt_check_fn=(lambda: preempt_flag[0]) if preempt_after_tab else None,
    )

    state: dict[str, Any] = {
        "screen": "hud",
        "tab": "枪械",
        "forging": mode == "noop_forging",
    }
    hud_img = synthesize_clean_hud_frame()
    panel_img = synthesize_non_hud_frame(with_red_back=True)
    orig_click = h.bundle.ports.input_driver.click

    def _capture() -> CapturedFrame:
        img = hud_img if state["screen"] == "hud" else panel_img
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
        lines = _build_panel_ocr(
            equip_type=state["tab"],
            quality_label="稀有",
            stock=758,
            need=40,
            universal_stock=3815,
            forging_timer="00:08:54" if state["forging"] else None,
            exp_text="240/3200" if state["forging"] else "200/3200",
        )
        rx1, ry1, rx2, ry2 = roi
        return [
            line
            for line in lines
            if rx1 <= (line.bbox[0] + line.bbox[2]) * 0.5 <= rx2
            and ry1 <= (line.bbox[1] + line.bbox[3]) * 0.5 <= ry2
        ]

    def _wrapped_click(x: float, y: float, **kwargs: Any) -> Any:
        label = str(kwargs.get("label") or "")
        res = orig_click(x, y, **kwargs)
        if label.startswith("equip:open_shortcut"):
            state["screen"] = "panel"
        elif label.startswith("equip:tab_") or label.startswith("equip:select_tab_"):
            state["tab"] = label.rsplit("_", 1)[-1]
            if preempt_after_tab:
                preempt_flag[0] = True
        elif label.startswith("equip:start_forge_"):
            state["forging"] = True
        elif label.startswith("equip:withdraw_red_back_") or label.startswith(
            "equip:unexpected_panel_back_"
        ):
            state["screen"] = "hud"
        return res

    h.bundle.ports.window.capture_frame = _capture  # type: ignore[method-assign]
    h.bundle.ports.vision.ocr_roi = _ocr_roi  # type: ignore[method-assign]
    h.bundle.ports.input_driver.click = _wrapped_click  # type: ignore[method-assign]
    return unit, reg, h, state


def _build_equip_forge_scenario() -> TaskContractScenario:
    """构造 `island.equip:forge` 的 ADR-0014 6 项离线契约测试矩阵场景。"""

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, h, _state = _build_equip_contract_harness(mode="forge_normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=True,
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, h, _state = _build_equip_contract_harness(mode="noop_forging")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        unit, reg, h, _state = _build_equip_contract_harness(mode="false_positive")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_equip_contract_harness(
            mode="forge_normal",
            preempt_after_tab=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, h, _state = _build_equip_contract_harness(mode="forge_normal")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=EQUIP_FORGE_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_equip_forge_6_item_contract_matrix(case_id: str) -> None:
    """`island.equip:forge` 完整通过 ADR-0014 全部 6 项离线契约测试矩阵。"""
    scenario = _build_equip_forge_scenario()
    run_contract_matrix_case(scenario, case_id)


def test_equip_persist_state_works_against_real_engine_sink(tmp_path: Path) -> None:
    """回归：实机 `EngineSink(StateStore)` 持久化冷却与轮换状态绝不触发 AttributeError。"""
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    store = StateStore(tmp_path / "equip_sink.db")
    acc = store.create_account(
        nickname="装备厂落盘测试号",
        channel="微信小游戏",
        server_name="1服",
        server_no="1",
        account_code="equip_test_01",
        sort_order=1,
        default_desired_config={
            "island": {"equip": {"enabled": True, "collect": True, "make": True}}
        },
        default_card_prefs={"version": 1, "order": [], "hidden": []},
        engine_binding={"engineType": "wechat_vision"},
    )
    acc_id = int(acc["id"])
    sink = EngineSink(store)
    now_ms = 1_750_000_000_000

    mod = IslandEquipModule()
    reg = ModuleRegistry([mod])
    frames = [_tagged_frame(1), _tagged_frame(2)]
    h = build_contract_offline_context(
        frames=frames,
        registry=reg,
        desired_config={
            "island": {"equip": {"enabled": True, "collect": True, "make": True}}
        },
        runtime_state={},
        start_wall_ms=now_ms,
        account_id=acc_id,
        sink=sink,
    )
    vision = _FakeVision(
        hud_flags={1: (True, False), 2: (False, True)},
        ocr_by_tag={
            2: _build_panel_ocr(
                equip_type="枪械",
                quality_label="稀有",
                stock=678,
                need=40,
                forging_timer="00:08:54",
                exp_text="280/3200",
            )
        },
    )
    h.bundle.ports.vision = vision  # type: ignore[assignment]
    h.bundle.ports.input_driver = _FakeInputDriver()  # type: ignore[assignment]

    task = IslandEquipForgeTask()
    entry = asyncio.run(task.enter(h.ctx))
    assert entry.verified
    draft = asyncio.run(task.execute(h.ctx, entry=entry))
    assert draft.wake_at_ms is not None

    persisted_cd = store.get_module_cooldowns(acc_id, EQUIP_MODULE_ID)
    assert persisted_cd.get(EQUIP_COOLDOWN_KEY) == draft.wake_at_ms


def test_parse_equip_material_label_tolerates_blade_ocr_confusion_and_tab_brightness() -> (
    None
):
    """实机回归：Apple Vision OCR 将「兵刃」误读为「兵刀」时仍可解析为兵刃，且页签亮度可正交兜底。"""
    from backend.engine.modules.island._equip_vision import (
        detect_active_equip_tab_by_brightness,
        parse_equip_material_label,
    )

    assert parse_equip_material_label("稀有兵刀材料") == ("兵刃", "BLUE")
    assert parse_equip_material_label("史诗兵力材料") == ("兵刃", "PURPLE")
    assert parse_equip_material_label("超凡防弹纤维") == ("防具", "RED")

    # 合成 894x1674 帧：仅右侧「兵刃」页签高亮为白底 (~195)，其余两页签为暗灰 (~95)
    img = np.full((1674, 894, 3), 95, dtype=np.uint8)
    img[810:868, 635:815] = 195
    assert detect_active_equip_tab_by_brightness(img) == "兵刃"

    # 纯黑帧不可误判
    blank = np.zeros((1674, 894, 3), dtype=np.uint8)
    assert detect_active_equip_tab_by_brightness(blank) is None
