"""工单 #105（父规格 #101）：联盟情报 `world.radar` 一等自治契约矩阵（零 skip）、注册表能力投影与 CLI 离线冒烟。

覆盖范围（100% 离线合成帧，Linux CI 与本机均零 skip 全绿）：
1. `WorldRadarModule` / `WorldRadarTask` 静态描述符锁定与纯只读 `evaluate_eligibility`
   （含 `enabled=false -> DISABLED` 与 30 级 + 月卡 6 子开关全关纯领奖模式 `RUNNABLE`）；
2. ADR-0014 强制 6 项离线契约测试矩阵（正常进出场与实效证据 / 0 图钉静默完结 /
   进场验真失败与点击无变化假阳性拦截 / `--no-deps` 独立运行 / 软抢占幂等撤退保增量 /
   外层硬中断零额外点击）；
3. 默认注册表聚合 `"世界"` 卡片为 `partial`、零无效切屏诚实投影至
   `modules["世界"]` 与 `modules["运行状态"].layout.projection.world`；
4. `python -m backend.vision.cli run-task world.radar --dry-run --json` 离线冒烟与强上下文审计绑定校验。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import pytest

from backend.engine.capabilities import resolve_account_card_capabilities
from backend.engine.core import (
    AutonomousTaskUnit,
    CycleContext,
    EligibilityView,
    FinishScope,
    ModuleRegistry,
    PriorityTier,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
    TaskRole,
    build_default_module_registry,
    build_static_scheduler_snapshot,
)
from backend.engine.core.card_assembler import CardAssembler
from backend.engine.core.window_mutex import FakeWindowLockProbe
from backend.engine.modules.world.layout import (
    RADAR_RED_BACK_PT,
    RADAR_REWARD_DISMISS_PT,
    RADAR_SHORTCUT_PT,
)
from backend.engine.modules.world.radar import (
    WORLD_RADAR_MODULE_ID,
    WORLD_RADAR_TASK_ID,
    WorldRadarModule,
    WorldRadarOutput,
    WorldRadarTask,
)
from backend.engine.modules.world.radar_vision import (
    ICON_BITMAPS,
    LevelProgress,
    RadarPinState,
    RadarQuality,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealExecutionEngine
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.cli import main as cli_main
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
    ContractTestHarness,
    TaskContractScenario,
    build_contract_offline_context,
    run_contract_matrix_case,
)
from tests.helpers.world_safety_frames import (
    RADAR_MAP_BGR,
    hsv_to_bgr,
    make_clean_hud_frame,
    make_radar_map_frame,
)


class _InMemoryAuditSink:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def record_context_click(self, record: Mapping[str, Any]) -> None:
        self.records.append(dict(record))


def _default_radar_cfg(**overrides: Any) -> dict[str, Any]:
    cfg = load_static_asset_bundle().clone_default_desired_config()
    cfg["world"]["radar"]["enabled"] = True
    for k, v in overrides.items():
        cfg["world"]["radar"][k] = v
    return cfg


def _draw_pin(
    frame: np.ndarray,
    cx: int,
    cy: int,
    *,
    quality: RadarQuality = RadarQuality.BLUE,
    icon_key: str = "box",
    state: RadarPinState = RadarPinState.IDLE,
) -> None:
    hsv_map = {
        RadarQuality.BLUE: (111, 168 if state is not RadarPinState.IN_PROGRESS else 135, 172),
        RadarQuality.PURPLE: (130, 155 if state is not RadarPinState.IN_PROGRESS else 128, 170),
        RadarQuality.ORANGE: (17, 196 if state is not RadarPinState.IN_PROGRESS else 150, 180),
    }
    body_bgr = hsv_to_bgr(*hsv_map[quality])
    pts = np.array(
        [
            [cx - 32, cy - 34],
            [cx + 32, cy - 34],
            [cx + 41, cy + 8],
            [cx, cy + 44],
            [cx - 41, cy + 8],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [pts], body_bgr)
    icon_v = 200 if state is RadarPinState.IN_PROGRESS else 255
    icon_bgr = (icon_v, icon_v, icon_v)
    bm = ICON_BITMAPS[icon_key]
    scaled = cv2.resize((bm.astype(np.uint8) * 255), (36, 36), interpolation=cv2.INTER_NEAREST)
    y0, x0 = cy - 22, cx - 18
    roi = frame[y0 : y0 + 36, x0 : x0 + 36]
    roi[scaled > 0] = icon_bgr
    if state is RadarPinState.CLAIMABLE:
        bx, by = cx + 35, cy - 43
        cv2.circle(frame, (bx, by), 18, (255, 255, 255), thickness=-1)
        cv2.line(frame, (bx - 8, by), (bx - 2, by + 7), (40, 210, 50), thickness=5)
        cv2.line(frame, (bx - 2, by + 7), (bx + 9, by - 7), (40, 210, 50), thickness=5)


def _make_reward_overlay_frame() -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), (65, 52, 48), dtype=np.uint8)


def _build_radar_contract_harness(
    store: VisionTemplateStore,
    *,
    claimable_coords: Sequence[tuple[int, int]] = ((545, 1085),),
    refresh_text: str = "",
    fail_entry: bool = False,
    claim_no_change: bool = False,
    preempt_after_claims: int | None = None,
    desired_config: Mapping[str, Any] | None = None,
) -> tuple[WorldRadarTask, ModuleRegistry, ContractTestHarness, dict[str, Any]]:
    mod = WorldRadarModule()
    unit = mod.radar_task
    reg = ModuleRegistry([mod])
    cfg = dict(desired_config) if desired_config is not None else _default_radar_cfg()

    clean_hud = make_clean_hud_frame(store)
    reward_frame = _make_reward_overlay_frame()
    unknown_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (45, 45, 50), dtype=np.uint8)

    state: dict[str, Any] = {
        "screen": "hud",
        "remaining_claims": list(claimable_coords),
        "progress": 28,
        "claimed": 0,
        "preempt": False,
        "frame_seq": 0,
    }

    def _render_radar() -> np.ndarray:
        frame = make_radar_map_frame(store, red_back=True)
        for cx, cy in state["remaining_claims"]:
            _draw_pin(frame, cx, cy, quality=RadarQuality.BLUE, icon_key="box", state=RadarPinState.CLAIMABLE)
        return frame

    harness = build_contract_offline_context(
        frames=[("hud", clean_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        preempt_check_fn=lambda: bool(state["preempt"]),
    )
    audit_sink = _InMemoryAuditSink()
    harness.bundle.ports.input_driver.set_context_click_audit_sink(audit_sink)
    state["audit_sink"] = audit_sink

    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.raw_input.click

    def _cap():
        base = orig_cap()
        state["frame_seq"] += 1
        seq = state["frame_seq"]
        scr = state["screen"]
        if scr == "hud":
            img, fid = clean_hud.copy(), f"hud_{seq}"
        elif scr == "radar":
            img, fid = _render_radar(), f"radar_{seq}"
        elif scr == "reward":
            img, fid = reward_frame.copy(), f"reward_{seq}"
        else:
            img, fid = unknown_frame.copy(), f"unknown_{seq}"
        return type(base)(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if state["screen"] == "hud" and abs(x - RADAR_SHORTCUT_PT[0]) <= 30 and abs(y - RADAR_SHORTCUT_PT[1]) <= 30:
            state["screen"] = "hud" if fail_entry else "radar"
            return
        if state["screen"] == "radar":
            if abs(x - RADAR_RED_BACK_PT[0]) <= 35 and abs(y - RADAR_RED_BACK_PT[1]) <= 35:
                state["screen"] = "hud"
                return
            for idx, (cx, cy) in enumerate(list(state["remaining_claims"])):
                if abs(x - cx) <= 40 and abs(y - cy) <= 45:
                    if not claim_no_change:
                        state["remaining_claims"].pop(idx)
                        state["progress"] += 1
                        state["claimed"] += 1
                        state["screen"] = "reward"
                        if preempt_after_claims is not None and state["claimed"] >= preempt_after_claims:
                            state["preempt"] = True
                    return
        elif state["screen"] == "reward":
            if abs(x - RADAR_REWARD_DISMISS_PT[0]) <= 120 and abs(y - RADAR_REWARD_DISMISS_PT[1]) <= 120:
                state["screen"] = "radar"
                return
        elif state["screen"] == "unknown":
            # HudGate / fallback recovery clicks back to hud
            state["screen"] = "hud"

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        scr = state["screen"]
        if scr == "radar":
            if roi_name == "radar_title":
                return [OcrLine("联盟情报7级", 0.99, (4, 4, 220, 50))]
            if roi_name == "radar_level_progress":
                return [OcrLine(f"{state['progress']}/50", 0.99, (150, 8, 240, 38))]
            if roi_name == "radar_refresh_top" and refresh_text:
                return [OcrLine(refresh_text, 0.99, (4, 4, 300, 36))]
            return []
        if scr == "reward":
            if roi_name == "world_popup_scan":
                return [OcrLine("恭喜获得", 0.99, (180, 80, 520, 170))]
            if roi_name == "modal_footer":
                return [OcrLine("点击空白区域关闭", 0.99, (150, 80, 370, 110))]
            return []
        return []

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.raw_input.click = _clk  # type: ignore[method-assign]
    harness.bundle.ocr._resolver = _ocr
    return unit, reg, harness, state


# ===========================================================================
# 1. 静态描述符与纯只读资格评估契约
# ===========================================================================


def test_world_radar_descriptor_and_pure_eligibility_contract() -> None:
    mod = WorldRadarModule()
    reg = ModuleRegistry([mod])
    unit = reg.get_task_unit(WORLD_RADAR_TASK_ID)
    assert unit is not None
    assert isinstance(unit, WorldRadarTask)
    assert isinstance(unit, AutonomousTaskUnit)
    assert not getattr(unit, "is_legacy_adapter", False)

    desc = unit.descriptor
    assert desc.task_id == "world.radar"
    assert desc.display_name == "联盟情报"
    assert desc.role is TaskRole.STANDALONE
    assert desc.default_tier is PriorityTier.P2
    assert desc.default_order == 30
    assert desc.finish_scope is FinishScope.CYCLE
    assert desc.preemptible is True
    assert desc.min_dwell_s == 0.0
    assert desc.leaves_clean_hud is True
    assert desc.establishes_reservation is False
    assert desc.requires_facts == ()

    expected_watched = {
        ("world", "radar", "enabled"),
        ("world", "radar", "pirate"),
        ("world", "radar", "collectRes"),
        ("world", "radar", "citySpy"),
        ("world", "radar", "other"),
        ("world", "radar", "fixed"),
        ("world", "radar", "refugee"),
        ("world", "fleet", "powerMarginPct"),
    }
    assert set(desc.watched_config_paths) == expected_watched

    def _eval(cfg: Mapping[str, Any]) -> TaskEligibility:
        return unit.evaluate_eligibility(
            EligibilityView(
                account_id=1,
                day_key="2026-12-16",
                now_ms=1_765_872_000_000,
                desired_config=cfg,
            )
        )

    # 总开关关闭 -> DISABLED
    cfg_off = _default_radar_cfg(enabled=False)
    assert _eval(cfg_off).status is TaskEligibilityStatus.DISABLED

    # 总开关开启 + 6 子开关全关（30 级 + 月卡纯自动领奖模式）-> RUNNABLE
    cfg_pure_claim = _default_radar_cfg(
        enabled=True,
        pirate=False,
        collectRes=False,
        citySpy=False,
        other=False,
        fixed=False,
        refugee=False,
    )
    assert _eval(cfg_pure_claim).status is TaskEligibilityStatus.RUNNABLE


# ===========================================================================
# 2. ADR-0014 强制 6 项离线契约测试矩阵（零 skip）
# ===========================================================================


def _build_world_radar_scenario() -> TaskContractScenario:
    tpl_store = VisionTemplateStore()

    def _normal_flow() -> ContractCaseSetup:
        unit, reg, harness, state = _build_radar_contract_harness(
            tpl_store,
            claimable_coords=((545, 1085),),
            refresh_text="",
        )

        def _post_check(h: ContractTestHarness, _rep: Any) -> bool:
            out = h.ctx.get_module_output(WORLD_RADAR_MODULE_ID)
            assert isinstance(out, WorldRadarOutput)
            assert out.claimed_count == 1
            assert out.level == 7
            assert out.level_progress == LevelProgress(29, 50)
            assert len(state["audit_sink"].records) >= 1
            return True

        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expected_finish_scope=FinishScope.CYCLE,
            expect_made_progress=True,
            expected_post_withdraw_check=_post_check,
        )

    def _verified_noop() -> ContractCaseSetup:
        unit, reg, harness, _state = _build_radar_contract_harness(
            tpl_store,
            claimable_coords=(),
            refresh_text="",
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        # 进海图正交验真失败 -> 严禁进入 execute、转 DEGRADED、绝不判 made_progress=True
        unit, reg, harness, _state = _build_radar_contract_harness(
            tpl_store,
            claimable_coords=((545, 1085),),
            fail_entry=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        # 2 枚待领奖图钉：领完第 1 枚后触发跨档软抢占 -> 立即返回 PREEMPTED 并保留第 1 枚实效证据
        unit, reg, harness, _state = _build_radar_contract_harness(
            tpl_store,
            claimable_coords=((545, 1085), (422, 810)),
            preempt_after_claims=1,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        unit, reg, harness, _state = _build_radar_contract_harness(
            tpl_store,
            claimable_coords=((545, 1085),),
        )
        return ContractCaseSetup(
            unit=unit,
            harness=harness,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=WORLD_RADAR_TASK_ID,
        normal_flow=_normal_flow,
        verified_noop=_verified_noop,
        false_positive=_false_positive,
        missing_facts=None,  # requires_facts=()，不变量④自动校验 --no-deps=True/False 独立运行
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_world_radar_contract_matrix_6_invariants(case_id: str) -> None:
    run_contract_matrix_case(_build_world_radar_scenario(), case_id)


# ===========================================================================
# 3. 能力聚合、诚实运行快照投影与 CLI `run-task world.radar` 离线冒烟
# ===========================================================================


def test_default_registry_lights_world_card_partial_and_mirrors_root_projection(tmp_path: Path) -> None:
    reg = build_default_module_registry()
    assert WORLD_RADAR_MODULE_ID in reg.module_ids
    assert reg.get_task_unit(WORLD_RADAR_TASK_ID) is not None

    # 能力真值源：「世界」复合卡片仅注册 world.radar 时自动聚合为 partial
    raw_caps = reg.derive_capabilities()
    card_caps = resolve_account_card_capabilities("wechat_vision", raw_caps)
    assert card_caps["世界"] == "partial"

    # 停机态静态快照包含 world.radar（开启时）且遵守 P2 / order=30
    cfg_on = _default_radar_cfg(enabled=True)
    snap = build_static_scheduler_snapshot(
        desired_config=cfg_on,
        daily_ledger={},
        runtime_state={},
        registry=reg,
        now_ms=1_765_872_000_000,
    )
    radar_row = next(t for t in snap["tasks"] if t["taskId"] == WORLD_RADAR_TASK_ID)
    assert radar_row["displayName"] == "联盟情报"
    assert radar_row["effectiveTier"] == "P2"

    # 卡片组装 + 根投影镜像：同时满足 modules["世界"] 与 modules["运行状态"].layout.projection.world
    store = StateStore(tmp_path / "proj.db")
    sink = EngineSink(store)
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep-world-proj",
        desired_config=cfg_on,
        projection=project_scheduling_config(cfg_on, module_registry=reg),
        sink=sink,
        now_ms=1_765_872_000_000,
        registered_module_ids=reg.module_ids,
    )
    ctx.set_module_output(
        WORLD_RADAR_MODULE_ID,
        WorldRadarOutput(
            observed_at_ms=1_765_872_000_000,
            level=7,
            level_progress=LevelProgress(29, 50),
            next_refresh_at_ms=1_765_874_400_000,
            claimable_count=1,
            radar_items=[
                {
                    "id": "pin-540-1080",
                    "title": "打捞宝箱",
                    "quality": "blue",
                    "state": 3,
                    "stateName": "待领奖",
                    "endsAt": None,
                    "requiredPower": None,
                    "requiredItems": [],
                    "rewards": [],
                }
            ],
            fleet_items=[
                {
                    "id": "fleet-1",
                    "name": "舰队一",
                    "power": 1_501_600,
                    "powerText": "150.16万",
                    "durability": None,
                    "maxDurability": None,
                    "state": "空闲中",
                    "movement": None,
                }
            ],
            gasoline=302_939,
            claimed_count=1,
        ),
    )
    cards = CardAssembler(reg).assemble_cards(ctx)
    assert "世界" in cards
    mirrored = RealExecutionEngine._mirror_world_projection_to_root(cards, now_ms=1_765_872_000_000)
    world_proj = mirrored["运行状态"]["layout"]["projection"]["world"]
    assert world_proj["schemaVersion"] == 1
    assert world_proj["radar"]["known"] is True
    assert world_proj["radar"]["data"]["level"] == 7
    assert world_proj["radar"]["data"]["levelProgress"] == {"current": 29, "max": 50}
    assert world_proj["radar"]["data"]["claimableCount"] == 1
    assert world_proj["fleet"]["known"] is True
    assert isinstance(world_proj["fleet"]["data"]["current"], list)
    assert world_proj["fleet"]["data"]["current"][0]["durability"] is None
    assert world_proj["pirate"]["known"] is False


def test_cli_run_task_world_radar_dry_run_binds_context_audit_sink_and_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = VisionTemplateStore()
    clean_hud = make_clean_hud_frame(store)
    radar_frame = make_radar_map_frame(store, red_back=True)

    db_path = tmp_path / "cli_world_radar.db"
    state_store = StateStore(db_path)
    cfg = _default_radar_cfg(enabled=True)
    acc = state_store.create_account(
        nickname="联盟情报CLI测试",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="cli-radar-1",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    acc_id = int(acc["id"])

    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    in_radar = {"open": False}
    orig_cap = bundle.window.capture_frame
    orig_clk = bundle.raw_input.click

    def _cap():
        base = orig_cap()
        if in_radar["open"]:
            return type(base)(
                frame_bgr=radar_frame.copy(),
                timestamp_s=base.timestamp_s,
                frame_id="radar_dry_run",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_radar_shortcut" in label:
            in_radar["open"] = True
        elif "withdraw" in label or "red_back" in label:
            in_radar["open"] = False

    def _ocr(_roi: Any, _fid: str | None, roi_name: str | None, _bbox: Any) -> list[OcrLine]:
        if not in_radar["open"]:
            return []
        if roi_name == "radar_title":
            return [OcrLine("联盟情报7级", 0.99, (4, 4, 220, 50))]
        if roi_name == "radar_refresh_top":
            return [OcrLine("下次刷新时间 00:40:30", 0.99, (4, 4, 300, 36))]
        return []

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.raw_input.click = _clk  # type: ignore[method-assign]
    bundle.ocr._resolver = _ocr

    rc = cli_main(
        [
            "run-task",
            WORLD_RADAR_TASK_ID,
            "--dry-run",
            "--no-deps",
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--artifacts-dir",
            str(tmp_path / "artifacts"),
            "--json",
        ],
        ports=bundle.ports,
        window_lock_probe=FakeWindowLockProbe(occupied=False),
        registry=build_default_module_registry(),
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0, f"world.radar CLI dry-run 失败: {payload}"
    assert payload["ok"] is True
    assert payload["taskId"] == WORLD_RADAR_TASK_ID
    assert payload["dryRun"] is True
    assert payload["guards"]["contextClickAuditBound"] is True
    assert payload["actionAudit"]["businessClickCount"] == 0
    assert payload["entryResult"]["verified"] is True
    assert payload["withdrawCalled"] is True
    bundle.raw_input.assert_no_forbidden_clicks(store.calibration)
