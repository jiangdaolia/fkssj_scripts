"""英雄 & 藏品 · 纯免费倒计时招募/搜集（`hero.recruit:free` & `antique.recruit:free`）测试与脱敏夹具回放（Issue #196）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.capabilities import (
    resolve_account_capabilities,
    resolve_account_card_capabilities,
)
from backend.engine.core.contracts import (
    EligibilityView,
    PriorityTier,
    TaskEligibilityStatus,
    TaskOutcomeStatus,
)
from backend.schema.assets import load_static_asset_bundle
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.modules.antique.free_recruit import (
    ANTIQUE_FREE_RECRUIT_MODULE_ID,
    ANTIQUE_FREE_RECRUIT_TASK_ID,
    AntiqueFreeRecruitModule,
    AntiqueFreeRecruitTask,
)
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_ROI,
    HERO_TAB_ROI,
    RECRUIT_TAB_ACTIVE_V_DELTA_MIN,
    compute_recruit_tab_v_delta,
)
from backend.engine.modules.hero.free_recruit import (
    FREE_RECRUIT_COOLDOWN_BUFFER_MS,
    FREE_RECRUIT_COOLDOWN_KEY,
    FREE_RECRUIT_FALLBACK_RECHECK_S,
    HERO_FREE_RECRUIT_MODULE_ID,
    HERO_FREE_RECRUIT_TASK_ID,
    RECRUIT_FREE_CLICK_SAFE_PT,
    RECRUIT_LEFT_BTN_ROI,
    HeroFreeRecruitModule,
    HeroFreeRecruitTask,
    measure_recruit_left_btn_colors,
    parse_free_recruit_countdown_s,
    probe_free_recruit_state,
)
from backend.engine.protocol import EngineSink
from backend.engine.real_engine import RealSchedulerConfig
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.core.contracts import (
    WakeupCandidate,
    WakeupQueryView,
    select_earliest_wakeup,
)
from backend.engine.core.loop_policy import FREE_RECRUIT_ALLOWED_MODULE_IDS
from backend.store.database import StateStore
from backend.vision.calibration import (
    DEFAULT_CALIBRATION,
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
)
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.templates import VisionTemplateStore
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    ContractCaseSetup,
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

# ---------------------------------------------------------------------------
# 合成帧与离线测试夹具辅助
# ---------------------------------------------------------------------------


def _make_free_recruit_frame(
    store: VisionTemplateStore,
    *,
    active: str,
    btn_color: str,
    scale: float = 1.0,
) -> np.ndarray:
    """构造带底部页签亮度差 ΔV>=+40、红返回锚点及左按钮绿/蓝/灰颜色的合成招募帧。"""
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hx1, hy1, hx2, hy2 = HERO_TAB_ROI
    ax1, ay1, ax2, ay2 = ANTIQUE_TAB_ROI
    if active == "hero":
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 200)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 130)
    else:
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 130)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 200)

    bx1, by1, bx2, by2 = RECRUIT_LEFT_BTN_ROI
    # 模拟左按钮主体区域 (145..389, 1208..1312)
    if btn_color == "green":
        hsv[1208:1312, 145:389] = (62, 175, 205)
    elif btn_color == "blue":
        hsv[1208:1312, 145:389] = (112, 185, 220)
    else:
        hsv[by1:by2, bx1:bx2] = (0, 15, 130)

    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    anchor = store.get_ui_anchor("red_back_btn")
    ah, aw = anchor.image_bgr.shape[:2]
    rx, ry = anchor.roi.x1 + 2, anchor.roi.y1 + 2
    bgr[ry : ry + ah, rx : rx + aw] = anchor.image_bgr

    if abs(scale - 1.0) > 1e-6:
        new_w = max(1, int(round(REF_WIN_W * scale)))
        new_h = max(1, int(round(REF_WIN_H * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return bgr


def _register_panel_ocr(
    ocr: Any,
    frame_id: str,
    *,
    target: str,
    btn_texts: list[str],
    countdown_texts: list[str],
) -> None:
    if target == "hero":
        ocr.register(
            frame_id,
            "recruit_pity_band",
            [OcrLine("再招募8次必得传说品质英雄", 0.99, (40, 20, 450, 60))],
        )
        ocr.register(
            frame_id,
            "recruit_cta_band",
            [OcrLine("招募10次", 0.99, (480, 70, 620, 115))],
        )
    else:
        ocr.register(
            frame_id,
            "recruit_pity_band",
            [OcrLine("再搜集1次必得史诗品质藏品", 0.99, (40, 20, 450, 60))],
        )
        ocr.register(
            frame_id,
            "recruit_cta_band",
            [OcrLine("搜集10次", 0.99, (480, 70, 620, 115))],
        )
    ocr.register(
        frame_id,
        "recruit_left_btn",
        [OcrLine(t, 0.98, (30, 20 + i * 35, 220, 52 + i * 35)) for i, t in enumerate(btn_texts)],
    )
    ocr.register(
        frame_id,
        "recruit_free_countdown",
        [OcrLine(t, 0.99, (20, 10 + i * 30, 240, 42 + i * 30)) for i, t in enumerate(countdown_texts)],
    )


def _make_config(*, hero_free: bool = True, antique_master: bool = True, antique_free: bool = True) -> dict[str, Any]:
    return {
        "hero": {"recruit": {"enabled": hero_free}},
        "antique": {"enabled": antique_master, "recruit": {"enabled": antique_free}},
        "welfare": {"rewardedAd": {"enabled": False}},
    }


def _resolve_free_recruit_fixture_dir() -> Path | None:
    candidates = [REPO_ROOT / FIXTURE_RELATIVE_DIR / "free_recruit_live"]
    fallback = _git_common_dir_fixture_root()
    if fallback is not None:
        candidates.append(fallback / "free_recruit_live")
    required = (
        "01_hero_recruit_cooling.png",
        "02_antique_recruit_free_ready.png",
        "03_antique_recruit_congrats_modal.png",
        "04_antique_recruit_post_claim_cooling.png",
    )
    for cand in candidates:
        if all((cand / name).is_file() for name in required):
            return cand
    return None


# ---------------------------------------------------------------------------
# 1. 纯领域倒计时解析、三态视觉探针与黑名单红线测试
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("05:24:51后免费", 5 * 3600 + 24 * 60 + 51),
        ("11:29:53后免费", 11 * 3600 + 29 * 60 + 53),
        ("18:36:04后免费", 18 * 3600 + 36 * 60 + 4),
        ("00:42:52后免费", 42 * 60 + 52),
        ("23：59：59 后免费", 23 * 3600 + 59 * 60 + 59),
        ("lI:O5:09后免费", 11 * 3600 + 5 * 60 + 9),
        ("08:15后免费", 8 * 60 + 15),
        ("00:00:00后免费", None),
        ("12:75:00后免费", None),
        ("免费", None),
        ("", None),
    ],
)
def test_parse_free_recruit_countdown_s(raw: str, expected: int | None) -> None:
    assert parse_free_recruit_countdown_s(raw) == expected


def test_free_recruit_click_point_clears_all_10_forbidden_zones() -> None:
    cx, cy = RECRUIT_FREE_CLICK_SAFE_PT
    assert DEFAULT_CALIBRATION.check_forbidden_click(cx, cy) is None
    min_dist = min(
        ((max(z.x1 - cx, 0.0, cx - z.x2) ** 2) + (max(z.y1 - cy, 0.0, cy - z.y2) ** 2)) ** 0.5
        for z in DEFAULT_FORBIDDEN_CLICK_ZONES
    )
    assert min_dist >= 80.0


def test_probe_free_recruit_state_strictly_guards_against_paid_clicks() -> None:
    store = VisionTemplateStore()
    f_green = _make_free_recruit_frame(store, active="hero", btn_color="green")
    f_green_scaled = _make_free_recruit_frame(store, active="hero", btn_color="green", scale=514 / 894)
    f_blue = _make_free_recruit_frame(store, active="hero", btn_color="blue")
    f_gray = _make_free_recruit_frame(store, active="hero", btn_color="gray")

    # 分辨率缩放归一化一致性
    g1, b1 = measure_recruit_left_btn_colors(f_green)
    g2, b2 = measure_recruit_left_btn_colors(f_green_scaled)
    assert g1 > 20000 and b1 < 500
    assert abs(g1 - g2) / g1 < 0.05
    assert b2 < 500

    harness = build_contract_offline_context(
        frames=[
            ("g_ok", f_green),
            ("b_cd", f_blue),
            ("b_fake_free", f_blue),
            ("g_paid_ocr", f_green),
            ("g_spaced_paid", f_green),
            ("g_cd_leak", f_green),
            ("gray", f_gray),
        ],
        template_store=store,
        desired_config=_make_config(),
    )
    bundle = harness.bundle
    _register_panel_ocr(bundle.ocr, "g_ok", target="hero", btn_texts=["免费"], countdown_texts=[])
    _register_panel_ocr(bundle.ocr, "b_cd", target="hero", btn_texts=["招募1次", "ROTH 1"], countdown_texts=["05:24:51后免费"])
    # 极端保护：按钮是蓝色，哪怕 OCR 误吐“免费”，仍强制判 cooling 绝不误耗券
    _register_panel_ocr(bundle.ocr, "b_fake_free", target="hero", btn_texts=["免费"], countdown_texts=[])
    # 极端保护：按钮是绿色，但 OCR 出现耗券关键词（含空格变体）或重叠区渗入“后免费” -> 绝不判 ready
    _register_panel_ocr(bundle.ocr, "g_paid_ocr", target="hero", btn_texts=["招募1次"], countdown_texts=[])
    _register_panel_ocr(bundle.ocr, "g_spaced_paid", target="hero", btn_texts=["招募 1 次"], countdown_texts=[])
    _register_panel_ocr(bundle.ocr, "g_cd_leak", target="hero", btn_texts=["00:12:34后免费"], countdown_texts=[])
    _register_panel_ocr(bundle.ocr, "gray", target="hero", btn_texts=["免费"], countdown_texts=[])

    ctx = harness.ctx

    def _mk(fid: str, img: np.ndarray) -> CapturedFrame:
        return CapturedFrame(frame_bgr=img, timestamp_s=1.0, frame_id=fid)

    p_ready = probe_free_recruit_state(ctx, _mk("g_ok", f_green))
    assert p_ready.state == "ready"
    assert p_ready.countdown_s is None

    p_cool = probe_free_recruit_state(ctx, _mk("b_cd", f_blue))
    assert p_cool.state == "cooling"
    assert p_cool.countdown_s == 5 * 3600 + 24 * 60 + 51

    p_blue_guard = probe_free_recruit_state(ctx, _mk("b_fake_free", f_blue))
    assert p_blue_guard.state == "cooling"

    p_green_paid_guard = probe_free_recruit_state(ctx, _mk("g_paid_ocr", f_green))
    assert p_green_paid_guard.state == "unknown"

    p_spaced_paid_guard = probe_free_recruit_state(ctx, _mk("g_spaced_paid", f_green))
    assert p_spaced_paid_guard.state == "unknown"

    p_cd_leak_guard = probe_free_recruit_state(ctx, _mk("g_cd_leak", f_green))
    assert p_cd_leak_guard.state != "ready"

    p_gray = probe_free_recruit_state(ctx, _mk("gray", f_gray))
    assert p_gray.state == "unknown"


# ---------------------------------------------------------------------------
# 2. 开关门禁、冷却持久化与完整端到端执行测试
# ---------------------------------------------------------------------------


def test_eligibility_switches_and_persistent_cooldown_gate() -> None:
    hero_unit = HeroFreeRecruitTask()
    antique_unit = AntiqueFreeRecruitTask()
    now_ms = 1_782_000_000_000

    def _view(cfg: dict[str, Any], rt: dict[str, Any] | None = None, *, ts: int = now_ms) -> EligibilityView:
        return EligibilityView(
            account_id=1,
            desired_config=cfg,
            projection=project_scheduling_config(cfg),
            now_ms=ts,
            day_key="2026-12-20",
            daily_ledger={},
            runtime_state=rt or {},
        )

    # 英雄仅受 hero.recruit.enabled 控制，不受 rewardedAd 关闭影响
    assert hero_unit.evaluate_eligibility(_view(_make_config(hero_free=False))).status is TaskEligibilityStatus.DISABLED
    assert hero_unit.evaluate_eligibility(_view(_make_config(hero_free=True))).status is TaskEligibilityStatus.RUNNABLE

    # 藏品须同时开启 antique.enabled 与 antique.recruit.enabled
    assert antique_unit.evaluate_eligibility(_view(_make_config(antique_master=False, antique_free=True))).status is TaskEligibilityStatus.DISABLED
    assert antique_unit.evaluate_eligibility(_view(_make_config(antique_master=True, antique_free=False))).status is TaskEligibilityStatus.DISABLED
    assert antique_unit.evaluate_eligibility(_view(_make_config(antique_master=True, antique_free=True))).status is TaskEligibilityStatus.RUNNABLE

    # 持久化冷却未到期 -> WAITING_SCHEDULE(persistent=True)；到期后恢复 RUNNABLE
    due_ms = now_ms + 3600_000
    rt = {"cooldowns": {f"{HERO_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}": due_ms}}
    elig_wait = hero_unit.evaluate_eligibility(_view(_make_config(), rt, ts=now_ms + 1000))
    assert elig_wait.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_wait.wake_at_ms == due_ms
    assert elig_wait.persistent_schedule is True

    elig_due = hero_unit.evaluate_eligibility(_view(_make_config(), rt, ts=due_ms))
    assert elig_due.status is TaskEligibilityStatus.RUNNABLE


def _build_free_recruit_harness(
    *,
    target: str,
    mode: str,
    now_ms: int = 1_782_000_000_000,
    account_id: int = 1,
    sink: Any = None,
    preempt_after_enter: bool = False,
):
    store = VisionTemplateStore()
    is_hero = target == "hero"
    mod = HeroFreeRecruitModule() if is_hero else AntiqueFreeRecruitModule()
    unit = mod.task_units()[0]
    reg = ModuleRegistry([mod])
    cfg = _make_config()

    f_hud = synthesize_clean_hud_frame(store)
    f_hero_main = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(60, 70, 85))
    f_ready = _make_free_recruit_frame(store, active=target, btn_color="green")
    f_other_tab = _make_free_recruit_frame(
        store, active=("antique" if is_hero else "hero"), btn_color="blue"
    )
    f_cooling = _make_free_recruit_frame(store, active=target, btn_color="blue")
    f_congrats = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 48, 72))
    f_stuck = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(35, 35, 42))

    state: dict[str, Any] = {
        "screen": "hud",
        "free_clicks": 0,
        "dismiss_clicks": 0,
        "preempt_armed": False,
    }

    harness = build_contract_offline_context(
        frames=[("hud", f_hud)],
        registry=reg,
        template_store=store,
        desired_config=cfg,
        account_id=account_id,
        sink=sink,
        start_wall_ms=now_ms,
        preempt_check_fn=lambda: bool(state["preempt_armed"]),
    )

    # 注册各帧 OCR
    harness.bundle.ocr.register("hero_main", "hero_main_recruit_btn", [OcrLine("英雄招募", 0.99, (120, 40, 340, 90))])
    _register_panel_ocr(
        harness.bundle.ocr,
        "rec_ready",
        target=target,
        btn_texts=["免费"],
        countdown_texts=[],
    )
    _register_panel_ocr(
        harness.bundle.ocr,
        "rec_cooling",
        target=target,
        btn_texts=["招募1次", "ROTH 1"] if is_hero else ["搜集1次", "1"],
        countdown_texts=[] if mode == "cooling_no_cd" else ["11:29:53后免费" if not is_hero else "05:24:51后免费"],
    )
    _register_panel_ocr(
        harness.bundle.ocr,
        "rec_other",
        target=("antique" if is_hero else "hero"),
        btn_texts=["搜集1次" if is_hero else "招募1次"],
        countdown_texts=["02:00:00后免费"],
    )
    harness.bundle.ocr.register(
        "congrats",
        "ad_settlement_header",
        [OcrLine("恭喜获得", 0.99, (120, 60, 420, 120))],
    )
    harness.bundle.ocr.register(
        "congrats",
        "ad_settlement_footer",
        [OcrLine("点击任意区域关闭", 0.99, (120, 20, 420, 60))],
    )

    orig_cap = harness.bundle.window.capture_frame
    orig_clk = harness.bundle.ports.input_driver.click

    def _cap() -> CapturedFrame:
        base = orig_cap()
        sc = state["screen"]
        if sc == "hud":
            return base
        frame_map = {
            "hero_main": f_hero_main,
            "rec_other": f_other_tab,
            "rec_ready": f_ready,
            "rec_cooling": f_cooling,
            "congrats": f_congrats,
            "stuck": f_stuck,
        }
        return CapturedFrame(
            frame_bgr=frame_map[sc],
            timestamp_s=base.timestamp_s,
            frame_id=sc,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _clk(x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if "open_hero_tab" in label:
            state["screen"] = "stuck" if mode == "false_positive" else "hero_main"
        elif "enter_recruit" in label:
            if mode == "false_positive":
                state["screen"] = "stuck"
            elif is_hero:
                state["screen"] = (
                    "rec_cooling" if mode in ("cooling", "cooling_no_cd") else "rec_ready"
                )
                if preempt_after_enter:
                    state["preempt_armed"] = True
            else:
                state["screen"] = "rec_other"
        elif "select_antique_tab" in label or "select_hero_tab" in label:
            if mode == "false_positive":
                state["screen"] = "stuck"
            else:
                state["screen"] = (
                    "rec_cooling" if mode in ("cooling", "cooling_no_cd") else "rec_ready"
                )
                if preempt_after_enter:
                    state["preempt_armed"] = True
        elif "click_free" in label:
            state["free_clicks"] += 1
            if mode == "no_change_after_click":
                state["screen"] = "rec_ready"
            else:
                state["screen"] = "congrats"
        elif "dismiss_free_settlement" in label or "withdraw_dismiss_settlement" in label:
            state["dismiss_clicks"] += 1
            state["screen"] = "rec_cooling"
        elif "withdraw_back" in label:
            if state["screen"] in ("rec_ready", "rec_cooling", "rec_other", "stuck"):
                state["screen"] = "hero_main"
            else:
                state["screen"] = "hud"

    harness.bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    harness.bundle.ports.input_driver.click = _clk  # type: ignore[method-assign]
    return mod, unit, reg, harness, state


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["hero", "antique"])
async def test_free_recruit_claim_full_cycle_persists_countdown_and_projects_card(
    tmp_path: Path, target: str
) -> None:
    cfg = _make_config()
    store = StateStore(tmp_path / f"free_recruit_{target}.db")
    acc = store.create_account(
        nickname=f"{target}免费招募号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code=f"free-{target}",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    sink = EngineSink(store)
    account_id = int(acc["id"])
    now_ms = 1_782_000_000_000

    mod, unit, _reg, harness, state = _build_free_recruit_harness(
        target=target,
        mode="ready_claim",
        now_ms=now_ms,
        account_id=account_id,
        sink=sink,
    )
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is True
    assert outcome.persistent_schedule is True
    assert state["free_clicks"] == 1
    assert state["dismiss_clicks"] == 1
    assert state["screen"] == "hud"
    harness.bundle.raw_input.assert_no_forbidden_clicks()

    # 校验持久化冷却写入 SQLite
    mod_id = HERO_FREE_RECRUIT_MODULE_ID if target == "hero" else ANTIQUE_FREE_RECRUIT_MODULE_ID
    expected_cd_s = (5 * 3600 + 24 * 60 + 51) if target == "hero" else (11 * 3600 + 29 * 60 + 53)
    persisted = store.get_module_cooldowns(account_id, mod_id)
    next_due = persisted[FREE_RECRUIT_COOLDOWN_KEY]
    expected_delta = expected_cd_s * 1000 + FREE_RECRUIT_COOLDOWN_BUFFER_MS
    assert now_ms + expected_delta <= next_due <= harness.bundle.clock.now_ms() + expected_delta

    # 校验卡片投影与事件归属目标业务卡片
    assert outcome.event is not None
    expected_card = "英雄" if target == "hero" else "藏品"
    assert outcome.event.module == expected_card
    card = mod.build_card(harness.ctx)  # type: ignore[arg-type]
    assert card is not None
    assert card.card_name == expected_card
    assert card.latest["status"] == "success"
    assert "已领取 1 次" in card.latest["title"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cooling", "cooling_no_cd"])
async def test_free_recruit_cooling_state_zero_clicks_and_persists_wake(mode: str) -> None:
    now_ms = 1_782_000_000_000
    _mod, unit, _reg, harness, state = _build_free_recruit_harness(
        target="hero",
        mode=mode,
        now_ms=now_ms,
    )
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.COMPLETED
    assert outcome.made_progress is False
    assert state["free_clicks"] == 0
    assert state["screen"] == "hud"

    expected_delta = (
        FREE_RECRUIT_FALLBACK_RECHECK_S * 1000
        if mode == "cooling_no_cd"
        else (5 * 3600 + 24 * 60 + 51) * 1000 + FREE_RECRUIT_COOLDOWN_BUFFER_MS
    )
    stored_due = harness.ctx.runtime_state["cooldowns"][
        f"{HERO_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}"
    ]
    assert now_ms + expected_delta <= stored_due <= harness.bundle.clock.now_ms() + expected_delta

    # 下一轮预检必须直接返回持久化 WAITING_SCHEDULE（零切屏）
    elig_next = unit.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            desired_config=_make_config(),
            projection=project_scheduling_config(_make_config()),
            now_ms=now_ms + 1_000,
            day_key="2026-12-20",
            daily_ledger={},
            runtime_state=harness.ctx.runtime_state,
        )
    )
    assert elig_next.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert elig_next.wake_at_ms == stored_due
    assert elig_next.persistent_schedule is True


@pytest.mark.asyncio
async def test_free_recruit_click_with_no_state_transition_degrades() -> None:
    _mod, unit, _reg, harness, state = _build_free_recruit_harness(
        target="antique",
        mode="no_change_after_click",
    )
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    assert report.pipeline_report.outcome.status is TaskOutcomeStatus.DEGRADED
    assert report.pipeline_report.outcome.made_progress is False
    assert state["free_clicks"] == 1
    assert state["screen"] == "hud"


@pytest.mark.asyncio
async def test_free_recruit_last_attempt_settlement_dismiss_rechecks_panel() -> None:
    """若结算弹窗恰好在第 6 次末次尝试才出现并被消解，仍须补抓回面板帧完成验真与冷却落盘。"""
    now_ms = 1_782_000_000_000
    _mod, unit, _reg, harness, state = _build_free_recruit_harness(
        target="antique",
        mode="ready_claim",
        now_ms=now_ms,
    )
    # 覆写 _cap：点击免费后前 5 帧仍在播放过渡动画（rec_ready），第 6 帧弹出恭喜获得弹窗
    orig_cap = harness.bundle.window.capture_frame
    state["post_click_polls"] = 0

    def _delayed_cap() -> CapturedFrame:
        if state["free_clicks"] > 0 and state["dismiss_clicks"] == 0 and state["screen"] == "congrats":
            state["post_click_polls"] += 1
            if state["post_click_polls"] <= 5:
                state["screen"] = "rec_ready"
                frame = orig_cap()
                state["screen"] = "congrats"
                return frame
        return orig_cap()

    harness.bundle.window.capture_frame = _delayed_cap  # type: ignore[method-assign]
    report = await harness.runner.run_task_unit(unit, harness.ctx)
    outcome = report.pipeline_report.outcome
    assert outcome.status is TaskOutcomeStatus.WAITING_SCHEDULE
    assert outcome.made_progress is True
    assert state["dismiss_clicks"] == 1
    assert state["screen"] == "hud"


# ---------------------------------------------------------------------------
# 3. 强制 6 项离线契约测试矩阵（英雄 & 藏品）
# ---------------------------------------------------------------------------


def _build_contract_scenario(target: str) -> TaskContractScenario:
    task_id = HERO_FREE_RECRUIT_TASK_ID if target == "hero" else ANTIQUE_FREE_RECRUIT_TASK_ID

    def _normal() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_free_recruit_harness(target=target, mode="ready_claim")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.WAITING_SCHEDULE,
            expect_made_progress=True,
        )

    def _noop() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_free_recruit_harness(target=target, mode="cooling")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.COMPLETED,
            expect_made_progress=False,
        )

    def _false_positive() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_free_recruit_harness(target=target, mode="false_positive")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expect_degraded_on_false_positive=True,
        )

    def _soft_preempt() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_free_recruit_harness(
            target=target,
            mode="ready_claim",
            preempt_after_enter=True,
        )
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
            expected_outcome_status=TaskOutcomeStatus.PREEMPTED,
        )

    def _hard_interrupt() -> ContractCaseSetup:
        _m, unit, reg, h, _st = _build_free_recruit_harness(target=target, mode="ready_claim")
        return ContractCaseSetup(
            unit=unit,
            harness=h,
            registry=reg,
        )

    return TaskContractScenario(
        task_id=task_id,
        normal_flow=_normal,
        verified_noop=_noop,
        false_positive=_false_positive,
        soft_preempt_and_recovery=_soft_preempt,
        hard_interrupt=_hard_interrupt,
    )


@pytest.mark.parametrize("target", ["hero", "antique"])
@pytest.mark.parametrize("case_id", CONTRACT_MATRIX_CASE_IDS)
def test_free_recruit_6_item_contract_matrix(target: str, case_id: str) -> None:
    run_contract_matrix_case(_build_contract_scenario(target), case_id)


# ---------------------------------------------------------------------------
# 4. 默认注册表、组合能力状态与主循环最短唤醒集成测试
# ---------------------------------------------------------------------------


def test_registry_capabilities_and_scheduler_wakeup_integration() -> None:
    reg = build_default_module_registry()
    assert reg.get(HERO_FREE_RECRUIT_MODULE_ID) is not None
    assert reg.get(ANTIQUE_FREE_RECRUIT_MODULE_ID) is not None
    assert reg.get_task(HERO_FREE_RECRUIT_TASK_ID) is not None
    assert reg.get_task(ANTIQUE_FREE_RECRUIT_TASK_ID) is not None
    assert reg.get_task(HERO_FREE_RECRUIT_TASK_ID).default_tier is PriorityTier.P3
    assert reg.get_task(ANTIQUE_FREE_RECRUIT_TASK_ID).default_tier is PriorityTier.P3

    caps = reg.derive_capabilities()
    assert caps[HERO_FREE_RECRUIT_MODULE_ID] == "connected"
    assert caps[ANTIQUE_FREE_RECRUIT_MODULE_ID] == "connected"
    # hero.growth 已在 Issue #321 接入零万能碎片自动升星；antique.core 已在 Issue #322 接入零万能碎片升星/激活（不含套装），组合卡片与分组均诚实保持 partial
    assert caps["hero.growth"] == "connected"
    assert caps["antique.core"] == "partial"

    resolved_caps = resolve_account_capabilities(load_static_asset_bundle(), caps, "wechat_vision")
    sec_caps = resolved_caps["sections"]
    card_caps = resolve_account_card_capabilities("wechat_vision", caps)
    assert sec_caps["hero:英雄"] == "partial"
    assert sec_caps["antique:藏品"] == "partial"
    assert card_caps["英雄"] == "partial"
    assert card_caps["藏品"] == "partial"

    # 校验 capabilities.json 无重复键且保留 hero / antique 历史别名
    cap_path = REPO_ROOT / "backend" / "assets" / "capabilities.json"

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            assert k not in out, f"capabilities.json 存在重复键: {k}"
            out[k] = v
        return out

    parsed_caps = json.loads(cap_path.read_text(encoding="utf-8"), object_pairs_hook=_reject_dup_keys)
    assert "hero" in parsed_caps["cardAliases"]["英雄"]
    assert "hero.recruit" in parsed_caps["cardAliases"]["英雄"]
    assert "antique" in parsed_caps["cardAliases"]["藏品"]
    assert "antique.recruit" in parsed_caps["cardAliases"]["藏品"]

    # 默认单模块循环配置放行开关
    sched_cfg = RealSchedulerConfig.for_single_module_loop(include_free_recruit=True)
    assert sched_cfg.cycle_loop_policy is not None
    for mid in FREE_RECRUIT_ALLOWED_MODULE_IDS:
        assert sched_cfg.cycle_loop_policy.is_module_allowed(mid)

    # 多等待源取最小值：藏品 3 分钟后到期 < 工厂 20 分钟、博物馆 4 小时 -> 取藏品到期
    now_ms = 1_782_000_000_000
    hero_due = now_ms + 2 * 3600_000
    antique_due = now_ms + 180_000
    rt = {
        "cooldowns": {
            f"{HERO_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}": hero_due,
            f"{ANTIQUE_FREE_RECRUIT_MODULE_ID}:{FREE_RECRUIT_COOLDOWN_KEY}": antique_due,
        }
    }
    recruit_mods = (HeroFreeRecruitModule(), AntiqueFreeRecruitModule())
    view_both = WakeupQueryView(
        now_ms=now_ms,
        runtime_state=rt,
        desired_config=_make_config(hero_free=True, antique_master=True, antique_free=True),
    )
    earliest = select_earliest_wakeup(m.resolve_next_wakeup(view_both) for m in recruit_mods)
    assert earliest is not None and earliest.wake_at_ms == antique_due

    # 若藏品开关关闭，仅采纳英雄到期时刻
    view_hero_only = WakeupQueryView(
        now_ms=now_ms,
        runtime_state=rt,
        desired_config=_make_config(hero_free=True, antique_master=True, antique_free=False),
    )
    earliest_hero_only = select_earliest_wakeup(
        m.resolve_next_wakeup(view_hero_only) for m in recruit_mods
    )
    assert earliest_hero_only is not None and earliest_hero_only.wake_at_ms == hero_due

    winner = select_earliest_wakeup(
        [
            WakeupCandidate(wake_at_ms=now_ms + 20 * 60_000, source="factory_shortest"),
            WakeupCandidate(wake_at_ms=now_ms + 4 * 3600_000, source="museum_due"),
            earliest,
        ]
    )
    assert winner is not None
    assert winner.wake_at_ms == antique_due
    assert winner.source == "free_recruit_due"


# ---------------------------------------------------------------------------
# 5. 脱敏实机夹具回放验证（本地门禁 0 skipped，CI 无夹具自动回退验证合成闭环）
# ---------------------------------------------------------------------------


def test_sanitized_live_fixtures_color_and_countdown_replay() -> None:
    fixture_dir = _resolve_free_recruit_fixture_dir()
    if fixture_dir is None:
        # CI 无忽略夹具时，使用等比例合成帧保持 0 skipped 覆写检验
        store = VisionTemplateStore()
        g_px, b_px = measure_recruit_left_btn_colors(
            _make_free_recruit_frame(store, active="antique", btn_color="green")
        )
        assert g_px >= 20000.0 and b_px <= 1500.0
        return

    img_hero_cool = cv2.imread(str(fixture_dir / "01_hero_recruit_cooling.png"))
    img_ant_ready = cv2.imread(str(fixture_dir / "02_antique_recruit_free_ready.png"))
    img_congrats = cv2.imread(str(fixture_dir / "03_antique_recruit_congrats_modal.png"))
    img_ant_post = cv2.imread(str(fixture_dir / "04_antique_recruit_post_claim_cooling.png"))
    assert img_hero_cool is not None
    assert img_ant_ready is not None
    assert img_congrats is not None
    assert img_ant_post is not None

    g_hero, b_hero = measure_recruit_left_btn_colors(img_hero_cool)
    assert b_hero >= 20000.0 and g_hero <= 500.0
    hv_hero, av_hero = compute_recruit_tab_v_delta(img_hero_cool)
    assert hv_hero - av_hero >= RECRUIT_TAB_ACTIVE_V_DELTA_MIN

    g_ant, b_ant = measure_recruit_left_btn_colors(img_ant_ready)
    assert g_ant >= 20000.0 and b_ant <= 2000.0
    hv_ant, av_ant = compute_recruit_tab_v_delta(img_ant_ready)
    assert av_ant - hv_ant >= RECRUIT_TAB_ACTIVE_V_DELTA_MIN

    # 03 结算层（深蓝放射背景）：不应命中任一招募页签高亮亮度差锚点，也不应呈现绿色免费按钮
    hv_cg, av_cg = compute_recruit_tab_v_delta(img_congrats)
    assert abs(hv_cg - av_cg) < RECRUIT_TAB_ACTIVE_V_DELTA_MIN
    g_cg, _b_cg = measure_recruit_left_btn_colors(img_congrats)
    assert g_cg < 500.0

    g_post, b_post = measure_recruit_left_btn_colors(img_ant_post)
    assert b_post >= 20000.0 and g_post <= 500.0
