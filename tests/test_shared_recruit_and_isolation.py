"""Unit tests for backend.engine.shared.recruit and AST isolation/acyclicity of backend.engine.shared."""

from __future__ import annotations

import ast
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.engine.core.contracts import (
    EligibilityView,
    FinishScope,
    PriorityTier,
    TaskDescriptor,
    TaskEligibilityStatus,
    TaskRole,
)
from backend.engine.shared import recruit
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine

_CST = timezone(timedelta(hours=8))
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SHARED_DIR = _REPO_ROOT / "backend" / "engine" / "shared"


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=_CST).timestamp() * 1000)


# ---------------------------------------------------------------------------
# recruit panel & config predicates
# ---------------------------------------------------------------------------


def test_recruit_panel_verification_requires_v_delta_and_orthogonal_keywords() -> None:
    frame_bgr = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    # Brighten hero tab (300..535, 1495..1595) relative to dark antique tab
    frame_bgr[1495:1595, 300:535] = (200, 200, 200)
    frame_bgr[1495:1595, 575:815] = (50, 50, 50)
    frame = CapturedFrame(frame_bgr=frame_bgr, timestamp_s=1.0, frame_id="hero_panel")

    def _ctx_with_ocr(text: str) -> SimpleNamespace:
        return SimpleNamespace(
            ports=SimpleNamespace(
                vision=SimpleNamespace(
                    ocr_backend=SimpleNamespace(_resolver=lambda *_a, **_k: []),
                    get_frame_ocr_cache=None,
                    ocr_roi=lambda _bgr, _roi, *, frame_id, roi_name: [
                        OcrLine(text=text, confidence=0.95, bbox=(0, 0, 50, 20))
                    ]
                    if roi_name == "recruit_cta_band"
                    else [],
                )
            )
        )

    ok_ver = recruit.verify_recruit_panel_context(
        _ctx_with_ocr("招募10次"), frame, target="hero"  # type: ignore[arg-type]
    )
    assert ok_ver.verified is True
    assert ok_ver.v_delta >= 40.0

    # Opposite keyword present -> rejected
    opp_ver = recruit.verify_recruit_panel_context(
        _ctx_with_ocr("招募10次 搜集10次"), frame, target="hero"  # type: ignore[arg-type]
    )
    assert opp_ver.verified is False
    assert "对侧" in opp_ver.reason

    # Checking antique target when hero tab is brighter -> V-delta negative -> rejected
    wrong_tab = recruit.verify_recruit_panel_context(
        _ctx_with_ocr("搜集10次"), frame, target="antique"  # type: ignore[arg-type]
    )
    assert wrong_tab.verified is False
    assert wrong_tab.v_anchor_ok is False


def test_recruit_config_switch_predicates() -> None:
    cfg = {
        "hero": {"recruit": {"enabled": True, "paid": True, "task": False}},
        "antique": {
            "enabled": True,
            "upgrade": False,
            "activate": True,
            "recruit": {"enabled": True, "paid": False},
        },
        "welfare": {"rewardedAd": {"enabled": True, "heroRecruit": {"enabled": False}}},
    }
    assert recruit.is_hero_free_recruit_enabled(cfg) is True
    assert recruit.is_hero_paid_recruit_enabled(cfg) is True
    assert recruit.is_hero_recruit_task_enabled(cfg) is False
    assert recruit.is_antique_free_recruit_enabled(cfg) is True
    assert recruit.is_antique_paid_recruit_enabled(cfg) is False
    assert recruit.is_antique_cultivation_enabled(cfg) is True

    enabled, reason = recruit.is_ad_recruit_enabled(
        SimpleNamespace(desired_config=cfg), config_subkey="heroRecruit"
    )
    assert enabled is False
    assert reason == "heroRecruit_subswitch_disabled"


# ---------------------------------------------------------------------------
# free recruit & batch recruit vision/runner/card seams
# ---------------------------------------------------------------------------


def test_free_recruit_countdown_and_button_state_classification() -> None:
    assert recruit.parse_free_recruit_countdown_s("11:22:33后免费") == 11 * 3600 + 22 * 60 + 33
    assert recruit.parse_free_recruit_countdown_s("05:10后免费") == 310
    assert recruit.parse_free_recruit_countdown_s("无倒计时") is None

    # Bright green left button (120..420, 1180..1340) + "免费" -> ready
    green_bgr = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    green_bgr[1210:1310, 150:380] = (0, 220, 0)
    frame = CapturedFrame(frame_bgr=green_bgr, timestamp_s=1.0, frame_id="free_ready")

    ctx = SimpleNamespace(
        ports=SimpleNamespace(
            vision=SimpleNamespace(
                ocr_backend=SimpleNamespace(_resolver=lambda *_a, **_k: []),
                get_frame_ocr_cache=None,
                ocr_roi=lambda _bgr, _roi, *, frame_id, roi_name: [
                    OcrLine(text="免费", confidence=0.99, bbox=(0, 0, 50, 20))
                ]
                if roi_name == "recruit_left_btn"
                else [],
            )
        )
    )
    probe = recruit.probe_free_recruit_state(ctx, frame)  # type: ignore[arg-type]
    assert probe.state == "ready"

    # Countdown present -> cooling even if OCR contains "免费" ("后免费")
    ctx_cd = SimpleNamespace(
        ports=SimpleNamespace(
            vision=SimpleNamespace(
                ocr_backend=SimpleNamespace(_resolver=lambda *_a, **_k: []),
                get_frame_ocr_cache=None,
                ocr_roi=lambda _bgr, _roi, *, frame_id, roi_name: [
                    OcrLine(text="02:00:00后免费", confidence=0.99, bbox=(0, 0, 50, 20))
                ],
            )
        )
    )
    probe_cd = recruit.probe_free_recruit_state(ctx_cd, frame)  # type: ignore[arg-type]
    assert probe_cd.state == "unknown"  # strong green + countdown -> refuses to blind click


def test_batch_recruit_vision_parsers_and_quota_policy() -> None:
    # Ticket balance picks rightmost capsule, rejects ratios/empty
    lines = [
        OcrLine(text="12345", confidence=0.95, bbox=(10, 10, 80, 40)),
        OcrLine(text="260", confidence=0.95, bbox=(200, 10, 280, 40)),
    ]
    assert recruit.parse_ticket_balance(lines, roi_width=345) == 260
    assert (
        recruit.parse_ticket_balance(
            [OcrLine(text="1/3", confidence=0.95, bbox=(10, 10, 40, 40))], roi_width=345
        )
        is None
    )

    assert recruit.parse_right_batch_size("招募50次", target="hero") == 50
    assert recruit.parse_right_batch_size("搜集50次", target="hero") is None
    assert recruit.parse_right_batch_size("搜集10次", target="antique") == 10

    assert recruit.parse_task_chest_progress("842/1000") == (842, 1000)
    assert recruit.parse_task_chest_progress("(2/3)") is None

    assert recruit.detect_diamond_shortage_prompt("钻石不足，是否购买钻石？") is True
    assert recruit.detect_diamond_shortage_prompt("招募10次") is False

    assert (
        recruit.can_afford_quota(
            batch_size=50, cards_consumed=250, target_cards=270, allow_overshoot_50=True
        )
        is True
    )
    assert (
        recruit.can_afford_quota(
            batch_size=50, cards_consumed=250, target_cards=270, allow_overshoot_50=False
        )
        is False
    )


def test_public_recruit_base_classes_eligibility_and_card_merge() -> None:
    class _DummyFreeTask(recruit.BaseFreeRecruitTask):
        recruit_target: recruit.RecruitTarget = "hero"
        target_label = "英雄免费招募"
        card_name = "英雄"
        tab_safe_pt = recruit.HERO_TAB_SAFE_PT
        descriptor = TaskDescriptor(
            task_id="hero.recruit:free",
            display_name="英雄免费招募",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            finish_scope=FinishScope.CYCLE,
        )

        def _is_enabled(self, cfg_or_view):
            return recruit.is_hero_free_recruit_enabled(cfg_or_view)

    class _DummyBatchTask(recruit.BaseBatchRecruitTask):
        recruit_target: recruit.RecruitTarget = "antique"
        weekly_sub_key = "antique"
        target_label = "藏品批量搜集"
        card_name = "藏品"
        tab_safe_pt = recruit.ANTIQUE_TAB_SAFE_PT
        descriptor = TaskDescriptor(
            task_id="antique.recruit:paid",
            display_name="藏品批量搜集",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            finish_scope=FinishScope.CYCLE,
        )

        def _is_enabled(self, cfg_or_view):
            return recruit.is_antique_paid_recruit_enabled(cfg_or_view)

    class _DummyAdTask(recruit.BaseAdRecruitClaimTask):
        recruit_target: recruit.RecruitTarget = "antique"
        config_subkey = "antiqueRecruit"
        target_label = "藏品视频搜集"
        tab_safe_pt = recruit.ANTIQUE_TAB_SAFE_PT
        descriptor = TaskDescriptor(
            task_id="antique.adRecruit:claim",
            display_name="藏品视频搜集",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P3,
            finish_scope=FinishScope.CYCLE,
        )

    now_thu = _ts_ms(2026, 12, 24, 10, 40, 0)  # Thursday
    view_free = EligibilityView(
        account_id=1,
        day_key="2026-12-24",
        now_ms=now_thu,
        desired_config={"hero": {"recruit": {"enabled": True}}},
        runtime_state={"cooldowns": {"hero.recruit:free_next_due_at": now_thu + 60_000}},
    )
    el_free = _DummyFreeTask(module_id="hero.recruit").evaluate_eligibility(view_free)
    assert el_free.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_free.wake_at_ms == now_thu + 60_000

    # Antique batch suppressed on Thursday when weekly antique gating enabled
    view_batch = EligibilityView(
        account_id=1,
        day_key="2026-12-24",
        now_ms=now_thu,
        desired_config={
            "antique": {"enabled": True, "recruit": {"enabled": True, "paid": True}},
            "activity": {"weekly": {"enabled": True, "antique": {"enabled": True}}},
        },
    )
    el_batch = _DummyBatchTask(module_id="antique.recruit").evaluate_eligibility(view_batch)
    assert el_batch.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert el_batch.reason == "weekly_antique_non_event_day"

    # Ad recruit runnable in second half hour when enabled
    view_ad = EligibilityView(
        account_id=1,
        day_key="2026-12-24",
        now_ms=now_thu,
        desired_config={"welfare": {"rewardedAd": {"enabled": True, "antiqueRecruit": {"enabled": True}}}},
    )
    el_ad = _DummyAdTask(module_id="antique.adRecruit").evaluate_eligibility(view_ad)
    assert el_ad.status is TaskEligibilityStatus.RUNNABLE

    # Free card + batch card merge
    ctx = SimpleNamespace(
        now_ms=lambda: now_thu,
        desired_config={"hero": {"recruit": {"enabled": True, "paid": True}}},
        runtime_state={},
        daily_ledger={},
        get_module_output=lambda _tid: None,
    )
    base_card = recruit.build_free_recruit_card(
        ctx,  # type: ignore[arg-type]
        module_id="hero.recruit",
        task_id="hero.recruit:free",
        card_name="英雄",
        target_label="英雄免费招募",
        switch_hint="英雄 › 免费招募",
        enabled=True,
    )
    merged = recruit.merge_batch_recruit_into_card(
        base_card,
        ctx,  # type: ignore[arg-type]
        target="hero",
        module_id="hero.recruit",
        task_id="hero.recruit:paid",
        paid_enabled=True,
    )
    assert len(base_card.header_stats) == 1
    assert len(merged.header_stats) == 2


# ---------------------------------------------------------------------------
# AST architecture isolation & internal DAG acyclicity guard
# ---------------------------------------------------------------------------


def _collect_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
    return imports


def test_shared_layer_has_zero_forbidden_imports_and_is_acyclic_dag() -> None:
    forbidden_prefixes = (
        "backend.engine.modules",
        "backend.engine.real_engine",
        "backend.engine.safety_runtime",
        "backend.engine.three_module_loop",
        "backend.engine.mock_engine",
        "backend.store",
        "backend.routes",
        "backend.app",
        "backend.cli",
    )

    py_files = sorted(_SHARED_DIR.rglob("*.py"))
    assert py_files, "backend/engine/shared must contain Python modules"

    graph: dict[str, set[str]] = {}
    module_names: set[str] = set()

    for path in py_files:
        rel = path.relative_to(_REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        mod_name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        module_names.add(mod_name)
        graph.setdefault(mod_name, set())

    violations: list[str] = []
    for path in py_files:
        rel = path.relative_to(_REPO_ROOT).with_suffix("")
        parts = list(rel.parts)
        mod_name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        for imp in _collect_imports(path):
            for bad in forbidden_prefixes:
                if imp == bad or imp.startswith(bad + "."):
                    violations.append(f"{mod_name} -> {imp}")
            if imp.startswith("backend.engine.shared"):
                # Resolve to exact module in graph (ignore self)
                target = imp
                while target and target not in module_names:
                    target = target.rsplit(".", 1)[0] if "." in target else ""
                if target and target != mod_name:
                    graph[mod_name].add(target)

    assert not violations, f"Forbidden imports in backend/engine/shared: {violations}"

    # Verify strict acyclicity via DFS 3-color cycle detection
    white, gray, black = 0, 1, 2
    color: dict[str, int] = {m: white for m in graph}
    cycles: list[list[str]] = []

    def _dfs(node: str, stack: list[str]) -> None:
        color[node] = gray
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if color.get(nxt, white) == gray:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
            elif color.get(nxt, white) == white:
                _dfs(nxt, stack)
        stack.pop()
        color[node] = black

    for m in sorted(graph):
        if color[m] == white:
            _dfs(m, [])

    assert not cycles, f"Import cycles detected inside backend/engine/shared: {cycles}"
