"""搁浅的货轮奖励筛选（ADR-0034）词典归一化、筛选逻辑、模板匹配自学习、早停与实机回放测试。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.world._treasure_loot_card import build_treasure_loot_card
from backend.engine.modules.world.treasure_loot import (
    LOOT_COOLDOWN_KEY,
    WORLD_TREASURE_LOOT_MODULE_ID,
    WorldTreasureLootTask,
)
from backend.engine.modules.world.treasure_loot_rewards import (
    BUILTIN_REWARD_TEMPLATES_DIR,
    RewardSlotMatch,
    TreasureLootRewardMatcher,
    build_cargo_reward_catalog,
    default_cargo_reward_catalog,
    evaluate_reward_filter,
    inspect_unknown_reward_slot,
)
from backend.engine.modules.world.treasure_loot_vision import (
    LOOT_LEVEL_MEGA1,
    LOOT_REFRESH_BUFFER_MS,
    TreasureLootListObservation,
    TreasureLootListRow,
    TreasureLootOverview,
    TreasureLootResult,
    filter_eligible_plans_for_target,
    parse_fleet_loot_plans,
)
from backend.vision.ports import CapturedFrame, OcrLine
from tests.helpers.world_radar_fixtures import (
    FIXTURE_RELATIVE_DIR,
    REPO_ROOT,
    _git_common_dir_fixture_root,
)


def _locate_fixture_dir(name: str) -> Path | None:
    for root in (REPO_ROOT / FIXTURE_RELATIVE_DIR, _git_common_dir_fixture_root()):
        if root is not None and (root / name).is_dir():
            return root / name
    return None


def _ms(hour: int, minute: int = 5) -> int:
    return int(datetime(2026, 12, 28, hour, minute, 0, tzinfo=SHANGHAI_TZ).timestamp() * 1000)


def _make_cycle(
    desired_config: dict[str, Any] | None = None,
    runtime_state: dict[str, Any] | None = None,
) -> CycleContext:
    return CycleContext(
        account_id=1,
        epoch=1,
        day_key="2026-12-28",
        desired_config=desired_config or {},
        runtime_state=runtime_state or {},
        projection={},
        sink=None,
    )


# ---------------------------------------------------------------------------
# 1. 候选词典双向归一化与筛选评估
# ---------------------------------------------------------------------------


def test_cargo_reward_catalog_normalization_and_extension() -> None:
    cat = default_cargo_reward_catalog()
    assert cat.normalize("RUBY") == "RUBY"
    assert cat.normalize("钻石") == "RUBY"
    assert cat.normalize("强化石") == "精铁"
    assert cat.normalize("传说装备材料自选") == "橙装材料自选包"
    assert cat.normalize("传说装备材料自选包") == "橙装材料自选包"
    assert cat.normalize("米娅碎片") == "波雅碎片"
    assert cat.normalize("传说技能书 x6") == "橙技能书"
    assert cat.display_label("RUBY") == "钻石"
    assert cat.display_label("装备洗炼石") == "传说装备洗刷皂"

    ext = build_cargo_reward_catalog(
        extra_entries=[{"value": "custom_core", "label": "传说海兽晶核"}]
    )
    assert ext.normalize("传说海兽晶核") == "custom_core"
    assert ext.display_label("custom_core") == "传说海兽晶核"


def test_evaluate_reward_filter_all_modes_and_fail_closed() -> None:
    # 未开启筛选：直接放行
    assert evaluate_reward_filter(
        filter_reward=False,
        reward_match_mode="all",
        reward_match_count=2,
        reward_filter=frozenset({"橙技能书"}),
        required_reward="RUBY",
        excluded_rewards=frozenset({"GOLD"}),
        observed_rewards=["GOLD"],
        has_unknown_slot=True,
    )

    # 排除名单优先于必含与想要
    assert not evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="any",
        reward_match_count=2,
        reward_filter=frozenset({"橙技能书"}),
        required_reward="RUBY",
        excluded_rewards=frozenset({"GOLD"}),
        observed_rewards=["RUBY", "橙技能书", "GOLD"],
    )

    # 存在未知图标且配置了排除名单 -> Fail-Closed 拒发
    assert not evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="any",
        reward_match_count=2,
        reward_filter=frozenset({"RUBY"}),
        required_reward=None,
        excluded_rewards=frozenset({"GOLD"}),
        observed_rewards=["RUBY"],
        has_unknown_slot=True,
    )

    # 未配置排除名单，且已识别图标已满足正向条件 -> 允许放行
    assert evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="any",
        reward_match_count=2,
        reward_filter=frozenset({"RUBY"}),
        required_reward=None,
        excluded_rewards=frozenset(),
        observed_rewards=["RUBY"],
        has_unknown_slot=True,
    )

    # all 模式：想要 + 固定并集必须全命中
    assert evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="all",
        reward_match_count=2,
        reward_filter=frozenset({"橙技能书", "RUBY"}),
        required_reward="装备洗炼石",
        excluded_rewards=frozenset(),
        observed_rewards=["橙技能书", "RUBY", "装备洗炼石", "精铁"],
    )
    assert not evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="all",
        reward_match_count=2,
        reward_filter=frozenset({"橙技能书", "RUBY"}),
        required_reward="装备洗炼石",
        excluded_rewards=frozenset(),
        observed_rewards=["橙技能书", "装备洗炼石"],
    )

    # any 模式：有固定项时必含存在即通过；无固定项时至少命中一种
    assert evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="any",
        reward_match_count=2,
        reward_filter=frozenset({"橙技能书"}),
        required_reward="装备洗炼石",
        excluded_rewards=frozenset(),
        observed_rewards=["装备洗炼石", "精铁"],
    )
    assert not evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="any",
        reward_match_count=2,
        reward_filter=frozenset({"橙技能书"}),
        required_reward="装备洗炼石",
        excluded_rewards=frozenset(),
        observed_rewards=["橙技能书", "精铁"],
    )

    # count 模式：固定项只计一次，去重并集命中 >= N
    assert not evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="count",
        reward_match_count=2,
        reward_filter=frozenset({"装备洗炼石", "橙技能书"}),
        required_reward="装备洗炼石",
        excluded_rewards=frozenset(),
        observed_rewards=["装备洗炼石", "精铁"],
    )
    assert evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="count",
        reward_match_count=2,
        reward_filter=frozenset({"装备洗炼石", "橙技能书", "RUBY"}),
        required_reward="装备洗炼石",
        excluded_rewards=frozenset(),
        observed_rewards=["装备洗炼石", "RUBY"],
    )

    # 想要与固定均为空时仅排除名单生效
    assert evaluate_reward_filter(
        filter_reward=True,
        reward_match_mode="all",
        reward_match_count=2,
        reward_filter=frozenset(),
        required_reward=None,
        excluded_rewards=frozenset({"GOLD"}),
        observed_rewards=["RUBY"],
    )


def test_parse_fleet_loot_plans_and_filter_with_rewards() -> None:
    cfg = {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 5,
                        "hours": [],
                        "participationMode": "stop_when_full",
                        "departureProgressMax": 99,
                        "maxPersonalProgress": 20,
                        "repeatAttack": False,
                        "filterReward": True,
                        "rewardMatchMode": "any",
                        "rewardMatchCount": 2,
                        "rewardFilter": ["钻石", "橙技能书"],
                        "requiredReward": "传说装备洗刷皂",
                        "excludedRewards": ["金币"],
                    }
                ],
            }
        }
    }
    plans = parse_fleet_loot_plans(cfg)
    assert len(plans) == 1
    p = plans[0]
    assert p.filter_reward is True
    assert p.reward_filter == frozenset({"RUBY", "橙技能书"})
    assert p.required_reward == "装备洗炼石"
    assert p.excluded_rewards == frozenset({"GOLD"})

    # 命中必含且无排除 -> 通过
    ok = filter_eligible_plans_for_target(
        plans,
        level_code=LOOT_LEVEL_MEGA1,
        now_ms=_ms(20),
        daily_rewards_remaining=3,
        require_personal_progress=False,
        observed_rewards=("装备洗炼石", "精铁"),
        has_unknown_reward=False,
    )
    assert [x.fleet_index for x in ok] == [0]

    # 未传入 observed_rewards -> 保守拒发
    blocked = filter_eligible_plans_for_target(
        plans,
        level_code=LOOT_LEVEL_MEGA1,
        now_ms=_ms(20),
        daily_rewards_remaining=3,
        require_personal_progress=False,
    )
    assert blocked == ()


# ---------------------------------------------------------------------------
# 2. 内置模板库 & 未知图标点击详情自学习闭环
# ---------------------------------------------------------------------------


def test_builtin_reward_templates_loaded_and_self_learning_loop(
    tmp_path: Path,
) -> None:
    builtin_matcher = TreasureLootRewardMatcher(learned_dir=tmp_path / "empty_learned")
    assert builtin_matcher.template_count >= 29

    # 构造只含 1 个内置模板的隔离匹配器，模拟遇到未收录的「传说技能书」图标
    sub_builtin = tmp_path / "builtin"
    sub_learned = tmp_path / "learned"
    sub_builtin.mkdir()
    ruby_img = cv2.imread(str(BUILTIN_REWARD_TEMPLATES_DIR / "RUBY.png"))
    book_img = cv2.imread(str(BUILTIN_REWARD_TEMPLATES_DIR / "橙技能书.png"))
    assert ruby_img is not None and book_img is not None
    cv2.imwrite(str(sub_builtin / "RUBY.png"), ruby_img)

    matcher = TreasureLootRewardMatcher(
        builtin_dir=sub_builtin,
        learned_dir=sub_learned,
    )
    val_before, _, _, _ = matcher.match_patch(book_img)
    assert val_before is None

    # 模拟点击未知图标后弹出说明浮层，OCR 识出「传说技能书」并自动落盘学习
    clicks: list[tuple[float, float, str]] = []

    class _FakeDriver:
        def click(self, x: float, y: float, **kwargs: Any) -> None:
            clicks.append((x, y, str(kwargs.get("label", ""))))

    class _FakeClock:
        def now_ms(self) -> int:
            return _ms(20)

        def sleep_interruptible(self, secs: float) -> None:
            pass

    class _FakeWindow:
        def capture_frame(self) -> CapturedFrame:
            return CapturedFrame(
                frame_bgr=np.zeros((1674, 894, 3), dtype=np.uint8),
                timestamp_s=float(_ms(20)) / 1000.0,
                frame_id="tooltip_frame",
            )

    class _FakeVision:
        def ocr_roi(self, image_bgr: Any, roi: Any, **kwargs: Any) -> list[OcrLine]:
            return [OcrLine(text="传说技能书", confidence=0.99, bbox=(300, 500, 180, 40))]

    class _FakePorts:
        input_driver = _FakeDriver()
        clock = _FakeClock()
        window = _FakeWindow()
        vision = _FakeVision()

    ctx = TaskExecutionContext(
        account_id=1,
        epoch="e1",
        day_key="2026-12-28",
        desired_config={},
        ports=_FakePorts(),
    )
    slot = RewardSlotMatch(
        slot_index=1,
        bbox=(409, 519, 497, 607),
        click_pt=(453.0, 563.0),
        recognized=False,
    )
    learned = inspect_unknown_reward_slot(
        ctx,
        slot=slot,
        patch_bgr=book_img,
        matcher=matcher,
        settle_s=0.0,
    )
    assert learned == "橙技能书"
    assert (sub_learned / "橙技能书.png").is_file()
    assert len(clicks) == 2  # 1 次点图标 + 1 次点空白关闭

    # 内存已热更新，且重启重新加载学习目录后也能零点击直接秒认
    val_after, lbl_after, sc_after, _ = matcher.match_patch(book_img)
    assert val_after == "橙技能书"
    assert lbl_after == "传说技能书"
    assert sc_after >= 0.95

    reloaded = TreasureLootRewardMatcher(
        builtin_dir=sub_builtin,
        learned_dir=sub_learned,
    )
    val_reloaded, _, _, _ = reloaded.match_patch(book_img)
    assert val_reloaded == "橙技能书"


def test_reward_slot_4_clamps_left_of_right_shop_and_skips_forbidden_overlap() -> None:
    """回归：槽位 4 (709..797) 点击点必须左偏至 <=738 避免抖动压到 right_shop_and_packs_col(x1=755)；
    完全落入 shortage_modal_buy_diamond 的行 3 槽位应零点击安全跳过，绝不触发安全熔断。"""
    from backend.engine.modules.world.treasure_loot_rewards import (
        REWARD_SLOT_CLICK_SAFE_RADIUS_PX,
        resolve_safe_reward_slot_click_pt,
    )
    from backend.vision.calibration import DEFAULT_CALIBRATION

    # 1. 行 0 第 5 个奖励槽 (709, 519, 797, 607)：原中点 753 距 x1=755 仅 2px，修正后须左偏且抖动包络全安全
    pt_slot4 = resolve_safe_reward_slot_click_pt((709, 519, 797, 607))
    assert pt_slot4 is not None
    assert 709.0 <= pt_slot4[0] <= 738.0
    assert pt_slot4[1] == pytest.approx(563.0)
    for dx in (-REWARD_SLOT_CLICK_SAFE_RADIUS_PX, 0.0, REWARD_SLOT_CLICK_SAFE_RADIUS_PX):
        for dy in (-REWARD_SLOT_CLICK_SAFE_RADIUS_PX, 0.0, REWARD_SLOT_CLICK_SAFE_RADIUS_PX):
            assert DEFAULT_CALIBRATION.check_forbidden_click(pt_slot4[0] + dx, pt_slot4[1] + dy) is None

    # 2. 行 3 槽位 1 (409, 1255, 497, 1343) 完全落入 shortage_modal_buy_diamond (315..585, 1215..1350)
    assert resolve_safe_reward_slot_click_pt((409, 1255, 497, 1343)) is None

    clicks: list[tuple[float, float, str]] = []

    class _NoClickDriver:
        def click(self, x: float, y: float, *, safe_radius_px: float | None = None, label: str = "") -> None:
            clicks.append((x, y, label))

    class _StubPorts:
        input_driver = _NoClickDriver()
        clock = None
        window = None
        vision = None

    ctx = TaskExecutionContext(
        account_id=1,
        epoch="e1",
        day_key="2026-12-31",
        desired_config={},
        ports=_StubPorts(),
    )
    blocked_slot = RewardSlotMatch(
        slot_index=1,
        bbox=(409, 1255, 497, 1343),
        click_pt=(453.0, 1299.0),
        recognized=False,
    )
    res = inspect_unknown_reward_slot(
        ctx,
        slot=blocked_slot,
        patch_bgr=None,
        matcher=TreasureLootRewardMatcher(),
        settle_s=0.0,
    )
    assert res is None
    assert clicks == []


# ---------------------------------------------------------------------------
# 3. 实机夹具跨 worktree 回归测试（本地必跑 0 skipped）
# ---------------------------------------------------------------------------


def test_live_fixtures_list_and_target_reward_recognition() -> None:
    fix_old = _locate_fixture_dir("treasure_loot_live")
    fix_new = _locate_fixture_dir("treasure_loot_rewards_20261228")
    if fix_old is None and fix_new is None:
        pytest.skip("CI 环境无本地实机夹具，跳过实机截图回放")

    matcher = TreasureLootRewardMatcher()

    if fix_new is not None and (fix_new / "05_list_page_00.png").is_file():
        img0 = cv2.imread(str(fix_new / "05_list_page_00.png"))
        assert img0 is not None
        # 行 0 万吨货轮 5 槽位精准识别
        obs0, _ = matcher.observe_list_row(img0, row_roi=(220, 390, 680, 520))
        assert not obs0.has_unknown_slot
        assert obs0.recognized_values == (
            "装备洗炼石",
            "成龙碎片",
            "紫藏品经验",
            "精铁",
            "RUBY",
        )
        # 行 1 中型货轮26
        obs1, _ = matcher.observe_list_row(img0, row_roi=(220, 640, 680, 770))
        assert not obs1.has_unknown_slot
        assert obs1.recognized_values == (
            "初级专武材料",
            "紫装材料自选包",
            "紫藏品经验",
            "RUBY",
        )

    if fix_old is not None and (fix_old / "12_world_cargo_ship_target.png").is_file():
        tgt_img = cv2.imread(str(fix_old / "12_world_cargo_ship_target.png"))
        assert tgt_img is not None
        tgt_obs, _ = matcher.observe_target_popup(tgt_img)
        assert not tgt_obs.has_unknown_slot
        assert tgt_obs.recognized_values == ("蓝装材料自选包", "宠物经验", "RUBY")


# ---------------------------------------------------------------------------
# 4. 扫描早停（只抢万吨且仅 1 艘不合奖励时 0 滚动早停）与能力注册
# ---------------------------------------------------------------------------


def test_mega_only_reward_mismatch_early_stops_without_scrolling() -> None:
    drags: list[str] = []

    class _FakeDriver:
        def click(self, x: float, y: float, **kwargs: Any) -> None:
            pass

        def drag(self, *args: Any, **kwargs: Any) -> None:
            drags.append(str(kwargs.get("label", "")))

    class _FakeClock:
        def now_ms(self) -> int:
            return _ms(20)

        def sleep_interruptible(self, secs: float) -> None:
            pass

    class _FakePorts:
        input_driver = _FakeDriver()
        clock = _FakeClock()

    cfg = {
        "world": {
            "treasureLoot": {
                "enabled": True,
                "fleets": [
                    {
                        "enabled": True,
                        "levels": 5,  # 仅万吨货轮
                        "hours": [],
                        "participationMode": "stop_when_full",
                        "departureProgressMax": 99,
                        "maxPersonalProgress": 20,
                        "repeatAttack": False,
                        "filterReward": True,
                        "rewardMatchMode": "all",
                        "rewardFilter": ["橙技能书"],
                        "requiredReward": None,
                        "excludedRewards": [],
                    }
                ],
            }
        }
    }
    plans = list(parse_fleet_loot_plans(cfg))
    ctx = TaskExecutionContext(
        account_id=1,
        epoch="e1",
        day_key="2026-12-28",
        desired_config=cfg,
        ports=_FakePorts(),
    )
    overview = TreasureLootOverview(
        is_overview_panel=True,
        refresh_in_s=1800,
        mega_remaining=1,
        medium_remaining=3,
        small_remaining=5,
        daily_rewards_remaining=3,
    )
    list_obs = TreasureLootListObservation(
        is_list_panel=True,
        rows=(
            TreasureLootListRow(
                row_index=0,
                name="万吨货轮",
                level_code=LOOT_LEVEL_MEGA1,
                occupying_fleets=2,
                rewards=("装备洗炼石", "成龙碎片", "紫藏品经验", "精铁", "RUBY"),
                reward_labels=("传说装备洗刷皂", "微醺之龙碎片", "史诗藏品经验", "强化石", "钻石"),
                has_unknown_reward=False,
            ),
            TreasureLootListRow(
                row_index=1,
                name="中型货轮26",
                level_code="medium",
                occupying_fleets=0,
            ),
        ),
    )

    task = WorldTreasureLootTask()
    outcome = task._scan_list_and_dispatch(
        ctx,
        list_obs=list_obs,
        plans=plans,
        daily_rem=3,
        now_ms=_ms(20),
        settle=0.0,
        recent_ops=[],
        overview=overview,
    )
    assert outcome.dispatched_count == 0
    assert outcome.transient_retry is False  # 绝不误判为瞬态漏识走 30s 反复重试
    assert "奖励" in outcome.skipped_reason
    assert drags == []  # 看完唯一 1 艘万吨后立即早停，0 次向下翻中/小型货轮


def test_adr0029_implemented_paths_and_card_reward_display() -> None:
    impl = set(WorldTreasureLootTask.descriptor.implemented_config_paths)
    watched = set(WorldTreasureLootTask.descriptor.watched_config_paths)
    for idx in range(3):
        for field in (
            "filterReward",
            "rewardMatchMode",
            "rewardMatchCount",
            "rewardFilter",
            "requiredReward",
            "excludedRewards",
        ):
            assert f"world.treasureLoot.fleets.{idx}.{field}" in impl
            assert ("world", "treasureLoot", "fleets", str(idx), field) in watched

    now_ms = _ms(20)
    res = TreasureLootResult(
        verified=True,
        dispatched_count=1,
        dispatched_entries=(
            {
                "targetName": "万吨货轮",
                "levelCode": LOOT_LEVEL_MEGA1,
                "fleetIndices": [0],
                "rewards": ["装备洗炼石", "RUBY"],
                "rewardLabels": ["传说装备洗刷皂", "钻石"],
            },
        ),
        daily_rewards_remaining=2,
        mega_remaining=1,
        medium_remaining=3,
        small_remaining=5,
        next_due_at_ms=now_ms + 3600_000 + LOOT_REFRESH_BUFFER_MS,
    )
    cycle = _make_cycle(
        runtime_state={
            "cooldowns": {
                f"{WORLD_TREASURE_LOOT_MODULE_ID}:{LOOT_COOLDOWN_KEY}": res.next_due_at_ms
            }
        }
    )
    card = build_treasure_loot_card(
        cycle,
        module_id=WORLD_TREASURE_LOOT_MODULE_ID,
        result=res,
        enabled=True,
        now_ms=now_ms,
    )
    assert "传说装备洗刷皂" in card.latest["desc"]
    assert "钻石" in card.latest["desc"]
