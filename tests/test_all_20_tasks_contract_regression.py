"""工单 #114（Spec #107 最终 Contract 收口）：全量 20 任务零双轨验收、AST 防回退守护、第 14 玩法零内核改扩展性、启动期硬校验与 CLI 离线冒烟。

覆盖验收标准：
1. `build_default_module_registry()` 全部 13 模块 **20 个调度任务** 100% 满足原生 `AutonomousTaskUnit` 契约，
   且 20/20 任务均已纳入离线 6 项契约测试矩阵（批次 A/B/C），零跳过、零豁免、零旧桥接器；
2. 静态 / AST 防回退守护：调度内核（`scheduler.py`、`task_control.py`、`executor.py`、`ledger.py`、`fact_store.py`、`runner.py`、
   `contracts.py`、`registry.py`、`context.py`）与 `real_engine.py` 中严禁残留按具体玩法模块名/任务名硬编码的开关表、
   资格表、配置分支表、规范目录副本、私有方法反射及已退役 `CycleContext` 裸字段/旧阶段 2 死方法；
3. 扩展性端到端验收：新增自定义第 14 个全新玩法模块（零内核修改），自动接入停机/运行双态快照、
   `watched_config_paths` 热更新重激活、`FactStore`/`ResourceRequest` 双向依赖与 `StandaloneTaskRunner` / `cli.py run-task` 独立运行；
4. `ModuleRegistry.register(...)` 启动期硬校验：对未实现完整自治契约的旧形态/半成品模块启动期立即报错拒绝注册；
5. `cli.py run-task` 离线冒烟：覆盖五类 `TaskRole` 代表性真实注册任务 `--dry-run --json` 全绿。
"""

from __future__ import annotations

import ast
import asyncio
import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.engine.assembly import build_default_module_registry
from backend.engine.core import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CycleContext,
    EligibilityView,
    EntryVerificationResult,
    FactProvision,
    FactRequirement,
    FactScope,
    FinishScope,
    ModuleDescriptor,
    ModuleRegistry,
    PriorityTier,
    SharedResourceLedger,
    StandaloneTaskRunner,
    TaskDescriptor,
    TaskEligibility,
    TaskEligibilityStatus,
    TaskExecutionContext,
    TaskExecutionDraft,
    TaskRole,
    TaskScheduler,
    TaskState,
    build_static_scheduler_snapshot,
)
from backend.engine.runtime.window_mutex import FakeWindowLockProbe
from backend.engine.protocol import EngineSink
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.store.database import StateStore
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.cli import main as cli_main
from backend.vision.ports import OcrLine
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import (
    CONTRACT_MATRIX_CASE_IDS,
    synthesize_clean_hud_frame,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_13_MODULE_IDS: frozenset[str] = frozenset(
    {
        "island.basic",
        "island.building",
        "island.farm",
        "island.factory",
        "island.gather.salvage",
        "island.gather.fishing",
        "island.gather.diving",
        "island.floater",
        "island.cargo",
        "island.choiceEvent",
        "guild.order",
        "island.resident",
        "activity.weekOrder",
        "island.museum",
        "island.equip",
        "island.pet.breed",
        "island.homeland",
        "hero.growth",
        "hero.recruit",
        "antique.recruit",
        "antique.core",
        "welfare.daily",
        "welfare.adShop",
        "hero.adRecruit",
        "antique.adRecruit",
        "battle.arena",
        "battle.league",
        "battle.trial",
        "battle.trial.adSweep",
        "battle.stage.adAfk",
        "world.radar",
        "world.treasureLoot",
        "cityWar.core",
    }
)

EXPECTED_20_TASK_IDS: frozenset[str] = frozenset(
    {
        "island.basic:calibration",
        "island.building:collector",
        "island.building:facility_bubbles",
        "island.farm:replant",
        "island.factory:produce",
        "island.gather.salvage:collect",
        "island.gather.fishing:collect",
        "island.gather.diving:collect",
        "island.floater:scan",
        "island.cargo:berth_1",
        "island.cargo:berth_2",
        "island.cargo:berth_3",
        "guild.order:recruit",
        "island.resident:deliver",
        "activity.weekOrder:deliver",
        "island.museum:explore",
        "island.equip:forge",
        "island.pet.breed:breed",
        "island.homeland:workshop",
        "hero.growth:star_up",
        "hero.recruit:free",
        "hero.recruit:paid",
        "antique.recruit:free",
        "antique.recruit:paid",
        "antique.core:cultivate",
        "welfare.daily:evening_tasks",
        "welfare.daily:idle_chest",
        "welfare.daily:redeem_codes",
        "welfare.adShop:claim",
        "hero.adRecruit:claim",
        "antique.adRecruit:claim",
        "battle.arena:sweep",
        "battle.league:hangup_reward",
        "battle.league:challenge",
        "battle.trial:sweep",
        "battle.trial.adSweep:claim",
        "battle.stage.adAfk:claim",
        "world.radar",
        "world.treasureLoot:loot",
        "world.treasureLoot:repair",
        "cityWar.core:battle",
        "cityWar.core:prewar_repair",
    }
)

RETIRED_KERNEL_SYMBOLS: tuple[str, ...] = (
    "CANONICAL_TASK_REGISTRY",
    "build_canonical_task_registry",
    "is_canonical_task_enabled",
    "evaluate_canonical_task_eligibility",
    "LegacyModuleTaskAdapter",
    "_CONFIG_BRANCH_TO_TASK_TARGETS",
    "_are_managed_materials_full",
    "recover_to_clean_hud",
    "requires_fresh_ledger",
    "base_observation_fn",
    "_clear_ephemeral_cargo_return_timers",
    "prepare_fulfillment_ledger",
    "reserve_inventory",
    "consume_free_inventory",
    "submit_gross_demands",
    "finalize_fulfillment_and_compute_gaps",
)

GAMEPLAY_HARDCODE_TOKENS: tuple[str, ...] = (
    "island.basic",
    "island.building",
    "island.farm",
    "island.factory",
    "island.cargo",
    "island.resident",
    "island.floater",
    "island.gather",
    "guild.order",
    "battle.trial",
    "welfare.daily",
    "world.radar",
)

RETIRED_CYCLE_CONTEXT_FIELDS: tuple[str, ...] = (
    # 26 个模块专属可变裸字段
    "top_bar",
    "calibration",
    "predicted_instant_items",
    "observed_instant_items",
    "farm_harvest",
    "farm_replant",
    "factories",
    "visited_buildings",
    "factory_loop_closed",
    "factory_pass2_buildings",
    "pass2_short_circuited",
    "instant_crafted_totals",
    "long_queued_totals",
    "pending_unmet_gaps",
    "collector",
    "facility_bubbles",
    "floater_result",
    "material_statuses",
    "material_statuses_sampled",
    "all_raw_full",
    "gather_scenes_entered",
    "gather_scene_runs",
    "gained_materials",
    "shortages_for_dag",
    "backtrack_triggered",
    "backtrack_results",
    # 18 个旧阶段 2 经济账本冗余镜像字段
    "stock",
    "in_progress",
    "free_slots_by_building",
    "free_inventory",
    "reserved_inventory",
    "reservations_by_source",
    "consumed_inventory_by_source",
    "gross_demands_by_source",
    "unmet_demands_by_source",
    "executed_demand_sources",
    "skipped_demand_sources",
    "gap_plan",
    "instant_craft_gaps",
    "instant_craft_gaps_by_building",
    "long_craft_gaps",
    "long_craft_gaps_by_building",
    "farm_crop_gaps",
    "gatherable_net_gaps",
    "restricted_raw_needs",
)


def _iter_non_docstring_string_literals(tree: ast.AST) -> list[tuple[int, str]]:
    """提取 AST 中除模块/类/函数 docstring 外的全部代码字符串字面量。"""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
        ):
            out.append((int(getattr(node, "lineno", 0)), node.value))
    return out


# ---------------------------------------------------------------------------
# 1. 全量 13 模块 20 任务原生自治契约与 6 项离线契约测试矩阵全覆盖校验
# ---------------------------------------------------------------------------


def test_all_13_modules_20_tasks_implement_native_autonomous_contract() -> None:
    """校验默认注册表全部 24 模块 / 30 任务 100% 实现原生 AutonomousTaskUnit 契约，零兼容桥、零缺失。"""
    reg = build_default_module_registry()
    expected_default_modules = EXPECTED_13_MODULE_IDS
    expected_default_tasks = EXPECTED_20_TASK_IDS
    assert len(expected_default_modules) == 33
    assert len(expected_default_tasks) == 42
    assert frozenset(reg.module_ids) == expected_default_modules
    all_descs = reg.all_tasks()
    all_units = reg.all_task_units()
    assert len(all_descs) == 42
    assert len(all_units) == 42
    assert {t.task_id for t in all_descs} == expected_default_tasks
    assert {u.descriptor.task_id for u in all_units} == expected_default_tasks

    assets = load_static_asset_bundle()
    default_cfg = assets.clone_default_desired_config()
    proj = project_scheduling_config(default_cfg, module_registry=reg)
    view = EligibilityView(
        account_id=1,
        day_key="2026-12-16",
        now_ms=1_765_872_000_000,
        desired_config=default_cfg,
        projection=proj,
    )

    for unit in all_units:
        td = unit.descriptor
        assert isinstance(unit, AutonomousTaskUnit)
        assert not getattr(unit, "is_legacy_adapter", False), (
            f"{td.task_id} 禁止使用兼容桥"
        )
        assert not hasattr(td, "requires_fresh_ledger"), (
            f"{td.task_id} 残留旧 requires_fresh_ledger"
        )
        assert type(unit).execute is not BaseAutonomousTask.execute
        if td.leaves_clean_hud:
            assert type(unit).enter is not BaseAutonomousTask.enter
        assert callable(getattr(unit, "evaluate_eligibility", None))
        assert callable(getattr(unit, "withdraw", None))
        assert callable(getattr(unit, "has_idle_work", None))
        # 纯只读资格评估在停机/无端口视图下必须稳定返回合法 TaskEligibility
        elig = unit.evaluate_eligibility(view)
        assert isinstance(elig, TaskEligibility)
        assert isinstance(elig.status, TaskEligibilityStatus)


def test_all_20_tasks_covered_by_offline_6_item_contract_matrix_zero_skips() -> None:
    """校验全部 20 个真实调度任务均已纳入批次 A/B/C 离线 6 项契约测试矩阵，零遗漏、零跳过、零豁免。"""
    from tests import (
        test_activity_week_order_contract as week_order_contract,
        test_arena_9h_sweep as arena_contract,
        test_city_war_contract as city_war_contract,
        test_contract_batch_a_gather_and_basic as batch_a,
        test_contract_batch_b_farm_and_factory as batch_b,
        test_contract_batch_c_fulfillment_and_daily as batch_c,
        test_hero_antique_free_recruit_tasks as free_recruit_contract,
        test_hero_growth_star_up_task as hero_growth_contract,
        test_shared_batch_recruit_tasks as batch_recruit_contract,
        test_antique_weekly_cultivation as antique_cultivation_contract,
        test_homeland_workshop_skeleton as homeland_contract,
        test_island_equip_forge as equip_contract,
        test_island_pet_breed as pet_breed_contract,
        test_world_treasure_loot as treasure_loot_contract,
        test_league_challenge_9h_drain as league_challenge_contract,
        test_league_hangup_5h_claim as league_contract,
        test_museum_explore as museum_contract,
        test_standalone_runner_and_contract_matrix as standalone_matrix,
        test_world_radar_contract as world_radar_contract,
    )

    scenarios = [
        # Batch A (7)
        batch_a._build_basic_calibration_scenario(),
        batch_a._build_building_collector_scenario(),
        batch_a._build_building_facility_bubbles_scenario(),
        batch_a._build_floater_scan_scenario(),
        batch_a._build_gather_scenario("salvage"),
        batch_a._build_gather_scenario("fishing"),
        batch_a._build_gather_scenario("diving"),
        # Batch B (2，农田收割与补种已合并进单一原子 island.farm:replant，工厂原 collect/idle_restock 已合并进 island.factory:produce)
        batch_b._build_farm_replant_scenario(),
        batch_b._build_factory_produce_scenario(),
        # Batch C (9)
        batch_c._make_trial_scenario(),
        batch_c._make_evening_tasks_scenario(),
        batch_c._make_idle_chest_scenario(),
        batch_c._make_redeem_codes_scenario(),
        batch_c._make_cargo_berth_scenario(1),
        batch_c._make_cargo_berth_scenario(2),
        batch_c._make_cargo_berth_scenario(3),
        batch_c._make_guild_scenario(),
        batch_c._make_resident_scenario(),
        # Rewarded Ad Tasks (Spec #173 / Issues #176-#177)
        standalone_matrix._build_welfare_ad_shop_scenario(),
        standalone_matrix._build_hero_ad_recruit_scenario(),
        standalone_matrix._build_antique_ad_recruit_scenario(),
        standalone_matrix._build_battle_trial_ad_sweep_scenario(),
        standalone_matrix._build_battle_stage_ad_afk_scenario(),
        # Arena (9h sweep, Issue #210)
        arena_contract._build_arena_sweep_scenario(),
        # League (5h hangup reward #199 + 9h/pre-23 auto challenge #200)
        league_contract._build_league_hangup_scenario(),
        league_challenge_contract._build_league_challenge_scenario(),
        # Museum (4h hero dispatch)
        museum_contract._build_museum_explore_scenario(),
        # Equip Factory (自动领取 + 自动打造)
        equip_contract._build_equip_forge_scenario(),
        pet_breed_contract._build_pet_breed_scenario(),
        treasure_loot_contract._build_treasure_loot_scenario(),
        treasure_loot_contract._build_treasure_loot_repair_scenario(),
        # Homeland Workshop (10h persistent cycle, Spec #214 / Issue #215)
        homeland_contract._build_homeland_workshop_scenario(),
        # Hero Growth & Sunday Cultivation (Issue #321)
        hero_growth_contract._build_hero_star_up_contract_scenario(),
        # Hero & Antique Free Recruit Countdown (Issue #196) & Shared Batch Recruit (Issue #320) & Antique Cultivation (#322)
        free_recruit_contract._build_contract_scenario("hero"),
        free_recruit_contract._build_contract_scenario("antique"),
        batch_recruit_contract._build_batch_recruit_contract_scenario("hero"),
        batch_recruit_contract._build_batch_recruit_contract_scenario("antique"),
        antique_cultivation_contract._build_antique_cultivation_contract_scenario(),
        # World (Spec #101 / Issue #105)
        world_radar_contract._build_world_radar_scenario(),
        # City War (城战自动出征与宝箱 + 19:45 城战前满血维修)
        city_war_contract._build_city_war_scenario(),
        city_war_contract._build_city_war_prewar_repair_scenario(),
        # Activity Week Order (不差钱商人自动化闭环, #312 / #315)
        week_order_contract._build_week_order_scenario(),
    ]

    assert len(CONTRACT_MATRIX_CASE_IDS) == 6
    covered_ids = {sc.task_id for sc in scenarios}
    assert len(scenarios) == 42
    assert len(scenarios) == len(EXPECTED_20_TASK_IDS)
    assert covered_ids == EXPECTED_20_TASK_IDS

    # 校验全部契约矩阵测试文件本身无 skip / skipif / xfail 豁免标记
    for mod in (
        antique_cultivation_contract,
        arena_contract,
        batch_recruit_contract,
        city_war_contract,
        hero_growth_contract,
        week_order_contract,
        batch_a,
        batch_b,
        batch_c,
        free_recruit_contract,
        homeland_contract,
        league_challenge_contract,
        league_contract,
        museum_contract,
        standalone_matrix,
        world_radar_contract,
    ):
        src_path = Path(mod.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in (
                "skip",
                "skipif",
                "xfail",
            ):
                pytest.fail(
                    f"{src_path.name}:{node.lineno} 禁止对契约矩阵用例使用 pytest.mark.{node.attr} 豁免"
                )


# ---------------------------------------------------------------------------
# 2. 静态 / AST 防回退守护测试（零硬编码旁路、零已退役黑板裸字段）
# ---------------------------------------------------------------------------


def test_ast_guard_zero_hardcoded_gameplay_tables_and_retired_symbols_in_kernel() -> (
    None
):
    """AST 防回退守护：调度内核零玩法模块/任务名硬编码表、零旧桥接/反射符号、零真实引擎旧旁路。"""
    kernel_files = [
        REPO_ROOT / "backend/engine/core/scheduler.py",
        REPO_ROOT / "backend/engine/core/scheduler_policy.py",
        REPO_ROOT / "backend/engine/core/scheduler_coordination.py",
        REPO_ROOT / "backend/engine/core/task_control.py",
        REPO_ROOT / "backend/engine/core/executor.py",
        REPO_ROOT / "backend/engine/core/ledger.py",
        REPO_ROOT / "backend/engine/core/fact_store.py",
        REPO_ROOT / "backend/engine/core/runner.py",
    ]
    for path in kernel_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, literal in _iter_non_docstring_string_literals(tree):
            for token in GAMEPLAY_HARDCODE_TOKENS:
                assert token not in literal, (
                    f"调度内核 {path.name}:{lineno} 严禁硬编码玩法模块/任务名 {token!r}（字面量={literal!r}）"
                )

    # 全 backend/engine 树禁止残留已退役符号
    engine_root = REPO_ROOT / "backend/engine"
    retired_set = set(RETIRED_KERNEL_SYMBOLS)
    for py_file in sorted(engine_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            candidates: list[str] = []
            if isinstance(node, ast.Name):
                candidates.append(node.id)
            elif isinstance(node, ast.Attribute):
                candidates.append(node.attr)
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                candidates.append(node.name)
            elif isinstance(node, ast.arg):
                candidates.append(node.arg)
            elif isinstance(node, ast.keyword) and node.arg:
                candidates.append(node.arg)
            for ident in candidates:
                assert ident not in retired_set, (
                    f"{py_file.relative_to(REPO_ROOT)}:{getattr(node, 'lineno', 0)} 残留已退役符号 {ident!r}"
                )

    # 调度器/执行器中严禁出现按旧 execute_task 调度分派调用
    for path in (
        REPO_ROOT / "backend/engine/core/scheduler.py",
        REPO_ROOT / "backend/engine/core/executor.py",
        REPO_ROOT / "backend/engine/core/runner.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "execute_task":
                pytest.fail(
                    f"{path.name}:{node.lineno} 禁止残留旧黑盒 execute_task 调度分派调用"
                )


def test_cycle_context_retired_bare_fields_and_dead_methods_removed() -> None:
    """校验 CycleContext 已彻底清退 45 个旧裸字段与旧阶段 2 死方法，仅保留清晰基础字段与 outputs/ledger/fact_store。"""
    current_fields = {f.name for f in dataclasses.fields(CycleContext)}
    for retired_field in RETIRED_CYCLE_CONTEXT_FIELDS:
        assert retired_field not in current_fields, (
            f"CycleContext 仍残留已退役裸字段 {retired_field!r}"
        )
    for dead_method in (
        "prepare_fulfillment_ledger",
        "reserve_inventory",
        "consume_free_inventory",
        "submit_gross_demands",
        "finalize_fulfillment_and_compute_gaps",
    ):
        assert not hasattr(CycleContext, dead_method), (
            f"CycleContext 仍残留旧阶段 2 死方法 {dead_method!r}"
        )


# ---------------------------------------------------------------------------
# 3. 第 14 个全新玩法零内核修改端到端扩展性测试
# ---------------------------------------------------------------------------


class _CustomExpeditionScoutTask(BaseAutonomousTask):
    """自定义第 14 玩法前置侦察任务：产出 `custom.expedition:map_intel` 事实。"""

    descriptor = TaskDescriptor(
        task_id="custom.expedition:scout",
        display_name="远征海图侦察",
        role=TaskRole.BOOTSTRAP,
        default_order=15,
        finish_scope=FinishScope.CYCLE,
        watched_config_paths=(("custom", "expedition"),),
        provides_facts=(
            FactProvision(
                fact_key="custom.expedition:map_intel",
                scope=FactScope.WAVE,
                description="远征海图情报快照",
            ),
        ),
        leaves_clean_hud=False,
    )

    def __init__(self, runs_log: list[str]) -> None:
        self._runs_log = runs_log

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        exp_cfg = (view.desired_config.get("custom") or {}).get("expedition") or {}
        if not bool(exp_cfg.get("enabled", False)):
            return TaskEligibility.disabled("expedition_disabled")
        return TaskEligibility.runnable()

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        self._runs_log.append("scout")
        intel = {"sector": "abyss_7", "ready": True}
        if ctx.fact_store is not None:
            ctx.fact_store.set_fact(
                "custom.expedition:map_intel",
                intel,
                scope=FactScope.WAVE,
                producer_task_id=self.descriptor.task_id,
                observed_at_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        ctx.set_output("custom.expedition:scout", intel)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="custom_scout_intel",
                    summary="海图侦察完成",
                    before=0,
                    after=1,
                    delta=1,
                ),
            ),
        )


class _CustomExpeditionExploreTask(BaseAutonomousTask):
    """自定义第 14 玩法消费/探索任务：依赖海图事实、支持 `watched_config_paths` 热更新重激活与双向资源请求唤醒。"""

    descriptor = TaskDescriptor(
        task_id="custom.expedition:explore",
        display_name="远征深海探索",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P1,
        default_order=10,
        finish_scope=FinishScope.CYCLE,
        establishes_reservation=True,
        watched_config_paths=(("custom", "expedition"),),
        requires_facts=(
            FactRequirement(
                fact_key="custom.expedition:map_intel",
                hard=True,
                description="必须先完成远征海图侦察",
            ),
        ),
        leaves_clean_hud=False,
    )

    def __init__(self, runs_log: list[str]) -> None:
        self._runs_log = runs_log

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        exp_cfg = (view.desired_config.get("custom") or {}).get("expedition") or {}
        if not bool(exp_cfg.get("enabled", False)):
            return TaskEligibility.disabled("expedition_disabled")
        return TaskEligibility.runnable()

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        self._runs_log.append("explore")
        assert ctx.fact_store is not None
        intel = ctx.fact_store.get_fact("custom.expedition:map_intel")
        assert intel is not None and intel.value["ready"] is True

        need_cloth = int(
            ((ctx.desired_config.get("custom") or {}).get("expedition") or {}).get(
                "clothCost", 2
            )
        )
        if ctx.ledger is not None and need_cloth > 0:
            cur_cloth = int(ctx.ledger.stock.get("布匹", 0))
            if cur_cloth < need_cloth:
                if ctx.demand_table is not None:
                    ctx.demand_table.set_demands(
                        self.descriptor.task_id,
                        {"布匹": need_cloth},
                        demand_source="custom_expedition",
                    )
                return TaskExecutionDraft.waiting_schedule(
                    wake_at_ms=ctx.now_ms() + 300_000,
                    persistent=False,
                    wait_summary=f"缺布匹×{need_cloth}，已登记模块需求表等待下轮重检",
                )
            ctx.ledger.record_stock_delta({"布匹": -need_cloth})
            if ctx.demand_table is not None:
                ctx.demand_table.clear_source(self.descriptor.task_id)

        ctx.set_output(
            "custom.expedition:explore", {"explored": True, "cost": need_cloth}
        )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="custom_explore_done",
                    summary=f"消耗布匹×{need_cloth}完成深海远征",
                    before=need_cloth,
                    after=0,
                    delta=need_cloth,
                ),
            ),
        )


class _CustomClothSupplierTask(BaseAutonomousTask):
    """配合验证第 14 玩法双向 `ResourceRequest` 唤醒的轻量供给任务。"""

    descriptor = TaskDescriptor(
        task_id="custom.expedition:supply_cloth",
        display_name="远征布匹补给",
        role=TaskRole.PRODUCER,
        default_tier=PriorityTier.P2,
        default_order=20,
        finish_scope=FinishScope.CYCLE,
        supplies_categories=("crafted",),
        leaves_clean_hud=False,
    )

    def __init__(self, runs_log: list[str]) -> None:
        self._runs_log = runs_log

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        exp_cfg = (view.desired_config.get("custom") or {}).get("expedition") or {}
        if not bool(exp_cfg.get("enabled", False)):
            return TaskEligibility.disabled("expedition_disabled")
        return TaskEligibility.runnable()

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        self._runs_log.append("supply_cloth")
        if ctx.ledger is not None and ctx.demand_table is not None:
            needed = sum(
                int(row.demands.get("布匹", 0))
                for row in ctx.demand_table.active_rows()
            )
            owned = int(ctx.ledger.stock.get("布匹", 0))
            gap = max(0, needed - owned)
            if gap > 0:
                ctx.ledger.record_stock_delta({"布匹": gap})
                return TaskExecutionDraft.completed(
                    finish_scope=FinishScope.CYCLE,
                    claimed_made_progress=True,
                    action_evidences=(
                        ActionEvidence(
                            kind="custom_supply_cloth",
                            summary=f"补齐布匹×{gap}",
                            before=owned,
                            after=owned + gap,
                            delta=gap,
                        ),
                    ),
                )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            verified_noop=True,
            verified_noop_reason="no_cloth_gap",
        )


class _CustomExpeditionModule(BaseGameplayModule):
    """模拟第 14 个全新玩法模块：无需改动调度内核一行代码。"""

    descriptor = ModuleDescriptor(
        module_id="custom.expedition",
        capability_id="",
        domain="custom",
        target_card="远征",
    )

    def __init__(self, runs_log: list[str]) -> None:
        self.units = (
            _CustomExpeditionScoutTask(runs_log),
            _CustomExpeditionExploreTask(runs_log),
            _CustomClothSupplierTask(runs_log),
        )


def test_14th_custom_gameplay_module_zero_kernel_edits_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """扩展性端到端验收：第 14 个自定义玩法零内核改动接入双态静态快照、热更新重激活、FactStore/ResourceRequest 双向依赖与独立/CLI 运行。"""
    runs_log: list[str] = []
    custom_mod = _CustomExpeditionModule(runs_log)
    reg = build_default_module_registry()
    base_mod_count = len(reg.modules)
    base_task_count = len(reg.all_tasks())
    reg.register(custom_mod)
    assert len(reg.modules) == base_mod_count + 1
    assert len(reg.all_tasks()) == base_task_count + 3

    assets = load_static_asset_bundle()
    base_cfg = assets.clone_default_desired_config()
    base_cfg["custom"] = {"expedition": {"enabled": False, "clothCost": 2}}

    # 1. 停机态静态快照：关闭时不包含，开启后自动投影至停机态调度快照
    snap_off = build_static_scheduler_snapshot(
        desired_config=base_cfg,
        daily_ledger={},
        runtime_state={},
        registry=reg,
        now_ms=1_765_872_000_000,
    )
    assert not any(
        t["taskId"] == "custom.expedition:explore" for t in snap_off["tasks"]
    )

    enabled_cfg = copy.deepcopy(base_cfg)
    enabled_cfg["custom"]["expedition"]["enabled"] = True
    snap_on = build_static_scheduler_snapshot(
        desired_config=enabled_cfg,
        daily_ledger={},
        runtime_state={},
        registry=reg,
        now_ms=1_765_872_000_000,
    )
    assert any(t["taskId"] == "custom.expedition:explore" for t in snap_on["tasks"])
    assert any(
        t["taskId"] == "custom.expedition:scout" for t in snap_on["bootstrapTasks"]
    )

    # 2. 运行态调度：FactStore 强前置自动先跑 scout -> explore 提交 ResourceRequest(布匹×2) 阻塞 ->
    #    supply_cloth 经优先级继承补齐布匹 -> 反向唤醒 explore 扣库完结！
    store = StateStore(tmp_path / "ext14.db")
    sink = EngineSink(store)
    acc = store.create_account(
        nickname="第14玩法扩展测试号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code="ext-14",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=enabled_cfg,
        default_card_prefs={},
    )
    acc_id = int(acc["id"])

    from backend.engine.core.demand_table import ModuleDemandTable

    isolated_reg = ModuleRegistry([custom_mod])
    proj = project_scheduling_config(enabled_cfg, module_registry=isolated_reg)
    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(stock={"布匹": 0, "碎布": 500})
    demand_table = ModuleDemandTable(registry=isolated_reg, epoch="ep-ext-14")
    now_box = [1_765_872_000_000]
    scheduler = TaskScheduler(
        registry=isolated_reg,
        ledger=ledger,
        demand_table=demand_table,
        clock_fn=lambda: now_box[0],
    )
    ctx = CycleContext.for_snapshot(
        account_id=acc_id,
        epoch="ep-ext-14",
        desired_config=enabled_cfg,
        projection=proj,
        sink=sink,
        now_ms=now_box[0],
        clock_fn=lambda: now_box[0],
        registered_module_ids=isolated_reg.module_ids,
        ledger=ledger,
        demand_table=demand_table,
    )

    tpl_store = VisionTemplateStore()
    clean_hud = synthesize_clean_hud_frame(tpl_store)

    async def _run_scheduler_and_standalone() -> None:
        await scheduler.hydrate(ctx)
        steps_w1 = await scheduler.drain_until_quiescent(ctx)

        # 第 1 轮：scout 建账 -> explore 缺布写模块需求表并挂起独立冷却 -> supply_cloth 按表产布
        assert [s.task_id for s in steps_w1] == [
            "custom.expedition:scout",
            "custom.expedition:explore",
            "custom.expedition:supply_cloth",
        ]
        assert demand_table.get_demands("custom.expedition:explore") == {"布匹": 2}
        assert ledger.stock["布匹"] == 2

        # 冷却到期唤醒第 2 轮：explore 消费布匹、清空模块需求表并完结
        now_box[0] += 300_000
        scheduler.on_wake_tick(now_ms=now_box[0], is_regular_wake=False, ctx=ctx)
        steps_w2 = await scheduler.drain_until_quiescent(ctx)
        assert [s.task_id for s in steps_w2] == ["custom.expedition:explore"]
        assert runs_log == ["scout", "explore", "supply_cloth", "explore"]
        assert (
            scheduler.get_task_view("custom.expedition:explore").state
            is TaskState.FINISHED
        )
        assert demand_table.has_source("custom.expedition:explore") is False
        assert ledger.stock["布匹"] == 0

        # 运行态调度快照同样自动投影新玩法任务（含 bootstrapTasks 与 tasks 状态）
        running_snap = scheduler.build_scheduler_snapshot(now_ms=1_765_872_000_000)
        assert any(
            t["taskId"] == "custom.expedition:explore" and t["state"] == "finished"
            for t in running_snap["tasks"]
        )
        assert any(
            t["taskId"] == "custom.expedition:scout"
            for t in running_snap["bootstrapTasks"]
        )

        # 3. 热更新 diff（watched_config_paths=(("custom", "expedition"),)）：无需内核硬编码表即可自动重激活！
        hot_cfg = copy.deepcopy(enabled_cfg)
        hot_cfg["custom"]["expedition"]["clothCost"] = 0
        hot_proj = project_scheduling_config(hot_cfg, module_registry=isolated_reg)
        await scheduler.apply_config_update(
            ctx, desired_config=hot_cfg, projection=hot_proj
        )
        assert (
            scheduler.get_task_view("custom.expedition:explore").state
            is TaskState.READY
        )
        reloaded_snap = scheduler.build_scheduler_snapshot(now_ms=1_765_872_000_000)
        assert any(
            t["taskId"] == "custom.expedition:explore" and t["state"] == "ready"
            for t in reloaded_snap["tasks"]
        )

        # 4. StandaloneTaskRunner 独立单任务运行（自动补跑 scout 强前置后完成 explore）
        bundle = build_offline_platform_ports(
            frames=[("hud", clean_hud)],
            template_store=tpl_store,
            jitter_scale=0.0,
            repeat_last=True,
        )
        runner_runs: list[str] = []
        runner_reg = ModuleRegistry([_CustomExpeditionModule(runner_runs)])
        runner = StandaloneTaskRunner(registry=runner_reg)
        runner_ctx = CycleContext.for_snapshot(
            account_id=acc_id,
            epoch="ep-ext-14-runner",
            desired_config=hot_cfg,
            projection=hot_proj,
            sink=sink,
            ports=bundle.ports,
            now_ms=1_765_872_000_000,
            registered_module_ids=runner_reg.module_ids,
        )
        run_report = await runner.run_task(
            "custom.expedition:explore",
            runner_ctx,
        )
        assert run_report.ok is True
        assert runner_runs == ["scout", "explore"]

    asyncio.run(_run_scheduler_and_standalone())

    # 5. cli.py run-task 离线独立运行第 14 个自定义玩法（--dry-run --json 零业务点击）
    cli_runs: list[str] = []
    cli_reg = ModuleRegistry([_CustomExpeditionModule(cli_runs)])
    bundle_cli = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    rc = cli_main(
        [
            "run-task",
            "custom.expedition:explore",
            "--dry-run",
            "--db-path",
            str(tmp_path / "ext14.db"),
            "--account-id",
            str(acc_id),
            "--json",
        ],
        ports=bundle_cli.ports,
        window_lock_probe=FakeWindowLockProbe(occupied=False),
        registry=cli_reg,
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert cli_out["ok"] is True
    assert cli_out["dryRun"] is True
    assert cli_out["taskId"] == "custom.expedition:explore"


# ---------------------------------------------------------------------------
# 4. ModuleRegistry.register(...) 启动期硬校验测试
# ---------------------------------------------------------------------------


def test_module_registry_startup_hard_validation_rejects_legacy_and_incomplete_modules() -> (
    None
):
    """启动期硬校验：任何未实现完整原生 AutonomousTaskUnit 契约的旧形态/半成品模块必须立即报错拒注册。"""

    # (a) 旧形态：声明 tasks + execute_task 但未实现 task_units()
    class _LegacyTasksOnlyModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="legacy.only_tasks", target_card="测试")
        tasks = (
            TaskDescriptor(
                task_id="legacy.only_tasks:run",
                display_name="旧任务",
                role=TaskRole.STANDALONE,
                default_tier=PriorityTier.P2,
            ),
        )

        async def execute_task(self, task_id: str, ctx: CycleContext) -> Any:
            _ = (task_id, ctx)
            return None

    with pytest.raises(TypeError, match="task_units"):
        ModuleRegistry([_LegacyTasksOnlyModule()])

    # (b) 仅定义 execute_task 而 task_units() 为空
    class _LegacyExecuteOnlyModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="legacy.exec_only", target_card="测试")

        async def execute_task(self, task_id: str, ctx: CycleContext) -> Any:
            _ = (task_id, ctx)
            return None

    with pytest.raises(TypeError, match="execute_task"):
        ModuleRegistry([_LegacyExecuteOnlyModule()])

    # (c) 未覆写 BaseAutonomousTask.execute()
    class _UnimplementedExecuteTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="broken.exec:run",
            display_name="缺执行体",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=False,
        )

    class _BrokenExecuteModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="broken.exec", target_card="测试")
        units = (_UnimplementedExecuteTask(),)

    with pytest.raises(TypeError, match="execute"):
        ModuleRegistry([_BrokenExecuteModule()])

    # (d) leaves_clean_hud=True 却未覆写 enter()
    class _MissingEnterTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="broken.enter:run",
            display_name="缺进场验真",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=True,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(
                verified_noop=True, verified_noop_reason="noop"
            )

    class _BrokenEnterModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="broken.enter", target_card="测试")
        units = (_MissingEnterTask(),)

    with pytest.raises(TypeError, match="enter"):
        ModuleRegistry([_BrokenEnterModule()])

    # (e) 伪装兼容桥（is_legacy_adapter=True）被拒绝
    class _FakeLegacyBridgeTask(BaseAutonomousTask):
        is_legacy_adapter = True
        descriptor = TaskDescriptor(
            task_id="broken.bridge:run",
            display_name="旧桥伪装",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(
                verified_noop=True, verified_noop_reason="noop"
            )

    class _FakeLegacyBridgeModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="broken.bridge", target_card="测试")
        units = (_FakeLegacyBridgeTask(),)

    with pytest.raises(TypeError, match="过渡兼容适配器"):
        ModuleRegistry([_FakeLegacyBridgeModule()])

    # (f) task_descriptors() 与 task_units() 任务集合不一致被拒绝
    class _ValidTask(BaseAutonomousTask):
        descriptor = TaskDescriptor(
            task_id="broken.mismatch:a",
            display_name="任务A",
            role=TaskRole.STANDALONE,
            default_tier=PriorityTier.P2,
            leaves_clean_hud=False,
        )

        async def execute(
            self,
            ctx: TaskExecutionContext,
            *,
            entry: EntryVerificationResult,
            session: Any = None,
        ) -> TaskExecutionDraft:
            _ = (ctx, entry, session)
            return TaskExecutionDraft.completed(
                verified_noop=True, verified_noop_reason="noop"
            )

    class _MismatchModule(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="broken.mismatch", target_card="测试")
        units = (_ValidTask(),)

        def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
            return (
                TaskDescriptor(
                    task_id="broken.mismatch:b",
                    display_name="任务B",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P2,
                    leaves_clean_hud=False,
                ),
            )

    with pytest.raises(ValueError, match="task_descriptors.*task_units"):
        ModuleRegistry([_MismatchModule()])


# ---------------------------------------------------------------------------
# 5. cli.py run-task 离线冒烟测试（覆盖五类 TaskRole 代表性真实任务）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "task_id,panel_ocr,extra_args",
    [
        # BOOTSTRAP（原地不离 HUD）
        ("island.building:collector", {}, []),
        # STANDALONE（原地不离 HUD）
        ("island.building:facility_bubbles", {}, []),
        # STANDALONE（外海 6fps 扫描，不离 HUD）
        ("island.floater:scan", {}, []),
        # STANDALONE（每日试炼副本面板，离场验真 + dry-run 撤退）
        ("battle.trial:sweep", {"trial_panel_title": [OcrLine("试炼副本", 0.99)]}, []),
        # CONSUMER（贸易 1 号泊位，注入工厂前置事实后进港验真 + dry-run 撤退）
        (
            "island.cargo:berth_1",
            {
                "trade_berth_1_btn": [OcrLine("全部交货", 0.99)],
                "trade_berth_2_btn": [OcrLine("返回时间: 01:00:00", 0.99)],
                "trade_berth_3_btn": [OcrLine("返回时间: 01:00:00", 0.99)],
            },
            [
                "--no-deps",
                "--inject-facts",
                '{"island.factory:snapshot": {"stock": {}}}',
            ],
        ),
        # PRODUCER（工厂排产，注入工厂前置事实后进厂验真 + dry-run 撤退）
        (
            "island.factory:produce",
            {"factory_title": [OcrLine("材料厂 3级", 0.99)]},
            [
                "--no-deps",
                "--inject-facts",
                '{"island.factory:snapshot": {"factories": {}}}',
            ],
        ),
        # GATHERER（拾荒补采，4 步导航进场验真 + dry-run 安全撤退）
        (
            "island.gather.salvage:collect",
            {
                "resource_storage_title": [OcrLine("资源储量", 0.99)],
                "go_get_modal_title": [OcrLine("获取途径", 0.99)],
                "go_get_btn": [OcrLine("前往", 0.99)],
                "salvage_header": [OcrLine("拾荒收获", 0.99)],
            },
            [],
        ),
        # STANDALONE（联盟情报，一步进海图正交验真 + dry-run 规范撤退，零硬前置）
        (
            "world.radar",
            {
                "radar_title": [OcrLine("联盟情报7级", 0.99, (4, 4, 220, 50))],
                "radar_refresh_top": [
                    OcrLine("下次刷新时间 00:40:30", 0.99, (4, 4, 300, 36))
                ],
            },
            ["--no-deps"],
        ),
    ],
)
def test_cli_run_task_offline_smoke_representative_real_tasks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    task_id: str,
    panel_ocr: dict[str, list[OcrLine]],
    extra_args: list[str],
) -> None:
    """`cli.py run-task --dry-run --json` 离线冒烟：覆盖 BOOTSTRAP / CONSUMER / PRODUCER / STANDALONE 真实任务。"""
    tpl_store = VisionTemplateStore()
    clean_hud = synthesize_clean_hud_frame(tpl_store)

    # 合成带返回/关闭锚点的面板帧，用于 leaves_clean_hud=True 任务的 dry-run 进场验真与自动撤退
    if task_id == "world.radar":
        from tests.helpers.world_safety_frames import make_radar_map_frame

        panel_frame = make_radar_map_frame(tpl_store, red_back=True)
    else:
        panel_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (62, 58, 72), dtype=np.uint8)
        for anchor_name in ("red_back_btn", "trade_close_x"):
            anchor = tpl_store.get_ui_anchor(anchor_name)
            th, tw = anchor.image_bgr.shape[:2]
            cx, cy = anchor.roi.center
            x1, y1 = cx - tw // 2, cy - th // 2
            panel_frame[y1 : y1 + th, x1 : x1 + tw] = anchor.image_bgr

    db_path = tmp_path / f"smoke_{task_id.replace(':', '_')}.db"
    store = StateStore(db_path)
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["cargo"] = True
    cfg["island"]["building"] = {"enabled": True, "collect": True}
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["gather"]["salvage"] = True
    cfg["gather"]["floater"] = True
    cfg["gather"]["floaterCollectWhenFull"] = True
    cfg["battle"]["trial"]["enabled"] = True
    cfg["world"]["radar"]["enabled"] = True
    acc = store.create_account(
        nickname="CLI冒烟号",
        channel="wechat",
        server_name="1区",
        server_no="1",
        account_code=f"smoke-{task_id}",
        sort_order=1,
        engine_binding={"engineType": "wechat_vision", "windowTitle": "疯狂水世界"},
        default_desired_config=cfg,
        default_card_prefs={},
    )
    acc_id = int(acc["id"])

    bundle = build_offline_platform_ports(
        frames=[("hud", clean_hud)],
        template_store=tpl_store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    in_panel = {"open": False}
    orig_cap = bundle.window.capture_frame
    orig_clk = bundle.raw_input.click

    def _cap():
        base = orig_cap()
        if in_panel["open"]:
            return type(base)(
                frame_bgr=panel_frame.copy(),
                timestamp_s=base.timestamp_s,
                frame_id="panel",
                geometry=base.geometry,
                sidebar_expanded=False,
            )
        return base

    def _clk(x: float, y: float, *, safe_radius_px=None, label: str = "") -> None:
        orig_clk(x, y, safe_radius_px=safe_radius_px, label=label)
        if any(
            k in label
            for k in (
                "open_trial_drawer",
                "trade:open_port",
                "open_start_factory",
                "open_resource_storage",
                "click_storage_get",
                "enter_subscene",
                "open_radar_shortcut",
            )
        ):
            in_panel["open"] = True
        elif any(
            k in label
            for k in (
                "trials:exit",
                "trade:close_port",
                "close_factory_panel",
                "click_go_get",
                "recover_close_resource_storage",
                "exit_red_back",
                "withdraw",
                "red_back",
            )
        ):
            in_panel["open"] = False

    bundle.window.capture_frame = _cap  # type: ignore[method-assign]
    bundle.raw_input.click = _clk  # type: ignore[method-assign]

    def _ocr(_roi, _fid, roi_name, _bbox):
        if roi_name == "basic_materials_bar":
            return [
                OcrLine("鱼: 200/500", 0.99),
                OcrLine("木材: 200/500", 0.99),
                OcrLine("塑料: 200/500", 0.99),
                OcrLine("碎布: 200/500", 0.99),
                OcrLine("废金属: 200/500", 0.99),
                OcrLine("玻璃: 200/500", 0.99),
                OcrLine("海藻: 200/500", 0.99),
            ]
        return list(panel_ocr.get(str(roi_name or ""), []))

    bundle.ocr._resolver = _ocr

    rc = cli_main(
        [
            "run-task",
            task_id,
            "--dry-run",
            *extra_args,
            "--db-path",
            str(db_path),
            "--account-id",
            str(acc_id),
            "--json",
        ],
        ports=bundle.ports,
        window_lock_probe=FakeWindowLockProbe(occupied=False),
        registry=build_default_module_registry(),
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0, f"{task_id} CLI dry-run 失败: {payload}"
    assert payload["command"] == "run-task"
    assert payload["ok"] is True
    assert payload["dryRun"] is True
    assert payload["taskId"] == task_id
    assert payload["actionAudit"]["businessClickCount"] == 0
    bundle.raw_input.assert_no_forbidden_clicks(tpl_store.calibration)
