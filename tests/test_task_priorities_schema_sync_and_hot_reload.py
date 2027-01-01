"""工单 #80 公开接缝测试：`basic.taskPriorities` 静态 Schema（672→673）、双向槽位同步、冲突裁决与热更新。"""

from __future__ import annotations

import base64
import copy
import json
import zlib
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.app import create_app


def _make_legacy_fkssj1_token(delta: dict[str, Any], tabs: list[str] | None = None) -> str:
    """构造不含 `basic.taskPriorities` 的旧版 672 字段时代 `fkssj1.` 分享码。"""
    envelope = {
        "v": 1,
        "project": "fkssj",
        "schemaVersion": 1,
        "tabs": tabs or ["island"],
        "delta": delta,
    }
    raw = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    comp = zlib.compressobj(level=9, wbits=-15)
    compressed = comp.compress(raw) + comp.flush()
    b64 = base64.urlsafe_b64encode(compressed).rstrip(b"=").decode("ascii")
    return f"fkssj1.{b64}"


@pytest.mark.asyncio
async def test_schema_673_health_search_diff_and_legacy_share_compatibility(
    tmp_path: Path,
) -> None:
    """Seam 1: 静态 Schema 扩容至 673 字段、健康检查/搜索索引/修订 diff 与旧 672 JSON & fkssj1. 分享码零破坏兼容。"""
    app = create_app(db_path=tmp_path / "console.db")

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. /api/health 报告 fieldCount == 683, visibleFieldCount == 635, editorCount == 6
            health_resp = await client.get("/api/health")
            assert health_resp.status_code == 200
            health_assets = health_resp.json()["data"]["assets"]
            assert health_assets["schema"]["fieldCount"] == 683
            assert health_assets["schema"]["visibleFieldCount"] == 635
            assert health_assets["schema"]["hiddenFieldCount"] == 48
            assert health_assets["editors"]["editorCount"] == 6

            # 2. /api/game-config/schema 暴露 basic.taskPriorities（稀疏默认 {}、kind == taskPriorities、完整搜索元数据）
            schema_resp = await client.get("/api/game-config/schema")
            assert schema_resp.status_code == 200
            schema_data = schema_resp.json()["data"]
            assert schema_data["fieldCount"] == 683
            assert schema_data["defaults"]["basic"]["taskPriorities"] == {}

            island_tab = next(t for t in schema_data["tabs"] if t["key"] == "island")
            assert island_tab["fieldCount"] == 171
            all_fields = [f for t in schema_data["tabs"] for g in t["groups"] for f in g["fields"]]
            assert len(all_fields) == 683
            tp_field = next(f for f in all_fields if f["path"] == "basic.taskPriorities")
            assert tp_field["kind"] == "taskPriorities"
            assert tp_field["tab"] == "island"
            assert tp_field["section"] == "基础设置"
            assert tp_field["default"] == {}
            assert "调度优先级" in tp_field["search"]["text"]
            assert "basic.taskpriorities" in tp_field["search"]["text"]

            # 3. 新建角色自动初始化 673 项配置，basic.taskPriorities 默认 {}
            role_a = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "优先级测试A", "channel": "微信小游戏", "serverName": "101服"},
                )
            ).json()["data"]
            role_b = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "优先级测试B", "channel": "微信小游戏", "serverName": "102服"},
                )
            ).json()["data"]

            cfg_a = (await client.get(f"/api/game-accounts/{role_a['id']}/config")).json()["data"][
                "desiredConfig"
            ]
            assert cfg_a["basic"]["taskPriorities"] == {}

            # 4. 旧版 672 字段 JSON（缺省 basic.taskPriorities）无报错导入并自然回退 {}
            legacy_672_json = copy.deepcopy(cfg_a)
            del legacy_672_json["basic"]["taskPriorities"]
            legacy_672_json["island"]["building"]["enabled"] = True
            put_legacy = await client.put(
                f"/api/game-accounts/{role_a['id']}/config",
                json={"desiredConfig": legacy_672_json, "note": "旧 672 JSON 兼容导入"},
            )
            assert put_legacy.status_code == 200
            assert put_legacy.json()["data"]["desiredConfig"]["basic"]["taskPriorities"] == {}
            assert put_legacy.json()["data"]["desiredConfig"]["island"]["building"]["enabled"] is True

            # 5. 旧版 fkssj1. 分享码（缺省 basic.taskPriorities）无报错导入并自然回退 {}
            legacy_token = _make_legacy_fkssj1_token(
                delta={"island": {"factory": {"keepStock": 35}}},
                tabs=["island"],
            )
            prev_legacy = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": role_b["id"], "shareText": legacy_token},
            )
            assert prev_legacy.status_code == 200
            prev_legacy_data = prev_legacy.json()["data"]
            assert prev_legacy_data["mergedConfig"]["basic"]["taskPriorities"] == {}
            assert prev_legacy_data["mergedConfig"]["island"]["factory"]["keepStock"] == 35

            # 6. 默认 {} 导出 fkssj1. 时稀疏省略 basic.taskPriorities；自定义后归属「基地」(island) 分区完整往返与 diff 预览
            exp_default = (
                await client.post(
                    "/api/console/share/export",
                    json={"accountId": role_b["id"], "tabs": ["island"]},
                )
            ).json()["data"]
            assert "taskPriorities" not in exp_default["delta"].get("basic", {})

            custom_cfg_a = copy.deepcopy(put_legacy.json()["data"]["desiredConfig"])
            custom_cfg_a["basic"]["taskPriorities"] = {
                "P0": ["island.cargo"],
                "P1": ["guild.order:recruit", "island.resident:deliver"],
                "P2": ["island.farm:replant", "island.factory:produce"],
                "P3": [
                    "battle.trial:sweep",
                    "welfare.daily:evening_tasks",
                    "welfare.daily:idle_chest",
                    "island.building:facility_bubbles",
                    "welfare.daily:redeem_codes",
                    "island.floater:scan",
                    "island.gather.salvage:collect",
                    "island.gather.fishing:collect",
                    "island.gather.diving:collect",
                ],
            }
            put_custom = await client.put(
                f"/api/game-accounts/{role_a['id']}/config",
                json={"desiredConfig": custom_cfg_a, "note": "自定义 P0 贸易订单"},
            )
            assert put_custom.status_code == 200

            exp_custom = (
                await client.post(
                    "/api/console/share/export",
                    json={"accountId": role_a["id"], "tabs": ["island"]},
                )
            ).json()["data"]
            assert exp_custom["delta"]["basic"]["taskPriorities"]["P0"] == ["island.cargo"]

            prev_custom = (
                await client.post(
                    "/api/console/share/preview",
                    json={"targetAccountId": role_b["id"], "shareText": exp_custom["shareCode"]},
                )
            ).json()["data"]
            assert prev_custom["mergedConfig"]["basic"]["taskPriorities"]["P0"] == ["island.cargo"]
            changed_paths = {
                ch["path"]: ch for grp in prev_custom["groups"] for ch in grp["changes"]
            }
            assert "basic.taskPriorities" in changed_paths
            assert changed_paths["basic.taskPriorities"]["oldValue"] == {}
            assert changed_paths["basic.taskPriorities"]["newValue"]["P0"] == ["island.cargo"]


@pytest.mark.asyncio
async def test_task_priorities_bidirectional_slot_swap_demotion_and_conflict_resolution_via_http(
    tmp_path: Path,
) -> None:
    """Seam 2: 单边修改双向槽位原地置换（含跨档换序防倒挂）、移出 demandPriority 落 P2 末尾、双边冲突上层静默对齐与结构校验。"""
    app = create_app(db_path=tmp_path / "console.db")

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "双向同步测试号", "channel": "微信小游戏", "serverName": "103服"},
                )
            ).json()["data"]
            aid = role["id"]

            cfg0 = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"][
                "desiredConfig"
            ]
            # 确认默认 demandPriority 中 trade=0, museum=1, guildShip=2, heroRaid=3, guild=4, resident=5, ..., factory=11
            assert cfg0["island"]["factory"]["demandPriority"] == [
                "trade",
                "museum",
                "guildShip",
                "heroRaid",
                "guild",
                "resident",
                "weekOrder",
                "building",
                "refugee",
                "petAdvance",
                "petFeed",
                "factory",
            ]

            # 1. 单边修改 basic.taskPriorities（把 guild 升到 P0，P1 中 resident 在 trade 之前，同时混入泊位别名和 bootstrap 检验折叠与剔除）
            cfg1 = copy.deepcopy(cfg0)
            cfg1["island"]["cargo"] = True
            cfg1["guild"]["enabled"] = True
            cfg1["guild"]["order"] = True
            cfg1["island"]["resident"]["enabled"] = True
            cfg1["basic"]["taskPriorities"] = {
                "P0": ["guild.order:recruit", "island.building:collector", "cityWar.core:battle"],
                "P1": ["island.resident:deliver", "island.cargo:berth_2", "island.cargo:berth_1"],
                "P2": ["island.farm:replant", "island.factory:produce", "island.basic:calibration"],
                "P3": ["battle.trial:sweep"],
            }
            resp1 = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg1, "note": "单边改 taskPriorities"},
            )
            assert resp1.status_code == 200
            saved1 = resp1.json()["data"]["desiredConfig"]

            # 校验泊位折叠为 island.cargo、bootstrap 绝不入表、未来任务 cityWar.core:battle 保留
            assert saved1["basic"]["taskPriorities"]["P0"] == [
                "guild.order:recruit",
                "cityWar.core:battle",
            ]
            assert saved1["basic"]["taskPriorities"]["P1"] == [
                "island.resident:deliver",
                "island.cargo",
            ]
            assert "island.building:collector" not in saved1["basic"]["taskPriorities"]["P0"]
            assert "island.basic:calibration" not in saved1["basic"]["taskPriorities"]["P2"]

            # 校验 demandPriority 仅对共有消费源槽位 [0, 4, 5] 原地置换为 [guild, resident, trade]，未实现源与 factory 索引纹丝不动
            expected_dp1 = [
                "guild",
                "museum",
                "guildShip",
                "heroRaid",
                "resident",
                "trade",
                "weekOrder",
                "building",
                "refugee",
                "petAdvance",
                "petFeed",
                "factory",
            ]
            assert saved1["island"]["factory"]["demandPriority"] == expected_dp1
            assert saved1["island"]["farm"]["demandPriority"] == expected_dp1

            # 2. 单边修改 demandPriority 导致原跨大档位消费源换序（将 trade 换到首位、guild 换到最后）
            #    -> 同步交换其在 taskPriorities 中的 (tier, index) 槽位防倒挂
            cfg2 = copy.deepcopy(saved1)
            cfg2["island"]["factory"]["demandPriority"] = [
                "trade",
                "museum",
                "guildShip",
                "heroRaid",
                "resident",
                "guild",
                "weekOrder",
                "building",
                "refugee",
                "petAdvance",
                "petFeed",
                "factory",
            ]
            cfg2["island"]["farm"]["demandPriority"] = list(
                cfg2["island"]["factory"]["demandPriority"]
            )
            resp2 = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg2, "note": "单边跨档改 demandPriority"},
            )
            assert resp2.status_code == 200
            saved2 = resp2.json()["data"]["desiredConfig"]
            assert saved2["basic"]["taskPriorities"]["P0"] == [
                "island.cargo",
                "cityWar.core:battle",
            ]
            assert saved2["basic"]["taskPriorities"]["P1"] == [
                "island.resident:deliver",
                "guild.order:recruit",
                "activity.weekOrder:deliver",
            ]

            # 3. 单边从 demandPriority 移除活跃消费源 resident -> 自动落入 P2 末尾，保留其余槽位顺序
            cfg3 = copy.deepcopy(saved2)
            dp_without_resident = [
                s for s in saved2["island"]["factory"]["demandPriority"] if s != "resident"
            ]
            cfg3["island"]["factory"]["demandPriority"] = list(dp_without_resident)
            cfg3["island"]["farm"]["demandPriority"] = list(dp_without_resident)
            resp3 = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg3, "note": "移出 resident"},
            )
            assert resp3.status_code == 200
            saved3 = resp3.json()["data"]["desiredConfig"]
            assert "resident" not in saved3["island"]["factory"]["demandPriority"]
            assert saved3["basic"]["taskPriorities"]["P0"] == [
                "island.cargo",
                "cityWar.core:battle",
            ]
            assert saved3["basic"]["taskPriorities"]["P1"] == [
                "guild.order:recruit",
                "activity.weekOrder:deliver",
            ]
            assert saved3["basic"]["taskPriorities"]["P2"][-1] == "island.resident:deliver"
            assert "island.farm:replant" in saved3["basic"]["taskPriorities"]["P2"]
            assert "island.factory:produce" in saved3["basic"]["taskPriorities"]["P2"]

            # 4. 同次保存双边冲突 -> 以上层 basic.taskPriorities 为准静默对齐 demandPriority，绝不 422
            cfg4 = copy.deepcopy(saved3)
            cfg4["basic"]["taskPriorities"] = {
                "P0": ["guild.order:recruit"],
                "P1": ["island.resident:deliver", "island.cargo"],
                "P2": ["island.farm:replant", "island.factory:produce"],
                "P3": [],
            }
            cfg4["island"]["factory"]["demandPriority"] = [
                "trade",
                "museum",
                "resident",
                "guild",
                "factory",
            ]
            cfg4["island"]["farm"]["demandPriority"] = list(
                cfg4["island"]["factory"]["demandPriority"]
            )
            resp4 = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg4, "note": "同次保存双边冲突"},
            )
            assert resp4.status_code == 200
            saved4 = resp4.json()["data"]["desiredConfig"]
            assert saved4["island"]["factory"]["demandPriority"] == [
                "guild",
                "museum",
                "resident",
                "trade",
                "factory",
            ]
            assert saved4["island"]["farm"]["demandPriority"] == [
                "guild",
                "museum",
                "resident",
                "trade",
                "factory",
            ]

            # 5. 外部 JSON 与 fkssj1. 分享码导入双边冲突 -> 以上层 basic.taskPriorities 为准静默对齐，绝不 422
            conflict_payload = {
                "basic": {
                    "taskPriorities": {
                        "P0": ["island.resident:deliver"],
                        "P1": ["island.cargo", "guild.order:recruit"],
                    }
                },
                "island": {
                    "factory": {
                        "demandPriority": ["guild", "museum", "trade", "resident", "factory"],
                    }
                },
            }
            prev_json = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "jsonPayload": conflict_payload, "tabs": ["island"]},
            )
            assert prev_json.status_code == 200
            merged_json = prev_json.json()["data"]["mergedConfig"]
            assert merged_json["island"]["factory"]["demandPriority"] == [
                "resident",
                "museum",
                "trade",
                "guild",
                "factory",
            ]
            assert merged_json["island"]["farm"]["demandPriority"] == [
                "resident",
                "museum",
                "trade",
                "guild",
                "factory",
            ]

            conflict_token = _make_legacy_fkssj1_token(delta=conflict_payload, tabs=["island"])
            prev_tok = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "shareText": conflict_token},
            )
            assert prev_tok.status_code == 200
            assert prev_tok.json()["data"]["mergedConfig"]["island"]["factory"][
                "demandPriority"
            ] == ["resident", "museum", "trade", "guild", "factory"]

            # 6. 一键恢复默认（单边清空 basic.taskPriorities 回 {}）-> 共有消费源顺序复位为 trade > guild > resident
            cfg5 = copy.deepcopy(saved4)
            cfg5["basic"]["taskPriorities"] = {}
            resp5 = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg5, "note": "一键恢复默认"},
            )
            assert resp5.status_code == 200
            saved5 = resp5.json()["data"]["desiredConfig"]
            assert saved5["basic"]["taskPriorities"] == {}
            assert saved5["island"]["factory"]["demandPriority"] == [
                "trade",
                "museum",
                "guild",
                "resident",
                "factory",
            ]

            # 7. 非法结构（非对象 / 非法档位键 / 非字符串项）触发 422
            for bad_tp in (["island.cargo"], {"P4": ["island.cargo"]}, {"P0": [123]}):
                bad_cfg = copy.deepcopy(saved5)
                bad_cfg["basic"]["taskPriorities"] = bad_tp
                bad_resp = await client.put(
                    f"/api/game-accounts/{aid}/config",
                    json={"desiredConfig": bad_cfg, "note": "非法 taskPriorities"},
                )
                assert bad_resp.status_code == 422


def test_demand_priority_write_and_speedup_clipping_consistency() -> None:
    """工厂/农田 demandPriority 写回与 demandSpeedUpSources 伴随裁剪在归一化与优先级联动间保持单一行为。"""
    from backend.schema.assets import load_static_asset_bundle
    from backend.schema.normalizer import normalize_desired_config

    assets = load_static_asset_bundle()
    catalog = assets.seed_catalog
    prev_cfg = assets.clone_default_desired_config()
    prev_cfg["island"]["factory"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    prev_cfg["island"]["farm"]["demandPriority"] = ["trade", "guild", "resident", "factory"]
    prev_cfg["island"]["factory"]["demandSpeedUpSources"] = ["trade", "resident", "trade"]
    prev_cfg["island"]["farm"]["demandSpeedUpSources"] = ["guild", "resident"]

    next_raw = copy.deepcopy(prev_cfg)
    # 仅改 factory 分支移除 resident，验证 farm 同步且两分支 demandSpeedUpSources 均去重并剔除 resident
    next_raw["island"]["factory"]["demandPriority"] = ["guild", "trade", "factory"]
    next_raw["island"]["farm"]["demandPriority"] = ["trade", "guild", "resident", "factory"]

    normalized = normalize_desired_config(next_raw, assets, catalog, previous_config=prev_cfg)
    assert normalized["island"]["factory"]["demandPriority"] == ["guild", "trade", "factory"]
    assert normalized["island"]["farm"]["demandPriority"] == ["guild", "trade", "factory"]
    assert normalized["island"]["factory"]["demandSpeedUpSources"] == ["trade"]
    assert normalized["island"]["farm"]["demandSpeedUpSources"] == ["guild"]
    assert normalized["basic"]["taskPriorities"]["P2"][-2:] == [
        "island.resident:deliver",
        "activity.weekOrder:deliver",
    ]


@pytest.mark.asyncio
async def test_active_drain_hot_reload_via_real_engine_and_scheduler(tmp_path: Path) -> None:
    """Seam 3a: 活跃排空期通过 RealExecutionEngine.on_config_updated 实时同步 TaskScheduler（关开关撤预留/检查点退出、开开关与扩当日上限水合 ready、改 finished(cycle) 参数重激活、跨档调优重算预留并触发软抢占）。"""
    import asyncio
    from backend.engine.core.context import CycleContext
    from backend.engine.core.contracts import (
        BaseGameplayModule,
        FinishScope,
        ModuleDescriptor,
        PriorityTier,
        TaskDescriptor,
        TaskEligibility,
        TaskExecutionOutcome,
        TaskRole,
        TaskState,
    )
    from backend.engine.core.ledger import SharedResourceLedger
    from backend.engine.core.registry import ModuleRegistry
    from backend.engine.core.scheduler import TaskScheduler
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore

    assets = load_static_asset_bundle()
    store = StateStore(db_path=tmp_path / "hot_reload.db")
    sink = EngineSink(store)
    base_cfg = assets.clone_default_desired_config()
    base_cfg["basic"]["hostingTime"] = ""
    base_cfg["island"]["cargo"] = True
    base_cfg["guild"]["enabled"] = True
    base_cfg["guild"]["order"] = True
    base_cfg["guild"]["orderDailyLimit"] = 5
    base_cfg["island"]["factory"]["enabled"] = True
    base_cfg["island"]["factory"]["produce"] = True
    base_cfg["island"]["factory"]["demandProduce"] = True
    base_cfg["island"]["factory"]["keepStock"] = 80
    base_cfg["island"]["farm"]["enabled"] = True
    base_cfg["battle"]["trial"]["enabled"] = False
    base_cfg["gather"]["salvage"] = True

    created = store.create_account(
        nickname="活跃热更新号",
        channel="微信小游戏",
        server_name="108服",
        server_no="108",
        account_code="hot-reload-1",
        sort_order=None,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=base_cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    aid = int(created["id"])

    guild_completed_today = 5
    preempt_gate = asyncio.Event()
    gather_started = asyncio.Event()
    gather_saw_preempt = False

    from tests.helpers.autonomous_stubs import FunctionTaskUnit

    def _eval_cargo(view) -> TaskEligibility:
        if not view.desired_config.get("island", {}).get("cargo"):
            return TaskEligibility.disabled()
        return TaskEligibility.runnable()

    def _eval_guild(view) -> TaskEligibility:
        g = view.desired_config.get("guild", {})
        if not (g.get("enabled") and g.get("order")):
            return TaskEligibility.disabled()
        limit = int(g.get("orderDailyLimit") or 5)
        if guild_completed_today >= limit:
            return TaskEligibility.finished_daily("已达今日募兵上限")
        return TaskEligibility.runnable()

    async def _exec_guild(ctx: CycleContext) -> TaskExecutionOutcome:
        nonlocal guild_completed_today
        guild_completed_today = int(ctx.desired_config.get("guild", {}).get("orderDailyLimit") or 5)
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.DAILY)

    def _eval_factory(view) -> TaskEligibility:
        if not view.desired_config.get("island", {}).get("factory", {}).get("enabled"):
            return TaskEligibility.disabled()
        return TaskEligibility.runnable()

    def _eval_farm(view) -> TaskEligibility:
        if not view.desired_config.get("island", {}).get("farm", {}).get("enabled"):
            return TaskEligibility.disabled()
        return TaskEligibility.runnable()

    def _eval_trial(view) -> TaskEligibility:
        if not view.desired_config.get("battle", {}).get("trial", {}).get("enabled"):
            return TaskEligibility.disabled()
        return TaskEligibility.runnable()

    def _eval_salvage(view) -> TaskEligibility:
        if not view.desired_config.get("gather", {}).get("salvage"):
            return TaskEligibility.disabled()
        return TaskEligibility.runnable()

    async def _exec_salvage(ctx: CycleContext) -> TaskExecutionOutcome:
        nonlocal gather_saw_preempt
        ctx.mark_dwell_started()
        gather_started.set()
        await preempt_gate.wait()
        if ctx.should_preempt():
            gather_saw_preempt = True
            return TaskExecutionOutcome.preempted()
        return TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE)

    class _CargoMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="island.cargo",
            target_card="贸易港口",
            demand_source="trade",
            establishes_reservation=True,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.cargo:berth_1",
                    display_name="贸易订单·1号泊位",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=10,
                    priority_group="island.cargo",
                    group_display_name="贸易订单",
                    demand_source="trade",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                    watched_config_paths=(("island", "cargo"), ("island", "trade")),
                ),
                eligibility_fn=_eval_cargo,
                execute_fn=lambda _ctx: TaskExecutionOutcome.completed(),
            ),
        )

    class _GuildMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(
            module_id="guild.order",
            target_card="联盟",
            demand_source="guild",
            establishes_reservation=True,
        )
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="guild.order:recruit",
                    display_name="联盟募兵",
                    role=TaskRole.CONSUMER,
                    default_tier=PriorityTier.P1,
                    default_order=20,
                    finish_scope=FinishScope.DAILY,
                    demand_source="guild",
                    establishes_reservation=True,
                    leaves_clean_hud=False,
                    watched_config_paths=(
                        ("guild", "enabled"),
                        ("guild", "order"),
                        ("guild", "orderDailyLimit"),
                    ),
                ),
                eligibility_fn=_eval_guild,
                execute_fn=_exec_guild,
            ),
        )

    class _FactoryMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.factory", target_card="工厂")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.factory:produce",
                    display_name="生产建筑排产",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=20,
                    supplies_categories=("crafted",),
                    leaves_clean_hud=False,
                    watched_config_paths=(("island", "factory"),),
                ),
                eligibility_fn=_eval_factory,
                execute_fn=lambda _ctx: TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE),
            ),
        )

    class _FarmMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.farm", target_card="农田")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.farm:replant",
                    display_name="农田补种",
                    role=TaskRole.PRODUCER,
                    default_tier=PriorityTier.P2,
                    default_order=10,
                    supplies_categories=("crop",),
                    leaves_clean_hud=False,
                    watched_config_paths=(("island", "farm"),),
                ),
                eligibility_fn=_eval_farm,
                execute_fn=lambda _ctx: TaskExecutionOutcome.completed(finish_scope=FinishScope.CYCLE),
            ),
        )

    class _TrialMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="battle.trial", target_card="试炼副本")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="battle.trial:sweep",
                    display_name="试炼副本扫荡",
                    role=TaskRole.STANDALONE,
                    default_tier=PriorityTier.P3,
                    default_order=10,
                    finish_scope=FinishScope.DAILY,
                    leaves_clean_hud=False,
                    watched_config_paths=(("battle", "trial"),),
                ),
                eligibility_fn=_eval_trial,
                execute_fn=lambda _ctx: TaskExecutionOutcome.completed(finish_scope=FinishScope.DAILY),
            ),
        )

    class _SalvageMod(BaseGameplayModule):
        descriptor = ModuleDescriptor(module_id="island.gather.salvage", target_card="资源")
        units = (
            FunctionTaskUnit(
                TaskDescriptor(
                    task_id="island.gather.salvage:collect",
                    display_name="拾荒主动补采",
                    role=TaskRole.GATHERER,
                    default_tier=PriorityTier.P3,
                    default_order=70,
                    supplies_categories=("gatherable",),
                    gather_method="拾荒",
                    preemptible=True,
                    min_dwell_s=15.0,
                    leaves_clean_hud=False,
                    watched_config_paths=(("gather", "salvage"),),
                ),
                eligibility_fn=_eval_salvage,
                execute_fn=_exec_salvage,
            ),
        )

    reg = ModuleRegistry([_CargoMod(), _GuildMod(), _FactoryMod(), _FarmMod(), _TrialMod(), _SalvageMod()])
    now_ms = [1_760_000_000_000]
    engine = RealExecutionEngine(
        sink,
        module_registry=reg,
        clock=lambda: now_ms[0],
        enable_background_loop=False,
        auto_bind_platform_ports=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, resume_delay_s=0.0),
    )

    await engine.start(aid, base_cfg, config_revision=1)
    proj = engine.get_scheduling_projection(aid)
    assert proj is not None
    from backend.engine.core.demand_table import ModuleDemandTable

    ledger = SharedResourceLedger()
    ledger.set_inventory_snapshot(stock={"木板": 10})
    demand_table = ModuleDemandTable(registry=reg, epoch="ep-hot-reload-1")
    scheduler = TaskScheduler(
        registry=reg,
        ledger=ledger,
        demand_table=demand_table,
        clock_fn=lambda: now_ms[0],
    )
    ctx = CycleContext(
        account_id=aid,
        epoch="ep-hot-reload-1",
        day_key="2025-10-09",
        desired_config=copy.deepcopy(base_cfg),
        projection=proj,
        sink=sink,
        clock_fn=lambda: now_ms[0],
        ledger=ledger,
        demand_table=demand_table,
    )
    await scheduler.hydrate(ctx)
    engine.bind_active_scheduler(aid, scheduler, ctx)

    # 1. 初始状态：battle.trial 关闭不在队，guild.order 因达当日上限 5 为 finished(daily)
    with pytest.raises(KeyError):
        scheduler.get_task_view("battle.trial:sweep")
    assert scheduler.get_task_view("guild.order:recruit").state is TaskState.FINISHED
    assert scheduler.get_task_view("guild.order:recruit").reason == "daily"

    # 先让 island.cargo:berth_1 在模块需求表登记木板需求，并让 cargo / farm / factory 完结本波次 finished(cycle)
    demand_table.set_demands("island.cargo:berth_1", {"木板": 10}, demand_source="trade")
    assert demand_table.get_demands("island.cargo:berth_1") == {"木板": 10}
    await scheduler.step_once(ctx)  # island.cargo:berth_1 -> completed(cycle)
    await scheduler.step_once(ctx)  # island.farm:replant -> finished(cycle)
    await scheduler.step_once(ctx)  # island.factory:produce -> finished(cycle)
    assert scheduler.get_task_view("island.farm:replant").state is TaskState.FINISHED
    assert scheduler.get_task_view("island.factory:produce").state is TaskState.FINISHED

    # 2. 热更新：开启 battle.trial + 调大 guild.orderDailyLimit=10 + 修改 factory.keepStock=120（不改 farm）
    cfg_v2 = copy.deepcopy(base_cfg)
    cfg_v2["battle"]["trial"]["enabled"] = True
    cfg_v2["guild"]["orderDailyLimit"] = 10
    cfg_v2["island"]["factory"]["keepStock"] = 120
    await engine.on_config_updated(aid, cfg_v2, config_revision=2)

    assert scheduler.get_task_view("battle.trial:sweep").state is TaskState.READY
    assert scheduler.get_task_view("guild.order:recruit").state is TaskState.READY
    assert scheduler.get_task_view("island.factory:produce").state is TaskState.READY
    assert scheduler.get_task_view("island.farm:replant").state is TaskState.FINISHED

    # 3. 验证调整 P0~P3 / demandPriority 立即生效于模块需求表排序，并触发跨档软抢占（突破 15s 防抖窗）
    # 先清空其他高优就绪任务使 P3 拾荒进入 running
    await scheduler.step_once(ctx)  # guild.order:recruit -> daily
    await scheduler.step_once(ctx)  # island.factory:produce -> cycle
    # 把 battle.trial 留在 P3（与拾荒同档，先令拾荒启动运行）
    cfg_v3 = copy.deepcopy(cfg_v2)
    cfg_v3["basic"]["taskPriorities"] = {
        "P0": [],
        "P1": ["island.cargo", "guild.order:recruit", "island.resident:deliver"],
        "P2": ["island.farm:replant", "island.factory:produce"],
        "P3": ["island.gather.salvage:collect", "battle.trial:sweep"],
    }
    await engine.on_config_updated(aid, cfg_v3, config_revision=3)
    demand_table.set_demands("island.cargo:berth_1", {"木板": 8}, demand_source="trade")
    demand_table.set_demands("guild.order:recruit", {"木板": 8}, demand_source="guild")
    rows_v3 = demand_table.active_rows(projection=ctx.projection)
    assert [r.source_id for r in rows_v3] == ["island.cargo:berth_1", "guild.order:recruit"]

    step_task = asyncio.create_task(scheduler.step_once(ctx))
    await asyncio.wait_for(gather_started.wait(), timeout=2.0)
    # 同档 P3 的 battle.trial 不触发软抢占
    assert scheduler.should_preempt_running(now_ms=now_ms[0] + 1_000) is False

    # 仅过 1 秒（15s 防抖窗内）：热更新把 battle.trial 升至 P0 且将 guild 排到 trade 前面
    now_ms[0] += 1_000
    cfg_v4 = copy.deepcopy(cfg_v3)
    cfg_v4["basic"]["taskPriorities"] = {
        "P0": ["battle.trial:sweep"],
        "P1": ["guild.order:recruit", "island.cargo", "island.resident:deliver"],
        "P2": ["island.farm:replant", "island.factory:produce"],
        "P3": ["island.gather.salvage:collect"],
    }
    cfg_v4["island"]["factory"]["demandPriority"] = ["guild", "trade", "resident", "factory"]
    cfg_v4["island"]["farm"]["demandPriority"] = ["guild", "trade", "resident", "factory"]
    await engine.on_config_updated(aid, cfg_v4, config_revision=4)

    # 模块需求表活跃顺位立即按新 demandPriority 重排，且运行中的 P3 拾荒立刻收到跨档 P0 软抢占信号（豁免 15s 防抖）
    rows_v4 = demand_table.active_rows(projection=ctx.projection)
    assert [r.source_id for r in rows_v4] == ["guild.order:recruit", "island.cargo:berth_1"]
    assert scheduler.should_preempt_running(now_ms=now_ms[0]) is True

    preempt_gate.set()
    rec = await asyncio.wait_for(step_task, timeout=2.0)
    assert rec is not None
    assert gather_saw_preempt is True
    assert rec.outcome.status.value == "preempted"

    # 4. 热更新关闭运行中任务（先重启拾荒后关开关 -> 检查点立即退出并移除队列）+ 关闭 island.cargo 与 guild.order -> 撤销账本预留并移除队列
    gather_started.clear()
    preempt_gate.clear()
    gather_saw_preempt = False
    # 先跑完 P0 battle.trial 以及因 demandPriority 变更重激活的 P2 farm / factory，使 P3 拾荒再次进入 running
    r_p0 = await scheduler.step_once(ctx)
    assert r_p0 is not None and r_p0.task_id == "battle.trial:sweep"
    r_farm = await scheduler.step_once(ctx)
    assert r_farm is not None and r_farm.task_id == "island.farm:replant"
    r_fac = await scheduler.step_once(ctx)
    assert r_fac is not None and r_fac.task_id == "island.factory:produce"
    step_task_2 = asyncio.create_task(scheduler.step_once(ctx))
    await asyncio.wait_for(gather_started.wait(), timeout=2.0)

    cfg_v5 = copy.deepcopy(cfg_v4)
    cfg_v5["island"]["cargo"] = False
    cfg_v5["guild"]["order"] = False
    cfg_v5["gather"]["salvage"] = False
    await engine.on_config_updated(aid, cfg_v5, config_revision=5)

    assert scheduler.should_preempt_running(now_ms=now_ms[0]) is True
    preempt_gate.set()
    rec_2 = await asyncio.wait_for(step_task_2, timeout=2.0)
    assert rec_2 is not None
    assert gather_saw_preempt is True

    with pytest.raises(KeyError):
        scheduler.get_task_view("island.cargo:berth_1")
    with pytest.raises(KeyError):
        scheduler.get_task_view("guild.order:recruit")
    with pytest.raises(KeyError):
        scheduler.get_task_view("island.gather.salvage:collect")
    assert demand_table.has_source("guild.order:recruit") is False
    assert demand_table.has_source("island.cargo:berth_1") is False

    await engine.stop(aid)


@pytest.mark.asyncio
async def test_cooling_sleep_hot_reload_preserves_sleep_unless_exiting_hosting_window(
    tmp_path: Path,
) -> None:
    """Seam 3b: 休眠期（cooling）热更新绝不提前打破 5~10 分钟休眠，但切出托管时间窗时立即转托管休息（resting）。"""
    from backend.engine.protocol import EngineSink
    from backend.engine.real_engine import RealExecutionEngine, RealSchedulerConfig
    from backend.schema.assets import load_static_asset_bundle
    from backend.store.database import StateStore
    from backend.vision.testing import build_offline_platform_ports
    import numpy as np

    assets = load_static_asset_bundle()
    store = StateStore(db_path=tmp_path / "cooling_hot_reload.db")
    sink = EngineSink(store)
    base_cfg = assets.clone_default_desired_config()
    base_cfg["basic"]["hostingTime"] = ""
    created = store.create_account(
        nickname="休眠热更新测试号",
        channel="微信小游戏",
        server_name="109服",
        server_no="109",
        account_code="cooling-hot-1",
        sort_order=None,
        engine_binding={"engineType": "wechat_vision"},
        default_desired_config=base_cfg,
        default_card_prefs=assets.default_card_preferences(),
    )
    aid = int(created["id"])

    # 固定北京时间 14:00:00（2026-06-01 06:00:00 UTC）
    bundle = build_offline_platform_ports(
        frames=[np.zeros((1600, 900, 3), dtype=np.uint8)],
        start_wall_ms=1_780_293_600_000,
    )
    clock = bundle.clock
    ports = bundle.ports
    engine = RealExecutionEngine(
        sink,
        clock=clock.now_ms,
        platform_ports=ports,
        enable_background_loop=False,
        scheduler_config=RealSchedulerConfig(startup_delay_s=0.0, resume_delay_s=0.0),
    )

    await engine.start(aid, base_cfg, config_revision=1)
    # 模拟已完成排空进入 7 分钟（420s）轮间冷却休眠
    wake_at = clock.now_ms() + 420_000
    session = engine._sessions[aid]
    session.run_status = "cooling"
    if session.safety is not None:
        session.safety.run_status = "cooling"
    session.set_wake_window(
        cooldown_tier="quiescent",
        next_wake_min_at=clock.now_ms() + 300_000,
        next_wake_max_at=clock.now_ms() + 600_000,
        next_wake_at=wake_at,
    )

    # 1. 仍在托管时间窗内热更新（包含 P0 改档与开关变更）-> 不打破 5~10 分钟休眠，也不误触发 wake_event
    session.wake_event.clear()
    cfg_v2 = copy.deepcopy(base_cfg)
    cfg_v2["basic"]["taskPriorities"] = {"P0": ["island.cargo"]}
    cfg_v2["island"]["cargo"] = True
    cfg_v2["island"]["factory"]["enabled"] = True
    await engine.on_config_updated(aid, cfg_v2, config_revision=2)

    assert session.run_status == "cooling"
    assert session.next_wake_at == wake_at
    assert session.wake_event.is_set() is False
    assert await engine.step_duty_cycle(aid) == "cooling_wait"
    assert ports.window.is_streaming() is False

    # 2. 热更新将托管时间窗切至 22:00-02:00（当前 14:00 落出窗外）-> 立即转托管休息 resting
    cfg_v3 = copy.deepcopy(cfg_v2)
    cfg_v3["basic"]["hostingTime"] = "22:00-02:00"
    await engine.on_config_updated(aid, cfg_v3, config_revision=3)

    assert session.run_status == "resting"
    assert session.last_cooldown_tier == "resting"
    assert await engine.step_duty_cycle(aid) == "resting_wait"

    await engine.stop(aid)


def test_editors_task_priorities_is_single_sot_and_matches_registry_entries_and_order() -> None:
    """防漂移守卫：删除硬编码回退表后，editors.json 与 ModuleRegistry 全部任务条目、折叠别名与默认顺序 100% 一致。"""
    import backend.schema.task_priorities as tp_mod
    from backend.engine.core.contracts import TaskRole
    from backend.engine.core.registry import build_default_module_registry
    from backend.schema.assets import load_static_asset_bundle
    from backend.schema.task_priorities import TASK_PRIORITY_TIERS, load_task_priorities_spec

    # 1. 硬编码默认任务组回退表必须彻底删除
    assert not hasattr(tp_mod, "_FALLBACK_DEFAULT_GROUPS")
    assert not hasattr(tp_mod, "_FALLBACK_BOOTSTRAP_IDS")
    assert not hasattr(tp_mod, "_FALLBACK_COLLAPSED_ALIASES")

    assets = load_static_asset_bundle()
    spec_from_editors = load_task_priorities_spec(assets.editors)
    spec_from_default = load_task_priorities_spec()
    assert spec_from_default == spec_from_editors

    # 显式传入缺失 basic.taskPriorities 的编辑器资产必须报错，绝不静默回退
    with pytest.raises(RuntimeError, match="basic.taskPriorities"):
        load_task_priorities_spec({"editors": []})

    # 2. 对比 ModuleRegistry 全部 42 个已注册任务
    reg = build_default_module_registry()
    reg_bootstrap_ids = {t.task_id for t in reg.bootstrap_tasks()}
    assert spec_from_editors.bootstrap_task_ids == reg_bootstrap_ids

    registry_groups: dict[str, list[Any]] = {}
    registry_aliases: dict[str, str] = {}
    for unit in reg.all_task_units():
        desc = unit.descriptor
        if desc.role is TaskRole.BOOTSTRAP:
            continue
        gid = desc.priority_group or desc.task_id
        registry_groups.setdefault(gid, []).append(desc)
        if desc.priority_group and desc.priority_group != desc.task_id:
            registry_aliases[desc.task_id] = desc.priority_group

    assert set(spec_from_editors.meta_by_group.keys()) == set(registry_groups.keys())
    assert dict(spec_from_editors.collapsed_aliases) == registry_aliases

    tp_editor_entry = next(
        item for item in assets.editors["editors"] if item.get("path") == "basic.taskPriorities"
    )
    raw_groups_by_id = {g["id"]: g for g in tp_editor_entry["defaultGroups"]}

    for gid, task_descs in registry_groups.items():
        meta = spec_from_editors.meta_by_group[gid]
        first_desc = task_descs[0]
        assert meta.default_tier == first_desc.default_tier.value
        assert meta.demand_source == (first_desc.demand_source or None)
        if len(task_descs) == 1:
            assert meta.default_order == first_desc.default_order, (
                f"任务 {gid} 默认顺位不一致: editors={meta.default_order} vs registry={first_desc.default_order}"
            )
        else:
            raw_collapsed = raw_groups_by_id[gid].get("collapsedTaskIds", [])
            assert set(raw_collapsed) == {d.task_id for d in task_descs}, (
                f"折叠组 {gid} collapsedTaskIds 不一致: editors={raw_collapsed} vs registry={[d.task_id for d in task_descs]}"
            )

    # 3. P0..P3 四个档位内的默认分组排序与 ModuleRegistry 100% 一致
    for tier in TASK_PRIORITY_TIERS:
        editors_order = [g.group_id for g in spec_from_editors.default_groups if g.default_tier == tier]
        registry_tier_groups = [
            (min(d.default_order for d in descs), gid)
            for gid, descs in registry_groups.items()
            if descs[0].default_tier.value == tier
        ]
        registry_order = [gid for _, gid in sorted(registry_tier_groups)]
        assert editors_order == registry_order, (
            f"档位 {tier} 默认顺序漂移:\n  editors ={editors_order}\n  registry={registry_order}"
        )

