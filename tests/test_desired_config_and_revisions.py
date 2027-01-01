"""后端公开接缝测试（Ticket #23）：期望配置 Schema/词典/能力声明、52 条旧键迁移、双向同步、双层校验、热通知与 20 版修订回滚。"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from backend.app import create_app


@pytest.mark.asyncio
async def test_schema_options_and_account_capabilities_expose_zero_hiding_metadata(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. 公开配置 Schema 资产接口：9 大页签、67 个分组、673 项字段（625 可见 + 48 隐藏）
            schema_resp = await client.get("/api/game-config/schema")
            assert schema_resp.status_code == 200
            schema_data = schema_resp.json()["data"]
            tabs = schema_data["tabs"]
            assert [t["key"] for t in tabs] == [
                "island",
                "hero",
                "antique",
                "battle",
                "world",
                "guild",
                "activity",
                "welfare",
                "cityWar",
            ]
            assert sum(len(t["groups"]) for t in tabs) == 68
            all_fields = [f for t in tabs for g in t["groups"] for f in g["fields"]]
            assert len(all_fields) == 682
            assert sum(1 for f in all_fields if not f.get("hidden")) == 634
            assert sum(1 for f in all_fields if f.get("hidden")) == 48

            # 2. 离线候选词典接口：82 组零空置 options + 6 组子编辑器动态目录
            opt_resp = await client.get("/api/game-config/options")
            assert opt_resp.status_code == 200
            opt_data = opt_resp.json()["data"]
            assert len(opt_data["options"]) == 82
            assert all(len(items) > 0 for items in opt_data["options"].values())
            assert len(opt_data["options"]["demandSources"]) == 12
            assert set(opt_data["dynamicSubCatalogs"].keys()) >= {
                "homeland",
                "discountShop",
                "heroSupply",
                "cityWar",
                "ultraTrial",
                "formationAndEntities",
            }

            # 3. 角色级细粒度三态能力接口：对比 mock 模拟引擎与 wechat_vision 真实引擎
            mock_role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟预览号",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            real_role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "真机挂机号",
                        "channel": "微信小游戏",
                        "serverName": "102服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]

            mock_cap_resp = await client.get(
                f"/api/game-accounts/{mock_role['id']}/capabilities"
            )
            assert mock_cap_resp.status_code == 200
            mock_cap = mock_cap_resp.json()["data"]
            assert mock_cap["engineType"] == "mock"
            assert len(mock_cap["sections"]) == 68
            assert all(v == "mock" for v in mock_cap["logCards"].values())
            assert len(mock_cap["demandSources"]) == 12

            real_cap_resp = await client.get(
                f"/api/game-accounts/{real_role['id']}/capabilities"
            )
            assert real_cap_resp.status_code == 200
            real_cap = real_cap_resp.json()["data"]
            assert real_cap["engineType"] == "wechat_vision"
            assert len(real_cap["sections"]) == 68
            # mock 角色的配置项/分组/页签/需求源均按真实执行引擎实现状态反映
            assert mock_cap["fields"] == real_cap["fields"]
            assert mock_cap["sectionProgress"] == real_cap["sectionProgress"]
            assert mock_cap["sections"] == real_cap["sections"]
            assert mock_cap["tabs"] == real_cap["tabs"]
            assert mock_cap["demandSources"] == real_cap["demandSources"]
            # 基地已实现分组、部分实现分组与尚未实现分组并存（消除旧模块级假绿）
            assert real_cap["sections"]["island:基础设置"] == "connected"
            assert real_cap["sections"]["island:贸易港口"] == "connected"
            assert real_cap["sections"]["island:工厂"] == "partial"
            assert real_cap["sections"]["island:农田"] == "partial"
            assert real_cap["sections"]["island:博物馆"] == "partial"
            assert real_cap["sections"]["island:家园"] == "partial"
            assert real_cap["sections"]["world:搁浅的货轮"] == "connected"
            assert real_cap["sections"]["welfare:福利"] == "partial"
            # 12 类需求源中 5 类已实现、1 类部分实现（museum 仅探宝派遣，不含工厂需求源）、6 类尚未实现
            connected_demands = {
                k for k, v in real_cap["demandSources"].items() if v == "connected"
            }
            unimplemented_demands = {
                k for k, v in real_cap["demandSources"].items() if v == "unimplemented"
            }
            assert connected_demands == {"trade", "guild", "resident", "weekOrder", "factory"}
            assert real_cap["demandSources"]["museum"] == "partial"
            assert unimplemented_demands == {
                "guildShip",
                "heroRaid",
                "building",
                "refugee",
                "petAdvance",
            }
            # 页签顶栏聚合实现进度涵盖规范文案（福利页签含「福利」6/18 与「激励广告」8/8）
            assert real_cap["sections"]["welfare:激励广告"] == "connected"
            assert real_cap["logCards"]["福利"] == "partial"
            assert real_cap["logCards"]["活动"] == "partial"
            assert real_cap["sections"]["activity:不差钱商人"] == "partial"
            assert real_cap["sections"]["activity:周（每日）活动"] == "partial"
            assert real_cap["tabs"]["welfare"]["status"] == "partial"
            assert real_cap["tabs"]["welfare"]["label"] == "部分实现 2/2"
            assert real_cap["sections"]["island:随机事件"] == "connected"
            assert real_cap["tabs"]["island"]["label"] == "部分实现 12/17"
            assert real_cap["tabs"]["world"]["label"] == "部分实现 6/14"
            assert real_cap["tabs"]["activity"]["status"] == "partial"
            assert real_cap["tabs"]["activity"]["label"] == "部分实现 2/16"


@pytest.mark.asyncio
async def test_put_config_applies_52_legacy_migrations_syncs_demand_priority_and_preserves_empty_priority(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "旧档迁移与双向同步测试号",
                        "channel": "微信小游戏",
                        "serverName": "105服",
                    },
                )
            ).json()["data"]
            aid = role["id"]

            # 1. 提交携带多种历史旧键、通配符数组项与旧字面量的配置载荷
            legacy_payload = {
                "desiredConfig": {
                    "reconnectInterval": 180000,
                    "island": {
                        "factory": {
                            "keepBusy": True,
                            "seedMinStock": 18,
                            "disabledFactories": ["选种厂", "军工厂"],
                            "demandPriority": ["resident", "trade", "guild"],
                            "demandSpeedUpSources": ["resident", "museum"],
                        },
                        "farm": {
                            "autoPlant": True,
                            "demandSpeedUpSources": ["trade"],
                        },
                        "pet": {
                            "levelUpTargetLevel": 5,
                        },
                        "resident": {
                            "blockedMaterials": ["养颜胶囊"],
                        },
                    },
                    "hero": {
                        "appointPriority": [
                            "production",
                            "training",
                            "trade",
                            "farming",
                            "pet",
                            "equipment",
                        ],
                        "supply": {
                            "claimAdvanced": True,
                            "production": {"bags": ["BLUE"]},
                            "puzzle": {
                                "autoMerge": True,
                                "mergeTargetLevel": 4,
                                "minimumLevel": "PURPLE_4",
                                "heroes": [
                                    {
                                        "heroId": 101,
                                        "attributes": ["attack", "hp"],
                                        "thresholds": {"attack": 50},
                                    }
                                ],
                            },
                        },
                    },
                    "battle": {
                        "arena": True,
                    },
                    "world": {
                        "reportCargoRewards": True,
                        "fleet": {
                            "chaseKeywords": "宿敌一号",
                            "chaseGuilds": ["太阳岛"],
                        },
                        "pirate": {
                            "attackTime": ["09:00", "21:30"],
                        },
                        "treasureLoot": {
                            "hours": [12, 20],
                            "fleets": [
                                {"rewardMinMatches": 3, "prepareMigration": True},
                                {"rewardMinMatches": 2},
                                {},
                            ],
                        },
                    },
                    "guild": {
                        "aidMode": "triple",
                        "help": True,
                        "helpItems": ["铁块"],
                        "ask": True,
                        "askItems": ["铁块"],
                        "continueHelp": {
                            "enabled": True,
                            "method": "levelDesc",
                            "items": ["铁块"],
                        },
                        "merchant": {
                            "minWaterCoinRed": 88,
                            "minWaterCoinOrange": 55,
                            "minWaterCoinPurple": 22,
                        },
                    },
                    "activity": {
                        "extremeTrial": {
                            "enabled": True,
                            "autoChallenge": True,
                            "retryCount": 12,
                            "autoClaim": True,
                        }
                    },
                }
            }

            save_resp = await client.put(
                f"/api/game-accounts/{aid}/config", json=legacy_payload
            )
            assert save_resp.status_code == 200
            saved = save_resp.json()["data"]["desiredConfig"]

            assert saved["basic"]["reconnectInterval"] == 180000
            assert saved["island"]["factory"]["produce"] is True
            assert saved["island"]["factory"]["seedStockMin"] == 18
            assert saved["island"]["factory"]["disabledFactories"] == ["种子厂", "军工厂"]
            assert saved["island"]["farm"]["plantingEnabled"] is True
            assert saved["island"]["farm"]["plantMode"] == "automatic"
            assert saved["island"]["pet"]["levelUpTargets"] == [5, 5, 5]
            assert saved["island"]["resident"]["blockedMaterials"] == ["藻泥胶原面膜"]
            assert saved["hero"]["appointPriority"] == [
                "production",
                "training",
                "trade",
                "building",
                "farming",
                "pet",
                "equipment",
            ]
            assert saved["hero"]["supply"]["claimSenior"] is True
            assert saved["hero"]["supply"]["production"]["bags"] == ["稀有补给材料"]
            assert saved["hero"]["supply"]["puzzle"]["autoCompose"] is True
            assert saved["hero"]["supply"]["puzzle"]["targetLevel"] == 4
            assert saved["hero"]["supply"]["puzzle"]["minimumLevel"] == 2
            assert saved["hero"]["supply"]["puzzle"]["heroes"] == [
                {"heroId": "101", "attributes": [5, 4], "thresholds": {"5": 50}}
            ]
            assert saved["battle"]["arena"]["enabled"] is True
            assert saved["battle"]["arena"]["challenge"] is True
            assert saved["battle"]["arena"]["chaseKeywords"] == "宿敌一号"
            assert saved["battle"]["arena"]["chaseGuilds"] == [1]
            assert saved["world"]["reportItems"] is True
            assert saved["world"]["chipMine"]["fleets"][0]["chaseGuilds"] == [1]
            assert saved["world"]["pirate"]["attackTime"] == {
                "start": "09:00",
                "end": "21:30",
            }
            assert "hours" not in saved["world"]["treasureLoot"]
            assert [f["hours"] for f in saved["world"]["treasureLoot"]["fleets"]] == [
                [12, 20],
                [12, 20],
                [12, 20],
            ]
            assert saved["world"]["treasureLoot"]["fleets"][0]["rewardMatchCount"] == 3
            assert saved["world"]["treasureLoot"]["fleets"][0]["prepareMove"] is True
            assert saved["guild"]["aidMode"] == "three"
            assert saved["guild"]["continueHelp"] is True
            assert saved["guild"]["continueHelpMode"] == "level"
            assert saved["guild"]["merchant"]["minCoins"] == {
                "large": 88,
                "medium": 55,
                "small": 22,
            }
            assert saved["activity"]["ultraTrial"]["enabled"] is True
            assert saved["activity"]["ultraTrial"]["autoChallenge"] is True
            assert saved["activity"]["ultraTrial"]["retryCount"] == 12
            assert saved["activity"]["ultraTrial"]["autoReward"] is True
            assert "extremeTrial" not in saved["activity"]

            # 工厂与农田需求优先级双向同步，各自保留独立的加速/催熟子集（不在优先序内的 museum 被自动剔除）
            assert saved["island"]["factory"]["demandPriority"] == [
                "resident",
                "trade",
                "guild",
            ]
            assert saved["island"]["farm"]["demandPriority"] == [
                "resident",
                "trade",
                "guild",
            ]
            assert saved["island"]["factory"]["demandSpeedUpSources"] == ["resident"]
            assert saved["island"]["farm"]["demandSpeedUpSources"] == ["trade"]

            # 2. 从农田侧调整顺序为 ["guild", "trade"] -> 工厂侧同步更新，且不在新列表中的 resident 从工厂加速中剔除
            saved["island"]["farm"]["demandPriority"] = ["guild", "trade"]
            sync_resp = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": saved},
            )
            assert sync_resp.status_code == 200
            synced = sync_resp.json()["data"]["desiredConfig"]
            assert synced["island"]["factory"]["demandPriority"] == ["guild", "trade"]
            assert synced["island"]["farm"]["demandPriority"] == ["guild", "trade"]
            assert synced["island"]["factory"]["demandSpeedUpSources"] == []
            assert synced["island"]["farm"]["demandSpeedUpSources"] == ["trade"]

            # 3. 清空需求优先级列表为 [] 并保存 -> 绝不被动补回默认 12 项
            synced["island"]["factory"]["demandPriority"] = []
            synced["island"]["farm"]["demandPriority"] = []
            clear_resp = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": synced},
            )
            assert clear_resp.status_code == 200
            cleared = (
                await client.get(f"/api/game-accounts/{aid}/config")
            ).json()["data"]["desiredConfig"]
            assert cleared["island"]["factory"]["demandPriority"] == []
            assert cleared["island"]["farm"]["demandPriority"] == []
            assert cleared["island"]["factory"]["demandSpeedUpSources"] == []
            assert cleared["island"]["farm"]["demandSpeedUpSources"] == []


@pytest.mark.asyncio
async def test_put_config_enforces_authoritative_cross_field_validation_while_preserving_unknown_open_catalog_entities(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "双层校验测试号",
                        "channel": "微信小游戏",
                        "serverName": "106服",
                    },
                )
            ).json()["data"]
            aid = role["id"]
            base_cfg = (
                await client.get(f"/api/game-accounts/{aid}/config")
            ).json()["data"]["desiredConfig"]

            # 1. 非法托管时间窗（0 分钟空区间 / 格式错误）-> HTTP 422 且不递增修订号
            bad_hosting = {**base_cfg, "basic": {**base_cfg["basic"], "hostingTime": "08:00-08:00"}}
            resp_hosting = await client.put(
                f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_hosting}
            )
            assert resp_hosting.status_code == 422

            # 2. 封闭控制流枚举非法值 -> HTTP 422
            bad_enum = {
                **base_cfg,
                "island": {
                    **base_cfg["island"],
                    "farm": {**base_cfg["island"]["farm"], "plantMode": "unknown_mode"},
                },
            }
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_enum}
                )
            ).status_code == 422

            # 3. 数值越界 -> HTTP 422
            bad_num = {
                **base_cfg,
                "island": {
                    **base_cfg["island"],
                    "factory": {**base_cfg["island"]["factory"], "seedStockMin": 999},
                },
            }
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_num}
                )
            ).status_code == 422

            # 4. 跨字段校验：英雄补给保留等级下限大于上限 -> HTTP 422
            bad_supply = {
                **base_cfg,
                "hero": {
                    **base_cfg["hero"],
                    "supply": {
                        **base_cfg["hero"]["supply"],
                        "puzzle": {
                            **base_cfg["hero"]["supply"]["puzzle"],
                            "retainMinLevel": 7,
                            "retainMaxLevel": 3,
                        },
                    },
                },
            }
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_supply}
                )
            ).status_code == 422

            # 5. 跨字段校验：货轮固定奖励同时位于排除奖励列表 -> HTTP 422
            bad_loot_fleet = {
                **base_cfg["world"]["treasureLoot"]["fleets"][0],
                "requiredReward": "高级招募券",
                "excludedRewards": ["高级招募券"],
            }
            bad_loot = {
                **base_cfg,
                "world": {
                    **base_cfg["world"],
                    "treasureLoot": {
                        **base_cfg["world"]["treasureLoot"],
                        "fleets": [
                            bad_loot_fleet,
                            base_cfg["world"]["treasureLoot"]["fleets"][1],
                            base_cfg["world"]["treasureLoot"]["fleets"][2],
                        ],
                    },
                },
            }
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_loot}
                )
            ).status_code == 422

            # 校验失败均未递增 configRevision（仍为初始版本 1）
            unchanged_cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]
            assert unchanged_cfg["configRevision"] == 1

            # 6. 跨午夜相邻托管时段归并 + 未收录开放实体宽容保留并返回 unknownCatalogRefs[]
            open_entity_cfg = (
                await client.get(f"/api/game-accounts/{aid}/config")
            ).json()["data"]["desiredConfig"]
            open_entity_cfg["basic"]["hostingTime"] = "22:00-24:00,00:00-06:30"
            open_entity_cfg["hero"]["heroes"] = ["新版本海神波塞冬_999"]
            open_entity_cfg["antique"]["suit"]["priority"] = [99001]

            ok_resp = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": open_entity_cfg},
            )
            assert ok_resp.status_code == 200
            ok_data = ok_resp.json()["data"]
            assert ok_data["configRevision"] == 2
            assert ok_data["desiredConfig"]["basic"]["hostingTime"] == "22:00-06:30"
            assert ok_data["desiredConfig"]["hero"]["heroes"] == ["新版本海神波塞冬_999"]
            assert ok_data["desiredConfig"]["antique"]["suit"]["priority"] == [99001]

            unknown_values = {str(ref["value"]) for ref in ok_data["unknownCatalogRefs"]}
            assert "新版本海神波塞冬_999" in unknown_values
            assert "99001" in unknown_values


@pytest.mark.asyncio
async def test_20_revision_ring_buffer_pruning_one_click_rollback_and_running_engine_hot_notification(
    tmp_path: Path,
) -> None:
    """使用真实临时 SQLite 与内置真实 MockEngine + 显式虚拟时钟 advance_to(now)，零内部业务替身验证 20 版回滚环、热保存与一键回滚可观测状态变迁。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from backend.engine.mock_engine import MockEngine

    sh_tz = ZoneInfo("Asia/Shanghai")
    # 14:00:00 (Asia/Shanghai)
    clock_now = [int(datetime(2026, 12, 13, 14, 0, 0, tzinfo=sh_tz).timestamp() * 1000)]

    db_path = tmp_path / "data" / "console.db"
    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        mock_seed=20261224,
        enable_mock_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        mock_engine = app.state.engines["mock"]
        assert isinstance(mock_engine, MockEngine)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "热更新与20版回滚测试号",
                        "channel": "微信小游戏",
                        "serverName": "108服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid = role["id"]

            cfg = (
                await client.get(f"/api/game-accounts/{aid}/config")
            ).json()["data"]["desiredConfig"]

            # 1. 未启动角色保存配置：递增至 v2，公开运行快照保持离线未启动（revision=0）
            cfg["island"]["factory"]["seedStockMin"] = 2
            r_v2 = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": cfg, "note": "停机状态改配"},
            )
            assert r_v2.status_code == 200
            assert r_v2.json()["data"]["configRevision"] == 2
            stopped_state = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert stopped_state["online"] is False
            assert stopped_state["runStatus"] == "stopped"
            assert stopped_state["revision"] == 0

            # 2. 启动角色并显式推进虚拟时钟，连续保存 23 次（v3..v25）：
            #    - 第 10 版（v10）配置全天托管 + 开启海商王（world.trade.enabled=True）
            #    - 第 25 版（v25）配置夜间托管窗 22:00-02:00（当前 14:00 处于窗外切入托管休息）+ 关闭海商王
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            await app.state.lifecycle.drain()
            clock_now[0] += 10_000
            await mock_engine.advance_to(clock_now[0])

            started_state = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            active_epoch = started_state["epoch"]
            assert started_state["online"] is True
            assert started_state["runStatus"] == "running"

            for target_rev in range(3, 26):
                cfg["island"]["factory"]["seedStockMin"] = target_rev
                if target_rev == 10:
                    cfg["basic"]["hostingTime"] = ""
                    cfg["world"]["trade"]["enabled"] = True
                elif target_rev == 25:
                    cfg["basic"]["hostingTime"] = "22:00-02:00"
                    cfg["world"]["trade"]["enabled"] = False
                clock_now[0] += 1_000
                resp = await client.put(
                    f"/api/game-accounts/{aid}/config",
                    json={"desiredConfig": cfg, "note": f"保存第 {target_rev} 版"},
                )
                assert resp.status_code == 200
                assert resp.json()["data"]["configRevision"] == target_rev

            # 通过 evt-state 公开接口断言：v25 热更新生效（不重启同 epoch，切入 resting 且海商王卡片关闭）
            clock_now[0] += 10_000
            await mock_engine.advance_to(clock_now[0])
            state_v25 = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert state_v25["epoch"] == active_epoch
            assert state_v25["online"] is True
            assert state_v25["runStatus"] == "resting"
            proj_v25 = state_v25["modules"]["运行状态"]["layout"]["projection"]
            assert proj_v25["activities"]["seaKing"]["status"] == "closed"

            revs_resp = await client.get(f"/api/game-accounts/{aid}/config/revisions")
            assert revs_resp.status_code == 200
            revs_data = revs_resp.json()["data"]
            assert revs_data["currentRevision"] == 25
            rev_numbers = [item["revision"] for item in revs_data["revisions"]]
            assert len(rev_numbers) == 20
            assert rev_numbers == list(range(25, 5, -1))
            assert all(item["createdAt"] > 0 for item in revs_data["revisions"])

            # 查看单个历史修订详情（v10）
            detail_v10 = await client.get(
                f"/api/game-accounts/{aid}/config/revisions/10"
            )
            assert detail_v10.status_code == 200
            assert (
                detail_v10.json()["data"]["desiredConfig"]["island"]["factory"][
                    "seedStockMin"
                ]
                == 10
            )

            # 已被裁剪出 20 版环外的 v1 回滚应返回 404
            expired_rb = await client.post(
                f"/api/game-accounts/{aid}/config/rollback", json={"revision": 1}
            )
            assert expired_rb.status_code == 404

            # 3. 一键回滚至 v10：生成新修订 v26 (source='rollback')、保持 20 版上限并立即热恢复全天运行与海商王激活
            clock_now[0] += 5_000
            rb_resp = await client.post(
                f"/api/game-accounts/{aid}/config/rollback", json={"revision": 10}
            )
            assert rb_resp.status_code == 200
            rb_data = rb_resp.json()["data"]
            assert rb_data["configRevision"] == 26
            assert rb_data["rolledBackFrom"] == 10
            assert rb_data["desiredConfig"]["island"]["factory"]["seedStockMin"] == 10

            clock_now[0] += 10_000
            await mock_engine.advance_to(clock_now[0])
            state_v26 = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert state_v26["epoch"] == active_epoch
            assert state_v26["runStatus"] == "running"
            assert state_v26["revision"] > state_v25["revision"]
            proj_v26 = state_v26["modules"]["运行状态"]["layout"]["projection"]
            assert proj_v26["activities"]["seaKing"]["status"] == "open"
            assert "海商王" in proj_v26["cardPolicy"]["standaloneModules"]

            after_revs = (
                await client.get(f"/api/game-accounts/{aid}/config/revisions")
            ).json()["data"]["revisions"]
            assert len(after_revs) == 20
            assert [item["revision"] for item in after_revs] == list(range(26, 6, -1))
            assert after_revs[0]["source"] == "rollback"



