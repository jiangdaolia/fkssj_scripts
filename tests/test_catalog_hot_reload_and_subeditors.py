"""后端公开接缝测试（Ticket #24）：离线候选词典免重启热扩展、双层校验 unknownCatalogRefs 与五大子编辑器权威守卫。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from backend.app import create_app


@pytest.mark.asyncio
async def test_options_overrides_hot_reload_deep_merges_options_and_subcatalogs_without_touching_revisions(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    overrides_file = tmp_path / "data" / "options-overrides.json"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "词典热扩展隔离测试号",
                        "channel": "微信小游戏",
                        "serverName": "201服",
                    },
                )
            ).json()["data"]
            aid = role["id"]

            # 初始覆写为空，内置种子词典保持完整零空置
            init_ov = await client.get("/api/console/options-overrides")
            assert init_ov.status_code == 200
            assert init_ov.json()["data"]["overrides"] == {
                "options": {},
                "dynamicSubCatalogs": {},
            }

            # 1. 通过 PUT /api/console/options-overrides 提交新增、改名与停用（覆盖 82 组 options 与 6 组子目录）
            put_payload = {
                "options": {
                    "heroes": [
                        {"value": "深海龙姬_S3", "label": "深海龙姬（S3新英雄）"},
                        {"value": "北境大帝", "label": "北境大帝·觉醒"},
                    ],
                    "petSpecies": [
                        {"value": "雷霆巨鲲", "label": "雷霆巨鲲"},
                    ],
                    "seedStockItems": [
                        {"value": "冰晶海藻种子", "label": "冰晶海藻种子", "min": 0, "max": 80, "default": 10, "step": 1},
                    ],
                    "cargoRewards": [
                        {"value": "蓝装材料自选包", "disabled": True},
                        {"value": "红装神铸自选箱", "label": "红装神铸自选箱"},
                    ],
                },
                "dynamicSubCatalogs": {
                    "cityWar": {
                        "maps": [
                            {
                                "id": 1,
                                "cities": [
                                    {"id": 1, "name": "太阳主岛（重命名）"},
                                    {"id": 999, "name": "新深海前哨城"},
                                ],
                            }
                        ]
                    },
                    "ultraTrial": {
                        "groups": [
                            {
                                "id": 32,
                                "name": "深渊潮汐",
                                "type": "环境词条",
                                "levels": [
                                    {"id": 9001, "stars": 1, "score": 5, "effect": "潮汐减速+10%"},
                                    {"id": 9002, "stars": 2, "score": 10, "effect": "潮汐减速+20%"},
                                ],
                            }
                        ]
                    },
                },
            }
            put_resp = await client.put("/api/console/options-overrides", json=put_payload)
            assert put_resp.status_code == 200
            assert overrides_file.is_file()

            # 2. 免重启读取 GET /api/game-config/options 验证按业务主键深度热合并生效，且未破坏内置其他条目
            merged = (await client.get("/api/game-config/options")).json()["data"]
            heroes_by_val = {str(h["value"]): h["label"] for h in merged["options"]["heroes"]}
            assert heroes_by_val["深海龙姬_S3"] == "深海龙姬（S3新英雄）"
            assert heroes_by_val["北境大帝"] == "北境大帝·觉醒"
            assert len(merged["options"]["heroes"]) == 45  # 原 44 + 新增 1

            cargo_vals = {str(c["value"]) for c in merged["options"]["cargoRewards"]}
            assert "蓝装材料自选包" not in cargo_vals
            assert "红装神铸自选箱" in cargo_vals

            s1_map = next(
                m for m in merged["dynamicSubCatalogs"]["cityWar"]["maps"] if m["id"] == 1
            )
            s1_cities = {c["id"]: c["name"] for c in s1_map["cities"]}
            assert len(s1_cities) == 98  # 原 S1 97 城保留 + 新增 #999
            assert s1_cities[1] == "太阳主岛（重命名）"
            assert s1_cities[999] == "新深海前哨城"
            # mapInfo 未被局部覆写冲掉
            assert s1_map["mapInfo"]["width"] == 240

            ut_groups = {
                g["id"]: g for g in merged["dynamicSubCatalogs"]["ultraTrial"]["groups"]
            }
            assert len(ut_groups) == 32  # 原 31 组保留 + 新增 #32
            assert ut_groups[32]["name"] == "深渊潮汐"

            # 3. 模拟外部进程直接修改磁盘 options-overrides.json 并推进 mtime -> 同一应用实例免重启感知热合并
            disk_data = json.loads(overrides_file.read_text(encoding="utf-8"))
            disk_data["options"]["heroes"].append(
                {"value": "外部热更英雄_888", "label": "外部热更英雄"}
            )
            overrides_file.write_text(
                json.dumps(disk_data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            st = overrides_file.stat()
            os.utime(overrides_file, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

            merged_after_disk = (await client.get("/api/game-config/options")).json()["data"]
            assert any(
                h["value"] == "外部热更英雄_888"
                for h in merged_after_disk["options"]["heroes"]
            )

            # 4. 词典扩展全程绝不触碰单角色期望配置修订号与 20 版回滚环
            revs = (
                await client.get(f"/api/game-accounts/{aid}/config/revisions")
            ).json()["data"]
            assert revs["currentRevision"] == 1
            assert len(revs["revisions"]) == 1
            # 内置静态资产内存种子本身仍保持只读未污染（44 英雄、97 城、31 组词条）
            assert len(app.state.assets.seed_catalog["options"]["heroes"]) == 44
            assert (
                len(
                    app.state.assets.seed_catalog["dynamicSubCatalogs"]["cityWar"]["maps"][0][
                        "cities"
                    ]
                )
                == 97
            )
            assert (
                len(
                    app.state.assets.seed_catalog["dynamicSubCatalogs"]["ultraTrial"]["groups"]
                )
                == 31
            )


@pytest.mark.asyncio
async def test_dual_layer_validation_preserves_all_open_entities_tracks_unknown_refs_and_clears_after_catalog_patch(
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
                        "nickname": "开放实体与子编辑器守卫号",
                        "channel": "微信小游戏",
                        "serverName": "202服",
                    },
                )
            ).json()["data"]
            aid = role["id"]
            cfg = (
                await client.get(f"/api/game-accounts/{aid}/config")
            ).json()["data"]["desiredConfig"]

            # 1. 五大子编辑器封闭枚举与结构不变量硬拦截（422）
            # 1.1 城战新版 orders 中禁止旧版 'goto' 角色枚举或越界 followFleet
            bad_cw = json.loads(json.dumps(cfg))
            bad_cw["world"]["cityWar"]["fleets"][0]["orders"] = [
                {
                    "role": "goto",
                    "targetMode": "cities",
                    "cityIds": [1],
                    "excludeCityIds": [],
                    "followFleet": 1,
                }
            ]
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_cw}
                )
            ).status_code == 422

            bad_cw_bounds = json.loads(json.dumps(cfg))
            bad_cw_bounds["world"]["cityWar"]["fleets"][0]["orders"] = [
                {
                    "role": "attack",
                    "targetMode": "follow",
                    "cityIds": [],
                    "excludeCityIds": [],
                    "defenderPowerPct": 999,
                    "followFleet": 5,
                }
            ]
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config",
                    json={"desiredConfig": bad_cw_bounds},
                )
            ).status_code == 422

            # 1.2 极限试炼同一词条组内多选星级冲突 -> 422
            bad_ut = json.loads(json.dumps(cfg))
            bad_ut["activity"]["ultraTrial"]["manual"]["difficulties"] = {
                "0": {"affixIds": [1, 2], "incremental": False, "affixPriority": [1]},
            }
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_ut}
                )
            ).status_code == 422

            # 1.3 阵型 presetId 非正整数或 species: 空品种名 -> 422
            bad_fm = json.loads(json.dumps(cfg))
            bad_fm["battle"]["formationPlans"] = [
                {
                    "id": "p1",
                    "name": "非法海兽方案",
                    "formation": {
                        "presetId": 1,
                        "petUid": "species:   ",
                        "heroPositions": [{"heroId": "北境大帝", "pos": {"x": 1, "y": 1}}],
                    },
                }
            ]
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": bad_fm}
                )
            ).status_code == 422

            # 1.4 词典覆写接口拒绝危险原型键或未知子目录 -> 422
            assert (
                await client.put(
                    "/api/console/options-overrides",
                    json={"dynamicSubCatalogs": {"unknownSubCat": {}}},
                )
            ).status_code == 422

            # 2. 涵盖 10 类开放游戏实体的未收录 ID 原样无损保存 + 城战 orders: [] 显式保留
            rich_cfg = json.loads(json.dumps(cfg))
            rich_cfg["battle"]["formationPlans"] = [
                {
                    "id": "plan-s4",
                    "name": "S4海渊队",
                    "formation": {
                        "presetId": 2,
                        "petUid": "species:幻光水母",
                        "heroPositions": [
                            {"heroId": "海渊女皇_S4", "pos": {"x": 4, "y": 6}},
                            {"heroId": "北境大帝", "pos": {"x": 4, "y": 4}},
                        ],
                    },
                }
            ]
            rich_cfg["hero"]["supply"]["puzzle"]["heroes"] = [
                {
                    "heroId": "海渊女皇_S4",
                    "attributes": [42, 99],
                    "thresholds": {"99": 2500},
                }
            ]
            rich_cfg["island"]["factory"]["seedStock"]["星芒海草种子"] = 25
            rich_cfg["island"]["factory"]["speedUpItems"] = ["纳米海盐"]
            rich_cfg["island"]["building"]["disabledBuildings"] = ["深渊灯塔"]
            rich_cfg["antique"]["suit"]["priority"] = [99088]
            rich_cfg["world"]["treasureLoot"]["fleets"][0]["rewardFilter"] = ["传说海兽晶核"]
            rich_cfg["world"]["cityWar"]["fleets"][0]["orders"] = [
                {
                    "role": "attack",
                    "targetMode": "cities",
                    "cityIds": [888],
                    "excludeCityIds": [],
                    "leastQueue": True,
                    "avoidStrongDefenders": False,
                    "defenderPowerPct": 100,
                    "minDefendersEnabled": False,
                    "minDefenders": 3,
                    "followPlayer": "",
                    "followFleet": 1,
                    "reattack": False,
                    "minOwnDefenders": 0,
                }
            ]
            # 舰队 2 显式设置空指令 orders: []（代表不自动派兵，不回退旧字段）；舰队 3 保持缺失 orders 键
            rich_cfg["world"]["cityWar"]["fleets"][1]["orders"] = []
            rich_cfg["activity"]["ultraTrial"]["manual"]["difficulties"] = {
                "0": {"affixIds": [], "incremental": False, "affixPriority": []},
                "1": {"affixIds": [], "incremental": False, "affixPriority": []},
                "2": {"affixIds": [9501], "incremental": True, "affixPriority": [1, 2]},
            }

            save_ok = await client.put(
                f"/api/game-accounts/{aid}/config", json={"desiredConfig": rich_cfg}
            )
            assert save_ok.status_code == 200
            save_data = save_ok.json()["data"]
            saved_cfg = save_data["desiredConfig"]

            # 验证无损保留与 orders: [] 显式存在
            assert saved_cfg["battle"]["formationPlans"][0]["formation"]["petUid"] == "species:幻光水母"
            assert saved_cfg["island"]["factory"]["seedStock"]["星芒海草种子"] == 25
            assert saved_cfg["world"]["cityWar"]["fleets"][1]["orders"] == []
            assert "orders" not in saved_cfg["world"]["cityWar"]["fleets"][2]

            # 验证 PUT 与重新 GET 均返回完整准确的 unknownCatalogRefs[]
            get_data = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]
            for refs in (save_data["unknownCatalogRefs"], get_data["unknownCatalogRefs"]):
                by_cat_and_val = {(r["catalogKey"], str(r["value"])) for r in refs}
                assert ("heroes", "海渊女皇_S4") in by_cat_and_val
                assert ("petSpecies", "幻光水母") in by_cat_and_val
                assert ("supplyAttributes", "99") in by_cat_and_val
                assert ("seedStockItems", "星芒海草种子") in by_cat_and_val
                assert ("materials", "纳米海盐") in by_cat_and_val
                assert ("buildingTypes", "深渊灯塔") in by_cat_and_val
                assert ("antiqueSuits", "99088") in by_cat_and_val
                assert ("cargoRewards", "传说海兽晶核") in by_cat_and_val
                assert ("cities", "888") in by_cat_and_val
                assert ("ultraTrialAffixes", "9501") in by_cat_and_val

            # 3. 通过 PATCH /api/console/options-overrides 一键将其中几项登记到本地词典后，
            # 无需修改角色配置（修订号保持 2），再次 GET /config 时已登记项自动从 unknownCatalogRefs 消退
            patch_resp = await client.patch(
                "/api/console/options-overrides",
                json={
                    "options": {
                        "heroes": [{"value": "海渊女皇_S4", "label": "海渊女皇"}],
                        "petSpecies": [{"value": "幻光水母", "label": "幻光水母"}],
                        "supplyAttributes": [{"value": 99, "label": "深海穿透"}],
                        "seedStockItems": [{"value": "星芒海草种子", "label": "星芒海草种子"}],
                    },
                    "dynamicSubCatalogs": {
                        "cityWar": {
                            "maps": [{"id": 1, "cities": [{"id": 888, "name": "珊瑚要塞"}]}]
                        },
                        "ultraTrial": {
                            "groups": [
                                {
                                    "id": 32,
                                    "name": "深海压迫",
                                    "type": "特殊",
                                    "levels": [
                                        {"id": 9501, "stars": 3, "score": 18, "effect": "压迫+30%"}
                                    ],
                                }
                            ]
                        },
                    },
                },
            )
            assert patch_resp.status_code == 200

            after_get = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]
            assert after_get["configRevision"] == 2
            remaining = {(r["catalogKey"], str(r["value"])) for r in after_get["unknownCatalogRefs"]}
            assert ("heroes", "海渊女皇_S4") not in remaining
            assert ("petSpecies", "幻光水母") not in remaining
            assert ("supplyAttributes", "99") not in remaining
            assert ("seedStockItems", "星芒海草种子") not in remaining
            assert ("cities", "888") not in remaining
            assert ("ultraTrialAffixes", "9501") not in remaining
            # 尚未登记的其余 4 项依然保持警示
            assert ("materials", "纳米海盐") in remaining
            assert ("buildingTypes", "深渊灯塔") in remaining
            assert ("antiqueSuits", "99088") in remaining
            assert ("cargoRewards", "传说海兽晶核") in remaining

