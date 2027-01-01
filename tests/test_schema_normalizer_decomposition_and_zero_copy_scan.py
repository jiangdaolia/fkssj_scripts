"""工单 #366 公开接缝测试：配置归一化器拆解、跨字段同步单一真相源与零深拷贝未收录词典扫描。"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.app import create_app
from backend.schema.assets import load_static_asset_bundle
from tests.helpers.ast_architecture import (
    find_module_import_cycles,
    load_package_sources,
)


def test_path_utils_and_cross_field_sync_are_single_source_for_normalizer_and_share_codec() -> (
    None
):
    """点路径工具与四项跨字段同步规则由统一模块提供，normalizer 与 share_codec 产出完全一致。"""
    from backend.schema.normalizer import normalize_desired_config
    from backend.schema.path_utils import (
        delete_wildcard_path,
        expand_wildcard_matches,
        get_path,
        has_path,
        set_path,
        substitute_wildcards,
    )
    from backend.schema.share_codec import (
        parse_share_input,
        prepare_sanitized_import_payload,
        preview_apply_to_target,
    )
    from backend.schema.sync import compute_expanded_companion_paths

    # 1. 点路径读写与通配符基础契约
    doc: dict[str, Any] = {"a": {"b": [{"x": 1}, {"x": 2}]}}
    assert has_path(doc, "a.b.1.x") is True
    assert get_path(doc, ("a", "b", "1", "x")) == 2
    assert has_path(doc, "a.b.5.x") is False
    set_path(doc, "a.b.1.y", 99)
    assert doc["a"]["b"][1]["y"] == 99
    matches = expand_wildcard_matches(doc, "a.b.*.x")
    assert [(parts, val) for parts, val in matches] == [
        (["a", "b", "0", "x"], 1),
        (["a", "b", "1", "x"], 2),
    ]
    assert substitute_wildcards(
        ["a", "b", "*", "z"], ["a", "b", "*", "x"], ["a", "b", "1", "x"]
    ) == ["a", "b", "1", "z"]
    delete_wildcard_path(doc, "a.b.*.y")
    assert "y" not in doc["a"]["b"][1]

    # 2. 四项跨字段同步在 normalizer 与 share_codec 间行为完全等价
    assets = load_static_asset_bundle()
    catalog = assets.seed_catalog
    payload: dict[str, Any] = {
        "island": {
            "factory": {
                "demandSpeedUpSources": ["trade", "museum"],
            },
            "farm": {
                "demandPriority": ["trade", "resident"],
                "demandSpeedUpSources": ["resident", "guild"],
                "harvest": False,
            },
        },
        "hero": {
            "appointPriority": ["trade", "production", "trade"],
        },
        "world": {
            "cityWar": {
                "fleets": [
                    {
                        "orders": [
                            {
                                "role": "attack",
                                "targetMode": "cities",
                            }
                        ]
                    },
                    {},
                    {},
                ]
            }
        },
    }

    norm = normalize_desired_config(payload, assets, catalog)

    parsed = parse_share_input(
        share_text=None,
        json_payload=payload,
        requested_tabs=["island", "hero", "cityWar"],
        share_schema=assets.share_schema,
    )
    scoped, stripped, ignored = prepare_sanitized_import_payload(parsed, assets, catalog)
    preview = preview_apply_to_target(
        assets.clone_default_desired_config(),
        parsed,
        scoped,
        stripped,
        ignored,
        assets,
        catalog,
    )
    merged = preview["mergedConfig"]

    # 规则 1：工厂/农田需求优先级与加速源裁剪
    assert norm["island"]["factory"]["demandPriority"] == ["trade", "resident"]
    assert norm["island"]["farm"]["demandPriority"] == ["trade", "resident"]
    assert norm["island"]["factory"]["demandSpeedUpSources"] == ["trade"]
    assert norm["island"]["farm"]["demandSpeedUpSources"] == ["resident"]
    assert merged["island"]["factory"]["demandPriority"] == norm["island"]["factory"]["demandPriority"]
    assert merged["island"]["farm"]["demandPriority"] == norm["island"]["farm"]["demandPriority"]
    assert (
        merged["island"]["factory"]["demandSpeedUpSources"]
        == norm["island"]["factory"]["demandSpeedUpSources"]
    )
    assert (
        merged["island"]["farm"]["demandSpeedUpSources"]
        == norm["island"]["farm"]["demandSpeedUpSources"]
    )

    # 规则 2：农田自动收割与开启种植双开关联动
    assert norm["island"]["farm"]["harvest"] is False
    assert norm["island"]["farm"]["plantingEnabled"] is False
    assert merged["island"]["farm"]["harvest"] is False
    assert merged["island"]["farm"]["plantingEnabled"] is False

    # 规则 3：英雄委任优先级去重与缺项默认补全
    assert norm["hero"]["appointPriority"][:2] == ["trade", "production"]
    assert len(norm["hero"]["appointPriority"]) == len(
        assets.schema["defaults"]["hero"]["appointPriority"]
    )
    assert merged["hero"]["appointPriority"] == norm["hero"]["appointPriority"]

    # 规则 4：城战舰队指令空值归一
    norm_order = norm["world"]["cityWar"]["fleets"][0]["orders"][0]
    merged_order = merged["world"]["cityWar"]["fleets"][0]["orders"][0]
    for order in (norm_order, merged_order):
        assert order["cityIds"] == []
        assert order["excludeCityIds"] == []
        assert order["followPlayer"] == ""

    # 规则 5：伴随联动路径单一实现
    expanded = compute_expanded_companion_paths(scoped, assets.share_schema)
    assert preview["expandedPaths"] == expanded
    assert "basic.taskPriorities" in expanded
    assert "island.factory.demandPriority" in expanded
    assert "island.farm.plantingEnabled" in expanded


def test_share_codec_and_task_priorities_have_zero_duplicate_path_or_sync_helpers() -> None:
    """结构契约守卫：share_codec 与 task_priorities 不得再重复定义点路径或跨字段同步私有拷贝。"""
    schema_dir = Path(__file__).resolve().parents[1] / "backend" / "schema"

    share_tree = ast.parse((schema_dir / "share_codec.py").read_text(encoding="utf-8"))
    share_funcs = {
        node.name for node in ast.walk(share_tree) if isinstance(node, ast.FunctionDef)
    }
    assert "_has_dot_path" not in share_funcs
    assert "_get_dot_path" not in share_funcs
    assert "_apply_companion_expansions_and_sync" not in share_funcs
    assert "_compute_expanded_companion_paths" not in share_funcs

    tp_tree = ast.parse((schema_dir / "task_priorities.py").read_text(encoding="utf-8"))
    tp_funcs = {node.name for node in ast.walk(tp_tree) if isinstance(node, ast.FunctionDef)}
    assert "_has_exact_path" not in tp_funcs
    assert "_get_exact_path" not in tp_funcs


def test_hosting_time_migrations_and_validators_decomposed_with_compat_facade() -> None:
    """配置归一化器拆解为托管时间窗、旧键迁移、领域校验器与同步器，门面完整兼容且单函数体积受控。"""
    from backend.schema import normalizer
    from backend.schema.errors import ConfigValidationError
    from backend.schema.hosting_time import normalize_and_validate_hosting_time
    from backend.schema.migrations import apply_legacy_migrations
    from backend.schema.validators import validate_and_finalize_desired_config

    # 1. 门面公开符号 100% 向后兼容
    assert normalizer.ConfigValidationError is ConfigValidationError
    assert normalizer.normalize_and_validate_hosting_time is normalize_and_validate_hosting_time
    assert normalizer.apply_legacy_migrations is apply_legacy_migrations
    assert normalizer.validate_and_finalize_desired_config is validate_and_finalize_desired_config

    # 2. 托管时间窗 1440 分钟掩码核心行为
    assert normalize_and_validate_hosting_time("") == ""
    assert normalize_and_validate_hosting_time("00:00-24:00") == ""
    assert normalize_and_validate_hosting_time("22:00-24:00,00:00-06:30") == "22:00-06:30"
    assert normalize_and_validate_hosting_time("08:00-12:00,10:00-14:00") == "08:00-14:00"
    for bad in ("   ", "08:00-08:00", "25:00-26:00", "08:00-12:00,", 123):
        with pytest.raises(ConfigValidationError):
            normalize_and_validate_hosting_time(bad)

    # 3. 体积与单向无环结构约束
    schema_dir = Path(__file__).resolve().parents[1] / "backend" / "schema"
    normalizer_lines = (schema_dir / "normalizer.py").read_text(encoding="utf-8").splitlines()
    assert len(normalizer_lines) <= 200

    for filename, max_func_lines in (
        ("hosting_time.py", 80),
        ("migrations.py", 100),
        ("validators.py", 80),
        ("catalog_refs.py", 80),
        ("sync.py", 65),
        ("path_utils.py", 50),
    ):
        tree = ast.parse((schema_dir / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.end_lineno is not None:
                func_len = node.end_lineno - node.lineno + 1
                assert func_len <= max_func_lines, (
                    f"{filename}:{node.name} 过长 ({func_len} > {max_func_lines})"
                )


def _build_rich_unknown_catalog_config() -> dict[str, Any]:
    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["hero"]["heroes"] = ["新版本海神_S9"]
    cfg["island"]["factory"]["speedUpItems"] = ["纳米海盐_S9"]
    cfg["island"]["building"]["disabledBuildings"] = ["深渊灯塔_S9"]
    cfg["antique"]["suit"]["priority"] = [99088]
    cfg["world"]["treasureLoot"]["fleets"][0]["rewardFilter"] = ["传说海兽晶核_S9"]
    cfg["island"]["factory"]["seedStock"]["星芒海草种子_S9"] = 20
    cfg["island"]["farm"]["cropSettings"] = [{"itemId": "星光小麦_S9", "stock": 100}]
    cfg["world"]["pirate"]["sweepTypes"] = [{"type": "幽灵船王_S9", "count": 3}]
    cfg["hero"]["supply"]["puzzle"]["heroes"] = [
        {"heroId": "海渊女皇_S9", "attributes": [42, 999], "thresholds": {"999": 1200}}
    ]
    cfg["battle"]["formationPlans"] = [
        {
            "id": "plan-s9",
            "name": "S9深海队",
            "formation": {
                "presetId": 1,
                "petUid": "species: 幻光水母_S9 ",
                "heroPositions": [
                    {"heroId": "海渊女皇_S9", "pos": {"x": 2, "y": 3}},
                    {"heroId": "北境大帝", "pos": {"x": 4, "y": 4}},
                ],
            },
        }
    ]
    cfg["world"]["cityWar"]["fleets"][0]["orders"] = [
        {
            "role": "attack",
            "targetMode": "cities",
            "cityIds": [8888, 8888],
            "excludeCityIds": [9999],
            "followPlayer": "",
        }
    ]
    cfg["world"]["cityWar"]["fleets"][1]["gotoCityId"] = 7777
    cfg["activity"]["ultraTrial"]["manual"]["difficulties"] = {
        "0": {"affixIds": [], "incremental": False, "affixPriority": []},
        "1": {"affixIds": [], "incremental": False, "affixPriority": []},
        "2": {"affixIds": [9501, 9501], "incremental": True, "affixPriority": [998]},
    }
    return cfg


def test_unknown_catalog_refs_zero_deepcopy_readonly_scan_matches_validator_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """零深拷贝只读词典扫描不得调用 copy.deepcopy，不修改输入，且输出与权威校验完全一致。"""
    from backend.schema.catalog_refs import scan_unknown_catalog_refs
    from backend.schema.normalizer import (
        collect_unknown_catalog_refs,
        validate_and_finalize_desired_config,
    )

    assets = load_static_asset_bundle()
    catalog = assets.seed_catalog
    cfg = _build_rich_unknown_catalog_config()
    before_json = json.dumps(cfg, ensure_ascii=False, sort_keys=True)

    _, expected_refs = validate_and_finalize_desired_config(cfg, assets, catalog)
    expected_pairs = {(r["catalogKey"], str(r["value"])) for r in expected_refs}
    assert ("heroes", "新版本海神_S9") in expected_pairs
    assert ("seedStockItems", "星芒海草种子_S9") in expected_pairs
    assert ("materials", "星光小麦_S9") in expected_pairs
    assert ("pirates", "幽灵船王_S9") in expected_pairs
    assert ("supplyAttributes", "999") in expected_pairs
    assert ("petSpecies", "幻光水母_S9") in expected_pairs
    assert ("cities", "8888") in expected_pairs
    assert ("cities", "9999") in expected_pairs
    assert ("cities", "7777") in expected_pairs
    assert ("ultraTrialAffixes", "9501") in expected_pairs
    assert ("ultraTrialGroups", "998") in expected_pairs

    def _forbid_deepcopy(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("只读未收录词典扫描禁止触发 copy.deepcopy")

    monkeypatch.setattr(copy, "deepcopy", _forbid_deepcopy)

    scanned_refs = scan_unknown_catalog_refs(cfg, assets, catalog)
    collected_refs = collect_unknown_catalog_refs(cfg, assets, catalog)
    assert scanned_refs == expected_refs
    assert collected_refs == expected_refs
    assert json.dumps(cfg, ensure_ascii=False, sort_keys=True) == before_json

    # 局部缺失与畸形分支安全降级，零异常且零 deepcopy
    partial_cfg: dict[str, Any] = {
        "island": {"factory": {"seedStock": {"未收录残缺种子": 10}}},
        "world": {"cityWar": {"fleets": "invalid_not_a_list"}},
    }
    partial_refs = scan_unknown_catalog_refs(partial_cfg, assets, catalog)
    assert partial_refs == [
        {
            "path": "island.factory.seedStock.未收录残缺种子",
            "catalogKey": "seedStockItems",
            "value": "未收录残缺种子",
        }
    ]


@pytest.mark.asyncio
async def test_get_game_account_config_scans_unknown_refs_with_zero_deepcopy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """读取期望配置接口 GET /api/game-accounts/{id}/config 全链路不触发全树深拷贝。"""
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            role = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "零拷贝读取测试号", "channel": "微信小游戏"},
                )
            ).json()["data"]
            aid = role["id"]

            rich_cfg = _build_rich_unknown_catalog_config()
            put_resp = await client.put(
                f"/api/game-accounts/{aid}/config", json={"desiredConfig": rich_cfg}
            )
            assert put_resp.status_code == 200
            put_unknowns = put_resp.json()["data"]["unknownCatalogRefs"]
            assert len(put_unknowns) >= 10

            # 预热词典缓存，随后拦截 copy.deepcopy 断言 GET /config 触发 0 次深拷贝
            _ = app.state.catalog.get_catalog()
            deepcopy_calls = 0
            real_deepcopy = copy.deepcopy

            def _counting_deepcopy(obj: Any, memo: Any = None) -> Any:
                nonlocal deepcopy_calls
                deepcopy_calls += 1
                return real_deepcopy(obj, memo)

            monkeypatch.setattr(copy, "deepcopy", _counting_deepcopy)
            get_resp = await client.get(f"/api/game-accounts/{aid}/config")
            assert get_resp.status_code == 200
            assert deepcopy_calls == 0
            get_data = get_resp.json()["data"]
            assert get_data["unknownCatalogRefs"] == put_unknowns
            assert get_data["desiredConfig"]["island"]["factory"]["gain"] is True
            assert get_data["desiredConfig"]["island"]["factory"]["produce"] is True


def test_schema_package_import_graph_is_strictly_acyclic() -> None:
    """backend/schema/ 拆解后所有子模块保持严格单向无环依赖。"""
    repo_root = Path(__file__).resolve().parents[1]
    schema_dir = repo_root / "backend" / "schema"
    cycles = find_module_import_cycles(load_package_sources(schema_dir, repo_root=repo_root))
    assert cycles == []


def test_legacy_migrations_and_domain_validator_edge_cases() -> None:
    """补齐历史旧键迁移与各玩法域校验器的关键边界回归。"""
    from backend.schema.normalizer import (
        ConfigValidationError,
        apply_legacy_migrations,
        normalize_desired_config,
        validate_and_finalize_desired_config,
    )

    assets = load_static_asset_bundle()
    catalog = assets.seed_catalog

    # 1. 旧键迁移：merchant.fallbackJoin、welfare.luckyFlip、ultraTrial.manual、avoidGuild 与废弃键清理
    migrated = apply_legacy_migrations(
        {
            "engine_binding": {"engineType": "wechat_vision"},
            "island": {
                "factory": {"rawReserve": 10, "stockReserve": 5},
                "farm": {"stockReserve": 3, "demandPlant": True},
            },
            "guild": {"merchant": {"fallbackJoin": True}},
            "welfare": {
                "luckyFlip": {
                    "enabled": True,
                    "buyTickets": True,
                    "draw": "海神券",
                    "prize": "红装箱",
                }
            },
            "world": {
                "treasureLoot": {
                    "fleets": [
                        {"avoidGuild": "雄水城", "helpAlly": True, "emptyOnly": False},
                        {},
                        {},
                    ]
                }
            },
            "activity": {
                "ultraTrial": {
                    "manual": {"difficulty": 1, "affixIds": [1, 10]},
                }
            },
        },
        assets,
        catalog,
    )
    assert "engine_binding" not in migrated
    assert "rawReserve" not in migrated["island"]["factory"]
    assert "demandPlant" not in migrated["island"]["farm"]
    assert migrated["guild"]["merchant"]["boardingMode"] == "fallback"
    assert migrated["welfare"]["uniqueLottery"] == {
        "enabled": True,
        "buyTickets": True,
        "prize": "海神券",
        "reward": "红装箱",
    }
    assert migrated["world"]["treasureLoot"]["fleets"][0]["avoidGuild"] == 1
    assert "helpAlly" not in migrated["world"]["treasureLoot"]["fleets"][0]
    assert migrated["activity"]["ultraTrial"]["manual"]["difficulties"]["1"]["affixIds"] == [1, 10]
    assert migrated["activity"]["ultraTrial"]["manual"]["difficulties"]["0"]["affixIds"] == []

    # 2. 各玩法域边界硬拦截
    base = normalize_desired_config({}, assets, catalog)

    bad_url = copy.deepcopy(base)
    bad_url["proxy"]["fishManager"]["baseUrl"] = "https://user:pass@example.com/api?k=1"
    with pytest.raises(ConfigValidationError, match="禁止包含用户名"):
        validate_and_finalize_desired_config(bad_url, assets, catalog)

    bad_formation = copy.deepcopy(base)
    bad_formation["battle"]["formationPlans"] = [
        {
            "id": "dup-pos",
            "name": "重叠阵型",
            "formation": {
                "presetId": 1,
                "petUid": "pet-1",
                "heroPositions": [
                    {"heroId": "北境大帝", "pos": {"x": 1, "y": 1}},
                    {"heroId": "海神", "pos": {"x": 1, "y": 1}},
                ],
            },
        }
    ]
    with pytest.raises(ConfigValidationError, match="重叠槽位坐标"):
        validate_and_finalize_desired_config(bad_formation, assets, catalog)

    bad_loot_count = copy.deepcopy(base)
    bad_loot_count["world"]["treasureLoot"]["fleets"][0].update(
        {
            "enabled": True,
            "filterReward": True,
            "rewardMatchMode": "count",
            "rewardFilter": ["高级招募券"],
            "requiredReward": None,
            "excludedRewards": [],
            "rewardMatchCount": 2,
        }
    )
    with pytest.raises(ConfigValidationError, match="至少需 2 项有效候选"):
        validate_and_finalize_desired_config(bad_loot_count, assets, catalog)

    bad_weekly = copy.deepcopy(base)
    bad_weekly["activity"]["weekly"]["enabled"] = True
    bad_weekly["activity"]["weekly"]["farming"].update(
        {"enabled": True, "stopCondition": "score", "scoreTarget": "custom", "customScore": None}
    )
    with pytest.raises(ConfigValidationError, match="customScore"):
        validate_and_finalize_desired_config(bad_weekly, assets, catalog)



