"""后端公开接缝测试（Slice 1）：静态资产只读加载校验、SQLite WAL/外键状态与健康检查接口。"""

from __future__ import annotations

import shutil
from pathlib import Path

import httpx
import pytest

from backend.app import create_app


@pytest.mark.asyncio
async def test_health_endpoint_verifies_sqlite_wal_foreign_keys_and_all_static_assets(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/api/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["code"] == 200
    assert body["success"] is True

    data = body["data"]
    assert data["status"] == "ok"
    assert data["database"]["journalMode"] == "wal"
    assert data["database"]["foreignKeys"] is True
    assert data["database"]["counts"]["realEngineDailyLedgers"] == 0
    assert data["database"]["counts"]["realEngineRuntimeStates"] == 0

    assets = data["assets"]
    assert assets["schema"] == {
        "version": 1,
        "tabCount": 9,
        "groupCount": 68,
        "fieldCount": 681,
        "visibleFieldCount": 633,
        "hiddenFieldCount": 48,
        "defaultNamespaceCount": 12,
    }
    assert assets["editors"] == {"editorCount": 6}
    assert assets["migrations"] == {"mappingCount": 52, "shapeNormalizationCount": 3}
    assert assets["shareSchema"] == {"schemaVersion": 1, "sectionCount": 9, "maxBytes": 49152}
    assert assets["seaSalt"] == {
        "skinAttribute": "html[data-skin=sea-salt]",
        "paletteCount": 14,
        "ruleCount": 256,
    }
    assert assets["moduleProjections"] == {
        "moduleCount": 25,
        "worldSectionCount": 9,
        "worldMapLayerCount": 11,
    }
    assert assets["seedCatalog"] == {
        "optionGroupCount": 82,
        "emptyOptionGroupCount": 0,
        "dynamicSubCatalogCount": 6,
        "scenario2CityCount": 281,
    }
    assert assets["worldMapScenario1"] == {
        "scenarioId": 1,
        "cityCount": 97,
        "territoryRunCount": 6272,
    }
    assert assets["runtimeSamples"] == {
        "evtStateProtocol": 2,
        "evtHistoryProtocol": 2,
        "evtHistoryEventCount": 200,
    }
    assert assets["recipes"] == {
        "schemaVersion": 1,
        "itemCount": 179,
        "craftedCount": 158,
        "cropCount": 13,
        "gatherableCount": 7,
        "restrictedRawCount": 1,
    }
    assert assets["capabilities"] == {
        "schemaVersion": 1,
        "sectionCount": 68,
        "demandSourceCount": 12,
        "logCardCount": 25,
        "compositeSectionCount": 3,
        "compositeLogCardCount": 5,
        "aliasCount": 11,
    }


def test_app_startup_rejects_missing_or_corrupted_static_assets(tmp_path: Path) -> None:
    broken_assets = tmp_path / "broken_assets"
    repo_assets = Path(__file__).resolve().parents[1] / "backend" / "assets"
    shutil.copytree(repo_assets, broken_assets)
    (broken_assets / "world-map-scenario-1.json").unlink()

    with pytest.raises(RuntimeError, match="world-map-scenario-1.json"):
        create_app(db_path=tmp_path / "console.db", assets_dir=broken_assets)


def test_app_startup_rejects_missing_or_incomplete_capabilities_asset(tmp_path: Path) -> None:
    import json

    repo_assets = Path(__file__).resolve().parents[1] / "backend" / "assets"

    missing_dir = tmp_path / "missing_caps"
    shutil.copytree(repo_assets, missing_dir)
    cap_path = missing_dir / "capabilities.json"
    if cap_path.exists():
        cap_path.unlink()

    with pytest.raises(RuntimeError, match="capabilities.json"):
        create_app(db_path=tmp_path / "missing.db", assets_dir=missing_dir)

    incomplete_dir = tmp_path / "incomplete_caps"
    shutil.copytree(repo_assets, incomplete_dir)
    (incomplete_dir / "capabilities.json").write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "sections": {"island:基础设置": "island.basic"},
                "demandSources": {"trade": "island.cargo"},
                "logCards": {"登录与连接": "island.basic"},
                "cardAliases": {"登录与连接": ["island.basic"]},
                "aliasToCanonical": {},
                "compositeSections": {},
                "compositeLogCards": {},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="capabilities.json"):
        create_app(db_path=tmp_path / "incomplete.db", assets_dir=incomplete_dir)


def test_recipe_yaml_loader_rejects_cycles_unknown_ingredients_and_layer_violations(
    tmp_path: Path,
) -> None:
    from backend.engine.scheduling_projector import load_and_validate_recipe_catalog

    # 1. 未知子原料引用必须拒绝
    unknown_ing_yaml = tmp_path / "unknown_ing.yaml"
    unknown_ing_yaml.write_text(
        """
schemaVersion: 1
items:
  布匹:
    category: crafted
    building: 材料厂
    slot: 0
    durationSeconds: 300
    ingredients:
      不存在的神秘纤维: 5
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="不存在的神秘纤维"):
        load_and_validate_recipe_catalog(unknown_ing_yaml)

    # 2. 底层基础原料声明前置配方违反四层层级约束必须拒绝
    bad_layer_yaml = tmp_path / "bad_layer.yaml"
    bad_layer_yaml.write_text(
        """
schemaVersion: 1
items:
  木材:
    category: gatherable
    gatherMethod: 拾荒
    ingredients:
      塑料: 1
  塑料:
    category: gatherable
    gatherMethod: 拾荒
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="木材"):
        load_and_validate_recipe_catalog(bad_layer_yaml)

    # 3. 循环依赖必须拒绝（非 DAG）
    cycle_yaml = tmp_path / "cycle.yaml"
    cycle_yaml.write_text(
        """
schemaVersion: 1
items:
  甲材料:
    category: crafted
    building: 材料厂
    slot: 0
    durationSeconds: 60
    ingredients:
      乙材料: 1
  乙材料:
    category: crafted
    building: 材料厂
    slot: 1
    durationSeconds: 60
    ingredients:
      甲材料: 1
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="循环依赖"):
        load_and_validate_recipe_catalog(cycle_yaml)
