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

    assets = data["assets"]
    assert assets["schema"] == {
        "version": 1,
        "tabCount": 9,
        "groupCount": 67,
        "fieldCount": 672,
        "visibleFieldCount": 624,
        "hiddenFieldCount": 48,
        "defaultNamespaceCount": 12,
    }
    assert assets["editors"] == {"editorCount": 5}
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


def test_app_startup_rejects_missing_or_corrupted_static_assets(tmp_path: Path) -> None:
    broken_assets = tmp_path / "broken_assets"
    repo_assets = Path(__file__).resolve().parents[1] / "backend" / "assets"
    shutil.copytree(repo_assets, broken_assets)
    (broken_assets / "world-map-scenario-1.json").unlink()

    with pytest.raises(RuntimeError, match="world-map-scenario-1.json"):
        create_app(db_path=tmp_path / "console.db", assets_dir=broken_assets)
