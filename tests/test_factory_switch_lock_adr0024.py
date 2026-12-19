"""ADR-0024 工厂双开关强锁定（归一化、分享码/批量补丁、旧档案读取与调度投影）契约测试。"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.app import create_app
from backend.engine.scheduling_projector import (
    is_demand_source_switch_enabled,
    project_scheduling_config,
)
from backend.schema.assets import load_static_asset_bundle
from backend.schema.normalizer import (
    normalize_desired_config,
    validate_and_finalize_desired_config,
)
from backend.schema.share_codec import export_config_share


def _encode_legacy_fkssj1(tabs: list[str], delta: dict[str, Any]) -> str:
    envelope = {
        "v": 1,
        "project": "fkssj",
        "schemaVersion": 1,
        "tabs": tabs,
        "delta": delta,
    }
    raw = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    comp = zlib.compressobj(level=9, wbits=-15)
    payload = comp.compress(raw) + comp.flush()
    b64 = base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")
    return f"fkssj1.{b64}"


def test_normalizer_forces_factory_gain_and_produce_true_while_preserving_master_and_disabled() -> None:
    assets = load_static_asset_bundle()
    catalog = assets.seed_catalog

    for master_enabled in (True, False):
        raw = {
            "island": {
                "factory": {
                    "enabled": master_enabled,
                    "gain": False,
                    "produce": False,
                    "disabledFactories": ["材料厂", "选种厂"],
                }
            }
        }
        normalized = normalize_desired_config(raw, assets, catalog)
        finalized, _ = validate_and_finalize_desired_config(normalized, assets, catalog)

        fac = finalized["island"]["factory"]
        assert fac["enabled"] is master_enabled
        assert fac["gain"] is True
        assert fac["produce"] is True
        assert fac["disabledFactories"] == ["材料厂", "种子厂"]


def test_scheduling_projector_locks_gain_and_produce_to_factory_enabled() -> None:
    assets = load_static_asset_bundle()
    legacy_enabled_cfg = assets.clone_default_desired_config()
    legacy_enabled_cfg["island"]["factory"]["enabled"] = True
    legacy_enabled_cfg["island"]["factory"]["gain"] = False
    legacy_enabled_cfg["island"]["factory"]["produce"] = False
    legacy_enabled_cfg["island"]["factory"]["disabledFactories"] = ["材料厂"]

    proj_on = project_scheduling_config(
        legacy_enabled_cfg,
        capabilities={"island.factory": "connected"},
    )
    assert proj_on.factory.enabled is True
    assert proj_on.factory.gain_enabled is True
    assert proj_on.factory.produce_enabled is True
    assert proj_on.factory.disabled_factories_official == ("材料厂",)
    assert proj_on.factory.get_building("金属厂") is not None
    assert proj_on.factory.get_building("金属厂").produce_enabled is True  # type: ignore[union-attr]
    assert proj_on.factory.get_building("材料厂") is not None
    assert proj_on.factory.get_building("材料厂").produce_enabled is False  # type: ignore[union-attr]
    assert is_demand_source_switch_enabled("factory", legacy_enabled_cfg) is True

    legacy_off_cfg = assets.clone_default_desired_config()
    legacy_off_cfg["island"]["factory"]["enabled"] = False
    legacy_off_cfg["island"]["factory"]["gain"] = True
    legacy_off_cfg["island"]["factory"]["produce"] = True

    proj_off = project_scheduling_config(
        legacy_off_cfg,
        capabilities={"island.factory": "connected"},
    )
    assert proj_off.factory.enabled is False
    assert proj_off.factory.gain_enabled is False
    assert proj_off.factory.produce_enabled is False
    assert is_demand_source_switch_enabled("factory", legacy_off_cfg) is False


def test_export_share_normalizes_legacy_false_factory_switches() -> None:
    assets = load_static_asset_bundle()
    catalog = assets.seed_catalog
    legacy_cfg = assets.clone_default_desired_config()
    legacy_cfg["island"]["factory"]["enabled"] = True
    legacy_cfg["island"]["factory"]["gain"] = False
    legacy_cfg["island"]["factory"]["produce"] = False

    exported = export_config_share(legacy_cfg, assets, catalog, tabs=["island"])
    exported_fac = exported["jsonPayload"]["config"]["island"]["factory"]
    assert exported_fac["enabled"] is True
    assert exported_fac["gain"] is True
    assert exported_fac["produce"] is True


@pytest.mark.asyncio
async def test_api_legacy_profile_share_code_and_batch_patch_force_factory_switches_true(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "factory_lock_adr0024.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            acc = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "旧档案测试号",
                        "channel": "微信小游戏",
                        "serverName": "180服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            aid = acc["id"]

            # 1. 模拟数据库存量旧档案（直接绕过 API 写入 gain=False, produce=False）
            stored = app.state.store.get_account_config(aid)
            assert stored is not None
            legacy_db_cfg = stored["desiredConfig"]
            legacy_db_cfg["island"]["factory"]["enabled"] = True
            legacy_db_cfg["island"]["factory"]["gain"] = False
            legacy_db_cfg["island"]["factory"]["produce"] = False
            app.state.store.save_account_config(
                aid,
                desired_config=legacy_db_cfg,
                source="manual_save",
                note="模拟存量旧档案",
            )

            # GET /config 读取旧档案应自动矫正为 True，同时保持 enabled=True
            get_resp = await client.get(f"/api/game-accounts/{aid}/config")
            assert get_resp.status_code == 200
            got_fac = get_resp.json()["data"]["desiredConfig"]["island"]["factory"]
            assert got_fac["enabled"] is True
            assert got_fac["gain"] is True
            assert got_fac["produce"] is True

            # 调度投影接口同样强兜底
            proj_resp = await client.get(f"/api/game-accounts/{aid}/scheduling-projection")
            assert proj_resp.status_code == 200
            proj_fac = proj_resp.json()["data"]["projection"]["factory"]
            assert proj_fac["enabled"] is True
            assert proj_fac["gain"] is True
            assert proj_fac["produce"] is True

            # 2. 旧版分享码传入 gain=False, produce=False：预览导入后强制矫正为 True
            legacy_code = _encode_legacy_fkssj1(
                ["island"],
                {
                    "island": {
                        "factory": {
                            "enabled": True,
                            "gain": False,
                            "produce": False,
                            "keepStock": 35,
                            "disabledFactories": ["金属厂"],
                        }
                    }
                },
            )
            prev_resp = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "shareText": legacy_code},
            )
            assert prev_resp.status_code == 200
            merged_fac = prev_resp.json()["data"]["mergedConfig"]["island"]["factory"]
            assert merged_fac["enabled"] is True
            assert merged_fac["gain"] is True
            assert merged_fac["produce"] is True
            assert merged_fac["keepStock"] == 35
            assert merged_fac["disabledFactories"] == ["金属厂"]

            # 3. 批量补丁传入 gain=False, produce=False：应用后落盘值强制矫正为 True
            batch_resp = await client.post(
                "/api/console/batch-patch",
                json={
                    "targetAccountIds": [aid],
                    "jsonPayload": {
                        "island": {
                            "factory": {
                                "enabled": True,
                                "gain": False,
                                "produce": False,
                                "keepStock": 42,
                            }
                        }
                    },
                    "tabs": ["island"],
                },
            )
            assert batch_resp.status_code == 200
            assert batch_resp.json()["data"]["summary"]["successCount"] == 1
            after_batch = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"][
                "desiredConfig"
            ]["island"]["factory"]
            assert after_batch["enabled"] is True
            assert after_batch["gain"] is True
            assert after_batch["produce"] is True
            assert after_batch["keepStock"] == 42

            # 4. PUT /config 显式提交 gain=False, produce=False 仍被自动矫正为 True
            bad_put_cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"][
                "desiredConfig"
            ]
            bad_put_cfg["island"]["factory"]["enabled"] = True
            bad_put_cfg["island"]["factory"]["gain"] = False
            bad_put_cfg["island"]["factory"]["produce"] = False
            put_resp = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": bad_put_cfg},
            )
            assert put_resp.status_code == 200
            put_fac = put_resp.json()["data"]["desiredConfig"]["island"]["factory"]
            assert put_fac["enabled"] is True
            assert put_fac["gain"] is True
            assert put_fac["produce"] is True
