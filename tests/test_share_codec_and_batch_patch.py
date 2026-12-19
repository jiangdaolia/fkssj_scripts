"""后端公开接缝测试（Ticket #25）：fkssj1. 稀疏差异分享码、安全护栏、旧键迁移、局部重建、单角色预览与多角色隔离批量 patch。"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any, Mapping

import httpx
import pytest

from backend.app import create_app


def _make_raw_fkssj1(payload_text: str) -> str:
    comp = zlib.compressobj(level=9, wbits=-15)
    compressed = comp.compress(payload_text.encode("utf-8")) + comp.flush()
    b64 = base64.urlsafe_b64encode(compressed).rstrip(b"=").decode("ascii")
    return f"fkssj1.{b64}"


@pytest.mark.asyncio
async def test_share_export_and_roundtrip_strips_private_fields_and_preserves_exact_tab_reset_semantics(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. 创建源角色 A 与目标角色 B
            role_a = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "源角色A",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {
                            "engineType": "wechat_vision",
                            "windowTitle": "微信-私有窗口A",
                        },
                    },
                )
            ).json()["data"]
            role_b = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "目标角色B",
                        "channel": "微信小游戏",
                        "serverName": "102服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid, bid = role_a["id"], role_b["id"]

            # 读取默认配置，了解默认开关状态
            cfg_a = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"][
                "desiredConfig"
            ]
            cfg_b = (await client.get(f"/api/game-accounts/{bid}/config")).json()["data"][
                "desiredConfig"
            ]
            default_demand_produce = cfg_a["island"]["factory"]["demandProduce"]
            default_keep_stock = cfg_a["island"]["factory"]["keepStock"]

            # 源角色 A：
            # - 在 island 页签中：island.factory.demandProduce 保持默认值，island.factory.keepStock 改为 12，
            #   island.factory.demandPriority 改为 ["trade", "resident"]
            # - 配置了私有 proxy.fishManager.baseUrl（必须物理剥离）
            # - 在 world.cityWar（属于 cityWar 页签，非 world）和 world.pirate（属于 world 页签）均有改动
            # - 在 guild 页签有改动
            cfg_a["island"]["factory"]["demandProduce"] = default_demand_produce
            cfg_a["island"]["factory"]["keepStock"] = 12
            cfg_a["island"]["factory"]["demandPriority"] = ["trade", "resident"]
            cfg_a["island"]["factory"]["demandSpeedUpSources"] = ["trade"]
            cfg_a["proxy"]["fishManager"]["baseUrl"] = "https://private-proxy-a.example.com"
            cfg_a["world"]["cityWar"]["enabled"] = True
            cfg_a["world"]["pirate"]["attack"] = not cfg_a["world"]["pirate"]["attack"]
            cfg_a["guild"]["aidMode"] = "three"

            save_a = await client.put(
                f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg_a}
            )
            assert save_a.status_code == 200

            # 目标角色 B：
            # - 在 island 页签中：island.factory.demandProduce 改成了「非默认值」（!default_demand_produce），keepStock 改为 55
            # - 配置了自己的私有 proxy.fishManager.baseUrl（导入后必须完整保留 B 自己的 proxy！）
            # - 在未勾选的 guild / world / cityWar 页签中都有自定义值（导入 island+cityWar 时，guild & world 必须 100% 原样不动）
            cfg_b["island"]["factory"]["demandProduce"] = not default_demand_produce
            cfg_b["island"]["factory"]["keepStock"] = 55
            cfg_b["proxy"]["fishManager"]["baseUrl"] = "https://private-proxy-b.example.com"
            cfg_b["guild"]["aidMode"] = "merit"
            cfg_b["world"]["pirate"]["attack"] = not cfg_a["world"]["pirate"]["attack"]
            cfg_b["world"]["cityWar"]["enabled"] = False
            cfg_b["world"]["trade"]["enabled"] = not cfg_b["world"]["trade"]["enabled"]
            save_b = await client.put(
                f"/api/game-accounts/{bid}/config", json={"desiredConfig": cfg_b}
            )
            assert save_b.status_code == 200
            saved_b_before = save_b.json()["data"]["desiredConfig"]

            # 2. 导出源角色 A 的 ["island", "cityWar"] 两个页签（显式带 engine_binding 混淆输入以验证剥离）
            export_resp = await client.post(
                "/api/console/share/export",
                json={
                    "accountId": aid,
                    "tabs": ["island", "cityWar"],
                },
            )
            assert export_resp.status_code == 200
            exp = export_resp.json()["data"]
            share_code: str = exp["shareCode"]
            assert share_code.startswith("fkssj1.")
            assert "=" not in share_code
            assert exp["tabs"] == ["island", "cityWar"]
            assert exp["schemaVersion"] == 1

            # 手工 raw-deflate 解码验证载荷严格符合规格：含 v/project/schemaVersion/tabs/delta，无 proxy/engine_binding，
            # 无未勾选页签 (guild, world.pirate, world.trade)，且 delta 稀疏（不含等于默认值的 island.factory.demandProduce）
            raw_b64 = share_code.split(".", 1)[1]
            padded = raw_b64 + "=" * ((4 - len(raw_b64) % 4) % 4)
            decoded_json = json.loads(
                zlib.decompress(base64.urlsafe_b64decode(padded), wbits=-15).decode("utf-8")
            )
            assert decoded_json["v"] == 1
            assert decoded_json["project"] == "fkssj"
            assert decoded_json["schemaVersion"] == 1
            assert decoded_json["tabs"] == ["island", "cityWar"]
            assert "proxy" not in decoded_json["delta"]
            assert "engine_binding" not in decoded_json["delta"]
            assert "guild" not in decoded_json["delta"]
            assert "pirate" not in decoded_json["delta"].get("world", {})
            assert "trade" not in decoded_json["delta"].get("world", {})
            assert decoded_json["delta"]["world"]["cityWar"]["enabled"] is True
            assert decoded_json["delta"]["island"]["factory"]["keepStock"] == 12
            assert "demandProduce" not in decoded_json["delta"]["island"]["factory"]

            # 可读 JSON 导出同样强制物理剥离 proxy 与 engine_binding，仅包含所选页签子树
            json_export = exp["jsonPayload"]
            assert json_export["v"] == 1
            assert json_export["project"] == "fkssj"
            assert json_export["tabs"] == ["island", "cityWar"]
            assert "proxy" not in json_export["config"]
            assert "engine_binding" not in json_export["config"]
            assert "guild" not in json_export["config"]
            assert "pirate" not in json_export["config"].get("world", {})
            assert json_export["config"]["world"]["cityWar"]["enabled"] is True
            assert any(p.startswith("proxy") for p in exp["strippedPaths"])

            # 3. 粘贴含自然语言前后缀的多行文本预览导入到目标角色 B
            pasted_text = (
                "兄弟们这是我刚调好的基地+城战配置，直接复制整段粘贴即可：\n"
                f"  {share_code}  \n"
                "—— 来自疯狂水世界 101 服，永久有效！"
            )
            preview_resp = await client.post(
                "/api/console/share/preview",
                json={
                    "targetAccountId": bid,
                    "shareText": pasted_text,
                },
            )
            assert preview_resp.status_code == 200
            prev = preview_resp.json()["data"]
            assert prev["format"] == "fkssj1"
            assert prev["tabs"] == ["island", "cityWar"]
            assert prev["changeCount"] >= 3

            merged = prev["mergedConfig"]
            # 核心不变量 1：导出方在所选页签内保持默认值的 island.factory.demandProduce 必须将目标角色 B 准确复位回默认值
            assert merged["island"]["factory"]["demandProduce"] is default_demand_produce
            assert merged["island"]["factory"]["keepStock"] == 12
            assert merged["island"]["factory"]["demandPriority"] == ["trade", "resident"]
            assert merged["island"]["farm"]["demandPriority"] == ["trade", "resident"]
            assert merged["world"]["cityWar"]["enabled"] is True

            # 核心不变量 2：未勾选页签（guild、world.pirate、activity 下的 world.trade）100% 原样不动
            assert merged["guild"] == saved_b_before["guild"]
            assert merged["world"]["pirate"] == saved_b_before["world"]["pirate"]
            assert merged["world"]["trade"] == saved_b_before["world"]["trade"]

            # 核心不变量 3：目标角色 B 私有 proxy 原样保留不被清空也不被 A 覆盖
            assert (
                merged["proxy"]["fishManager"]["baseUrl"]
                == "https://private-proxy-b.example.com"
            )

            # 核心不变量 4：预览按分组归类「旧值 → 新值」，且绝不直接修改数据库中的角色 B
            changed_paths = {
                ch["path"]: ch for grp in prev["groups"] for ch in grp["changes"]
            }
            assert "island.factory.demandProduce" in changed_paths
            assert changed_paths["island.factory.demandProduce"]["oldValue"] is (
                not default_demand_produce
            )
            assert (
                changed_paths["island.factory.demandProduce"]["newValue"]
                is default_demand_produce
            )
            assert changed_paths["island.factory.demandProduce"]["isResetToDefault"] is True
            assert "island.factory.keepStock" in changed_paths
            assert changed_paths["island.factory.keepStock"]["oldValue"] == 55
            assert changed_paths["island.factory.keepStock"]["newValue"] == 12
            assert "world.cityWar.enabled" in changed_paths

            # 数据库中角色 B 仍未被修改（预览只供写入内存草稿）
            db_b_after_preview = (await client.get(f"/api/game-accounts/{bid}/config")).json()[
                "data"
            ]
            assert db_b_after_preview["configRevision"] == 2
            assert db_b_after_preview["desiredConfig"]["island"]["factory"]["keepStock"] == 55

            # 4. 可读 JSON 文件导出同样可无损往返预览，结果与 fkssj1. 完全一致
            json_preview_resp = await client.post(
                "/api/console/share/preview",
                json={
                    "targetAccountId": bid,
                    "shareText": json.dumps(json_export, ensure_ascii=False),
                },
            )
            assert json_preview_resp.status_code == 200
            assert json_preview_resp.json()["data"]["mergedConfig"] == merged
            assert json_preview_resp.json()["data"]["format"] == "json"
            assert default_keep_stock != 12


@pytest.mark.asyncio
async def test_share_preview_enforces_security_limits_legacy_migrations_and_unknown_catalog_refs(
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
                        "nickname": "安全护栏与迁移测试号",
                        "channel": "微信小游戏",
                        "serverName": "109服",
                    },
                )
            ).json()["data"]
            aid = role["id"]

            # 1. 原型污染危险键拦截（__proto__ / constructor / prototype）-> HTTP 422
            for bad_key in ("__proto__", "constructor", "prototype"):
                poison_text = (
                    '{"v":1,"project":"fkssj","schemaVersion":1,"tabs":["island"],'
                    f'"delta":{{"island":{{"{bad_key}":{{"polluted":true}}}}}}}}'
                )
                resp_json = await client.post(
                    "/api/console/share/preview",
                    json={"targetAccountId": aid, "shareText": poison_text},
                )
                assert resp_json.status_code == 422, f"JSON 未拦截危险键 {bad_key}"

                resp_token = await client.post(
                    "/api/console/share/preview",
                    json={
                        "targetAccountId": aid,
                        "shareText": _make_raw_fkssj1(poison_text),
                    },
                )
                assert resp_token.status_code == 422, f"fkssj1 未拦截危险键 {bad_key}"

            # 2. 体积超限（> 49152 字节 UTF-8，含解压炸弹）-> HTTP 422
            oversized_payload = json.dumps(
                {
                    "v": 1,
                    "project": "fkssj",
                    "schemaVersion": 1,
                    "tabs": ["island"],
                    "delta": {
                        "island": {
                            "resident": {
                                "blockedMaterials": ["same_material_item"] * 4500
                            }
                        }
                    },
                }
            )
            assert len(oversized_payload.encode("utf-8")) > 49152
            bomb_token = _make_raw_fkssj1(oversized_payload)
            assert len(bomb_token) < 1000  # 压缩后很小，但解压超出 48KiB 上限
            resp_bomb = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "shareText": bomb_token},
            )
            assert resp_bomb.status_code == 422

            # 3. 嵌套深度超限（> 12 层）-> HTTP 422
            deep: dict[str, Any] = {"leaf": 1}
            for i in range(14):
                deep = {f"d{i}": deep}
            resp_depth = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "shareText": json.dumps(deep)},
            )
            assert resp_depth.status_code == 422

            # 4. 数组超长（> 1024）-> HTTP 422
            long_arr = json.dumps(
                {
                    "v": 1,
                    "project": "fkssj",
                    "schemaVersion": 1,
                    "tabs": ["island"],
                    "delta": {
                        "island": {
                            "resident": {
                                "blockedMaterials": [f"m{i}" for i in range(1025)]
                            }
                        }
                    },
                }
            )
            resp_arr = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "shareText": long_arr},
            )
            assert resp_arr.status_code == 422

            # 5. 字符串超长（> 256）-> HTTP 422
            long_str = json.dumps(
                {
                    "v": 1,
                    "project": "fkssj",
                    "schemaVersion": 1,
                    "tabs": ["island"],
                    "delta": {"basic": {"hostingTime": "a" * 260}},
                }
            )
            resp_str = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "shareText": long_str},
            )
            assert resp_str.status_code == 422

            # 6. 52 条旧键迁移 + 白名单清洗 + 敏感凭据/proxy 剥离 + 未知开放实体保留提示
            legacy_share = {
                "reconnectInterval": 240000,
                "engine_binding": {"engineType": "wechat_vision"},
                "proxy": {"fishManager": {"baseUrl": "https://leak.example.com"}},
                "apiToken": "secret_leak_value",
                "unknownExtraKey": {"foo": "bar"},
                "island": {
                    "factory": {
                        "keepBusy": True,
                        "seedMinStock": 15,
                        "demandPriority": ["guild", "trade"],
                        "demandSpeedUpSources": ["guild", "museum"],
                    },
                    "farm": {
                        "autoPlant": True,
                        "demandSpeedUpSources": ["trade"],
                    },
                    "resident": {
                        "blockedMaterials": ["养颜胶囊"],
                    },
                },
                "hero": {
                    "heroes": ["未收录神将_888"],
                    "supply": {
                        "claimAdvanced": True,
                    },
                },
                "activity": {
                    "extremeTrial": {
                        "enabled": True,
                        "autoClaim": True,
                    }
                },
            }
            legacy_preview = await client.post(
                "/api/console/share/preview",
                json={
                    "targetAccountId": aid,
                    "shareText": json.dumps(legacy_share, ensure_ascii=False),
                    "tabs": ["island", "hero", "activity"],
                },
            )
            assert legacy_preview.status_code == 200
            lp = legacy_preview.json()["data"]
            mc = lp["mergedConfig"]

            assert mc["basic"]["reconnectInterval"] == 240000
            assert mc["island"]["factory"]["produce"] is True
            assert mc["island"]["factory"]["seedStockMin"] == 15
            assert mc["island"]["factory"]["demandPriority"] == ["guild", "trade"]
            assert mc["island"]["farm"]["demandPriority"] == ["guild", "trade"]
            assert mc["island"]["factory"]["demandSpeedUpSources"] == ["guild"]
            assert mc["island"]["farm"]["demandSpeedUpSources"] == ["trade"]
            assert mc["island"]["farm"]["plantingEnabled"] is True
            assert mc["island"]["farm"]["plantMode"] == "automatic"
            assert mc["island"]["resident"]["blockedMaterials"] == ["藻泥胶原面膜"]
            assert mc["hero"]["supply"]["claimSenior"] is True
            assert mc["hero"]["heroes"] == ["未收录神将_888"]
            assert mc["activity"]["ultraTrial"]["enabled"] is True
            assert mc["activity"]["ultraTrial"]["autoReward"] is True
            assert "unknownExtraKey" not in mc
            assert "engine_binding" not in mc

            stripped = set(lp["strippedPaths"])
            assert any(p == "engine_binding" or p.startswith("engine_binding.") for p in stripped)
            assert "apiToken" in stripped
            assert any(p.startswith("proxy") for p in stripped)
            assert "unknownExtraKey" in set(lp["ignoredPaths"])
            assert any(
                str(ref["value"]) == "未收录神将_888" for ref in lp["unknownCatalogRefs"]
            )


@pytest.mark.asyncio
async def test_batch_patch_isolates_conflicting_accounts_notifies_running_engines_and_records_revisions(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    clock_now = [1_797_138_000_000]
    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        enable_mock_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 创建 3 个角色：
            # - role_ok_running: 运行中、hero.supply.puzzle.retainMaxLevel=8（与补丁 retainMinLevel=6 兼容）
            # - role_conflict: 运行中、hero.supply.puzzle.retainMaxLevel=4（与补丁 retainMinLevel=6 跨字段冲突）
            # - role_ok_stopped: 停机中、hero.supply.puzzle.retainMaxLevel=8（校验通过但不触发热通知）
            role_ok_running = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "运行兼容号", "channel": "微信小游戏", "serverName": "201服"},
                )
            ).json()["data"]
            role_conflict = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "跨字段冲突号", "channel": "微信小游戏", "serverName": "202服"},
                )
            ).json()["data"]
            role_ok_stopped = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "停机兼容号", "channel": "微信小游戏", "serverName": "203服"},
                )
            ).json()["data"]

            id_ok_run = role_ok_running["id"]
            id_conflict = role_conflict["id"]
            id_ok_stop = role_ok_stopped["id"]

            # 设置 role_ok_running 的 island.factory.demandProduce = True（保存为 v2），用于一并验证所选页签先重置为默认树再叠加 delta
            cfg_run = (await client.get(f"/api/game-accounts/{id_ok_run}/config")).json()["data"][
                "desiredConfig"
            ]
            cfg_run["island"]["factory"]["demandProduce"] = True
            assert (
                await client.put(
                    f"/api/game-accounts/{id_ok_run}/config", json={"desiredConfig": cfg_run}
                )
            ).status_code == 200

            # 在 role_conflict 未勾选的 hero 页签注入历史跨字段失配（retainMinLevel=7 > retainMaxLevel=4，保存为 v2）
            cfg_c = (await client.get(f"/api/game-accounts/{id_conflict}/config")).json()["data"][
                "desiredConfig"
            ]
            cfg_c["hero"]["supply"]["puzzle"]["retainMinLevel"] = 7
            cfg_c["hero"]["supply"]["puzzle"]["retainMaxLevel"] = 4
            app.state.store.save_account_config(
                id_conflict,
                desired_config=cfg_c,
                source="manual_save",
                note="模拟存量跨字段冲突配置",
            )

            # 启动 role_ok_running 与 role_conflict，停机保留 role_ok_stopped
            assert (await client.post(f"/api/game-accounts/{id_ok_run}/start", json={})).status_code == 200
            assert (await client.post(f"/api/game-accounts/{id_conflict}/start", json={})).status_code == 200
            await app.state.lifecycle.drain()

            # 0. 验证任何跳过页签默认树复位的额外 mergeMode='patch' 参数已被彻底移除（返回 422）
            patch_json = {
                "island": {
                    "factory": {
                        "keepStock": 45,
                    }
                }
            }
            rejected_patch_mode = await client.post(
                "/api/console/batch-patch/preview",
                json={
                    "targetAccountIds": [id_ok_run],
                    "jsonPayload": patch_json,
                    "tabs": ["island"],
                    "mergeMode": "patch",
                },
            )
            assert rejected_patch_mode.status_code == 422

            # 1. 先执行批量预检（严格执行先重置 island 为默认树再叠加 keepStock=45）：返回 2 个 ready、1 个 conflict、1 个 not_found
            preview_resp = await client.post(
                "/api/console/batch-patch/preview",
                json={
                    "targetAccountIds": [id_ok_run, id_conflict, id_ok_stop, 99999],
                    "jsonPayload": patch_json,
                    "tabs": ["island"],
                },
            )
            assert preview_resp.status_code == 200
            p_data = preview_resp.json()["data"]
            assert "mergeMode" not in p_data
            assert p_data["summary"] == {
                "total": 4,
                "readyCount": 2,
                "conflictCount": 2,
                "unchangedCount": 0,
            }
            by_id = {item["accountId"]: item for item in p_data["results"]}
            assert by_id[id_ok_run]["status"] == "ready"
            assert by_id[id_ok_run]["changeCount"] == 2  # demandProduce 复位为默认 False + keepStock 改为 45
            assert by_id[id_ok_stop]["status"] == "ready"
            assert by_id[id_conflict]["status"] == "conflict"
            assert "retainMinLevel" in by_id[id_conflict]["error"]
            assert by_id[99999]["status"] == "not_found"

            # 2. 执行多角色批量导入：隔离冲突角色，兼容角色原子递增 revision、写入 share_import 历史、仅热通知运行中角色
            exec_resp = await client.post(
                "/api/console/batch-patch",
                json={
                    "targetAccountIds": [id_ok_run, id_conflict, id_ok_stop, 99999],
                    "jsonPayload": patch_json,
                    "tabs": ["island"],
                    "note": "批量同步基地备货水位",
                },
            )
            assert exec_resp.status_code == 200
            e_data = exec_resp.json()["data"]
            assert e_data["source"] == "share_import"
            assert e_data["summary"] == {
                "total": 4,
                "successCount": 2,
                "failedCount": 2,
            }
            res_by_id = {item["accountId"]: item for item in e_data["results"]}
            assert res_by_id[id_ok_run]["success"] is True
            assert res_by_id[id_ok_run]["configRevision"] == 3
            assert res_by_id[id_ok_run]["notifiedEngine"] is True

            assert res_by_id[id_ok_stop]["success"] is True
            assert res_by_id[id_ok_stop]["configRevision"] == 2
            assert res_by_id[id_ok_stop]["notifiedEngine"] is False

            assert res_by_id[id_conflict]["success"] is False
            assert res_by_id[id_conflict]["configRevision"] == 2  # 保持原修订号未递增
            assert "retainMinLevel" in res_by_id[id_conflict]["error"]
            assert res_by_id[id_conflict]["notifiedEngine"] is False

            assert res_by_id[99999]["success"] is False

            # 验证仅运行中且校验通过的 id_ok_run 收到了真实引擎热通知（evt-history 产生 #v3 热更新事件，停机号仍为离线），且 island 页签未包含在补丁内的 demandProduce 已复位为默认 False、锁定开关 produce 恒定为 True
            ok_run_cfg = (await client.get(f"/api/game-accounts/{id_ok_run}/config")).json()["data"][
                "desiredConfig"
            ]
            assert ok_run_cfg["island"]["factory"]["keepStock"] == 45
            assert ok_run_cfg["island"]["factory"]["demandProduce"] is False
            assert ok_run_cfg["island"]["factory"]["produce"] is True

            ok_run_hist = (
                await client.get(f"/api/game-accounts/evt-history?id={id_ok_run}&limit=10")
            ).json()["data"]
            assert any("热更新应用期望配置 #v3" in e["title"] for e in ok_run_hist["events"])

            ok_stop_state = (
                await client.get(f"/api/game-accounts/evt-state?id={id_ok_stop}")
            ).json()["data"]
            assert ok_stop_state["online"] is False
            assert ok_stop_state["revision"] == 0

            # 验证冲突角色数据库原配置丝毫未改
            conflict_after = (await client.get(f"/api/game-accounts/{id_conflict}/config")).json()[
                "data"
            ]
            assert conflict_after["configRevision"] == 2
            assert conflict_after["desiredConfig"]["hero"]["supply"]["puzzle"]["retainMinLevel"] == 7
            assert conflict_after["desiredConfig"]["hero"]["supply"]["puzzle"]["retainMaxLevel"] == 4

            # 验证成功角色写入了 share_import 修订历史
            revs_ok = (
                await client.get(f"/api/game-accounts/{id_ok_run}/config/revisions")
            ).json()["data"]["revisions"]
            assert revs_ok[0]["revision"] == 3
            assert revs_ok[0]["source"] == "share_import"


@pytest.mark.asyncio
async def test_cross_role_copy_preserves_unselected_tabs_strips_proxy_and_records_copy_from_revision(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    clock_now = [1_797_139_000_000]
    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        enable_mock_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            src_role = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "模板大号", "channel": "微信小游戏", "serverName": "301服"},
                )
            ).json()["data"]
            dst_role = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "被同步小号", "channel": "微信小游戏", "serverName": "302服"},
                )
            ).json()["data"]
            sid, did = src_role["id"], dst_role["id"]

            src_cfg = (await client.get(f"/api/game-accounts/{sid}/config")).json()["data"][
                "desiredConfig"
            ]
            src_cfg["welfare"]["redeemCode"] = not src_cfg["welfare"]["redeemCode"]
            src_cfg["guild"]["aidMode"] = "three"
            src_cfg["proxy"]["fishManager"]["baseUrl"] = "https://src-only-proxy.example.com"
            assert (
                await client.put(
                    f"/api/game-accounts/{sid}/config", json={"desiredConfig": src_cfg}
                )
            ).status_code == 200

            dst_cfg = (await client.get(f"/api/game-accounts/{did}/config")).json()["data"][
                "desiredConfig"
            ]
            dst_cfg["guild"]["aidMode"] = "merit"
            dst_cfg["proxy"]["fishManager"]["baseUrl"] = "https://dst-only-proxy.example.com"
            assert (
                await client.put(
                    f"/api/game-accounts/{did}/config", json={"desiredConfig": dst_cfg}
                )
            ).status_code == 200

            # 启动目标角色，验证 copy_from 落盘并热通知运行中引擎
            assert (await client.post(f"/api/game-accounts/{did}/start", json={})).status_code == 200
            await app.state.lifecycle.drain()

            # 仅复制 welfare 页签
            copy_resp = await client.post(
                "/api/console/batch-patch",
                json={
                    "sourceAccountId": sid,
                    "targetAccountIds": [did],
                    "tabs": ["welfare"],
                },
            )
            assert copy_resp.status_code == 200
            cd = copy_resp.json()["data"]
            assert cd["format"] == "copy_from"
            assert cd["source"] == "copy_from"
            assert cd["summary"]["successCount"] == 1
            assert cd["results"][0]["notifiedEngine"] is True

            dst_after = (await client.get(f"/api/game-accounts/{did}/config")).json()["data"]
            assert dst_after["configRevision"] == 3
            assert dst_after["desiredConfig"]["welfare"]["redeemCode"] == src_cfg["welfare"]["redeemCode"]
            # 未勾选的 guild 与目标角色自身 proxy 均 100% 保留
            assert dst_after["desiredConfig"]["guild"]["aidMode"] == "merit"
            assert (
                dst_after["desiredConfig"]["proxy"]["fishManager"]["baseUrl"]
                == "https://dst-only-proxy.example.com"
            )

            # 修订历史 source 为 copy_from，且公开事件流可观测到 #v3 热更新通知
            revs_dst = (
                await client.get(f"/api/game-accounts/{did}/config/revisions")
            ).json()["data"]["revisions"]
            assert revs_dst[0]["revision"] == 3
            assert revs_dst[0]["source"] == "copy_from"
            assert "模板大号" in revs_dst[0]["note"]
            dst_hist = (
                await client.get(f"/api/game-accounts/evt-history?id={did}&limit=10")
            ).json()["data"]
            assert any("热更新应用期望配置 #v3" in e["title"] for e in dst_hist["events"])


@pytest.mark.asyncio
async def test_world_citywar_activity_prefix_boundaries_companion_paths_and_json_payload_guards(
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
                    json={"nickname": "前缀边界与伴随联动测试号", "channel": "微信小游戏", "serverName": "401服"},
                )
            ).json()["data"]
            aid = role["id"]

            cfg = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"][
                "desiredConfig"
            ]
            # 同时修改 world、activity(world.trade)、cityWar(world.cityWar) 三个共享 world 根的子分支
            cfg["world"]["pirate"]["attack"] = True
            cfg["world"]["trade"]["enabled"] = True
            cfg["world"]["cityWar"]["enabled"] = True
            cfg["island"]["factory"]["demandPriority"] = ["resident", "trade", "guild"]
            cfg["island"]["factory"]["demandSpeedUpSources"] = ["resident", "trade"]
            cfg["island"]["farm"]["demandSpeedUpSources"] = ["resident", "guild"]
            assert (
                await client.put(
                    f"/api/game-accounts/{aid}/config", json={"desiredConfig": cfg}
                )
            ).status_code == 200

            # 1. 仅导入空的 world 页签 delta -> 仅复位 world.pirate.attack，world.trade(activity) 与 world.cityWar(cityWar) 丝毫不改
            world_only_code = _make_raw_fkssj1(
                json.dumps(
                    {
                        "v": 1,
                        "project": "fkssj",
                        "schemaVersion": 1,
                        "tabs": ["world"],
                        "delta": {},
                    }
                )
            )
            world_prev = await client.post(
                "/api/console/share/preview",
                json={"targetAccountId": aid, "shareText": world_only_code},
            )
            assert world_prev.status_code == 200
            wm = world_prev.json()["data"]["mergedConfig"]
            assert wm["world"]["pirate"]["attack"] is False  # world 页签准确复位
            assert wm["world"]["trade"]["enabled"] is True  # activity 页签零改动
            assert wm["world"]["cityWar"]["enabled"] is True  # cityWar 页签零改动

            # 2. 伴随路径联动扩展：导入 island 页签（先重置默认树再叠加 farm.demandPriority + factory.seedRestock） -> 同步 factory.demandPriority、裁剪双侧加速源并上报 expandedPaths
            comp_prev = await client.post(
                "/api/console/share/preview",
                json={
                    "targetAccountId": aid,
                    "jsonPayload": {
                        "island": {
                            "factory": {
                                "seedRestock": True,
                                "demandSpeedUpSources": ["resident", "trade"],
                            },
                            "farm": {
                                "demandPriority": ["trade"],
                                "demandSpeedUpSources": ["resident", "guild"],
                            },
                        }
                    },
                    "tabs": ["island"],
                },
            )
            assert comp_prev.status_code == 200
            cp = comp_prev.json()["data"]
            assert cp["mergedConfig"]["island"]["factory"]["demandPriority"] == ["trade"]
            assert cp["mergedConfig"]["island"]["farm"]["demandPriority"] == ["trade"]
            assert cp["mergedConfig"]["island"]["factory"]["demandSpeedUpSources"] == ["trade"]
            assert cp["mergedConfig"]["island"]["farm"]["demandSpeedUpSources"] == []
            assert "island.factory.seedStockMin" in cp["expandedPaths"]
            assert "island.farm.demandSpeedUpSources" in cp["expandedPaths"]

            # 3. 直接 jsonPayload 传入超大数值 (> 10^12) 与危险键 -> HTTP 422
            huge_num_resp = await client.post(
                "/api/console/share/preview",
                json={
                    "targetAccountId": aid,
                    "jsonPayload": {"basic": {"reconnectInterval": 10**13}},
                },
            )
            assert huge_num_resp.status_code == 422

            proto_dict_resp = await client.post(
                "/api/console/share/preview",
                json={
                    "targetAccountId": aid,
                    "jsonPayload": {"island": {"__proto__": {"x": 1}}},
                },
            )
            assert proto_dict_resp.status_code == 422


@pytest.mark.asyncio
async def test_batch_patch_isolates_engine_hot_notification_exception_without_aborting_remaining_accounts(
    tmp_path: Path,
) -> None:
    """回归测试：批量 batch-patch 中单个运行角色的 engine.on_config_updated 抛出异常时，不得中断后续角色的落盘与热通知。"""

    class FlakyHotNotifyEngine:
        def __init__(self, fail_account_id: int) -> None:
            self.fail_account_id = fail_account_id
            self.notified_ids: list[int] = []

        def get_capabilities(self) -> Mapping[str, str]:
            return {"default": "mock"}

        async def start(
            self, account_id: int, desired_config: dict[str, Any], config_revision: int
        ) -> None:
            return None

        async def stop(self, account_id: int) -> None:
            return None

        async def on_config_updated(
            self, account_id: int, desired_config: dict[str, Any], config_revision: int
        ) -> None:
            if account_id == self.fail_account_id:
                raise RuntimeError("模拟单角色热通知通道瞬断")
            self.notified_ids.append(account_id)

        async def on_redeem_codes_updated(self) -> None:
            return None

    flaky_engine = FlakyHotNotifyEngine(fail_account_id=1)
    app = create_app(
        db_path=tmp_path / "flaky_batch" / "console.db",
        engines={"mock": flaky_engine},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            r1 = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "热通知异常号", "channel": "微信小游戏"},
                )
            ).json()["data"]
            r2 = (
                await client.post(
                    "/api/game-accounts",
                    json={"nickname": "后续正常号", "channel": "微信小游戏"},
                )
            ).json()["data"]
            flaky_engine.fail_account_id = r1["id"]

            await client.post(f"/api/game-accounts/{r1['id']}/start", json={})
            await client.post(f"/api/game-accounts/{r2['id']}/start", json={})
            await app.state.lifecycle.drain()

            resp = await client.post(
                "/api/console/batch-patch",
                json={
                    "targetAccountIds": [r1["id"], r2["id"]],
                    "jsonPayload": {"welfare": {"redeemCode": False}},
                    "tabs": ["welfare"],
                    "note": "验证热通知异常逐角色隔离",
                },
            )
            assert resp.status_code == 200
            data = resp.json()["data"]
            assert data["summary"]["successCount"] == 2
            by_id = {item["accountId"]: item for item in data["results"]}

            # r1 配置已成功落盘，但热通知失败被安全捕获并记录告警，notifiedEngine=False
            assert by_id[r1["id"]]["success"] is True
            assert by_id[r1["id"]]["notifiedEngine"] is False
            assert "热通知" in by_id[r1["id"]].get("warning", "")

            # r2 完全不受 r1 异常波及，配置落盘且成功完成热通知
            assert by_id[r2["id"]]["success"] is True
            assert by_id[r2["id"]]["notifiedEngine"] is True
            assert flaky_engine.notified_ids == [r2["id"]]
