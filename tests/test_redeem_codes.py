"""后端公开接缝测试（Ticket #22）：全局游戏兑换码批量去重录入、五态台账、过期熔断、重激活与单角色重试。"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from backend.app import create_app


@pytest.mark.asyncio
async def test_batch_redeem_code_registration_trims_deduplicates_case_insensitively_preserves_literal_and_filters_auto_redeem_roles(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        store = app.state.store
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 创建 3 个角色：角色 1、2 默认开启 welfare.redeemCode=True，角色 3 关闭 welfare.redeemCode=False
            r1 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "兑奖一号",
                        "channel": "微信小游戏",
                        "serverName": "101服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            r2 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "兑奖二号",
                        "channel": "微信小游戏",
                        "serverName": "102服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            r3 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "关闭兑奖三号",
                        "channel": "微信小游戏",
                        "serverName": "103服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]

            cfg3 = store.get_account_config(r3["id"])
            assert cfg3 is not None
            cfg3["desiredConfig"]["welfare"]["redeemCode"] = False
            store.save_account_desired_config(r3["id"], cfg3["desiredConfig"], note="关闭自动兑奖")

            # 1. 批量录入：包含首尾空白、多行与逗号/分号分隔、同批次大小写重复
            batch_resp = await client.post(
                "/api/console/redeem-codes",
                json={
                    "rawText": "  Water2026VIP  \n water2026vip \n  SeaSalt_888 , WATER2026VIP ; \n   ",
                    "note": "  十二月直播礼包  ",
                },
            )
            assert batch_resp.status_code == 201
            batch_data = batch_resp.json()["data"]
            assert batch_data["createdCount"] == 2
            assert batch_data["duplicateCount"] == 2
            assert [item["code"] for item in batch_data["created"]] == [
                "Water2026VIP",
                "SeaSalt_888",
            ]

            # 2. 二次批量录入：与库内已有口令大小写冲突时保留首次原始字面量，仅新增未收录口令
            second_resp = await client.post(
                "/api/console/redeem-codes",
                json={
                    "codes": ["  seasalt_888  ", "DeepOceanAbC"],
                    "note": "补充口令",
                },
            )
            assert second_resp.status_code == 201
            second_data = second_resp.json()["data"]
            assert second_data["createdCount"] == 1
            assert second_data["duplicateCount"] == 1
            assert [item["code"] for item in second_data["created"]] == ["DeepOceanAbC"]

            # 空输入应返回 422
            empty_resp = await client.post(
                "/api/console/redeem-codes",
                json={"rawText": "   \n , ;  "},
            )
            assert empty_resp.status_code == 422

            # 3. 查询全局兑换码池与分角色台账：仅开启 welfare.redeemCode 的角色 1、2 进入五态台账
            list_resp = await client.get("/api/console/redeem-codes")
            assert list_resp.status_code == 200
            pool = list_resp.json()["data"]
            by_code = {entry["code"]: entry for entry in pool["items"]}
            assert set(by_code.keys()) == {"Water2026VIP", "SeaSalt_888", "DeepOceanAbC"}
            assert [a["accountId"] for a in pool["ineligibleAccounts"]] == [r3["id"]]

            water_entry = by_code["Water2026VIP"]
            assert water_entry["note"] == "十二月直播礼包"
            assert water_entry["enabled"] is True
            assert water_entry["globalStatus"] == "active"
            assert [(row["accountId"], row["status"]) for row in water_entry["ledger"]] == [
                (r1["id"], "pending"),
                (r2["id"], "pending"),
            ]

            # 4. 编辑备注与停用 SeaSalt_888
            seasalt_id = by_code["SeaSalt_888"]["id"]
            patch_disable = await client.patch(
                f"/api/console/redeem-codes/{seasalt_id}",
                json={"note": "暂停下发等待维护结束", "enabled": False},
            )
            assert patch_disable.status_code == 200
            assert patch_disable.json()["data"]["note"] == "暂停下发等待维护结束"
            assert patch_disable.json()["data"]["enabled"] is False

            # 启动角色 1：自动核销已启用的 Water2026VIP 与 DeepOceanAbC，已停用的 SeaSalt_888 保持 pending
            await client.post(f"/api/game-accounts/{r1['id']}/start", json={})

            after_start_pool = (await client.get("/api/console/redeem-codes")).json()["data"]
            by_code_after = {entry["code"]: entry for entry in after_start_pool["items"]}
            assert {
                row["accountId"]: row["status"] for row in by_code_after["Water2026VIP"]["ledger"]
            } == {
                r1["id"]: "redeemed",
                r2["id"]: "pending",
            }
            assert {
                row["accountId"]: row["status"] for row in by_code_after["SeaSalt_888"]["ledger"]
            } == {
                r1["id"]: "pending",
                r2["id"]: "pending",
            }

            # 重新启用 SeaSalt_888 -> 自动热通知运行中的角色 1 完成核销
            patch_enable = await client.patch(
                f"/api/console/redeem-codes/{seasalt_id}",
                json={"enabled": True},
            )
            assert patch_enable.status_code == 200
            assert {
                row["accountId"]: row["status"] for row in patch_enable.json()["data"]["ledger"]
            } == {
                r1["id"]: "redeemed",
                r2["id"]: "pending",
            }


@pytest.mark.asyncio
async def test_redeem_five_states_global_expiration_circuit_breaker_reactivation_single_role_retry_and_top15_projection(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "console.db"
    app = create_app(db_path=db_path)

    async with app.router.lifespan_context(app):
        sink = app.state.sink
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. 创建 4 个真机引擎角色以精确驱动五态流转与熔断边界
            role_ids: list[int] = []
            for idx in range(1, 5):
                created = (
                    await client.post(
                        "/api/game-accounts",
                        json={
                            "nickname": f"真机角色_{idx}",
                            "channel": "微信小游戏",
                            "serverName": f"20{idx}服",
                            "engineBinding": {"engineType": "wechat_vision"},
                        },
                    )
                ).json()["data"]
                role_ids.append(created["id"])
                await sink.push_snapshot(
                    created["id"],
                    epoch=f"ep-v-{idx}",
                    online=True,
                    run_status="running",
                )

            a1, a2, a3, a4 = role_ids

            reg = (
                await client.post(
                    "/api/console/redeem-codes",
                    json={"code": "GiftPack2026", "note": "全服福利"},
                )
            ).json()["data"]["created"][0]
            code_id = reg["id"]

            # a1 成功兑换、a2 已领过跳过、a3 界面超时单角色失败、a4 仍为 pending
            await sink.report_redeem_result(a1, code_id, status="redeemed", message="钻石×200")
            await sink.report_redeem_result(
                a2, code_id, status="skipped_claimed", message="该角色曾领取过同批礼包"
            )
            await sink.report_redeem_result(
                a3,
                code_id,
                status="failed",
                message="兑换输入框点击识别超时",
                is_global_expired=False,
            )

            pool_step1 = (await client.get("/api/console/redeem-codes")).json()["data"]["items"][0]
            assert pool_step1["globalStatus"] == "active"
            assert {r["accountId"]: r["status"] for r in pool_step1["ledger"]} == {
                a1: "redeemed",
                a2: "skipped_claimed",
                a3: "failed",
                a4: "pending",
            }
            assert pool_step1["summary"] == {
                "pending": 1,
                "redeemed": 1,
                "skipped_expired": 0,
                "skipped_claimed": 1,
                "failed": 1,
            }

            # 2. 单角色独立重试：仅将 a3 从 failed 重置回 pending，不影响其他角色；对已兑换的 a1 重试返回 409
            retry_redeemed = await client.post(
                f"/api/console/redeem-codes/{code_id}/accounts/{a1}/retry"
            )
            assert retry_redeemed.status_code == 409

            retry_a3 = await client.post(
                f"/api/console/redeem-codes/{code_id}/accounts/{a3}/retry"
            )
            assert retry_a3.status_code == 200
            assert {r["accountId"]: r["status"] for r in retry_a3.json()["data"]["ledger"]} == {
                a1: "redeemed",
                a2: "skipped_claimed",
                a3: "pending",
                a4: "pending",
            }

            # 3. a4 收到游戏明确返回「已过期 / 不存在」-> 触发全局过期熔断，a3 与 a4 均置 skipped_expired，a1/a2 原状态保留
            await sink.report_redeem_result(
                a4,
                code_id,
                status="skipped_expired",
                message="游戏提示：该兑换码已过期或不存在",
                is_global_expired=True,
            )
            pool_expired = (await client.get("/api/console/redeem-codes")).json()["data"]["items"][
                0
            ]
            assert pool_expired["globalStatus"] == "expired"
            assert {r["accountId"]: r["status"] for r in pool_expired["ledger"]} == {
                a1: "redeemed",
                a2: "skipped_claimed",
                a3: "skipped_expired",
                a4: "skipped_expired",
            }

            # 全局已过期状态下直接单角色重试应被 409 拦截，需先重新激活
            retry_while_expired = await client.post(
                f"/api/console/redeem-codes/{code_id}/accounts/{a3}/retry"
            )
            assert retry_while_expired.status_code == 409

            # 4. 玩家手动重新激活：全局恢复 active，所有 skipped_expired 重置回 pending，已兑与已领过原样保留
            reactivated = await client.patch(
                f"/api/console/redeem-codes/{code_id}",
                json={"reactivate": True},
            )
            assert reactivated.status_code == 200
            react_data = reactivated.json()["data"]
            assert react_data["globalStatus"] == "active"
            assert {r["accountId"]: r["status"] for r in react_data["ledger"]} == {
                a1: "redeemed",
                a2: "skipped_claimed",
                a3: "pending",
                a4: "pending",
            }

            # 5. 验证 Mock 角色对 EXPIRED_* 口令自动触发全局熔断，以及最近 15 条成功记录向福利快照的封顶投射
            m1 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟熔断角色A",
                        "channel": "微信小游戏",
                        "serverName": "301服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            m2 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "模拟熔断角色B",
                        "channel": "微信小游戏",
                        "serverName": "302服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            await client.post(f"/api/game-accounts/{m1['id']}/start", json={})
            await client.post(f"/api/game-accounts/{m2['id']}/start", json={})

            # 录入 18 条有效码 + 1 条 EXPIRED_ 模拟过期码
            eighteen_codes = [f"ValidGift_{i:02d}" for i in range(1, 19)]
            exp_batch = await client.post(
                "/api/console/redeem-codes",
                json={"codes": [*eighteen_codes, "EXPIRED_WINTER2025"]},
            )
            assert exp_batch.status_code == 201
            created_by_code = {c["code"]: c for c in exp_batch.json()["data"]["created"]}
            exp_item = created_by_code["EXPIRED_WINTER2025"]
            assert exp_item["mockStatus"] == "expired"
            assert exp_item["realStatus"] == "active"
            assert exp_item["globalStatus"] == "active"
            ledger_by_acc = {row["accountId"]: row["status"] for row in exp_item["ledger"]}
            assert ledger_by_acc[m1["id"]] == "skipped_expired"
            assert ledger_by_acc[m2["id"]] == "skipped_expired"
            for real_aid in (a1, a2, a3, a4):
                assert ledger_by_acc[real_aid] == "pending"

            # 检查 m1 的福利状态快照（modules["福利"] 与 modules["兑换码领取"]）均只保留最近 15 条成功记录
            m1_state = (
                await client.get(f"/api/game-accounts/evt-state?id={m1['id']}")
            ).json()["data"]
            assert "福利" in m1_state["modules"]
            assert "兑换码领取" in m1_state["modules"]
            welfare_rows = m1_state["modules"]["福利"]["layout"]["tables"][0]["rows"]
            assert len(welfare_rows) == 15
            assert welfare_rows[0]["code"] == "ValidGift_18"

            # 检查 m1 事件历史记录了全局过期熔断告警事件
            m1_welfare_hist = (
                await client.get(
                    f"/api/game-accounts/evt-history?id={m1['id']}&module=福利"
                )
            ).json()["data"]
            assert any(e["status"] == "warning" for e in m1_welfare_hist["events"])

            # 删除兑换码级联清理
            del_code = await client.delete(f"/api/console/redeem-codes/{exp_item['id']}")
            assert del_code.status_code == 200
            assert (
                await client.delete(f"/api/console/redeem-codes/{exp_item['id']}")
            ).status_code == 404


@pytest.mark.asyncio
async def test_mock_and_real_redeem_domains_are_strictly_isolated_across_rebind_and_pending_query_is_pure_readonly(
    tmp_path: Path,
) -> None:
    import sqlite3

    db_path = tmp_path / "redeem_isolation" / "console.db"
    app = create_app(db_path=db_path, enable_mock_background_loop=False)

    async with app.router.lifespan_context(app):
        store = app.state.store
        sink = app.state.sink
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            m1 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "先模拟后转真机号",
                        "channel": "微信小游戏",
                        "serverName": "601服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            m2 = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "纯模拟对照号",
                        "channel": "微信小游戏",
                        "serverName": "602服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            r_real = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "原生真机号",
                        "channel": "微信小游戏",
                        "serverName": "603服",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]

            await client.post(f"/api/game-accounts/{m1['id']}/start", json={})
            await client.post(f"/api/game-accounts/{m2['id']}/start", json={})
            await app.state.lifecycle.drain()

            # 1. 登记 1 条正常码 + 1 条模拟过期触发码 EXPIRED_MOCK_ONLY
            batch = (
                await client.post(
                    "/api/console/redeem-codes",
                    json={"codes": ["VIP_SHARED_2026", "EXPIRED_MOCK_ONLY"]},
                )
            ).json()["data"]
            by_code = {c["code"]: c for c in batch["created"]}
            vip_id = by_code["VIP_SHARED_2026"]["id"]
            exp_id = by_code["EXPIRED_MOCK_ONLY"]["id"]

            # 模拟域内：m1 触发 EXPIRED_MOCK_ONLY 熔断跳过 m2，且 m1/m2 均已模拟核销 VIP_SHARED_2026；
            # 真实域内：r_real 完全不受污染，两条口令在真实全局池均为 active 且对 r_real 保持 pending！
            assert by_code["EXPIRED_MOCK_ONLY"]["mockStatus"] == "expired"
            assert by_code["EXPIRED_MOCK_ONLY"]["realStatus"] == "active"
            assert by_code["EXPIRED_MOCK_ONLY"]["globalStatus"] == "active"
            exp_ledger = {r["accountId"]: r["status"] for r in by_code["EXPIRED_MOCK_ONLY"]["ledger"]}
            assert exp_ledger == {
                m1["id"]: "skipped_expired",
                m2["id"]: "skipped_expired",
                r_real["id"]: "pending",
            }
            vip_ledger = {r["accountId"]: r["status"] for r in by_code["VIP_SHARED_2026"]["ledger"]}
            assert vip_ledger == {
                m1["id"]: "redeemed",
                m2["id"]: "redeemed",
                r_real["id"]: "pending",
            }

            # 2. 将已在模拟域兑完 VIP_SHARED_2026 且被 EXPIRED_MOCK_ONLY 熔断的 m1 换绑为真实引擎 wechat_vision
            rebind = await client.patch(
                f"/api/game-accounts/{m1['id']}",
                json={"engineBinding": {"engineType": "wechat_vision", "windowTitle": "WeChat.app"}},
            )
            assert rebind.status_code == 200
            assert rebind.json()["data"]["isStarted"] is False

            pool_after_rebind = (await client.get("/api/console/redeem-codes")).json()["data"]
            by_code_rebound = {c["code"]: c for c in pool_after_rebind["items"]}
            assert {
                r["accountId"]: r["status"] for r in by_code_rebound["VIP_SHARED_2026"]["ledger"]
            }[m1["id"]] == "pending"
            assert {
                r["accountId"]: r["status"] for r in by_code_rebound["EXPIRED_MOCK_ONLY"]["ledger"]
            }[m1["id"]] == "pending"

            # 3. 验证 list_pending_active_redeem_codes_for_account 为 100% 纯只读查询（即使底层连接开启 PRAGMA query_only = ON 也绝不报错）
            orig_open = store._open_connection

            def _readonly_open() -> sqlite3.Connection:
                conn = orig_open()
                conn.execute("PRAGMA query_only = ON;")
                return conn

            store._open_connection = _readonly_open  # type: ignore[method-assign]
            try:
                pending_m1 = store.list_pending_active_redeem_codes_for_account(m1["id"])
                pending_real = store.list_pending_active_redeem_codes_for_account(r_real["id"])
            finally:
                store._open_connection = orig_open  # type: ignore[method-assign]

            assert [p["codeId"] for p in pending_m1] == [vip_id, exp_id]
            assert [p["codeId"] for p in pending_real] == [vip_id, exp_id]

            # 换绑后的 m1 在真实域可干净完成兑奖回写
            await client.post(f"/api/game-accounts/{m1['id']}/start", json={})
            await app.state.lifecycle.drain()
            await sink.report_redeem_result(m1["id"], vip_id, status="redeemed", message="真机钻石×300")
            await sink.report_redeem_result(m1["id"], exp_id, status="redeemed", message="真机招募券×5")

            final_pool = (await client.get("/api/console/redeem-codes")).json()["data"]
            final_by_code = {c["code"]: c for c in final_pool["items"]}
            assert {
                r["accountId"]: r["status"] for r in final_by_code["EXPIRED_MOCK_ONLY"]["ledger"]
            } == {
                m1["id"]: "redeemed",
                m2["id"]: "skipped_expired",
                r_real["id"]: "pending",
            }

            # 4. 通过 PUT /config 关闭再开启 welfare.redeemCode，写时同步台账资格，纯只读查询即时反映
            cfg_real = (await client.get(f"/api/game-accounts/{r_real['id']}/config")).json()["data"]["desiredConfig"]
            cfg_real["welfare"]["redeemCode"] = False
            assert (
                await client.put(
                    f"/api/game-accounts/{r_real['id']}/config",
                    json={"desiredConfig": cfg_real},
                )
            ).status_code == 200
            assert store.list_pending_active_redeem_codes_for_account(r_real["id"]) == []

            cfg_real["welfare"]["redeemCode"] = True
            assert (
                await client.put(
                    f"/api/game-accounts/{r_real['id']}/config",
                    json={"desiredConfig": cfg_real},
                )
            ).status_code == 200
            assert [p["codeId"] for p in store.list_pending_active_redeem_codes_for_account(r_real["id"])] == [
                vip_id,
                exp_id,
            ]


