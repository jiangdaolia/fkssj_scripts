"""游戏兑换码池与双域隔离台账子仓储。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Mapping

from backend.store.session import (
    SHANGHAI_TZ,
    VALID_REDEEM_LEDGER_STATUSES,
    DatabaseSession,
    verify_or_bind_epoch_in_tx,
)


def is_auto_redeem_enabled(desired_config_json: str) -> bool:
    try:
        cfg = json.loads(desired_config_json)
    except Exception:
        return True
    return bool(cfg.get("welfare", {}).get("redeemCode", True))


def account_redeem_domain(engine_binding_json: str) -> str:
    try:
        binding = json.loads(engine_binding_json)
    except Exception:
        return "mock"
    engine_type = (
        str(binding.get("engineType", "mock"))
        if isinstance(binding, Mapping)
        else "mock"
    )
    return "mock" if engine_type == "mock" else "real"


def collect_eligible_redeem_accounts(
    conn: sqlite3.Connection,
) -> tuple[dict[int, str], list[dict[str, Any]], dict[int, sqlite3.Row]]:
    acc_rows = conn.execute(
        """
        SELECT id, nickname, server_name, desired_config_json, engine_binding_json
        FROM game_accounts
        ORDER BY sort_order ASC, id ASC;
        """
    ).fetchall()
    eligible_domains: dict[int, str] = {}
    ineligible_accounts: list[dict[str, Any]] = []
    acc_by_id: dict[int, sqlite3.Row] = {}
    for acc in acc_rows:
        aid = int(acc["id"])
        acc_by_id[aid] = acc
        if is_auto_redeem_enabled(str(acc["desired_config_json"])):
            eligible_domains[aid] = account_redeem_domain(str(acc["engine_binding_json"]))
        else:
            ineligible_accounts.append(
                {
                    "accountId": aid,
                    "nickname": str(acc["nickname"]),
                    "serverName": str(acc["server_name"]),
                }
            )
    return eligible_domains, ineligible_accounts, acc_by_id


def sync_eligible_redeem_ledgers_in_tx(
    conn: sqlite3.Connection, now_ms: int
) -> tuple[dict[int, str], list[dict[str, Any]], dict[int, sqlite3.Row]]:
    eligible_domains, ineligible_accounts, acc_by_id = collect_eligible_redeem_accounts(conn)

    if ineligible_accounts:
        ineligible_ids = [a["accountId"] for a in ineligible_accounts]
        placeholders = ",".join("?" for _ in ineligible_ids)
        conn.execute(
            f"""
            DELETE FROM redeem_code_ledger
            WHERE account_id IN ({placeholders}) AND status = 'pending';
            """,
            ineligible_ids,
        )

    if eligible_domains:
        code_rows = conn.execute(
            "SELECT id, real_status, mock_status FROM redeem_codes ORDER BY id ASC;"
        ).fetchall()
        for c_row in code_rows:
            cid = int(c_row["id"])
            real_expired = str(c_row["real_status"]) == "expired"
            mock_expired = str(c_row["mock_status"]) == "expired"
            for aid, dom in eligible_domains.items():
                is_exp = mock_expired if dom == "mock" else real_expired
                init_status = "skipped_expired" if is_exp else "pending"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO redeem_code_ledger (
                        code_id, account_id, domain, status, message, updated_at
                    ) VALUES (?, ?, ?, ?, '', ?);
                    """,
                    (cid, aid, dom, init_status, now_ms),
                )

    return eligible_domains, ineligible_accounts, acc_by_id


class RedeemCodeRepository:
    """域 4：游戏兑换码池、双域隔离台账与福利卡片投影子仓储。"""

    def __init__(self, session: DatabaseSession) -> None:
        self._session = session

    @property
    def session(self) -> DatabaseSession:
        return self._session

    @staticmethod
    def _serialize_redeem_code_with_ledger_in_tx(
        conn: sqlite3.Connection,
        code_row: sqlite3.Row,
        acc_by_id: dict[int, sqlite3.Row],
        eligible_domains: dict[int, str],
    ) -> dict[str, Any]:
        cid = int(code_row["id"])
        ledger_rows = conn.execute(
            """
            SELECT l.account_id, l.domain, l.status, l.message, l.updated_at
            FROM redeem_code_ledger l
            JOIN game_accounts a ON a.id = l.account_id
            WHERE l.code_id = ?
            ORDER BY a.sort_order ASC, a.id ASC;
            """,
            (cid,),
        ).fetchall()

        summary: dict[str, int] = {
            "pending": 0,
            "redeemed": 0,
            "skipped_expired": 0,
            "skipped_claimed": 0,
            "failed": 0,
        }
        ledger_items: list[dict[str, Any]] = []
        for lr in ledger_rows:
            aid = int(lr["account_id"])
            acc = acc_by_id.get(aid)
            if acc is None:
                continue
            acc_domain = account_redeem_domain(str(acc["engine_binding_json"]))
            if str(lr["domain"]) != acc_domain:
                continue
            st = str(lr["status"])
            is_eligible = aid in eligible_domains
            if not is_eligible and st == "pending":
                continue
            if st in summary:
                summary[st] += 1
            ledger_items.append(
                {
                    "accountId": aid,
                    "nickname": str(acc["nickname"]),
                    "serverName": str(acc["server_name"]),
                    "domain": acc_domain,
                    "autoRedeemEnabled": is_eligible,
                    "status": st,
                    "message": str(lr["message"]),
                    "updatedAt": int(lr["updated_at"]),
                }
            )

        real_st = str(code_row["real_status"])
        mock_st = str(code_row["mock_status"])
        has_real_account = any(
            account_redeem_domain(str(acc["engine_binding_json"])) == "real"
            for acc in acc_by_id.values()
        )
        effective_global_status = real_st if (has_real_account or not acc_by_id) else mock_st

        return {
            "id": cid,
            "code": str(code_row["code"]),
            "note": str(code_row["note"]),
            "enabled": bool(code_row["enabled"]),
            "globalStatus": effective_global_status,
            "realStatus": real_st,
            "mockStatus": mock_st,
            "createdAt": int(code_row["created_at"]),
            "updatedAt": int(code_row["updated_at"]),
            "ledger": ledger_items,
            "summary": summary,
        }

    def list_redeem_codes_with_ledgers(self) -> dict[str, Any]:
        with self._session.connection() as conn:
            eligible_domains, ineligible_accounts, acc_by_id = collect_eligible_redeem_accounts(
                conn
            )
            code_rows = conn.execute("SELECT * FROM redeem_codes ORDER BY id DESC;").fetchall()
            items = [
                self._serialize_redeem_code_with_ledger_in_tx(
                    conn, c_row, acc_by_id, eligible_domains
                )
                for c_row in code_rows
            ]
        return {
            "items": items,
            "ineligibleAccounts": ineligible_accounts,
        }

    def get_redeem_code_detail(self, code_id: int) -> dict[str, Any] | None:
        with self._session.connection() as conn:
            code_row = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            if code_row is None:
                return None
            eligible_domains, _, acc_by_id = collect_eligible_redeem_accounts(conn)
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, code_row, acc_by_id, eligible_domains
            )

    def batch_register_redeem_codes(
        self,
        raw_codes: list[str],
        *,
        note: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        cleaned_tokens = [token.strip() for token in raw_codes if token and token.strip()]
        if not cleaned_tokens:
            raise ValueError("请至少输入一个有效的游戏兑换码")

        now_ms = self._session.now_ms()
        clean_note = note.strip()
        created_ids: list[int] = []
        duplicates: list[str] = []
        seen_norms_in_batch: set[str] = set()

        with self._session.transaction() as conn:
            for literal in cleaned_tokens:
                norm = literal.upper()
                if norm in seen_norms_in_batch:
                    duplicates.append(literal)
                    continue
                seen_norms_in_batch.add(norm)

                existing = conn.execute(
                    "SELECT id FROM redeem_codes WHERE code_norm = ?;", (norm,)
                ).fetchone()
                if existing is not None:
                    duplicates.append(literal)
                    continue

                cursor = conn.execute(
                    """
                    INSERT INTO redeem_codes (
                        code, code_norm, note, enabled, global_status, real_status, mock_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'active', 'active', 'active', ?, ?);
                    """,
                    (literal, norm, clean_note, 1 if enabled else 0, now_ms, now_ms),
                )
                created_ids.append(int(cursor.lastrowid))

            eligible_domains, _, acc_by_id = sync_eligible_redeem_ledgers_in_tx(conn, now_ms)

            created_items: list[dict[str, Any]] = []
            for cid in created_ids:
                c_row = conn.execute(
                    "SELECT * FROM redeem_codes WHERE id = ?;", (cid,)
                ).fetchone()
                assert c_row is not None
                created_items.append(
                    self._serialize_redeem_code_with_ledger_in_tx(
                        conn, c_row, acc_by_id, eligible_domains
                    )
                )

        return {
            "created": created_items,
            "duplicates": duplicates,
            "createdCount": len(created_items),
            "duplicateCount": len(duplicates),
        }

    def update_redeem_code(
        self,
        code_id: int,
        *,
        note: str | None = None,
        enabled: bool | None = None,
        reactivate: bool = False,
    ) -> dict[str, Any] | None:
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            if existing is None:
                return None

            assignments = ["updated_at = ?"]
            params: list[Any] = [now_ms]

            if note is not None:
                assignments.append("note = ?")
                params.append(note.strip())
            if enabled is not None:
                assignments.append("enabled = ?")
                params.append(1 if enabled else 0)
            if reactivate:
                assignments.append("global_status = 'active'")
                assignments.append("real_status = 'active'")
                assignments.append("mock_status = 'active'")
                if enabled is None:
                    assignments.append("enabled = 1")

            params.append(code_id)
            conn.execute(
                f"UPDATE redeem_codes SET {', '.join(assignments)} WHERE id = ?;",
                params,
            )

            eligible_domains, _, acc_by_id = sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            if reactivate:
                conn.execute(
                    """
                    UPDATE redeem_code_ledger
                    SET status = 'pending', message = '', updated_at = ?
                    WHERE code_id = ? AND status = 'skipped_expired';
                    """,
                    (now_ms, code_id),
                )

            c_row = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            assert c_row is not None
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, c_row, acc_by_id, eligible_domains
            )

    def retry_account_redeem_code(self, code_id: int, account_id: int) -> dict[str, Any]:
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
            c_row = conn.execute(
                "SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)
            ).fetchone()
            if c_row is None:
                raise KeyError(f"游戏兑换码 #{code_id} 不存在")
            acc_row = conn.execute(
                "SELECT id, desired_config_json, engine_binding_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc_row is None:
                raise KeyError(f"角色档案 #{account_id} 不存在")
            acc_domain = account_redeem_domain(str(acc_row["engine_binding_json"]))
            domain_status = (
                str(c_row["mock_status"]) if acc_domain == "mock" else str(c_row["real_status"])
            )
            if domain_status == "expired":
                raise RuntimeError("该游戏兑换码已全局过期熔断，请先手动重新激活")
            if not is_auto_redeem_enabled(str(acc_row["desired_config_json"])):
                raise RuntimeError("该角色尚未开启自动领取游戏兑换码（welfare.redeemCode）")

            ledger_row = conn.execute(
                "SELECT status FROM redeem_code_ledger WHERE code_id = ? AND account_id = ? AND domain = ?;",
                (code_id, account_id, acc_domain),
            ).fetchone()
            if ledger_row is not None and str(ledger_row["status"]) in (
                "redeemed",
                "skipped_claimed",
            ):
                raise RuntimeError("该角色已完成兑换或已领过该礼包，无需重置重试")

            conn.execute(
                """
                INSERT INTO redeem_code_ledger (code_id, account_id, domain, status, message, updated_at)
                VALUES (?, ?, ?, 'pending', '', ?)
                ON CONFLICT(code_id, account_id, domain) DO UPDATE SET
                    status = 'pending',
                    message = '',
                    updated_at = excluded.updated_at;
                """,
                (code_id, account_id, acc_domain, now_ms),
            )

            eligible_domains, _, acc_by_id = sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            return self._serialize_redeem_code_with_ledger_in_tx(
                conn, c_row, acc_by_id, eligible_domains
            )

    def delete_redeem_code(self, code_id: int) -> bool:
        with self._session.transaction() as conn:
            cursor = conn.execute("DELETE FROM redeem_codes WHERE id = ?;", (code_id,))
            return cursor.rowcount > 0

    def list_pending_active_redeem_codes_for_account(
        self, account_id: int, *, include_failed: bool = False
    ) -> list[dict[str, Any]]:
        """纯只读查询指定角色在当前绑定执行域（mock / real）下的待领取有效游戏兑换码（零写副作用）。"""
        with self._session.connection() as conn:
            acc = conn.execute(
                "SELECT desired_config_json, engine_binding_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None or not is_auto_redeem_enabled(str(acc["desired_config_json"])):
                return []
            acc_domain = account_redeem_domain(str(acc["engine_binding_json"]))
            status_col = "mock_status" if acc_domain == "mock" else "real_status"
            status_filter = (
                "l.status IN ('pending', 'failed')" if include_failed else "l.status = 'pending'"
            )
            rows = conn.execute(
                f"""
                SELECT c.id AS code_id, c.code, c.note
                FROM redeem_codes c
                JOIN redeem_code_ledger l ON l.code_id = c.id
                WHERE l.account_id = ?
                  AND l.domain = ?
                  AND {status_filter}
                  AND c.enabled = 1
                  AND c.{status_col} = 'active'
                ORDER BY c.id ASC;
                """,
                (account_id, acc_domain),
            ).fetchall()
        return [
            {
                "codeId": int(r["code_id"]),
                "code": str(r["code"]),
                "note": str(r["note"]),
            }
            for r in rows
        ]

    @staticmethod
    def _project_welfare_redeem_snapshot_in_tx(
        conn: sqlite3.Connection,
        account_id: int,
        now_ms: int,
        *,
        domain: str,
    ) -> None:
        snap_row = conn.execute(
            "SELECT revision, modules_json FROM runtime_snapshots WHERE account_id = ?;",
            (account_id,),
        ).fetchone()
        if snap_row is None:
            return

        redeemed_rows = conn.execute(
            """
            SELECT c.code, l.message, l.updated_at
            FROM redeem_code_ledger l
            JOIN redeem_codes c ON c.id = l.code_id
            WHERE l.account_id = ? AND l.domain = ? AND l.status = 'redeemed'
            ORDER BY l.updated_at DESC, c.id DESC
            LIMIT 15;
            """,
            (account_id, domain),
        ).fetchall()

        table_rows: list[dict[str, Any]] = []
        for rr in redeemed_rows:
            ts_ms = int(rr["updated_at"])
            time_str = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ).strftime(
                "%Y/%m/%d %H:%M:%S"
            )
            table_rows.append(
                {
                    "code": str(rr["code"]),
                    "at": ts_ms // 1000,
                    "time": time_str,
                    "category": "本地全局池",
                    "result": "领取成功",
                    "reward": str(rr["message"] or "已入账"),
                }
            )

        total_redeemed_count = int(
            conn.execute(
                "SELECT COUNT(*) FROM redeem_code_ledger WHERE account_id = ? AND domain = ? AND status = 'redeemed';",
                (account_id, domain),
            ).fetchone()[0]
        )

        modules = json.loads(snap_row["modules_json"])
        prev_welfare = modules.get("福利") if isinstance(modules.get("福利"), dict) else {}
        prev_layout = (
            prev_welfare.get("layout") if isinstance(prev_welfare.get("layout"), dict) else {}
        )
        prev_overview = prev_layout.get("overview")
        merged_layout: dict[str, Any] = {
            "schemaVersion": 2,
            "timeline": True,
            "alert": None,
            "headerStats": [
                {"label": "已兑总数", "value": total_redeemed_count, "color": "blue"}
            ],
            "kvList": [
                {"label": "当前状态", "value": "自动兑奖已就绪"},
                {
                    "label": "最近更新",
                    "value": datetime.fromtimestamp(
                        now_ms / 1000.0, tz=SHANGHAI_TZ
                    ).strftime("%Y/%m/%d %H:%M:%S"),
                },
            ],
            "tables": [
                {
                    "label": "最近领取成功记录（最多15条）",
                    "columns": [
                        {"key": "time", "label": "领取时间"},
                        {"key": "category", "label": "分类"},
                        {"key": "code", "label": "兑换码"},
                        {"key": "result", "label": "结果"},
                        {"key": "reward", "label": "奖励"},
                    ],
                    "rows": table_rows,
                }
            ],
        }
        if isinstance(prev_overview, dict):
            merged_layout["overview"] = prev_overview

        welfare_card_payload: dict[str, Any] = {
            "layout": merged_layout,
            "updatedAt": now_ms,
        }
        if isinstance(prev_welfare.get("latest"), dict):
            welfare_card_payload["latest"] = prev_welfare["latest"]

        modules["兑换码领取"] = welfare_card_payload
        modules["福利"] = welfare_card_payload
        next_rev = int(snap_row["revision"]) + 1
        conn.execute(
            """
            UPDATE runtime_snapshots
            SET modules_json = ?, revision = ?, updated_at = ?
            WHERE account_id = ?;
            """,
            (json.dumps(modules, ensure_ascii=False), next_rev, now_ms, account_id),
        )

    def upsert_redeem_code(self, code: str, *, note: str = "") -> dict[str, Any]:
        trimmed = code.strip()
        if not trimmed:
            raise ValueError("游戏兑换码不能为空")
        norm = trimmed.upper()
        now_ms = self._session.now_ms()
        with self._session.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM redeem_codes WHERE code_norm = ?;", (norm,)
            ).fetchone()
            if existing is None:
                cursor = conn.execute(
                    """
                    INSERT INTO redeem_codes (
                        code, code_norm, note, enabled, global_status, real_status, mock_status, created_at, updated_at
                    ) VALUES (?, ?, ?, 1, 'active', 'active', 'active', ?, ?);
                    """,
                    (trimmed, norm, note.strip(), now_ms, now_ms),
                )
                code_id = int(cursor.lastrowid)
            else:
                code_id = int(existing["id"])
            sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            row = conn.execute("SELECT * FROM redeem_codes WHERE id = ?;", (code_id,)).fetchone()
        assert row is not None
        return {
            "id": int(row["id"]),
            "code": str(row["code"]),
            "note": str(row["note"]),
            "enabled": bool(row["enabled"]),
            "globalStatus": str(row["real_status"]),
            "realStatus": str(row["real_status"]),
            "mockStatus": str(row["mock_status"]),
            "createdAt": int(row["created_at"]),
        }

    def upsert_redeem_ledger(
        self,
        account_id: int,
        code_id: int,
        *,
        status: str,
        message: str = "",
        is_global_expired: bool = False,
        domain: str | None = None,
        epoch: str | None = None,
        updated_at: int | None = None,
    ) -> None:
        effective_status = "skipped_expired" if is_global_expired else status
        if effective_status not in VALID_REDEEM_LEDGER_STATUSES:
            raise ValueError(f"非法的兑换码台账状态: {effective_status}")

        now_ms = updated_at if updated_at is not None else self._session.now_ms()
        with self._session.transaction() as conn:
            acc = conn.execute(
                "SELECT engine_binding_json FROM game_accounts WHERE id = ?;",
                (account_id,),
            ).fetchone()
            if acc is None:
                return
            if epoch is not None and not verify_or_bind_epoch_in_tx(
                conn, account_id, epoch, allow_bind=False
            ):
                return

            bound_domain = account_redeem_domain(str(acc["engine_binding_json"]))
            if domain is not None and domain in ("mock", "real") and domain != bound_domain:
                # 拒绝跨执行域迟到写入污染当前角色台账
                return
            target_domain = bound_domain

            sync_eligible_redeem_ledgers_in_tx(conn, now_ms)
            conn.execute(
                """
                INSERT INTO redeem_code_ledger (code_id, account_id, domain, status, message, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(code_id, account_id, domain) DO UPDATE SET
                    status = excluded.status,
                    message = excluded.message,
                    updated_at = excluded.updated_at;
                """,
                (code_id, account_id, target_domain, effective_status, message, now_ms),
            )
            if is_global_expired:
                if target_domain == "mock":
                    conn.execute(
                        "UPDATE redeem_codes SET mock_status = 'expired', updated_at = ? WHERE id = ?;",
                        (now_ms, code_id),
                    )
                else:
                    conn.execute(
                        "UPDATE redeem_codes SET real_status = 'expired', global_status = 'expired', updated_at = ? WHERE id = ?;",
                        (now_ms, code_id),
                    )
                conn.execute(
                    """
                    UPDATE redeem_code_ledger
                    SET status = 'skipped_expired',
                        message = CASE WHEN message = '' THEN ? ELSE message END,
                        updated_at = ?
                    WHERE code_id = ?
                      AND domain = ?
                      AND status NOT IN ('redeemed', 'skipped_claimed');
                    """,
                    (
                        message or "全局过期熔断自动跳过",
                        now_ms,
                        code_id,
                        target_domain,
                    ),
                )
            if effective_status == "redeemed":
                self._project_welfare_redeem_snapshot_in_tx(
                    conn, account_id, now_ms, domain=target_domain
                )
