"""工厂进度账本按账号原子 JSON 磁盘仓库（L3，依赖 `models` 与 `reconciliation`）。"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Mapping

from backend.engine.factory_progress_ledger.models import (
    AccountFactoryProgressState,
    BuildingQueueState,
    DEFAULT_NON_INSTANT_REFRESH_DAYS,
    FactoryDailyCalibration,
    FactoryDynamicProgress,
    FactoryPermanentCalibration,
)
from backend.engine.factory_progress_ledger.reconciliation import (
    invalidate_non_instant_calibration,
    invalidate_on_human_yield,
    rollover_if_new_day,
)


class FactoryProgressStore:
    def __init__(self, state_dir):
        self.state_dir = Path(state_dir)

    def _path(self, account_id):
        return self.state_dir / f"factory_progress_account_{account_id}.json"

    def load(
        self,
        account_id,
        *,
        current_day_key,
        non_instant_refresh_days: int = DEFAULT_NON_INSTANT_REFRESH_DAYS,
    ):
        try:
            raw = json.loads(self._path(account_id).read_text(encoding="utf-8"))
            if raw.get("schema_version") != 1 or int(raw["account_id"]) != int(
                account_id
            ):
                raise ValueError("incompatible state")
            raw_daily = dict(raw["daily"])
            daily_non_instant = raw_daily.pop("daily_non_instant_items", None) or []
            raw_anchor = raw_daily.pop("non_instant_calibrated_day_key", None)
            raw_refreshed_days = (
                raw_daily.pop("duration_refreshed_day_by_item", None) or {}
            )
            d = FactoryDailyCalibration(
                **raw_daily,
                non_instant_calibrated_day_key=str(raw_anchor or "").strip(),
                duration_refreshed_day_by_item={
                    str(k).strip(): str(v).strip()
                    for k, v in raw_refreshed_days.items()
                    if str(k).strip() and str(v).strip()
                }
                if isinstance(raw_refreshed_days, Mapping)
                else {},
            )
            d.daily_non_instant_items = {
                str(x).strip() for x in daily_non_instant if str(x).strip()
            }
            d.unlocked_items_by_building = {
                k: tuple(v) for k, v in d.unlocked_items_by_building.items()
            }
            # 向后兼容：旧 JSON 缺少 `permanent` 字段时按空永久秒产表恢复
            raw_permanent = raw.get("permanent") or {}
            permanent_instant = raw_permanent.get("permanent_instant_items") or []
            permanent = FactoryPermanentCalibration(
                {str(x).strip() for x in permanent_instant if str(x).strip()}
            )
            dyn = dict(raw["dynamic"])
            raw_min_visit = dyn.get("min_next_visit_at_ms")
            dyn["min_next_visit_at_ms"] = (
                int(raw_min_visit)
                if raw_min_visit is not None and not isinstance(raw_min_visit, bool)
                else None
            )
            dyn["buildings"] = {
                k: BuildingQueueState(
                    official_name=str(v.get("official_name") or k),
                    queue_slots=tuple(v.get("queue_slots") or ()),
                    slot1_remaining_s=v.get("slot1_remaining_s"),
                    recorded_at_ms=int(v.get("recorded_at_ms") or 0),
                    queue_capacity=int(v.get("queue_capacity") or 6),
                    level=v.get("level"),
                    next_claim_at_ms=(
                        int(v["next_claim_at_ms"])
                        if v.get("next_claim_at_ms") is not None
                        and not isinstance(v.get("next_claim_at_ms"), bool)
                        else None
                    ),
                )
                for k, v in (dyn.get("buildings") or {}).items()
            }
            state = AccountFactoryProgressState(
                int(account_id),
                d,
                FactoryDynamicProgress(**dyn),
                schema_version=int(raw["schema_version"]),
                permanent=permanent,
            )
        except Exception:
            return AccountFactoryProgressState(
                int(account_id),
                FactoryDailyCalibration(current_day_key),
                FactoryDynamicProgress(),
            )
        rollover_if_new_day(
            state,
            current_day_key,
            non_instant_refresh_days=non_instant_refresh_days,
        )
        return state

    def save(self, state):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(state.account_id)
        payload = asdict(state)
        # set[str] 落盘排序为 list[str]，避免 JSON 不可序列化且保证确定性
        payload["daily"]["daily_non_instant_items"] = sorted(
            payload["daily"].get("daily_non_instant_items") or ()
        )
        raw_ref_map = payload["daily"].get("duration_refreshed_day_by_item") or {}
        payload["daily"]["duration_refreshed_day_by_item"] = {
            str(k): str(v) for k, v in sorted(raw_ref_map.items())
        }
        payload["permanent"]["permanent_instant_items"] = sorted(
            payload["permanent"].get("permanent_instant_items") or ()
        )
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        fd, tmp = tempfile.mkstemp(dir=self.state_dir, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(serialized)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return path

    def clear_dynamic(self, account_id, *, current_day_key, reason="human_yield"):
        state = self.load(account_id, current_day_key=current_day_key)
        invalidate_on_human_yield(state, reason=reason)
        self.save(state)
        return state

    def clear_non_instant_calibration(
        self,
        account_id: int,
        *,
        current_day_key: str,
        reason: str = "manual_non_instant_refresh",
    ) -> AccountFactoryProgressState:
        state = self.load(account_id, current_day_key=current_day_key)
        invalidate_non_instant_calibration(
            state,
            current_day_key=current_day_key,
            reason=reason,
        )
        self.save(state)
        return state


__all__ = ["FactoryProgressStore"]
