"""离线候选词典提供器：内置只读 82 组零空置种子词典 + 本地 options-overrides.json 按 mtime 热合并接缝。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


class CatalogProvider:
    """提供 82 组表单 options 与 6 组子编辑器动态目录，并为 #24 预留免重启 mtime 热合并接缝。"""

    def __init__(
        self,
        seed_catalog: dict[str, Any],
        overrides_path: Path | None = None,
    ) -> None:
        self._seed_catalog = seed_catalog
        self._overrides_path = Path(overrides_path) if overrides_path is not None else None
        self._cached_mtime_ns: int | None = None
        self._cached_merged: dict[str, Any] | None = None

    @property
    def overrides_path(self) -> Path | None:
        return self._overrides_path

    def get_catalog(self) -> dict[str, Any]:
        mtime_ns = self._current_overrides_mtime_ns()
        if self._cached_merged is not None and mtime_ns == self._cached_mtime_ns:
            return copy.deepcopy(self._cached_merged)

        merged = {
            "catalogVersion": self._seed_catalog.get("catalogVersion", 1),
            "options": copy.deepcopy(self._seed_catalog.get("options", {})),
            "dynamicSubCatalogs": copy.deepcopy(
                self._seed_catalog.get("dynamicSubCatalogs", {})
            ),
            "worldMapScenarios": copy.deepcopy(
                self._seed_catalog.get("worldMapScenarios", {})
            ),
        }

        if mtime_ns is not None and self._overrides_path is not None:
            try:
                raw_overrides = json.loads(self._overrides_path.read_text(encoding="utf-8"))
                if isinstance(raw_overrides, dict):
                    self._apply_overrides(merged, raw_overrides)
            except Exception:
                # 损坏的本地覆写文件不应击穿只读内置种子词典读取
                pass

        self._cached_mtime_ns = mtime_ns
        self._cached_merged = merged
        return copy.deepcopy(merged)

    def _current_overrides_mtime_ns(self) -> int | None:
        if self._overrides_path is None or not self._overrides_path.is_file():
            return None
        try:
            return self._overrides_path.stat().st_mtime_ns
        except OSError:
            return None

    @staticmethod
    def _apply_overrides(target: dict[str, Any], overrides: dict[str, Any]) -> None:
        opt_overrides = overrides.get("options")
        if isinstance(opt_overrides, dict):
            target_opts = target["options"]
            for group_key, items in opt_overrides.items():
                if not isinstance(items, list):
                    continue
                existing = target_opts.setdefault(group_key, [])
                by_val = {str(item.get("value")): idx for idx, item in enumerate(existing) if isinstance(item, dict) and "value" in item}
                for entry in items:
                    if not isinstance(entry, dict) or "value" not in entry:
                        continue
                    if entry.get("disabled") is True:
                        val_key = str(entry["value"])
                        if val_key in by_val:
                            existing[by_val[val_key]] = None
                        continue
                    clean_entry = {k: v for k, v in entry.items() if k != "disabled"}
                    val_key = str(clean_entry["value"])
                    if val_key in by_val and existing[by_val[val_key]] is not None:
                        existing[by_val[val_key]].update(clean_entry)
                    else:
                        by_val[val_key] = len(existing)
                        existing.append(copy.deepcopy(clean_entry))
                target_opts[group_key] = [x for x in existing if x is not None]
