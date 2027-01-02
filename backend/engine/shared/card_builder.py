"""可组合的状态卡面（`CardContribution`）构建器（ADR-0039 组合优先原则）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import copy
from typing import Any

from backend.engine.core.contracts import CardContribution
from backend.engine.shared.time_utils import (
    format_duration_hhmmss,
    format_shanghai_hhmm,
    format_shanghai_hhmmss,
)


class CardBuilder:
    """链式组合构建 `CardContribution`，支持全新构建与基于既有卡片的不可变扩展。"""

    def __init__(
        self,
        card_name: str,
        *,
        module_id: str = "",
        updated_at: int | None = None,
    ) -> None:
        self._card_name = str(card_name or "").strip()
        self._module_id = str(module_id or "").strip()
        self._updated_at = updated_at
        self._latest: dict[str, Any] | None = None
        self._sections: list[dict[str, Any]] = []
        self._overview: dict[str, Any] | None = None
        self._overview_kind: str = ""
        self._header_stats: list[dict[str, Any]] = []
        self._kv_list: list[dict[str, Any]] = []
        self._grid: dict[str, Any] | None = None
        self._tables: list[dict[str, Any]] = []
        self._timeline: bool | None = None
        self._meta: dict[str, Any] = {}
        self._alert: dict[str, str] | None = None
        self._raw_layout: dict[str, Any] | None = None
        self._is_fallback: bool = False

    @classmethod
    def from_existing(
        cls,
        card: CardContribution,
        *,
        updated_at: int | None = None,
    ) -> CardBuilder:
        """从已有 `CardContribution` 深拷贝初始化构建器，绝不原地篡改原卡片实例。"""
        builder = cls(
            card.card_name,
            module_id=card.module_id,
            updated_at=card.updated_at if updated_at is None else updated_at,
        )
        builder._latest = copy.deepcopy(card.latest) if card.latest is not None else None
        builder._sections = copy.deepcopy(list(card.sections))
        builder._overview = copy.deepcopy(card.overview) if card.overview is not None else None
        builder._overview_kind = card.overview_kind
        builder._header_stats = copy.deepcopy(list(card.header_stats))
        builder._kv_list = copy.deepcopy(list(card.kv_list))
        builder._grid = copy.deepcopy(card.grid) if card.grid is not None else None
        builder._tables = copy.deepcopy(list(card.tables))
        builder._timeline = card.timeline
        builder._meta = copy.deepcopy(dict(card.meta))
        builder._alert = dict(card.alert) if card.alert is not None else None
        builder._raw_layout = (
            copy.deepcopy(card.raw_layout) if card.raw_layout is not None else None
        )
        builder._is_fallback = bool(card.is_fallback)
        return builder

    def latest(
        self,
        status: str,
        title: str,
        desc: str = "",
        *,
        ts: int | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> CardBuilder:
        entry: dict[str, Any] = {
            "status": str(status),
            "title": str(title),
            "desc": str(desc),
        }
        eff_ts = self._updated_at if ts is None else ts
        if eff_ts is not None:
            entry["ts"] = int(eff_ts)
        if extra:
            entry.update(dict(extra))
        self._latest = entry
        return self

    def set_latest(self, latest: Mapping[str, Any] | None) -> CardBuilder:
        self._latest = copy.deepcopy(dict(latest)) if latest is not None else None
        return self

    def add_header_stat(
        self,
        label: str,
        value: Any,
        *,
        color: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> CardBuilder:
        item: dict[str, Any] = {"label": str(label), "value": value}
        if color is not None:
            item["color"] = str(color)
        if extra:
            item.update(dict(extra))
        self._header_stats.append(item)
        return self

    def set_header_stats(self, items: Sequence[Mapping[str, Any]]) -> CardBuilder:
        self._header_stats = [copy.deepcopy(dict(item)) for item in items]
        return self

    def add_kv(
        self,
        label: str,
        value: Any,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> CardBuilder:
        item: dict[str, Any] = {"label": str(label), "value": value}
        if extra:
            item.update(dict(extra))
        self._kv_list.append(item)
        return self

    def set_kv_list(self, items: Sequence[Mapping[str, Any]]) -> CardBuilder:
        self._kv_list = [copy.deepcopy(dict(item)) for item in items]
        return self

    def add_countdown_kv(
        self,
        label: str,
        wake_at_ms: int | None,
        *,
        now_ms: int | None = None,
        fallback: str = "--",
        time_format: str = "hhmmss",
    ) -> CardBuilder:
        """追加格式化后的下次唤醒时刻与可选剩余倒计时 KV 行。"""
        if wake_at_ms is None or int(wake_at_ms) <= 0:
            return self.add_kv(label, fallback)
        wake_i = int(wake_at_ms)
        time_text = (
            format_shanghai_hhmm(wake_i)
            if time_format == "hhmm"
            else format_shanghai_hhmmss(wake_i)
        )
        if now_ms is not None and wake_i > int(now_ms):
            rem_s = max(1, (wake_i - int(now_ms)) // 1000)
            value = f"{time_text}（剩余 {format_duration_hhmmss(rem_s)}）"
        else:
            value = time_text
        return self.add_kv(label, value)

    def add_section(self, section: Mapping[str, Any]) -> CardBuilder:
        self._sections.append(copy.deepcopy(dict(section)))
        return self

    def set_sections(self, sections: Sequence[Mapping[str, Any]]) -> CardBuilder:
        self._sections = [copy.deepcopy(dict(s)) for s in sections]
        return self

    def add_table(self, table: Mapping[str, Any]) -> CardBuilder:
        self._tables.append(copy.deepcopy(dict(table)))
        return self

    def set_tables(self, tables: Sequence[Mapping[str, Any]]) -> CardBuilder:
        self._tables = [copy.deepcopy(dict(t)) for t in tables]
        return self

    def set_grid(self, grid: Mapping[str, Any] | None) -> CardBuilder:
        self._grid = copy.deepcopy(dict(grid)) if grid is not None else None
        return self

    def set_overview(
        self,
        overview: Mapping[str, Any] | None,
        *,
        kind: str = "",
    ) -> CardBuilder:
        self._overview = copy.deepcopy(dict(overview)) if overview is not None else None
        if kind:
            self._overview_kind = str(kind)
        return self

    def set_overview_kind(self, kind: str) -> CardBuilder:
        self._overview_kind = str(kind)
        return self

    def set_alert(
        self,
        level: str,
        message: str,
        *,
        text_key: str = "message",
        extra: Mapping[str, str] | None = None,
    ) -> CardBuilder:
        payload: dict[str, str] = {"level": str(level), str(text_key): str(message)}
        if extra:
            payload.update({str(k): str(v) for k, v in extra.items()})
        self._alert = payload
        return self

    def set_alert_dict(self, alert: Mapping[str, str] | None) -> CardBuilder:
        self._alert = {str(k): str(v) for k, v in alert.items()} if alert is not None else None
        return self

    def clear_alert(self) -> CardBuilder:
        self._alert = None
        return self

    def set_raw_layout(self, raw_layout: Mapping[str, Any] | None) -> CardBuilder:
        self._raw_layout = (
            copy.deepcopy(dict(raw_layout)) if raw_layout is not None else None
        )
        return self

    def set_meta(self, key: str, value: Any) -> CardBuilder:
        self._meta[str(key)] = copy.deepcopy(value)
        return self

    def update_meta(self, mapping: Mapping[str, Any]) -> CardBuilder:
        for k, v in mapping.items():
            self._meta[str(k)] = copy.deepcopy(v)
        return self

    def with_timeline(self, enabled: bool | None) -> CardBuilder:
        self._timeline = enabled
        return self

    def as_fallback(self, is_fallback: bool = True) -> CardBuilder:
        self._is_fallback = bool(is_fallback)
        return self

    def build(self) -> CardContribution:
        return CardContribution(
            card_name=self._card_name,
            module_id=self._module_id,
            updated_at=self._updated_at,
            latest=self._latest,
            sections=self._sections,
            overview=self._overview,
            overview_kind=self._overview_kind,
            header_stats=self._header_stats,
            kv_list=self._kv_list,
            grid=self._grid,
            tables=self._tables,
            timeline=self._timeline,
            meta=self._meta,
            alert=self._alert,
            raw_layout=self._raw_layout,
            is_fallback=self._is_fallback,
        )


__all__ = [
    "CardBuilder",
]
