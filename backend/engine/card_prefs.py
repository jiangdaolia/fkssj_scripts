"""向后兼容单向重导出门面：权威定义已归位 `backend/schema/card_prefs.py`（ADR-0040）。"""

from __future__ import annotations

from backend.schema.card_prefs import (
    DEFAULT_25_CARD_MODULES,
    EXCLUDED_LEGACY_CARD_NAMES,
    WORLD_9_SECTION_KEYS,
    sanitize_card_preferences,
)

__all__ = [
    "DEFAULT_25_CARD_MODULES",
    "EXCLUDED_LEGACY_CARD_NAMES",
    "WORLD_9_SECTION_KEYS",
    "sanitize_card_preferences",
]
