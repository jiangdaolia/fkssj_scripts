"""Spec #330 / #340 非基地玩法域迁移至 `backend.engine.shared` 的静态架构边界与行为契约测试。

验证范围（非 `island/`、非 `world/` 的七大玩法域）：
- `activity`、`antique`、`battle`、`city_war`、`guild`、`hero`、`welfare`
- 排除由 #341 Contract 负责删除的遗留寄生模块本体（如 `_star_up_vision_primitives.py`、
  `weekly_policy.py`、`_stage_afk_common.py` 等），仅断言所有活跃业务文件不再存在
  寄生依赖、跨业务域私有导入或重复上海时区实现。
"""

from __future__ import annotations

import ast
from pathlib import Path

MODULES_ROOT = Path("backend/engine/modules")

LEGACY_FILES_RESERVED_FOR_CONTRACT_341: frozenset[Path] = frozenset(
    {
        MODULES_ROOT / "activity" / "_star_up_vision_primitives.py",
        MODULES_ROOT / "activity" / "weekly_policy.py",
        MODULES_ROOT / "battle" / "_stage_afk_common.py",
    }
)


def _iter_active_domain_files(domain: str) -> list[Path]:
    return [
        path
        for path in sorted((MODULES_ROOT / domain).rglob("*.py"))
        if path not in LEGACY_FILES_RESERVED_FOR_CONTRACT_341
    ]


def _collect_import_violations(domain: str) -> list[str]:
    violations: list[str] = []
    for path in _iter_active_domain_files(domain):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [alias.name for alias in node.names]
                if mod.startswith("backend.engine.modules."):
                    parts = mod.split(".")
                    target_domain = parts[3] if len(parts) > 3 else ""
                    if target_domain.startswith("_"):
                        violations.append(
                            f"{path}:{node.lineno}: forbids modules._* import ({mod})"
                        )
                    elif target_domain != domain:
                        has_priv_mod = any(p.startswith("_") for p in parts[3:])
                        has_priv_sym = any(n.startswith("_") for n in names)
                        if has_priv_mod or has_priv_sym:
                            violations.append(
                                f"{path}:{node.lineno}: forbids cross-domain private import "
                                f"from {mod} import {', '.join(names)}"
                            )
                        elif target_domain == "activity" and parts[4:5] == ["weekly_policy"]:
                            violations.append(
                                f"{path}:{node.lineno}: use backend.engine.shared.weekly_policy "
                                f"instead of {mod}"
                            )
                        elif target_domain in ("hero", "antique") and domain in (
                            "hero",
                            "antique",
                        ):
                            violations.append(
                                f"{path}:{node.lineno}: forbids hero<->antique cross-domain import "
                                f"from {mod} import {', '.join(names)}"
                            )
                        elif target_domain == "island":
                            violations.append(
                                f"{path}:{node.lineno}: forbids cross-domain island import "
                                f"from {mod} import {', '.join(names)}"
                            )
                if mod == "backend.engine.mock_engine" and any(
                    name in {"SHANGHAI_TZ", "format_shanghai_day"} for name in names
                ):
                    violations.append(
                        f"{path}:{node.lineno}: use backend.engine.shared.time_utils "
                        f"instead of backend.engine.mock_engine ({', '.join(names)})"
                    )
                if mod == "zoneinfo" and "ZoneInfo" in names:
                    violations.append(
                        f"{path}:{node.lineno}: use SHANGHAI_TZ from backend.engine.shared.time_utils "
                        f"instead of local ZoneInfo"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("backend.engine.modules."):
                        parts = alias.name.split(".")
                        target_domain = parts[3] if len(parts) > 3 else ""
                        if target_domain.startswith("_") or (
                            target_domain != domain
                            and any(p.startswith("_") for p in parts[3:])
                        ):
                            violations.append(
                                f"{path}:{node.lineno}: forbids import {alias.name}"
                            )
    return violations


def test_activity_and_guild_domains_use_shared_primitives_only() -> None:
    for domain in ("activity", "guild"):
        assert _collect_import_violations(domain) == []


def test_city_war_domain_uses_shared_primitives_only() -> None:
    assert _collect_import_violations("city_war") == []


def test_battle_and_welfare_domains_use_shared_primitives_only() -> None:
    for domain in ("battle", "welfare"):
        assert _collect_import_violations(domain) == []


def test_hero_and_antique_domains_use_shared_primitives_only() -> None:
    for domain in ("hero", "antique"):
        assert _collect_import_violations(domain) == []


def test_recruit_tasks_inherit_explicit_public_shared_bases() -> None:
    from backend.engine.modules.antique.ad_recruit import AntiqueAdRecruitClaimTask
    from backend.engine.modules.antique.free_recruit import (
        AntiqueBatchRecruitTask,
        AntiqueFreeRecruitTask,
    )
    from backend.engine.modules.hero.ad_recruit import HeroAdRecruitClaimTask
    from backend.engine.modules.hero.batch_recruit import HeroBatchRecruitTask
    from backend.engine.modules.hero.free_recruit import HeroFreeRecruitTask
    from backend.engine.shared.recruit import (
        BaseAdRecruitClaimTask,
        BaseBatchRecruitTask,
        BaseFreeRecruitTask,
    )

    assert issubclass(HeroAdRecruitClaimTask, BaseAdRecruitClaimTask)
    assert issubclass(AntiqueAdRecruitClaimTask, BaseAdRecruitClaimTask)
    assert issubclass(HeroFreeRecruitTask, BaseFreeRecruitTask)
    assert issubclass(AntiqueFreeRecruitTask, BaseFreeRecruitTask)
    assert issubclass(HeroBatchRecruitTask, BaseBatchRecruitTask)
    assert issubclass(AntiqueBatchRecruitTask, BaseBatchRecruitTask)


def test_rewarded_ad_recheck_and_stage_afk_5h_cooldown_are_single_source() -> None:
    from backend.engine.modules.battle import stage_ad_afk
    from backend.engine.modules.welfare import ad_shop, daily
    from backend.engine.rewarded_ad_ledger import (
        read_ad_recheck_due_at_ms as ledger_read_ad_recheck_due_at_ms,
    )
    from backend.engine.shared.rewarded_ad import (
        read_ad_recheck_due_at_ms as shared_read_ad_recheck_due_at_ms,
    )
    from backend.engine.shared.stage_afk import sample_5h_cooldown_ms

    assert shared_read_ad_recheck_due_at_ms is ledger_read_ad_recheck_due_at_ms
    assert ad_shop.read_ad_recheck_due_at_ms is ledger_read_ad_recheck_due_at_ms
    assert stage_ad_afk.sample_5h_cooldown_ms is sample_5h_cooldown_ms
    assert daily._sample_5h_cooldown_ms is sample_5h_cooldown_ms
