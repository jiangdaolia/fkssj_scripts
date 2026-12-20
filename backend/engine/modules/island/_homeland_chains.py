"""家园工坊五大体系合成链字典加载器、静态资产校验与只读查询接口（ADR-0028）。

职责边界：
- 从单一静态只读资产 `backend/assets/homeland_chains.json` 加载捕鱼（含副产鱼皮）、
  打捞与净水（含次级生成器海水过滤器与水系）、缝纫（含副产粗纸）、木工与家具
  （含副产玩具）、珊瑚与珠宝以及工坊体力瓶/家园币道具 1–5 级完整合成链与生成器映射。
- 启动/首次读取时校验 schema 版本、体系完整性、链内/跨链棋子名称唯一性、
  安全封顶与次级生成器引用一致性，并对外暴露只读不可变查询对象。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

DEFAULT_HOMELAND_CHAINS_PATH = Path(__file__).resolve().parents[3] / "assets" / "homeland_chains.json"
SUPPORTED_SCHEMA_VERSION = 1

ChainRole = Literal[
    "main",
    "sub",
    "water",
    "secondary_producer_component",
    "consumable_stamina",
    "consumable_coin",
]

VALID_CHAIN_ROLES: frozenset[str] = frozenset(
    {
        "main",
        "sub",
        "water",
        "secondary_producer_component",
        "consumable_stamina",
        "consumable_coin",
    }
)

REQUIRED_WORKSHOP_SYSTEMS: frozenset[str] = frozenset(
    {
        "fishing",
        "salvage",
        "sewing",
        "woodworking",
        "coral",
    }
)


class HomelandChainsAssetError(ValueError):
    """静态家园工坊合成链配置资产校验失败。"""


@dataclass(frozen=True)
class WorkshopSystemSpec:
    system_id: str
    display_name: str
    main_chain: str
    sub_chain: str | None = None
    secondary_component_chain: str | None = None


@dataclass(frozen=True)
class SecondaryProducerSpec:
    chain_id: str
    item_name: str
    level: int
    max_on_board: int
    estimated_uses: int
    conservative_max_burst: int


@dataclass(frozen=True)
class ChainDefinition:
    chain_id: str
    system: str
    role: ChainRole
    display_name: str
    items: tuple[str, ...]
    producer_keywords: tuple[str, ...]
    is_byproduct: bool
    safety_cap_level: int
    consumable_producer: bool
    max_burst_taps: int
    secondary_producer: SecondaryProducerSpec | None = None

    @property
    def max_level(self) -> int:
        return len(self.items)

    def item_at(self, level: int) -> str | None:
        if 1 <= level <= len(self.items):
            return self.items[level - 1]
        return None


@dataclass(frozen=True)
class ItemLookup:
    chain_id: str
    level: int
    canonical_name: str
    role: ChainRole
    system: str


class HomelandChainCatalog:
    """不可变家园工坊合成链与生成器映射只读字典。"""

    def __init__(
        self,
        *,
        schema_version: int,
        systems: Mapping[str, WorkshopSystemSpec],
        chains: Mapping[str, ChainDefinition],
        name_index: Mapping[str, ItemLookup],
        producer_names: tuple[str, ...],
        consumable_producer_keywords: tuple[str, ...],
    ) -> None:
        self._schema_version = schema_version
        self._systems: Mapping[str, WorkshopSystemSpec] = MappingProxyType(dict(systems))
        self._chains: Mapping[str, ChainDefinition] = MappingProxyType(dict(chains))
        self._name_index: Mapping[str, ItemLookup] = MappingProxyType(dict(name_index))
        self._producer_names = producer_names
        self._consumable_producer_keywords = consumable_producer_keywords

    @property
    def schema_version(self) -> int:
        return self._schema_version

    @property
    def systems(self) -> Mapping[str, WorkshopSystemSpec]:
        return self._systems

    @property
    def chains(self) -> Mapping[str, ChainDefinition]:
        return self._chains

    @property
    def producer_names(self) -> tuple[str, ...]:
        return self._producer_names

    def get_chain(self, chain_id: str) -> ChainDefinition | None:
        return self._chains.get(str(chain_id or "").strip())

    def lookup_item(self, name: str) -> ItemLookup | None:
        cleaned = str(name or "").strip()
        if not cleaned:
            return None
        return self._name_index.get(cleaned)

    def canonicalize_name(self, name: str) -> str:
        cleaned = str(name or "").strip()
        hit = self._name_index.get(cleaned)
        return hit.canonical_name if hit is not None else cleaned

    def item_at(self, chain_id: str, level: int) -> str | None:
        chain = self.get_chain(chain_id)
        if chain is None:
            return None
        return chain.item_at(level)

    def next_item(self, name: str, level: int | None = None) -> tuple[str, int] | None:
        hit = self.lookup_item(name)
        if hit is None:
            return None
        chain = self._chains[hit.chain_id]
        cur_lv = hit.level if level is None else int(level)
        if cur_lv < 1 or cur_lv >= chain.max_level:
            return None
        nxt = chain.item_at(cur_lv + 1)
        if nxt is None:
            return None
        return (nxt, cur_lv + 1)

    def is_max_level(self, name: str, level: int | None = None) -> bool:
        hit = self.lookup_item(name)
        if hit is None:
            return False
        chain = self._chains[hit.chain_id]
        cur_lv = hit.level if level is None else int(level)
        return cur_lv >= chain.max_level

    def is_byproduct_chain(self, chain_id: str) -> bool:
        chain = self.get_chain(chain_id)
        return bool(chain is not None and chain.is_byproduct)

    def safety_cap_for_chain(self, chain_id: str) -> int:
        chain = self.get_chain(chain_id)
        if chain is None:
            return 3
        return chain.safety_cap_level

    def producer_keywords_for_chain(self, chain_id: str) -> tuple[str, ...]:
        chain = self.get_chain(chain_id)
        if chain is None:
            return ()
        return chain.producer_keywords

    def producer_matches_chain(self, producer_name: str, chain_id: str) -> bool:
        cleaned = str(producer_name or "").strip()
        if not cleaned:
            return False
        keywords = self.producer_keywords_for_chain(chain_id)
        return any(kw in cleaned for kw in keywords)

    def is_known_producer_name(self, name: str) -> bool:
        cleaned = str(name or "").strip()
        if not cleaned:
            return False
        return any(kw in cleaned for kw in self._producer_names)

    def is_consumable_producer_name(self, name: str) -> bool:
        cleaned = str(name or "").strip()
        if not cleaned:
            return False
        return any(kw in cleaned for kw in self._consumable_producer_keywords)

    def secondary_producer_for_chain(self, chain_id: str) -> SecondaryProducerSpec | None:
        chain = self.get_chain(chain_id)
        if chain is None:
            return None
        return chain.secondary_producer

    def max_burst_for_producer(
        self,
        producer_name: str,
        chain_id: str | None = None,
        *,
        default_regular: int = 18,
        default_consumable: int = 10,
    ) -> int:
        if chain_id is not None:
            chain = self.get_chain(chain_id)
            if chain is not None and chain.max_burst_taps > 0:
                if chain.secondary_producer is not None and self.is_consumable_producer_name(producer_name):
                    return min(chain.max_burst_taps, chain.secondary_producer.conservative_max_burst)
                return chain.max_burst_taps
        if self.is_consumable_producer_name(producer_name):
            return default_consumable
        return default_regular

    def chains_for_system(self, system: str) -> tuple[ChainDefinition, ...]:
        return tuple(ch for ch in self._chains.values() if ch.system == system)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HomelandChainsAssetError(f"字段 {field_name} 必须为非空字符串")
    return value.strip()


def _require_int(value: Any, field_name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise HomelandChainsAssetError(f"字段 {field_name} 必须为 >= {min_value} 的整数")
    return value


def validate_homeland_chains_asset(raw: Mapping[str, Any]) -> HomelandChainCatalog:
    """校验家园工坊静态合成链资产并构建只读目录。"""
    if not isinstance(raw, Mapping):
        raise HomelandChainsAssetError("资产根节点必须为 JSON 对象")

    schema_version = raw.get("schemaVersion")
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise HomelandChainsAssetError(
            f"不支持的 schemaVersion={schema_version!r}，期望 {SUPPORTED_SCHEMA_VERSION}"
        )

    raw_systems = raw.get("systems")
    raw_chains = raw.get("chains")
    if not isinstance(raw_systems, Mapping) or not isinstance(raw_chains, Mapping):
        raise HomelandChainsAssetError("资产必须包含 systems 与 chains 映射")

    missing_systems = REQUIRED_WORKSHOP_SYSTEMS - set(raw_systems.keys())
    if missing_systems:
        raise HomelandChainsAssetError(f"缺少必需工坊体系定义: {sorted(missing_systems)}")

    parsed_chains: dict[str, ChainDefinition] = {}
    name_index: dict[str, ItemLookup] = {}
    pending_secondary_refs: list[tuple[str, SecondaryProducerSpec]] = []
    consumable_keywords: list[str] = []

    for chain_id, entry in raw_chains.items():
        cid = _require_non_empty_str(chain_id, "chainId")
        if not isinstance(entry, Mapping):
            raise HomelandChainsAssetError(f"链路 {cid} 必须为对象")

        system = _require_non_empty_str(entry.get("system"), f"chains.{cid}.system")
        role = _require_non_empty_str(entry.get("role"), f"chains.{cid}.role")
        if role not in VALID_CHAIN_ROLES:
            raise HomelandChainsAssetError(f"链路 {cid} 的 role={role!r} 非法")
        display_name = _require_non_empty_str(entry.get("displayName"), f"chains.{cid}.displayName")

        raw_items = entry.get("items")
        if not isinstance(raw_items, list) or not raw_items:
            raise HomelandChainsAssetError(f"链路 {cid}.items 必须为非空数组")
        items_tuple = tuple(_require_non_empty_str(it, f"chains.{cid}.items[{idx}]") for idx, it in enumerate(raw_items))

        raw_keywords = entry.get("producerKeywords", [])
        if not isinstance(raw_keywords, list):
            raise HomelandChainsAssetError(f"链路 {cid}.producerKeywords 必须为数组")
        keywords_tuple = tuple(
            _require_non_empty_str(kw, f"chains.{cid}.producerKeywords[{idx}]")
            for idx, kw in enumerate(raw_keywords)
        )

        is_byproduct = entry.get("isByproduct")
        if not isinstance(is_byproduct, bool):
            raise HomelandChainsAssetError(f"链路 {cid}.isByproduct 必须为布尔值")

        safety_cap_level = _require_int(entry.get("safetyCapLevel"), f"chains.{cid}.safetyCapLevel", min_value=1)
        if safety_cap_level > len(items_tuple):
            raise HomelandChainsAssetError(
                f"链路 {cid}.safetyCapLevel={safety_cap_level} 超过最大等级 {len(items_tuple)}"
            )

        consumable_producer = entry.get("consumableProducer")
        if not isinstance(consumable_producer, bool):
            raise HomelandChainsAssetError(f"链路 {cid}.consumableProducer 必须为布尔值")

        max_burst_taps = _require_int(entry.get("maxBurstTaps"), f"chains.{cid}.maxBurstTaps", min_value=0)

        sec_spec: SecondaryProducerSpec | None = None
        raw_sec = entry.get("requiresSecondaryProducer")
        if raw_sec is not None:
            if not isinstance(raw_sec, Mapping):
                raise HomelandChainsAssetError(f"链路 {cid}.requiresSecondaryProducer 必须为对象")
            sec_spec = SecondaryProducerSpec(
                chain_id=_require_non_empty_str(raw_sec.get("chainId"), f"chains.{cid}.requiresSecondaryProducer.chainId"),
                item_name=_require_non_empty_str(raw_sec.get("itemName"), f"chains.{cid}.requiresSecondaryProducer.itemName"),
                level=_require_int(raw_sec.get("level"), f"chains.{cid}.requiresSecondaryProducer.level", min_value=1),
                max_on_board=_require_int(
                    raw_sec.get("maxOnBoard"), f"chains.{cid}.requiresSecondaryProducer.maxOnBoard", min_value=1
                ),
                estimated_uses=_require_int(
                    raw_sec.get("estimatedUses"), f"chains.{cid}.requiresSecondaryProducer.estimatedUses", min_value=1
                ),
                conservative_max_burst=_require_int(
                    raw_sec.get("conservativeMaxBurst"),
                    f"chains.{cid}.requiresSecondaryProducer.conservativeMaxBurst",
                    min_value=1,
                ),
            )
            pending_secondary_refs.append((cid, sec_spec))

        if consumable_producer:
            for kw in keywords_tuple:
                if kw not in consumable_keywords:
                    consumable_keywords.append(kw)

        chain_def = ChainDefinition(
            chain_id=cid,
            system=system,
            role=role,  # type: ignore[arg-type]
            display_name=display_name,
            items=items_tuple,
            producer_keywords=keywords_tuple,
            is_byproduct=is_byproduct,
            safety_cap_level=safety_cap_level,
            consumable_producer=consumable_producer,
            max_burst_taps=max_burst_taps,
            secondary_producer=sec_spec,
        )
        parsed_chains[cid] = chain_def

        for lv, item_name in enumerate(items_tuple, start=1):
            if item_name in name_index:
                prev = name_index[item_name]
                raise HomelandChainsAssetError(
                    f"合成链棋子名称重复: {item_name!r} 同时出现在 {prev.chain_id} 与 {cid}"
                )
            name_index[item_name] = ItemLookup(
                chain_id=cid,
                level=lv,
                canonical_name=item_name,
                role=chain_def.role,
                system=system,
            )

    # 校验次级生成器引用一致性
    for cid, sec_spec in pending_secondary_refs:
        target_chain = parsed_chains.get(sec_spec.chain_id)
        if target_chain is None:
            raise HomelandChainsAssetError(
                f"链路 {cid} 的次级生成器引用链路 {sec_spec.chain_id!r} 不存在"
            )
        expected_item = target_chain.item_at(sec_spec.level)
        if expected_item != sec_spec.item_name:
            raise HomelandChainsAssetError(
                f"链路 {cid} 的次级生成器 {sec_spec.item_name!r}(Lv{sec_spec.level}) 与链路 "
                f"{sec_spec.chain_id} 对应项 {expected_item!r} 不一致"
            )
        if sec_spec.item_name not in consumable_keywords:
            consumable_keywords.append(sec_spec.item_name)

    # 校验五大体系引用
    parsed_systems: dict[str, WorkshopSystemSpec] = {}
    for sys_id, sys_entry in raw_systems.items():
        sid = _require_non_empty_str(sys_id, "systemId")
        if not isinstance(sys_entry, Mapping):
            raise HomelandChainsAssetError(f"体系 {sid} 必须为对象")
        main_chain = _require_non_empty_str(sys_entry.get("mainChain"), f"systems.{sid}.mainChain")
        if main_chain not in parsed_chains:
            raise HomelandChainsAssetError(f"体系 {sid}.mainChain={main_chain!r} 未在 chains 中定义")
        sub_chain_raw = sys_entry.get("subChain")
        sub_chain: str | None = None
        if sub_chain_raw is not None:
            sub_chain = _require_non_empty_str(sub_chain_raw, f"systems.{sid}.subChain")
            if sub_chain not in parsed_chains:
                raise HomelandChainsAssetError(f"体系 {sid}.subChain={sub_chain!r} 未在 chains 中定义")
        sec_chain_raw = sys_entry.get("secondaryComponentChain")
        sec_chain: str | None = None
        if sec_chain_raw is not None:
            sec_chain = _require_non_empty_str(sec_chain_raw, f"systems.{sid}.secondaryComponentChain")
            if sec_chain not in parsed_chains:
                raise HomelandChainsAssetError(
                    f"体系 {sid}.secondaryComponentChain={sec_chain!r} 未在 chains 中定义"
                )
        parsed_systems[sid] = WorkshopSystemSpec(
            system_id=sid,
            display_name=_require_non_empty_str(sys_entry.get("displayName"), f"systems.{sid}.displayName"),
            main_chain=main_chain,
            sub_chain=sub_chain,
            secondary_component_chain=sec_chain,
        )

    # 校验别名映射
    raw_aliases = raw.get("aliases", {})
    if not isinstance(raw_aliases, Mapping):
        raise HomelandChainsAssetError("aliases 必须为映射对象")
    for alias_name, target in raw_aliases.items():
        alias = _require_non_empty_str(alias_name, "alias")
        if not isinstance(target, Mapping):
            raise HomelandChainsAssetError(f"aliases.{alias} 必须为对象")
        target_cid = _require_non_empty_str(target.get("chainId"), f"aliases.{alias}.chainId")
        target_lv = _require_int(target.get("level"), f"aliases.{alias}.level", min_value=1)
        target_chain = parsed_chains.get(target_cid)
        if target_chain is None:
            raise HomelandChainsAssetError(f"别名 {alias!r} 指向不存在的链路 {target_cid!r}")
        canonical = target_chain.item_at(target_lv)
        if canonical is None:
            raise HomelandChainsAssetError(f"别名 {alias!r} 指向越界等级 Lv{target_lv}")
        if alias in name_index:
            raise HomelandChainsAssetError(f"别名 {alias!r} 与既有规范棋子名或别名重复")
        name_index[alias] = ItemLookup(
            chain_id=target_cid,
            level=target_lv,
            canonical_name=canonical,
            role=target_chain.role,
            system=target_chain.system,
        )

    raw_producer_names = raw.get("producerNames", [])
    if not isinstance(raw_producer_names, list) or not raw_producer_names:
        raise HomelandChainsAssetError("producerNames 必须为非空数组")
    producer_names = tuple(
        _require_non_empty_str(nm, f"producerNames[{idx}]") for idx, nm in enumerate(raw_producer_names)
    )

    return HomelandChainCatalog(
        schema_version=schema_version,
        systems=parsed_systems,
        chains=parsed_chains,
        name_index=name_index,
        producer_names=producer_names,
        consumable_producer_keywords=tuple(consumable_keywords),
    )


@lru_cache(maxsize=8)
def _load_homeland_chains_cached(resolved_path: Path) -> HomelandChainCatalog:
    if not resolved_path.is_file():
        raise HomelandChainsAssetError(f"家园工坊合成链资产文件不存在: {resolved_path}")
    try:
        raw = json.loads(resolved_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HomelandChainsAssetError(f"家园工坊合成链资产 JSON 解析失败: {exc}") from exc
    return validate_homeland_chains_asset(raw)


def load_homeland_chains(path: Path | None = None) -> HomelandChainCatalog:
    """加载并校验家园工坊合成链只读字典（按规范化路径缓存）。"""
    resolved = (path or DEFAULT_HOMELAND_CHAINS_PATH).resolve()
    return _load_homeland_chains_cached(resolved)


def get_default_homeland_chains() -> HomelandChainCatalog:
    """获取默认内置家园工坊五大体系合成链只读字典单例。"""
    return load_homeland_chains(DEFAULT_HOMELAND_CHAINS_PATH)
