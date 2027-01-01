"""离线候选词典提供器：内置只读 82 组零空置种子词典 + 本地 options-overrides.json 按 mtime 深度热合并。"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any


class CatalogOverrideValidationError(ValueError):
    """本地候选词典覆写载荷格式或主键校验失败。"""


_FORBIDDEN_KEYS: frozenset[str] = frozenset({"__proto__", "constructor", "prototype"})
_SUB_CATALOG_PRIMARY_KEYS: tuple[str, ...] = (
    "id",
    "raidId",
    "heroId",
    "uid",
    "index",
    "times",
    "value",
)


def _check_no_forbidden_keys(node: Any) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if str(k) in _FORBIDDEN_KEYS:
                raise CatalogOverrideValidationError(f"禁止包含危险原型属性键: {k}")
            _check_no_forbidden_keys(v)
    elif isinstance(node, list):
        for item in node:
            _check_no_forbidden_keys(item)


def _detect_list_primary_key(items: list[Any]) -> str | None:
    for item in items:
        if not isinstance(item, dict):
            continue
        for candidate in _SUB_CATALOG_PRIMARY_KEYS:
            if candidate in item and isinstance(item[candidate], (str, int)) and not isinstance(
                item[candidate], bool
            ):
                return candidate
    return None


def _deep_merge_sub_catalog_node(target_node: Any, override_node: Any) -> Any:
    if isinstance(target_node, dict) and isinstance(override_node, dict):
        merged = copy.deepcopy(target_node)
        for k, ov_val in override_node.items():
            if k == "disabled":
                continue
            if k in merged:
                merged[k] = _deep_merge_sub_catalog_node(merged[k], ov_val)
            else:
                merged[k] = copy.deepcopy(ov_val)
        return merged

    if isinstance(target_node, list) and isinstance(override_node, list):
        pk = _detect_list_primary_key(override_node) or _detect_list_primary_key(target_node)
        if pk is not None:
            result_list: list[Any] = copy.deepcopy(target_node)
            index_by_pk: dict[str, int] = {
                str(elem[pk]): idx
                for idx, elem in enumerate(result_list)
                if isinstance(elem, dict) and pk in elem
            }
            for ov_item in override_node:
                if not isinstance(ov_item, dict) or pk not in ov_item:
                    continue
                pk_val = str(ov_item[pk])
                if ov_item.get("disabled") is True:
                    if pk_val in index_by_pk:
                        result_list[index_by_pk[pk_val]] = None
                    continue
                clean_ov = {k: v for k, v in ov_item.items() if k != "disabled"}
                if pk_val in index_by_pk and result_list[index_by_pk[pk_val]] is not None:
                    pos = index_by_pk[pk_val]
                    result_list[pos] = _deep_merge_sub_catalog_node(result_list[pos], clean_ov)
                else:
                    index_by_pk[pk_val] = len(result_list)
                    result_list.append(copy.deepcopy(clean_ov))
            return [x for x in result_list if x is not None]
        return copy.deepcopy(override_node)

    return copy.deepcopy(override_node)


def _merge_override_documents(
    base_doc: dict[str, Any], patch_doc: dict[str, Any]
) -> dict[str, Any]:
    """将增量覆写补丁按业务主键合并进既有 options-overrides 文档（保留 disabled: true 墓碑）。"""
    out = {
        "options": copy.deepcopy(base_doc.get("options", {})),
        "dynamicSubCatalogs": copy.deepcopy(base_doc.get("dynamicSubCatalogs", {})),
    }

    patch_opts = patch_doc.get("options")
    if isinstance(patch_opts, dict):
        for group_key, items in patch_opts.items():
            if not isinstance(items, list):
                continue
            cur_list: list[dict[str, Any]] = list(out["options"].get(group_key, []))
            by_val = {
                str(it["value"]): idx
                for idx, it in enumerate(cur_list)
                if isinstance(it, dict) and "value" in it
            }
            for entry in items:
                if not isinstance(entry, dict) or "value" not in entry:
                    continue
                v_str = str(entry["value"])
                if entry.get("disabled") is True:
                    tombstone = {"value": entry["value"], "disabled": True}
                    if v_str in by_val:
                        cur_list[by_val[v_str]] = tombstone
                    else:
                        by_val[v_str] = len(cur_list)
                        cur_list.append(tombstone)
                else:
                    clean = {k: v for k, v in entry.items() if k != "disabled"}
                    if "label" not in clean or not str(clean["label"]).strip():
                        clean["label"] = str(clean["value"])
                    if v_str in by_val:
                        existing = cur_list[by_val[v_str]]
                        existing.pop("disabled", None)
                        existing.update(copy.deepcopy(clean))
                    else:
                        by_val[v_str] = len(cur_list)
                        cur_list.append(copy.deepcopy(clean))
            out["options"][group_key] = cur_list

    patch_subs = patch_doc.get("dynamicSubCatalogs")
    if isinstance(patch_subs, dict):
        for sub_key, sub_patch in patch_subs.items():
            if not isinstance(sub_patch, dict):
                continue
            if sub_key not in out["dynamicSubCatalogs"]:
                out["dynamicSubCatalogs"][sub_key] = copy.deepcopy(sub_patch)
            else:
                out["dynamicSubCatalogs"][sub_key] = _merge_override_sub_node_preserving_tombstones(
                    out["dynamicSubCatalogs"][sub_key], sub_patch
                )

    return out


def _merge_override_sub_node_preserving_tombstones(base_node: Any, patch_node: Any) -> Any:
    if isinstance(base_node, dict) and isinstance(patch_node, dict):
        merged = copy.deepcopy(base_node)
        for k, pv in patch_node.items():
            if k in merged:
                merged[k] = _merge_override_sub_node_preserving_tombstones(merged[k], pv)
            else:
                merged[k] = copy.deepcopy(pv)
        return merged

    if isinstance(base_node, list) and isinstance(patch_node, list):
        pk = _detect_list_primary_key(patch_node) or _detect_list_primary_key(base_node)
        if pk is not None:
            res = copy.deepcopy(base_node)
            by_pk = {
                str(el[pk]): idx
                for idx, el in enumerate(res)
                if isinstance(el, dict) and pk in el
            }
            for p_item in patch_node:
                if not isinstance(p_item, dict) or pk not in p_item:
                    continue
                pk_str = str(p_item[pk])
                if p_item.get("disabled") is True:
                    tomb = {pk: p_item[pk], "disabled": True}
                    if pk_str in by_pk:
                        res[by_pk[pk_str]] = tomb
                    else:
                        by_pk[pk_str] = len(res)
                        res.append(tomb)
                else:
                    clean = {k: v for k, v in p_item.items() if k != "disabled"}
                    if pk_str in by_pk:
                        cur_el = res[by_pk[pk_str]]
                        cur_el.pop("disabled", None)
                        res[by_pk[pk_str]] = _merge_override_sub_node_preserving_tombstones(
                            cur_el, clean
                        )
                    else:
                        by_pk[pk_str] = len(res)
                        res.append(copy.deepcopy(clean))
            return res
    return copy.deepcopy(patch_node)


class CatalogProvider:
    """提供 82 组表单 options 与 6 组子编辑器动态目录，支持 options-overrides.json 免重启按 mtime 深度热合并。"""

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

    def validate_overrides_payload(self, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise CatalogOverrideValidationError("词典覆写载荷必须为 JSON 对象")
        _check_no_forbidden_keys(raw)

        allowed_top = {"options", "dynamicSubCatalogs"}
        extra_top = set(raw.keys()) - allowed_top
        if extra_top:
            raise CatalogOverrideValidationError(
                f"词典覆写顶层仅允许 options 与 dynamicSubCatalogs，非法键: {sorted(extra_top)}"
            )

        clean_options: dict[str, list[dict[str, Any]]] = {}
        raw_options = raw.get("options", {})
        if raw_options is not None:
            if not isinstance(raw_options, dict):
                raise CatalogOverrideValidationError("overrides.options 必须为对象")
            for group_key, items in raw_options.items():
                if not isinstance(group_key, str) or not group_key.strip():
                    raise CatalogOverrideValidationError("options 分组键必须为非空字符串")
                if not isinstance(items, list):
                    raise CatalogOverrideValidationError(f"options.{group_key} 必须为数组")
                norm_list: list[dict[str, Any]] = []
                for idx, entry in enumerate(items):
                    if not isinstance(entry, dict) or "value" not in entry:
                        raise CatalogOverrideValidationError(
                            f"options.{group_key}[{idx}] 必须为包含业务主键 value 的对象"
                        )
                    val = entry["value"]
                    if isinstance(val, bool) or not isinstance(val, (str, int)):
                        raise CatalogOverrideValidationError(
                            f"options.{group_key}[{idx}].value 必须为字符串或整数"
                        )
                    if isinstance(val, str) and not val.strip():
                        raise CatalogOverrideValidationError(
                            f"options.{group_key}[{idx}].value 不能为空白字符串"
                        )
                    item_copy = copy.deepcopy(entry)
                    if isinstance(val, str):
                        item_copy["value"] = val.strip()
                    if item_copy.get("disabled") is not True:
                        item_copy.pop("disabled", None)
                        raw_label = item_copy.get("label")
                        if raw_label is None or not str(raw_label).strip():
                            item_copy["label"] = str(item_copy["value"])
                        else:
                            item_copy["label"] = str(raw_label).strip()
                    if len(item_copy) > 0:
                        norm_list.append(item_copy)
                if norm_list:
                    clean_options[group_key] = norm_list

        clean_subs: dict[str, dict[str, Any]] = {}
        raw_subs = raw.get("dynamicSubCatalogs", {})
        if raw_subs is not None:
            if not isinstance(raw_subs, dict):
                raise CatalogOverrideValidationError("overrides.dynamicSubCatalogs 必须为对象")
            known_sub_keys = set(self._seed_catalog.get("dynamicSubCatalogs", {}).keys())
            for sub_key, sub_val in raw_subs.items():
                if sub_key not in known_sub_keys:
                    raise CatalogOverrideValidationError(
                        f"未知的 dynamicSubCatalogs 子目录键: {sub_key!r}（支持 {sorted(known_sub_keys)}）"
                    )
                if not isinstance(sub_val, dict):
                    raise CatalogOverrideValidationError(
                        f"dynamicSubCatalogs.{sub_key} 必须为对象"
                    )
                if sub_val:
                    clean_subs[sub_key] = copy.deepcopy(sub_val)

        return {
            "options": clean_options,
            "dynamicSubCatalogs": clean_subs,
        }

    def get_overrides(self) -> dict[str, Any]:
        empty = {"options": {}, "dynamicSubCatalogs": {}}
        if self._overrides_path is None or not self._overrides_path.is_file():
            return empty
        try:
            parsed = json.loads(self._overrides_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                return empty
            return {
                "options": copy.deepcopy(parsed.get("options", {}))
                if isinstance(parsed.get("options"), dict)
                else {},
                "dynamicSubCatalogs": copy.deepcopy(parsed.get("dynamicSubCatalogs", {}))
                if isinstance(parsed.get("dynamicSubCatalogs"), dict)
                else {},
            }
        except Exception:
            return empty

    def save_overrides(self, raw_overrides: dict[str, Any]) -> dict[str, Any]:
        cleaned = self.validate_overrides_payload(raw_overrides)
        if self._overrides_path is not None:
            self._overrides_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._overrides_path.with_suffix(
                f".{os.getpid()}.tmp"
            )
            tmp_path.write_text(
                json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp_path.replace(self._overrides_path)
        # 主动失效内存缓存，确保同纳秒内后续请求也必定重新合并最新落盘结果
        self._cached_mtime_ns = None
        self._cached_merged = None
        return cleaned

    def patch_overrides(self, raw_patch: dict[str, Any]) -> dict[str, Any]:
        validated_patch = self.validate_overrides_payload(raw_patch)
        current = self.get_overrides()
        merged_doc = _merge_override_documents(current, validated_patch)
        return self.save_overrides(merged_doc)

    def _ensure_cached_catalog(self) -> dict[str, Any]:
        mtime_ns = self._current_overrides_mtime_ns()
        if (
            self._cached_merged is not None
            and mtime_ns == self._cached_mtime_ns
        ):
            return self._cached_merged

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
        return merged

    def get_catalog_readonly(self) -> Mapping[str, Any]:
        """返回当前热合并词典的只读顶层视图（零深拷贝，供只读校验与未收录引用扫描使用）。"""
        return MappingProxyType(self._ensure_cached_catalog())

    def get_catalog(self) -> dict[str, Any]:
        return copy.deepcopy(self._ensure_cached_catalog())

    def _current_overrides_mtime_ns(self) -> int | None:
        if self._overrides_path is None or not self._overrides_path.is_file():
            return None
        try:
            return self._overrides_path.stat().st_mtime_ns
        except OSError:
            return None

    @staticmethod
    def _apply_overrides(target: dict[str, Any], overrides: dict[str, Any]) -> None:
        # 1. 合并 82 组 options（业务主键：value）
        opt_overrides = overrides.get("options")
        if isinstance(opt_overrides, dict):
            target_opts = target["options"]
            for group_key, items in opt_overrides.items():
                if not isinstance(items, list):
                    continue
                existing = target_opts.setdefault(group_key, [])
                by_val = {
                    str(item.get("value")): idx
                    for idx, item in enumerate(existing)
                    if isinstance(item, dict) and "value" in item
                }
                for entry in items:
                    if not isinstance(entry, dict) or "value" not in entry:
                        continue
                    val_key = str(entry["value"])
                    if entry.get("disabled") is True:
                        if val_key in by_val:
                            existing[by_val[val_key]] = None
                        continue
                    clean_entry = {k: v for k, v in entry.items() if k != "disabled"}
                    if "label" not in clean_entry:
                        clean_entry["label"] = str(clean_entry["value"])
                    if val_key in by_val and existing[by_val[val_key]] is not None:
                        existing[by_val[val_key]].update(copy.deepcopy(clean_entry))
                    else:
                        by_val[val_key] = len(existing)
                        existing.append(copy.deepcopy(clean_entry))
                target_opts[group_key] = [x for x in existing if x is not None]

        # 2. 深度合并 6 组 dynamicSubCatalogs（按对象数组业务主键 id/raidId/heroId/uid/index 等递归合并）
        sub_overrides = overrides.get("dynamicSubCatalogs")
        if isinstance(sub_overrides, dict):
            target_subs = target["dynamicSubCatalogs"]
            for sub_key, sub_patch in sub_overrides.items():
                if not isinstance(sub_patch, dict):
                    continue
                if sub_key in target_subs:
                    target_subs[sub_key] = _deep_merge_sub_catalog_node(
                        target_subs[sub_key], sub_patch
                    )
                else:
                    target_subs[sub_key] = copy.deepcopy(sub_patch)

        # 3. 同源跨目录自动对齐（确保通用下拉与子编辑器目录一致）
        CatalogProvider._sync_cross_catalog_aliases(target)

    @staticmethod
    def _sync_cross_catalog_aliases(target: dict[str, Any]) -> None:
        opts = target.get("options", {})
        subs = target.get("dynamicSubCatalogs", {})

        # 3.1 supplyAttributes <-> heroSupply.attributes
        sup_opts = opts.get("supplyAttributes")
        hero_sup = subs.get("heroSupply")
        if isinstance(sup_opts, list) and isinstance(hero_sup, dict):
            sub_attrs = hero_sup.setdefault("attributes", [])
            if isinstance(sub_attrs, list):
                sub_by_id = {
                    str(a["id"]): a
                    for a in sub_attrs
                    if isinstance(a, dict) and "id" in a
                }
                opt_by_val = {
                    str(o["value"]): o
                    for o in sup_opts
                    if isinstance(o, dict) and "value" in o
                }
                for val_str, opt_item in opt_by_val.items():
                    if val_str not in sub_by_id:
                        sub_attrs.append(
                            {"id": opt_item["value"], "name": str(opt_item.get("label", val_str))}
                        )
                    else:
                        sub_by_id[val_str]["name"] = str(
                            opt_item.get("label", sub_by_id[val_str].get("name", val_str))
                        )
                for id_str, sub_item in sub_by_id.items():
                    if id_str not in opt_by_val:
                        sup_opts.append(
                            {
                                "value": sub_item["id"],
                                "label": str(sub_item.get("name", id_str)),
                            }
                        )

        # 3.2 cityWar.maps[].cities[] -> options.cities 补齐新增城池
        cw_maps = subs.get("cityWar", {}).get("maps")
        city_opts = opts.get("cities")
        if isinstance(cw_maps, list) and isinstance(city_opts, list):
            opt_city_by_val = {
                str(c["value"]): c
                for c in city_opts
                if isinstance(c, dict) and "value" in c
            }
            for m in cw_maps:
                if not isinstance(m, dict):
                    continue
                map_name = str(m.get("name", f"S{m.get('id', '?')}"))
                for city in m.get("cities", []) or []:
                    if not isinstance(city, dict) or "id" not in city:
                        continue
                    cid_str = str(city["id"])
                    cname = str(city.get("name", f"城池#{cid_str}"))
                    if cid_str not in opt_city_by_val:
                        new_opt = {
                            "value": city["id"],
                            "label": f"#{cid_str} {cname}（{map_name}）",
                        }
                        opt_city_by_val[cid_str] = new_opt
                        city_opts.append(new_opt)
