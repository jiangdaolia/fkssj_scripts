"""双层数据驱动视觉模板与标定加载器（只读种子目录 + 本机热覆盖目录）。

目录结构（种子层与覆盖层完全同构）：
- 仓库只读种子目录：backend/assets/vision/
- 本机热覆盖目录：  data/vision-overrides/（由 .gitignore 忽略，支持玩家零改代码热更新）
  ├── calibration/
  │   ├── calibration.yaml
  │   └── bubbles/*.png
  ├── ui_anchors/
  │   ├── manifest.yaml
  │   └── *.png
  └── items/
      ├── manifest.yaml
      └── <官方中文物品名>.png

加载规则：
1. calibration.yaml：按顶层字段覆盖合并，强制校验基准画布 894×1674、全部 9 类高危付费硬黑名单、
   跨面板物品缩放索引（factory/resident/cargo/guild）及外海安全多边形掩码。
2. ui_anchors：先加载种子 manifest.yaml，再按锚点名合并覆盖层 manifest.yaml；同名 PNG 覆盖层优先、
   否则自动回退至种子层 PNG。
3. items & bubbles：先加载种子清单与全部种子 PNG，再扫描覆盖层清单与覆盖层目录下所有 *.png，
   同名覆盖种子，新增物品免改 manifest 即插即用。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import cv2
import numpy as np
import yaml

from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    DEFAULT_HUD_EXCLUSION_RECTS,
    DEFAULT_PANEL_ITEM_SCALES,
    DEFAULT_SEA_MASKS,
    REF_CANVAS_H,
    REF_CANVAS_W,
    REF_SIDEBAR_W,
    REF_TITLE_H,
    REF_WIN_H,
    REF_WIN_W,
    ForbiddenClickZone,
    Rect,
    SeaMaskConfig,
    VisionCalibration,
)

TemplateSource = Literal["seed", "override"]

_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_BGR_IMAGE_CACHE: dict[tuple[Path, int, int, int], np.ndarray] = {}
_BGR_IMAGE_CACHE_MAX_ENTRIES = 512
_ITEM_IMAGE_CACHE: dict[
    tuple[Path, int, int, int], tuple[np.ndarray, np.ndarray | None]
] = {}
_ITEM_IMAGE_CACHE_MAX_ENTRIES = 512

DEFAULT_SEED_DIR = Path(__file__).resolve().parents[1] / "assets" / "vision"
DEFAULT_OVERRIDE_DIR = Path(__file__).resolve().parents[2] / "data" / "vision-overrides"


@dataclass(frozen=True)
class UiAnchorTemplate:
    """单个静态 UI 锚点模板与基准 ROI / 匹配阈值。"""

    name: str
    roi: Rect
    threshold: float
    image_bgr: np.ndarray
    source: TemplateSource
    file_path: Path
    description: str = ""


@dataclass(frozen=True)
class ItemTemplate:
    """单个官方中文物品模板（支持 4 通道 RGBA 透明底前景掩码及旧 3 通道中心核回退）。"""

    name: str
    image_bgr: np.ndarray
    source: TemplateSource
    file_path: Path
    reference_panel: str = "factory"
    alpha_mask: np.ndarray | None = None
    tight_bgr: np.ndarray | None = None
    tight_alpha: np.ndarray | None = None
    tight_offset: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class BubbleTemplate:
    """建筑/资源收集器气泡模板。"""

    name: str
    image_bgr: np.ndarray
    source: TemplateSource
    file_path: Path


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_YAML_LOADER)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def read_bgr_image(path: Path) -> np.ndarray:
    """跨平台兼容中文路径的 BGR 图像读取（按文件元信息缓存只读解码结果并返回独立拷贝）。"""
    st = path.stat()
    cache_key = (path.resolve(), st.st_ino, st.st_mtime_ns, st.st_size)
    cached = _BGR_IMAGE_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Empty image file: {path}")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError(f"Failed to decode 3-channel BGR image: {path}")
    if len(_BGR_IMAGE_CACHE) >= _BGR_IMAGE_CACHE_MAX_ENTRIES:
        _BGR_IMAGE_CACHE.clear()
    _BGR_IMAGE_CACHE[cache_key] = img
    return img.copy()


_read_bgr_image = read_bgr_image


def _extract_tight_foreground(
    bgr: np.ndarray,
    alpha_mask: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int]]:
    if alpha_mask is None or alpha_mask.size == 0:
        return None, None, (0, 0)
    ys, xs = np.where(alpha_mask > 0)
    if ys.size < 20:
        return None, None, (0, 0)
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    return (
        np.ascontiguousarray(bgr[y1:y2, x1:x2]),
        np.ascontiguousarray(alpha_mask[y1:y2, x1:x2]),
        (x1, y1),
    )


def _read_item_image(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """读取物品图标 PNG：4 通道透明底返回 `(bgr, binary_alpha_mask)`，3 通道或全不透明返回 `(bgr, None)`。"""
    st = path.stat()
    cache_key = (path.resolve(), st.st_ino, st.st_mtime_ns, st.st_size)
    cached = _ITEM_IMAGE_CACHE.get(cache_key)
    if cached is not None:
        return cached[0].copy(), (cached[1].copy() if cached[1] is not None else None)

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Empty image file: {path}")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    raw = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"Failed to decode item image: {path}")
    alpha_mask: np.ndarray | None = None
    if raw.shape[2] == 4:
        bgr = np.ascontiguousarray(raw[:, :, :3])
        alpha_raw = raw[:, :, 3]
        binary = np.where(alpha_raw >= 128, 255, 0).astype(np.uint8)
        nz = int(cv2.countNonZero(binary))
        if 20 <= nz < binary.size:
            alpha_mask = np.ascontiguousarray(binary)
    elif raw.shape[2] == 3:
        bgr = np.ascontiguousarray(raw)
    else:
        raise ValueError(f"Unsupported channel count {raw.shape[2]} in {path}")

    if len(_ITEM_IMAGE_CACHE) >= _ITEM_IMAGE_CACHE_MAX_ENTRIES:
        _ITEM_IMAGE_CACHE.clear()
    _ITEM_IMAGE_CACHE[cache_key] = (bgr, alpha_mask)
    return bgr.copy(), (alpha_mask.copy() if alpha_mask is not None else None)


def _parse_rect(raw: Any, *, field_name: str) -> Rect:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"Expected 4-int rect for {field_name}, got {raw!r}")
    return Rect(int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))


def resolve_safe_child(base_dir: Path, filename: str) -> Path:
    """将模板相对路径安全解析到指定根目录内，严防 ../ 或绝对路径穿越。"""
    base_resolved = base_dir.resolve()
    raw_path = Path(filename)
    if raw_path.is_absolute():
        raise ValueError(f"Template filename {filename!r} escapes root {base_resolved} (absolute path)")
    candidate = (base_resolved / raw_path).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise ValueError(f"Template filename {filename!r} escapes root {base_resolved}")
    return candidate


_resolve_safe_child = resolve_safe_child


def _resolve_dual_file(
    seed_subdir: Path,
    override_subdir: Path | None,
    filename: str,
) -> tuple[Path, TemplateSource]:
    if override_subdir is not None:
        candidate = _resolve_safe_child(override_subdir, filename)
        if candidate.is_file():
            return candidate, "override"
    seed_candidate = _resolve_safe_child(seed_subdir, filename)
    if seed_candidate.is_file():
        return seed_candidate, "seed"
    raise FileNotFoundError(
        f"Template image {filename!r} not found in override ({override_subdir}) or seed ({seed_subdir})"
    )


class VisionTemplateStore:
    """双层视觉模板与标定只读/热覆盖仓库。"""

    def __init__(
        self,
        *,
        seed_dir: Path | str | None = None,
        override_dir: Path | str | None = None,
    ) -> None:
        self.seed_dir = Path(seed_dir) if seed_dir is not None else DEFAULT_SEED_DIR
        self.override_dir = (
            Path(override_dir) if override_dir is not None else DEFAULT_OVERRIDE_DIR
        )
        self._calibration: VisionCalibration
        self._clean_hud_anchor_names: tuple[str, ...] = ()
        self._ui_anchors: dict[str, UiAnchorTemplate] = {}
        self._items: dict[str, ItemTemplate] = {}
        self._bubbles: dict[str, BubbleTemplate] = {}
        self._core_mask_shrink_ratio: float = 0.72
        self._default_item_similarity_threshold: float = 0.72
        self.reload()

    def reload(self) -> None:
        """重新从种子目录与覆盖目录加载全部标定与模板并执行合法性校验。"""
        if not self.seed_dir.is_dir():
            raise FileNotFoundError(f"Vision seed directory does not exist: {self.seed_dir}")

        self._calibration = self._load_calibration()
        self._clean_hud_anchor_names, self._ui_anchors = self._load_ui_anchors()
        self._items = self._load_items()
        self._bubbles = self._load_bubbles()

    @property
    def calibration(self) -> VisionCalibration:
        return self._calibration

    @property
    def clean_hud_anchor_names(self) -> tuple[str, ...]:
        return self._clean_hud_anchor_names

    @property
    def core_mask_shrink_ratio(self) -> float:
        return self._core_mask_shrink_ratio

    @property
    def default_item_similarity_threshold(self) -> float:
        return self._default_item_similarity_threshold

    def list_ui_anchor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._ui_anchors))

    def list_item_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))

    def list_bubble_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._bubbles))

    def get_ui_anchor(self, name: str) -> UiAnchorTemplate:
        if name not in self._ui_anchors:
            raise KeyError(f"Unknown UI anchor template: {name!r}")
        return self._ui_anchors[name]

    def get_item_template(self, item_name: str) -> ItemTemplate:
        if item_name not in self._items:
            raise KeyError(f"Unknown item template: {item_name!r}")
        return self._items[item_name]

    def has_item_template(self, item_name: str) -> bool:
        return item_name in self._items

    def register_learned_item_template(
        self,
        item_name: str,
        rgba_bgra: np.ndarray,
        *,
        reference_panel: str = "factory",
        persist: bool = True,
    ) -> ItemTemplate:
        """将新解锁物品的 4 通道 BGRA 透明底图标写入本机热覆盖目录并即时注册入内存。"""
        clean_name = str(item_name or "").strip()
        if not clean_name:
            raise ValueError("item_name must be non-empty")
        if (
            rgba_bgra is None
            or rgba_bgra.ndim != 3
            or rgba_bgra.shape[2] != 4
            or rgba_bgra.shape[0] < 16
            or rgba_bgra.shape[1] < 16
        ):
            raise ValueError("rgba_bgra must be a valid 4-channel BGRA image")
        if reference_panel not in self._calibration.panel_item_scales:
            raise ValueError(f"Unknown reference_panel: {reference_panel!r}")

        bgr = np.ascontiguousarray(rgba_bgra[:, :, :3])
        binary = np.where(rgba_bgra[:, :, 3] >= 128, 255, 0).astype(np.uint8)
        alpha_mask: np.ndarray | None = (
            np.ascontiguousarray(binary)
            if 20 <= int(cv2.countNonZero(binary)) < binary.size
            else None
        )
        tight_bgr, tight_alpha, tight_offset = _extract_tight_foreground(bgr, alpha_mask)

        target_dir = self.override_dir / "items"
        target_path = _resolve_safe_child(target_dir, f"{clean_name}.png")
        if persist:
            target_dir.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".png", rgba_bgra)
            if not ok:
                raise RuntimeError(f"Failed to encode RGBA item template for {clean_name!r}")
            tmp_path = target_path.with_suffix(".png.tmp")
            tmp_path.write_bytes(encoded.tobytes())
            tmp_path.replace(target_path)
            self._persist_item_manifest_entry(
                target_dir,
                item_name=clean_name,
                filename=target_path.name,
                reference_panel=reference_panel,
            )

        tpl = ItemTemplate(
            name=clean_name,
            image_bgr=bgr,
            source="override",
            file_path=target_path,
            reference_panel=reference_panel,
            alpha_mask=alpha_mask,
            tight_bgr=tight_bgr,
            tight_alpha=tight_alpha,
            tight_offset=tight_offset,
        )
        self._items[clean_name] = tpl
        return tpl

    def _persist_item_manifest_entry(
        self,
        items_dir: Path,
        *,
        item_name: str,
        filename: str,
        reference_panel: str,
    ) -> None:
        """原子更新覆盖层 items/manifest.yaml 中的物品来源元数据（如 reference_panel）。"""
        manifest_path = items_dir / "manifest.yaml"
        existing = _read_yaml_mapping(manifest_path) if manifest_path.is_file() else {}
        manifest_data: dict[str, Any] = dict(existing)
        manifest_data.setdefault("schemaVersion", 1)
        raw_items = manifest_data.get("items")
        items_map: dict[str, Any] = dict(raw_items) if isinstance(raw_items, Mapping) else {}
        entry = dict(items_map.get(item_name, {})) if isinstance(items_map.get(item_name), Mapping) else {}
        entry["file"] = filename
        entry["reference_panel"] = reference_panel
        items_map[item_name] = entry
        manifest_data["items"] = items_map

        rendered = yaml.safe_dump(manifest_data, allow_unicode=True, sort_keys=False)
        tmp_manifest = manifest_path.with_suffix(".yaml.tmp")
        tmp_manifest.write_text(rendered, encoding="utf-8")
        tmp_manifest.replace(manifest_path)

    def get_bubble_template(self, name: str = "building_bubble") -> BubbleTemplate:
        if name not in self._bubbles:
            raise KeyError(f"Unknown bubble template: {name!r}")
        return self._bubbles[name]

    def summary(self) -> dict[str, Any]:
        return {
            "seedDir": str(self.seed_dir),
            "overrideDir": str(self.override_dir),
            "forbiddenZoneCount": len(self._calibration.forbidden_zones),
            "panelScaleKeys": sorted(self._calibration.panel_item_scales),
            "cleanHudAnchors": list(self._clean_hud_anchor_names),
            "uiAnchorCount": len(self._ui_anchors),
            "itemTemplateCount": len(self._items),
            "bubbleTemplateCount": len(self._bubbles),
            "overriddenItems": sorted(
                k for k, v in self._items.items() if v.source == "override"
            ),
            "overriddenUiAnchors": sorted(
                k for k, v in self._ui_anchors.items() if v.source == "override"
            ),
        }

    # ------------------------------------------------------------------
    # Internal loaders
    # ------------------------------------------------------------------

    def _load_calibration(self) -> VisionCalibration:
        seed_path = self.seed_dir / "calibration" / "calibration.yaml"
        override_path = self.override_dir / "calibration" / "calibration.yaml"

        seed_data = _read_yaml_mapping(seed_path)
        override_data = _read_yaml_mapping(override_path)

        merged: dict[str, Any] = dict(seed_data)
        for key, value in override_data.items():
            if key in ("canvas", "sea_masks") and isinstance(value, dict) and isinstance(
                merged.get(key), dict
            ):
                nested = dict(merged[key])
                nested.update(value)
                merged[key] = nested
            else:
                merged[key] = value

        canvas_raw = merged.get("canvas", {})
        if not isinstance(canvas_raw, Mapping):
            raise ValueError("calibration.canvas must be a mapping")

        # 9 类高危付费硬黑名单
        raw_zones = merged.get("forbidden_click_zones")
        if raw_zones is None:
            forbidden_zones = DEFAULT_FORBIDDEN_CLICK_ZONES
        else:
            if not isinstance(raw_zones, list):
                raise ValueError("calibration.forbidden_click_zones must be a list")
            parsed_zones: list[ForbiddenClickZone] = []
            for entry in raw_zones:
                if not isinstance(entry, Mapping):
                    raise ValueError(f"Invalid forbidden zone entry: {entry!r}")
                parsed_zones.append(
                    ForbiddenClickZone(
                        name=str(entry["name"]),
                        x1=int(entry["x1"]),
                        y1=int(entry["y1"]),
                        x2=int(entry["x2"]),
                        y2=int(entry["y2"]),
                        reason=str(entry.get("reason", "")),
                    )
                )
            forbidden_zones = tuple(parsed_zones)

        # 跨面板缩放索引
        raw_scales = merged.get("panel_item_scales")
        if raw_scales is None:
            panel_scales = dict(DEFAULT_PANEL_ITEM_SCALES)
        else:
            if not isinstance(raw_scales, Mapping):
                raise ValueError("calibration.panel_item_scales must be a mapping")
            panel_scales = {str(k): float(v) for k, v in raw_scales.items()}

        # HUD 禁区矩形
        raw_hud_rects = merged.get("hud_exclusion_rects")
        if raw_hud_rects is None:
            hud_rects = DEFAULT_HUD_EXCLUSION_RECTS
        else:
            if not isinstance(raw_hud_rects, list):
                raise ValueError("calibration.hud_exclusion_rects must be a list")
            hud_rects = tuple(
                _parse_rect(item, field_name=f"hud_exclusion_rects[{idx}]")
                for idx, item in enumerate(raw_hud_rects)
            )

        # 外海多边形掩码
        raw_sea_masks = merged.get("sea_masks")
        if raw_sea_masks is None:
            sea_masks = dict(DEFAULT_SEA_MASKS)
        else:
            if not isinstance(raw_sea_masks, Mapping):
                raise ValueError("calibration.sea_masks must be a mapping")
            sea_masks = {}
            for mask_name, spec in raw_sea_masks.items():
                if not isinstance(spec, Mapping):
                    raise ValueError(f"Invalid sea_masks[{mask_name!r}] entry")
                raw_polys = spec.get("polygons", [])
                if not isinstance(raw_polys, list) or not raw_polys:
                    raise ValueError(f"sea_masks[{mask_name!r}].polygons must be a non-empty list")
                polys = tuple(
                    tuple((int(pt[0]), int(pt[1])) for pt in poly) for poly in raw_polys
                )
                sea_masks[str(mask_name)] = SeaMaskConfig(
                    name=str(mask_name),
                    mode=str(spec.get("mode", "include_polygons")),  # type: ignore[arg-type]
                    polygons=polys,
                    default_erode_px=int(spec.get("default_erode_px", 20)),
                )

        return VisionCalibration(
            ref_win_w=int(canvas_raw.get("ref_win_w", REF_WIN_W)),
            ref_win_h=int(canvas_raw.get("ref_win_h", REF_WIN_H)),
            ref_title_h=int(canvas_raw.get("ref_title_h", REF_TITLE_H)),
            ref_canvas_w=int(canvas_raw.get("ref_canvas_w", REF_CANVAS_W)),
            ref_canvas_h=int(canvas_raw.get("ref_canvas_h", REF_CANVAS_H)),
            ref_sidebar_w=int(canvas_raw.get("ref_sidebar_w", REF_SIDEBAR_W)),
            forbidden_zones=forbidden_zones,
            panel_item_scales=panel_scales,
            hud_exclusion_rects=hud_rects,
            sea_masks=sea_masks,
        )

    def _load_ui_anchors(self) -> tuple[tuple[str, ...], dict[str, UiAnchorTemplate]]:
        seed_subdir = self.seed_dir / "ui_anchors"
        override_subdir = self.override_dir / "ui_anchors"

        seed_manifest = _read_yaml_mapping(seed_subdir / "manifest.yaml")
        override_manifest = _read_yaml_mapping(override_subdir / "manifest.yaml")

        clean_hud_raw = override_manifest.get(
            "clean_hud_anchors", seed_manifest.get("clean_hud_anchors", [])
        )
        if not isinstance(clean_hud_raw, list) or len(clean_hud_raw) != 4:
            raise ValueError(
                f"ui_anchors/manifest.yaml must declare exactly 4 clean_hud_anchors, got {clean_hud_raw!r}"
            )
        clean_hud_names = tuple(str(name) for name in clean_hud_raw)

        merged_specs: dict[str, dict[str, Any]] = {}
        seed_anchors = seed_manifest.get("anchors", {})
        if not isinstance(seed_anchors, Mapping):
            raise ValueError("seed ui_anchors/manifest.yaml 'anchors' must be a mapping")
        for name, spec in seed_anchors.items():
            if not isinstance(spec, Mapping):
                raise ValueError(f"Invalid seed UI anchor spec for {name!r}")
            merged_specs[str(name)] = dict(spec)

        override_anchors = override_manifest.get("anchors", {})
        if override_anchors:
            if not isinstance(override_anchors, Mapping):
                raise ValueError("override ui_anchors/manifest.yaml 'anchors' must be a mapping")
            for name, spec in override_anchors.items():
                if not isinstance(spec, Mapping):
                    raise ValueError(f"Invalid override UI anchor spec for {name!r}")
                key = str(name)
                base = dict(merged_specs.get(key, {}))
                base.update(spec)
                merged_specs[key] = base

        loaded: dict[str, UiAnchorTemplate] = {}
        for name, spec in merged_specs.items():
            roi = _parse_rect(spec.get("roi"), field_name=f"ui_anchors.{name}.roi")
            threshold = float(spec.get("threshold", 0.8))
            if not (0.0 < threshold <= 1.0):
                raise ValueError(
                    f"UI anchor {name!r} threshold must be in (0, 1], got {threshold!r}"
                )
            filename = str(spec.get("file", f"{name}.png"))
            file_path, source = _resolve_dual_file(seed_subdir, override_subdir, filename)
            img = _read_bgr_image(file_path)
            if img.shape[0] > roi.height or img.shape[1] > roi.width:
                raise ValueError(
                    f"UI anchor {name!r} image ({img.shape[1]}x{img.shape[0]}) exceeds ROI ({roi.width}x{roi.height})"
                )
            loaded[name] = UiAnchorTemplate(
                name=name,
                roi=roi,
                threshold=threshold,
                image_bgr=img,
                source=source,
                file_path=file_path,
                description=str(spec.get("description", "")),
            )

        for hud_name in clean_hud_names:
            if hud_name not in loaded:
                raise ValueError(f"clean_hud_anchor {hud_name!r} missing from anchors manifest")

        return clean_hud_names, loaded

    def _load_items(self) -> dict[str, ItemTemplate]:
        seed_subdir = self.seed_dir / "items"
        override_subdir = self.override_dir / "items"

        seed_manifest = _read_yaml_mapping(seed_subdir / "manifest.yaml")
        override_manifest = _read_yaml_mapping(override_subdir / "manifest.yaml")

        shrink_ratio = float(
            override_manifest.get(
                "core_mask_shrink_ratio",
                seed_manifest.get("core_mask_shrink_ratio", 0.72),
            )
        )
        if not (0.2 <= shrink_ratio <= 1.0):
            raise ValueError(f"Invalid core_mask_shrink_ratio: {shrink_ratio!r}")
        self._core_mask_shrink_ratio = shrink_ratio

        default_thresh = float(
            override_manifest.get(
                "default_similarity_threshold",
                seed_manifest.get("default_similarity_threshold", 0.72),
            )
        )
        if not (0.0 < default_thresh <= 1.0):
            raise ValueError(f"Invalid default_similarity_threshold: {default_thresh!r}")
        self._default_item_similarity_threshold = default_thresh

        merged_specs: dict[str, dict[str, Any]] = {}
        for manifest in (seed_manifest, override_manifest):
            entries = manifest.get("items", {})
            if entries:
                if not isinstance(entries, Mapping):
                    raise ValueError("items/manifest.yaml 'items' must be a mapping")
                for name, spec in entries.items():
                    if not isinstance(spec, Mapping):
                        raise ValueError(f"Invalid item manifest spec for {name!r}")
                    key = str(name)
                    base = dict(merged_specs.get(key, {}))
                    base.update(spec)
                    merged_specs[key] = base

        # 自动发现种子目录与覆盖目录下的 *.png（支持零改代码放入新解锁物品图标）
        for directory in (seed_subdir, override_subdir):
            if directory.is_dir():
                for png_path in sorted(directory.glob("*.png")):
                    item_name = png_path.stem
                    if item_name not in merged_specs:
                        merged_specs[item_name] = {
                            "file": png_path.name,
                            "reference_panel": "factory",
                        }

        loaded: dict[str, ItemTemplate] = {}
        for item_name, spec in merged_specs.items():
            filename = str(spec.get("file", f"{item_name}.png"))
            ref_panel = str(spec.get("reference_panel", "factory"))
            if ref_panel not in self._calibration.panel_item_scales:
                raise ValueError(
                    f"Item {item_name!r} references unknown panel {ref_panel!r}"
                )
            file_path, source = _resolve_dual_file(seed_subdir, override_subdir, filename)
            img, alpha_mask = _read_item_image(file_path)
            tight_bgr, tight_alpha, tight_offset = _extract_tight_foreground(img, alpha_mask)
            loaded[item_name] = ItemTemplate(
                name=item_name,
                image_bgr=img,
                source=source,
                file_path=file_path,
                reference_panel=ref_panel,
                alpha_mask=alpha_mask,
                tight_bgr=tight_bgr,
                tight_alpha=tight_alpha,
                tight_offset=tight_offset,
            )

        return loaded

    def _load_bubbles(self) -> dict[str, BubbleTemplate]:
        seed_subdir = self.seed_dir / "calibration" / "bubbles"
        override_subdir = self.override_dir / "calibration" / "bubbles"

        names_to_files: dict[str, str] = {}
        for directory in (seed_subdir, override_subdir):
            if directory.is_dir():
                for png_path in sorted(directory.glob("*.png")):
                    names_to_files[png_path.stem] = png_path.name

        loaded: dict[str, BubbleTemplate] = {}
        for name, filename in names_to_files.items():
            file_path, source = _resolve_dual_file(seed_subdir, override_subdir, filename)
            img = _read_bgr_image(file_path)
            loaded[name] = BubbleTemplate(
                name=name,
                image_bgr=img,
                source=source,
                file_path=file_path,
            )
        return loaded
