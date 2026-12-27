"""家园工坊双层四变体图形模板库与滑窗中心核匹配引擎。

双层存储架构（与 `backend/vision/templates.py` 同构）：
- 只读种子层：`backend/assets/vision/homeland_items/`（入库只读资产）
- 本机热覆盖层：`data/vision-overrides/homeland_items/`（被 `.gitignore` 忽略，运行时自学习仅写本层）

四态视觉变体（`HOMELAND_ICON_VARIANTS`）：
- `board_clean`：棋盘普通态（浅蓝格底、无绿勾）
- `board_checked`：棋盘订单成品态（居中压底大绿勾）
- `order_clean`：顶部订单托盘常规态（银色托盘、无绿勾）
- `order_checked`：顶部订单托盘就绪态（右上大绿勾）

所有中文文件名读写统一经 `path.read_bytes()` + `cv2.imdecode` 与 `cv2.imencode` + 原子写盘，
并严格执行路径防穿越校验。
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np

from backend.vision.templates import (
    DEFAULT_OVERRIDE_DIR,
    DEFAULT_SEED_DIR,
    TemplateSource,
    _read_bgr_image,
    _resolve_safe_child,
)

HomelandIconVariant = Literal[
    "board_clean",
    "board_checked",
    "order_clean",
    "order_checked",
]

HOMELAND_ICON_VARIANTS: tuple[HomelandIconVariant, ...] = (
    "board_clean",
    "board_checked",
    "order_clean",
    "order_checked",
)

DEFAULT_HOMELAND_SEED_DIR: Path = DEFAULT_SEED_DIR / "homeland_items"
DEFAULT_HOMELAND_OVERRIDE_DIR: Path = DEFAULT_OVERRIDE_DIR / "homeland_items"

# 常见 OCR 繁体字形到官方简体名的归一化映射（消除如「紙袋」与「纸袋」重复）
_TRAD_TO_SIMP_MAP: dict[str, str] = {
    "紙": "纸",
    "魚": "鱼",
    "網": "网",
    "濾": "滤",
    "體": "体",
    "園": "园",
    "幣": "币",
    "繩": "绳",
    "熱": "热",
    "綿": "棉",
    "膠": "胶",
    "湯": "汤",
    "餅": "饼",
    "醬": "酱",
    "鮮": "鲜",
    "薩": "萨",
    "褲": "裤",
    "連": "连",
    "團": "团",
    "輪": "轮",
    "針": "针",
    "線": "线",
    "縫": "缝",
    "機": "机",
    "壺": "壶",
    "撈": "捞",
    "籃": "篮",
    "氣": "气",
    "疊": "叠",
    "箏": "筝",
    "風": "风",
    "鐵": "铁",
    "銅": "铜",
    "銀": "银",
    "鋁": "铝",
    "鈦": "钛",
    "鍋": "锅",
    "燈": "灯",
    "櫃": "柜",
    "鹽": "盐",
    "麵": "面",
    "藥": "药",
    "鈣": "钙",
    "電": "电",
    "磚": "砖",
    "彈": "弹",
    "槍": "枪",
    "護": "护",
    "滅": "灭",
    "麥": "麦",
    "種": "种",
}


@dataclass(frozen=True)
class HomelandIconEntry:
    """单个四变体图形模板条目。"""

    name: str
    level: int
    variant: HomelandIconVariant
    image_bgr: np.ndarray
    source: TemplateSource
    file_path: Path


@dataclass(frozen=True)
class HomelandIconMatch:
    """四变体滑窗中心核匹配结果。"""

    name: str
    level: int
    variant: HomelandIconVariant
    score: float
    used_upper_fallback: bool = False


def normalize_homeland_item_name(raw_name: str) -> str:
    """将物品名称做去空白与常见 OCR 繁简归一。"""
    cleaned = str(raw_name or "").strip()
    if not cleaned:
        return ""
    return "".join(_TRAD_TO_SIMP_MAP.get(ch, ch) for ch in cleaned)


def _validate_item_name_for_filename(name: str) -> str:
    clean = normalize_homeland_item_name(name)
    if not clean:
        raise ValueError("物品名称不能为空")
    if "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
        raise ValueError(f"非法的物品文件名: {name!r}")
    return clean


def _validate_variant(variant: str) -> HomelandIconVariant:
    if variant not in HOMELAND_ICON_VARIANTS:
        raise ValueError(
            f"非法的视觉变体 {variant!r}，允许值为 {HOMELAND_ICON_VARIANTS}"
        )
    return variant  # type: ignore[return-value]


def _encode_png_bytes(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image_bgr)
    if not ok or encoded is None:
        raise RuntimeError("PNG 编码失败")
    return encoded.tobytes()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_hl_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fp:
            fp.write(payload)
            fp.flush()
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def core_crop(image_bgr: np.ndarray, size: int) -> np.ndarray:
    """裁剪图像中心 `size×size` 核心区。"""
    h, w = image_bgr.shape[:2]
    cy, cx = h // 2, w // 2
    half = max(4, int(size) // 2)
    return image_bgr[
        max(0, cy - half) : min(h, cy + half), max(0, cx - half) : min(w, cx + half)
    ]


def slide_match_score(
    search_roi: np.ndarray,
    template_bgr: np.ndarray,
    *,
    core_size: int,
    upper_only: bool = False,
) -> float:
    """使用归一化相关系数（TM_CCOEFF_NORMED）执行滑窗中心核匹配，容忍跨列/托盘微漂移。"""
    if search_roi.size == 0 or template_bgr.size == 0:
        return 0.0
    tpl_core = core_crop(template_bgr, core_size)
    roi = search_roi
    if upper_only:
        th_full = tpl_core.shape[0]
        tpl_core = tpl_core[: max(16, int(th_full * 0.62)), :]
        sh_full = roi.shape[0]
        roi = roi[: max(tpl_core.shape[0] + 4, int(sh_full * 0.72)), :]

    sh, sw = roi.shape[:2]
    th, tw = tpl_core.shape[:2]
    if sh <= 0 or sw <= 0 or th <= 0 or tw <= 0:
        return 0.0
    if sh < th or sw < tw:
        tpl_core = cv2.resize(tpl_core, (min(tw, sw), min(th, sh)))
    res = cv2.matchTemplate(
        roi.astype(np.float32),
        tpl_core.astype(np.float32),
        cv2.TM_CCOEFF_NORMED,
    )
    return float(res.max())


class HomelandIconStore:
    """家园工坊双层（只读种子 + 本机热覆盖）四变体图形模板仓库。"""

    def __init__(
        self,
        *,
        seed_dir: Path | str | None = None,
        override_dir: Path | str | None = None,
    ) -> None:
        self.seed_dir = (
            Path(seed_dir) if seed_dir is not None else DEFAULT_HOMELAND_SEED_DIR
        )
        self.override_dir = (
            Path(override_dir)
            if override_dir is not None
            else DEFAULT_HOMELAND_OVERRIDE_DIR
        )
        self._entries: dict[
            tuple[str, int, HomelandIconVariant], HomelandIconEntry
        ] = {}
        self._wood_tile_bgr: np.ndarray | None = None
        self.reload()

    @property
    def wood_tile_bgr(self) -> np.ndarray | None:
        return None if self._wood_tile_bgr is None else self._wood_tile_bgr.copy()

    def reload(self) -> None:
        self._entries.clear()
        self._wood_tile_bgr = None
        self._load_layer(self.seed_dir, source="seed")
        if self.override_dir.is_dir():
            self._load_layer(self.override_dir, source="override")

    def _load_layer(self, layer_dir: Path, *, source: TemplateSource) -> None:
        index_path = layer_dir / "index.json"
        if not index_path.is_file():
            return
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return

        wood_rel = raw.get("woodTileFile")
        if isinstance(wood_rel, str) and wood_rel.strip():
            wood_path = _resolve_safe_child(layer_dir, wood_rel.strip())
            if wood_path.is_file():
                self._wood_tile_bgr = _read_bgr_image(wood_path)

        items_map = raw.get("items") if isinstance(raw.get("items"), dict) else raw
        for rec in items_map.values():
            if not isinstance(rec, dict) or "name" not in rec or "file" not in rec:
                continue
            cname = normalize_homeland_item_name(str(rec["name"]))
            level = int(rec.get("level", 0))
            variant_raw = str(rec.get("variant", "board_clean"))
            if not cname or level <= 0 or variant_raw not in HOMELAND_ICON_VARIANTS:
                continue
            variant: HomelandIconVariant = variant_raw  # type: ignore[assignment]
            img_path = _resolve_safe_child(layer_dir, str(rec["file"]))
            if not img_path.is_file():
                continue
            img = _read_bgr_image(img_path)
            self._entries[(cname, level, variant)] = HomelandIconEntry(
                name=cname,
                level=level,
                variant=variant,
                image_bgr=img,
                source=source,
                file_path=img_path,
            )

    def keys(self) -> tuple[tuple[str, int, HomelandIconVariant], ...]:
        return tuple(self._entries.keys())

    def __len__(self) -> int:
        return len(self._entries)

    def has(self, name: str, level: int, variant: HomelandIconVariant) -> bool:
        cname = normalize_homeland_item_name(name)
        return (cname, int(level), variant) in self._entries

    def get(
        self, name: str, level: int, variant: HomelandIconVariant
    ) -> np.ndarray | None:
        cname = normalize_homeland_item_name(name)
        entry = self._entries.get((cname, int(level), variant))
        return None if entry is None else entry.image_bgr.copy()

    def source_of(
        self, name: str, level: int, variant: HomelandIconVariant
    ) -> TemplateSource | None:
        cname = normalize_homeland_item_name(name)
        entry = self._entries.get((cname, int(level), variant))
        return None if entry is None else entry.source

    def persist_override(
        self,
        name: str,
        level: int,
        variant: str,
        crop_bgr: np.ndarray,
        *,
        overwrite: bool = False,
    ) -> Path:
        """将自学习视觉变体持久化写入本机热覆盖目录（永不写只读种子目录）。"""
        cname = _validate_item_name_for_filename(name)
        lv = int(level)
        if lv <= 0:
            raise ValueError(f"物品等级必须为正整数，收到 {level!r}")
        var = _validate_variant(variant)
        if (
            crop_bgr is None
            or crop_bgr.ndim != 3
            or crop_bgr.shape[0] < 8
            or crop_bgr.shape[1] < 8
        ):
            raise ValueError("非法的图标裁剪图像")

        key = (cname, lv, var)
        existing = self._entries.get(key)
        if existing is not None and not overwrite:
            return existing.file_path

        canonical_key = f"{cname}_Lv{lv}_{var}"
        fname = f"{canonical_key}.png"
        self.override_dir.mkdir(parents=True, exist_ok=True)
        out_path = _resolve_safe_child(self.override_dir, fname)
        _atomic_write_bytes(out_path, _encode_png_bytes(crop_bgr))

        index_path = self.override_dir / "index.json"
        if index_path.is_file():
            raw_meta = json.loads(index_path.read_text(encoding="utf-8"))
            items_meta = (
                dict(raw_meta.get("items", {}))
                if isinstance(raw_meta, dict)
                and isinstance(raw_meta.get("items"), dict)
                else (dict(raw_meta) if isinstance(raw_meta, dict) else {})
            )
        else:
            items_meta = {}
        items_meta[canonical_key] = {
            "name": cname,
            "level": lv,
            "variant": var,
            "file": fname,
            "width": int(crop_bgr.shape[1]),
            "height": int(crop_bgr.shape[0]),
        }
        payload = {
            "schemaVersion": 1,
            "items": dict(sorted(items_meta.items())),
        }
        _atomic_write_bytes(
            index_path,
            (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )

        self._entries[key] = HomelandIconEntry(
            name=cname,
            level=lv,
            variant=var,
            image_bgr=crop_bgr.copy(),
            source="override",
            file_path=out_path,
        )
        return out_path

    def match_variants(
        self,
        search_roi: np.ndarray,
        *,
        preferred_variants: Sequence[HomelandIconVariant],
        core_size: int = 52,
        min_score: float = 0.72,
        fallback_upper_variants: Sequence[HomelandIconVariant] = (),
        fallback_min_score: float = 0.70,
    ) -> HomelandIconMatch | None:
        """先对首选变体执行全中心核滑窗匹配，未过阈值时可选回退至上半身滑窗匹配（绕开绿勾遮挡）。"""
        pref_set = set(preferred_variants)
        best: HomelandIconMatch | None = None
        for entry in self._entries.values():
            if entry.variant not in pref_set:
                continue
            score = slide_match_score(
                search_roi,
                entry.image_bgr,
                core_size=core_size,
                upper_only=False,
            )
            if best is None or score > best.score:
                best = HomelandIconMatch(
                    name=entry.name,
                    level=entry.level,
                    variant=entry.variant,
                    score=score,
                    used_upper_fallback=False,
                )
        if best is not None and best.score >= min_score:
            return best

        if fallback_upper_variants:
            fb_set = set(fallback_upper_variants)
            best_fb: HomelandIconMatch | None = None
            for entry in self._entries.values():
                if entry.variant not in fb_set:
                    continue
                score = slide_match_score(
                    search_roi,
                    entry.image_bgr,
                    core_size=core_size,
                    upper_only=True,
                )
                if best_fb is None or score > best_fb.score:
                    best_fb = HomelandIconMatch(
                        name=entry.name,
                        level=entry.level,
                        variant=entry.variant,
                        score=score,
                        used_upper_fallback=True,
                    )
            if best_fb is not None and best_fb.score >= fallback_min_score:
                return best_fb
        return None
