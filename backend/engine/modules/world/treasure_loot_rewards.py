"""搁浅的货轮（`world.treasureLoot`）奖励词典归一化、图标模板匹配、未知图标点详情自学习与筛选评估。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import json
import logging
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    ocr_roi,
    safe_click,
)
from backend.vision.calibration import DEFAULT_CALIBRATION, VisionCalibration
from backend.vision.ports import CapturedFrame

_LOGGER = logging.getLogger(__name__)

_ASSETS_DIR = Path(__file__).resolve().parents[3] / "assets"
_SEED_CATALOG_PATH = _ASSETS_DIR / "merged-offline-seed-catalog.json"
BUILTIN_REWARD_TEMPLATES_DIR = _ASSETS_DIR / "vision" / "treasure_loot" / "rewards"
DEFAULT_LEARNED_REWARD_TEMPLATES_DIR = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "runtime-artifacts"
    / "vision_learned"
    / "treasure_loot_rewards"
)

# 894x1674 基准坐标系下的货轮列表 5 个奖励槽位 X 区间
LIST_REWARD_SLOT_XS: tuple[tuple[int, int], ...] = (
    (309, 397),
    (409, 497),
    (509, 597),
    (609, 697),
    (709, 797),
)
# 目标详情弹窗「货轮奖励」区域 ROI
TARGET_POPUP_REWARD_ROI: tuple[int, int, int, int] = (160, 540, 735, 665)
# 物品说明浮层 OCR 扫描区域（覆盖居中及槽位上下浮层）
ITEM_TOOLTIP_OCR_ROI: tuple[int, int, int, int] = (120, 260, 780, 1260)
# 关闭物品说明浮层的安全空白区（复用左侧零黑名单点）
REWARD_TOOLTIP_DISMISS_PT: tuple[float, float] = (32.0, 800.0)
# 未知奖励图标点击安全半径与右栏禁区安全上界（避开 right_shop_and_packs_col x1=755）
REWARD_SLOT_CLICK_SAFE_RADIUS_PX: float = 4.0
REWARD_SLOT_SAFE_MAX_X: float = 738.0


def _is_jitter_envelope_safe(
    x: float,
    y: float,
    *,
    radius_px: float,
    calibration: VisionCalibration,
) -> bool:
    """校验中心点及截断抖动包络（中心 + 8 方向外缘）全部零命中硬黑名单。"""
    r = max(0.0, float(radius_px))
    diag = r * 0.75
    probe_pts = (
        (x, y),
        (x - r, y),
        (x + r, y),
        (x, y - r),
        (x, y + r),
        (x - diag, y - diag),
        (x + diag, y - diag),
        (x - diag, y + diag),
        (x + diag, y + diag),
    )
    for px, py in probe_pts:
        if calibration.check_forbidden_click(px, py) is not None:
            return False
    return True


def resolve_safe_reward_slot_click_pt(
    bbox: tuple[int, int, int, int],
    *,
    safe_radius_px: float = REWARD_SLOT_CLICK_SAFE_RADIUS_PX,
    calibration: VisionCalibration = DEFAULT_CALIBRATION,
) -> tuple[float, float] | None:
    """在奖励图标框内计算抖动后仍 100% 避开全部硬黑名单的安全点击点（无安全点返回 `None`）。"""
    x1, y1, x2, y2 = bbox
    cx_raw = (x1 + x2) / 2.0
    cy_raw = (y1 + y2) / 2.0
    # 槽位 4（x=709..797）中点 753 紧贴 right_shop_and_packs_col (x1=755)，优先左偏至安全左半区
    min_x = float(x1) + 12.0
    max_x = min(float(x2) - 12.0, REWARD_SLOT_SAFE_MAX_X)
    preferred_x = max(min_x, min(cx_raw, max_x)) if max_x >= min_x else cx_raw
    min_y = float(y1) + 12.0
    max_y = float(y2) - 12.0
    envelope_r = max(float(safe_radius_px), 4.0) + 2.0

    candidates = [
        (preferred_x, cy_raw),
        (min_x, cy_raw),
        (preferred_x, min_y),
        (preferred_x, max_y),
        (min_x, min_y),
        (min_x, max_y),
    ]
    for cand_x, cand_y in candidates:
        if not (x1 <= cand_x <= x2 and y1 <= cand_y <= y2):
            continue
        if _is_jitter_envelope_safe(
            cand_x, cand_y, radius_px=envelope_r, calibration=calibration
        ):
            return (round(cand_x, 1), round(cand_y, 1))
    return None

# 模板匹配参数（经 13 艘实机货轮 44 槽位 + LOO 负样本标定）
_MATCH_SIZE = 64
REWARD_MATCH_MIN_SCORE = 0.80
REWARD_MATCH_MIN_MARGIN = 0.08


def _build_match_mask() -> np.ndarray:
    mask = np.ones((_MATCH_SIZE, _MATCH_SIZE), dtype=np.uint8) * 255
    mask[:4, :] = 0
    mask[-4:, :] = 0
    mask[:, :4] = 0
    mask[:, -4:] = 0
    # 掩码右下角数量数字区（如 150 / 7500 / 12400）
    mask[int(_MATCH_SIZE * 0.62) :, int(_MATCH_SIZE * 0.36) :] = 0
    return mask


_MATCH_MASK = _build_match_mask()
_MATCH_MASK_BOOL = _MATCH_MASK > 0
_CLEAN_TOKEN_RE = re.compile(r"[\s·•・()（）\[\]【】:,：，、!！?？\-_]+")


def _compact_token(text: str) -> str:
    return _CLEAN_TOKEN_RE.sub("", str(text or "").strip()).lower()


# ---------------------------------------------------------------------------
# 1. 候选词典归一化（value <-> label 双向映射）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CargoRewardCatalog:
    """`cargoRewards` 规范键与界面显示名映射。"""

    value_to_label: Mapping[str, str]
    token_to_value: Mapping[str, str]

    def normalize(self, raw: Any) -> str | None:
        """将任意配置值、界面显示名或 OCR 文本归一化为规范 `value`。"""
        if raw is None or isinstance(raw, bool):
            return None
        text = str(raw).strip()
        if not text:
            return None
        if text in self.value_to_label:
            return text
        tok = _compact_token(text)
        if not tok:
            return None
        if tok in self.token_to_value:
            return self.token_to_value[tok]
        # 兼容常见「自选包 / 自选」后缀差异
        if tok.endswith("包") and tok[:-1] in self.token_to_value:
            return self.token_to_value[tok[:-1]]
        if f"{tok}包" in self.token_to_value:
            return self.token_to_value[f"{tok}包"]
        # 子串长词优先匹配（用于 OCR 浮层带前缀/数量噪声，如「传说技能书 x6」）
        best_val: str | None = None
        best_len = 0
        for cand_tok, val in self.token_to_value.items():
            if len(cand_tok) >= 2 and cand_tok in tok and len(cand_tok) > best_len:
                best_val = val
                best_len = len(cand_tok)
        return best_val

    def display_label(self, value: str) -> str:
        return self.value_to_label.get(value, value)


def _load_seed_cargo_rewards() -> list[tuple[str, str]]:
    if not _SEED_CATALOG_PATH.is_file():
        return []
    try:
        payload = json.loads(_SEED_CATALOG_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    groups = payload.get("optionGroups") or payload.get("options") or {}
    if not isinstance(groups, Mapping):
        return []
    items = groups.get("cargoRewards")
    if not isinstance(items, list):
        return []
    out: list[tuple[str, str]] = []
    for entry in items:
        if isinstance(entry, Mapping):
            val = str(entry.get("value") or "").strip()
            lbl = str(entry.get("label") or val).strip()
            if val:
                out.append((val, lbl or val))
    return out


@lru_cache(maxsize=1)
def default_cargo_reward_catalog() -> CargoRewardCatalog:
    return build_cargo_reward_catalog()


def build_cargo_reward_catalog(
    extra_entries: Sequence[Mapping[str, Any]] | None = None,
) -> CargoRewardCatalog:
    v2l: dict[str, str] = {}
    t2v: dict[str, str] = {}
    for val, lbl in _load_seed_cargo_rewards():
        v2l[val] = lbl
        t2v[_compact_token(val)] = val
        t2v[_compact_token(lbl)] = val
    for entry in extra_entries or ():
        if not isinstance(entry, Mapping):
            continue
        val = str(entry.get("value") or "").strip()
        lbl = str(entry.get("label") or val).strip()
        if not val:
            continue
        v2l[val] = lbl or val
        t2v[_compact_token(val)] = val
        t2v[_compact_token(lbl or val)] = val
    return CargoRewardCatalog(value_to_label=v2l, token_to_value=t2v)


# ---------------------------------------------------------------------------
# 2. 纯筛选评估逻辑（严格对齐 schema.json + Fail-Closed）
# ---------------------------------------------------------------------------


def evaluate_reward_filter(
    *,
    filter_reward: bool,
    reward_match_mode: str,
    reward_match_count: int,
    reward_filter: frozenset[str],
    required_reward: str | None,
    excluded_rewards: frozenset[str],
    observed_rewards: Sequence[str],
    has_unknown_slot: bool = False,
) -> bool:
    """按参考站 schema 语义与 Fail-Closed 原则评估货轮奖励是否满足舰队筛选条件。

    顺序：
    1. 未开启 `filter_reward` 直接放行；
    2. 排除名单 `excluded_rewards` 最高优先：命中任一或存在未知图标且配置了排除名单时拒发；
    3. 必含奖励 `required_reward` 次之：未在已识别集合中出现时拒发；
    4. 正向并集 `positive = reward_filter ∪ ({required_reward} if required_reward)`：
       - 为空时不限制正向奖励（仅排除名单生效）；
       - `all`：并集全部命中；
       - `any`：有固定项时已满足必含即通过，否则至少命中 1 种；
       - `count`：并集不同命中种数达到 `min(20, max(2, reward_match_count), len(positive))`。
    """
    if not filter_reward:
        return True

    observed_set = {str(r).strip() for r in observed_rewards if str(r or "").strip()}

    # 1. 排除名单（最高优先）
    if excluded_rewards:
        if observed_set & excluded_rewards:
            return False
        if has_unknown_slot:
            return False

    # 2. 固定必含奖励
    req = str(required_reward or "").strip() or None
    if req is not None:
        if req in excluded_rewards:
            return False
        if req not in observed_set:
            return False

    # 3. 正向匹配模式
    positive_targets = set(reward_filter)
    if req is not None:
        positive_targets.add(req)
    if not positive_targets:
        return True

    mode = str(reward_match_mode or "all").strip().lower()
    hits = len(observed_set & positive_targets)
    if mode == "any":
        if req is not None:
            return True
        return hits >= 1
    if mode == "count":
        need = max(2, min(20, int(reward_match_count)))
        if len(positive_targets) < need:
            return False
        return hits >= need
    # 默认 all：全部命中
    return positive_targets.issubset(observed_set)


# ---------------------------------------------------------------------------
# 3. 静态模板库与图标槽位识别
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardSlotMatch:
    """单个货轮奖励图标槽位的识别结果。"""

    slot_index: int
    bbox: tuple[int, int, int, int]
    click_pt: tuple[float, float]
    value: str | None = None
    label: str = ""
    score: float = 0.0
    margin: float = 0.0
    recognized: bool = False


@dataclass(frozen=True)
class ShipRewardObservation:
    """单艘货轮的全部奖励槽位观测结果。"""

    slots: tuple[RewardSlotMatch, ...] = ()

    @property
    def recognized_values(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in self.slots:
            if s.recognized and s.value and s.value not in seen:
                seen.append(s.value)
        return tuple(seen)

    @property
    def recognized_labels(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in self.slots:
            if s.recognized and s.label and s.label not in seen:
                seen.append(s.label)
        return tuple(seen)

    @property
    def unknown_slots(self) -> tuple[RewardSlotMatch, ...]:
        return tuple(s for s in self.slots if not s.recognized)

    @property
    def has_unknown_slot(self) -> bool:
        return any(not s.recognized for s in self.slots)


@dataclass
class _CompiledTemplate:
    value: str
    label: str
    bgr64: np.ndarray
    lab64: np.ndarray


def _compile_template(value: str, label: str, bgr: np.ndarray) -> _CompiledTemplate:
    img64 = cv2.resize(bgr, (_MATCH_SIZE, _MATCH_SIZE), interpolation=cv2.INTER_AREA)
    lab64 = cv2.cvtColor(img64, cv2.COLOR_BGR2LAB).astype(np.float32)
    return _CompiledTemplate(value=value, label=label, bgr64=img64, lab64=lab64)


def _match_patch_against_template(
    patch_bgr64: np.ndarray,
    patch_lab64: np.ndarray,
    tpl: _CompiledTemplate,
) -> float:
    res = cv2.matchTemplate(
        patch_bgr64, tpl.bgr64, cv2.TM_CCOEFF_NORMED, mask=_MATCH_MASK
    )
    s_bgr = float(res[0, 0])
    if not np.isfinite(s_bgr):
        s_bgr = 0.0
    diff_lab = float(
        np.abs(patch_lab64[_MATCH_MASK_BOOL] - tpl.lab64[_MATCH_MASK_BOOL]).mean()
    )
    s_col = max(0.0, 1.0 - diff_lab / 45.0)
    return 0.65 * s_bgr + 0.35 * s_col


class TreasureLootRewardMatcher:
    """货轮奖励图标模板匹配器（合并内置基线 + 运行期自学习模板）。"""

    def __init__(
        self,
        *,
        builtin_dir: Path | None = None,
        learned_dir: Path | None = None,
        catalog: CargoRewardCatalog | None = None,
        min_score: float = REWARD_MATCH_MIN_SCORE,
        min_margin: float = REWARD_MATCH_MIN_MARGIN,
    ) -> None:
        self._builtin_dir = builtin_dir or BUILTIN_REWARD_TEMPLATES_DIR
        self._learned_dir = learned_dir or DEFAULT_LEARNED_REWARD_TEMPLATES_DIR
        self._catalog = catalog or default_cargo_reward_catalog()
        self._min_score = float(min_score)
        self._min_margin = float(min_margin)
        self._templates: list[_CompiledTemplate] = []
        self._load_all()

    @property
    def template_count(self) -> int:
        return len(self._templates)

    def _load_all(self) -> None:
        self._templates.clear()
        loaded_values: set[str] = set()
        self._load_directory(self._builtin_dir, loaded_values)
        self._load_directory(self._learned_dir, loaded_values)

    def _load_directory(self, directory: Path, loaded_values: set[str]) -> None:
        if not directory.is_dir():
            return
        index_path = directory / "index.json"
        if index_path.is_file():
            try:
                payload = json.loads(index_path.read_text(encoding="utf-8"))
                for entry in payload.get("templates", []):
                    val = str(entry.get("value") or "").strip()
                    fname = str(entry.get("file") or "").strip()
                    if not val or not fname:
                        continue
                    fpath = directory / fname
                    if not fpath.is_file():
                        continue
                    img = cv2.imread(str(fpath))
                    if img is None or img.size == 0:
                        continue
                    lbl = str(entry.get("label") or self._catalog.display_label(val))
                    self._templates.append(_compile_template(val, lbl, img))
                    loaded_values.add(val)
            except Exception as exc:
                _LOGGER.warning("加载货轮奖励模板索引失败 %s: %s", index_path, exc)
        # 补充加载目录中直接存放的 `<value>.png`（尤其是自学习目录）
        for png in sorted(directory.glob("*.png")):
            val = png.stem.strip()
            if not val or val in loaded_values:
                continue
            norm = self._catalog.normalize(val) or val
            img = cv2.imread(str(png))
            if img is None or img.size == 0:
                continue
            lbl = self._catalog.display_label(norm)
            self._templates.append(_compile_template(norm, lbl, img))
            loaded_values.add(norm)

    def match_patch(self, patch_bgr: np.ndarray) -> tuple[str | None, str, float, float]:
        """匹配单个方形图标切片，返回 `(value_or_None, label, best_score, margin)`。"""
        if patch_bgr is None or patch_bgr.size == 0 or not self._templates:
            return None, "", 0.0, 0.0
        img64 = cv2.resize(
            patch_bgr, (_MATCH_SIZE, _MATCH_SIZE), interpolation=cv2.INTER_AREA
        )
        lab64 = cv2.cvtColor(img64, cv2.COLOR_BGR2LAB).astype(np.float32)

        # 按 value 取最高分（同一物品允许多个样本模板）
        per_value: dict[str, tuple[float, str]] = {}
        for tpl in self._templates:
            sc = _match_patch_against_template(img64, lab64, tpl)
            prev = per_value.get(tpl.value)
            if prev is None or sc > prev[0]:
                per_value[tpl.value] = (sc, tpl.label)

        ranked = sorted(
            ((sc, val, lbl) for val, (sc, lbl) in per_value.items()),
            reverse=True,
        )
        if not ranked:
            return None, "", 0.0, 0.0
        best_sc, best_val, best_lbl = ranked[0]
        second_sc = ranked[1][0] if len(ranked) > 1 else 0.0
        margin = best_sc - second_sc if len(ranked) > 1 else best_sc
        if best_sc >= self._min_score and (
            len(ranked) == 1 or margin >= self._min_margin
        ):
            return best_val, best_lbl, best_sc, margin
        return None, "", best_sc, margin

    def learn_template(
        self,
        value: str,
        patch_bgr: np.ndarray,
    ) -> Path | None:
        """将通过详情浮层确认的未知奖励图标沉淀到本地学习模板目录并热更新内存库。"""
        norm = self._catalog.normalize(value) or str(value or "").strip()
        if not norm or patch_bgr is None or patch_bgr.size == 0:
            return None
        lbl = self._catalog.display_label(norm)
        self._templates.append(_compile_template(norm, lbl, patch_bgr))
        try:
            self._learned_dir.mkdir(parents=True, exist_ok=True)
            safe_name = re.sub(r"[\\/:\*\?\"<>\|]+", "_", norm)
            dst = self._learned_dir / f"{safe_name}.png"
            tmp = self._learned_dir / f".{safe_name}.tmp.png"
            if cv2.imwrite(str(tmp), patch_bgr):
                tmp.replace(dst)
                return dst
        except Exception as exc:
            _LOGGER.warning("写入货轮奖励自学习模板失败 (%s): %s", norm, exc)
        return None

    def observe_list_row(
        self,
        frame_bgr: np.ndarray,
        *,
        row_roi: tuple[int, int, int, int],
    ) -> tuple[ShipRewardObservation, dict[int, np.ndarray]]:
        """从「货轮列表」单行下方提取 3～5 个奖励槽位并匹配，同时返回各槽位原始切片。"""
        extracted = extract_list_row_reward_slots(frame_bgr, row_roi=row_roi)
        return self._match_extracted_slots(extracted)

    def observe_target_popup(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[ShipRewardObservation, dict[int, np.ndarray]]:
        """从世界大地图「货轮目标详情」弹窗提取奖励槽位并匹配。"""
        extracted = extract_target_popup_reward_slots(frame_bgr)
        return self._match_extracted_slots(extracted)

    def _match_extracted_slots(
        self,
        extracted: Sequence[tuple[int, tuple[int, int, int, int], np.ndarray]],
    ) -> tuple[ShipRewardObservation, dict[int, np.ndarray]]:
        matches: list[RewardSlotMatch] = []
        patches: dict[int, np.ndarray] = {}
        for s_idx, bbox, patch in extracted:
            x1, y1, x2, y2 = bbox
            safe_pt = resolve_safe_reward_slot_click_pt(bbox)
            click_pt = safe_pt if safe_pt is not None else ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            val, lbl, sc, margin = self.match_patch(patch)
            matches.append(
                RewardSlotMatch(
                    slot_index=s_idx,
                    bbox=bbox,
                    click_pt=click_pt,
                    value=val,
                    label=lbl,
                    score=round(sc, 4),
                    margin=round(margin, 4),
                    recognized=val is not None,
                )
            )
            patches[s_idx] = patch
        return ShipRewardObservation(slots=tuple(matches)), patches


def extract_list_row_reward_slots(
    frame_bgr: np.ndarray,
    *,
    row_roi: tuple[int, int, int, int],
) -> list[tuple[int, tuple[int, int, int, int], np.ndarray]]:
    """利用 HSV 饱和度在货轮列表单行奖励带动态定位最多 5 个 88×88 图标槽位。"""
    if frame_bgr is None or frame_bgr.ndim < 3:
        return []
    h, w = frame_bgr.shape[:2]
    if h < 100 or w < 800:
        return []
    _, ry1, _, _ = row_roi
    y0 = max(0, int(ry1) + 110)
    y1 = min(h, int(ry1) + 245)
    if y1 - y0 < 60:
        return []

    out: list[tuple[int, tuple[int, int, int, int], np.ndarray]] = []
    for s_idx, (x1, x2) in enumerate(LIST_REWARD_SLOT_XS):
        if x2 > w:
            continue
        strip = frame_bgr[y0:y1, x1:x2]
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        sat_row = (hsv[:, :, 1] > 45).mean(axis=1) > 0.35
        ys = np.where(sat_row)[0]
        if len(ys) < 55:
            continue
        iy1 = int(ys[0])
        side = x2 - x1  # 88
        iy2 = iy1 + side
        if iy2 > strip.shape[0]:
            continue
        patch = strip[iy1:iy2, :]
        if float(patch.std()) < 15.0:
            continue
        out.append((s_idx, (x1, y0 + iy1, x2, y0 + iy2), patch.copy()))
    return out


def extract_target_popup_reward_slots(
    frame_bgr: np.ndarray,
) -> list[tuple[int, tuple[int, int, int, int], np.ndarray]]:
    """从世界大地图货轮目标详情弹窗中提取居中排列的奖励图标槽位。"""
    if frame_bgr is None or frame_bgr.ndim < 3:
        return []
    h, w = frame_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = TARGET_POPUP_REWARD_ROI
    if rx2 > w or ry2 > h:
        return []
    band = frame_bgr[ry1:ry2, rx1:rx2]
    bg = np.median(band[:8, :, :].reshape(-1, 3), axis=0)
    diff = np.abs(band.astype(np.float32) - bg).mean(axis=2)
    mask_fg = (diff > 20).astype(np.uint8) * 255
    mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(mask_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = sorted(
        (
            cv2.boundingRect(c)
            for c in cnts
            if 70 <= cv2.boundingRect(c)[2] <= 125
            and 70 <= cv2.boundingRect(c)[3] <= 125
        ),
        key=lambda b: b[0],
    )
    out: list[tuple[int, tuple[int, int, int, int], np.ndarray]] = []
    for idx, (bx, by, bw, bh) in enumerate(boxes):
        side = min(bw, bh)
        patch = band[by : by + side, bx : bx + side]
        if float(patch.std()) < 15.0:
            continue
        out.append(
            (idx, (rx1 + bx, ry1 + by, rx1 + bx + side, ry1 + by + side), patch.copy())
        )
    return out


# ---------------------------------------------------------------------------
# 4. 未知图标点击看详情 OCR 与自动学习闭环
# ---------------------------------------------------------------------------


def inspect_unknown_reward_slot(
    ctx: TaskExecutionContext,
    *,
    slot: RewardSlotMatch,
    patch_bgr: np.ndarray | None,
    matcher: TreasureLootRewardMatcher,
    catalog: CargoRewardCatalog | None = None,
    settle_s: float = 0.35,
) -> str | None:
    """点击未知奖励图标弹出物品说明浮层，OCR 名称映射后自动沉淀为本地学习模板。"""
    ports = getattr(ctx, "ports", None)
    vision = getattr(ports, "vision", None) if ports is not None else None
    store = getattr(vision, "template_store", None) if vision is not None else None
    calibration = getattr(store, "calibration", None) or DEFAULT_CALIBRATION

    click_pt = resolve_safe_reward_slot_click_pt(
        slot.bbox,
        safe_radius_px=REWARD_SLOT_CLICK_SAFE_RADIUS_PX,
        calibration=calibration,
    )
    if click_pt is None:
        if _is_jitter_envelope_safe(
            slot.click_pt[0],
            slot.click_pt[1],
            radius_px=REWARD_SLOT_CLICK_SAFE_RADIUS_PX + 2.0,
            calibration=calibration,
        ):
            click_pt = slot.click_pt
        else:
            _LOGGER.info(
                "跳过位于禁区重叠范围内的未知奖励槽位点击 (slot=%s, bbox=%s)",
                slot.slot_index,
                slot.bbox,
            )
            return None

    cat = catalog or default_cargo_reward_catalog()
    safe_click(
        ctx,
        click_pt[0],
        click_pt[1],
        label=f"treasure_loot:inspect_reward_slot_{slot.slot_index}",
        safe_radius_px=REWARD_SLOT_CLICK_SAFE_RADIUS_PX,
        settle_s=settle_s,
    )
    after_frame: CapturedFrame = capture_frame(ctx)
    lines = ocr_roi(
        ctx,
        after_frame,
        ITEM_TOOLTIP_OCR_ROI,
        roi_name="loot_reward_tooltip",
    )
    found_value: str | None = None
    for ln in lines:
        txt = str(ln.text or "").strip()
        if not txt or "货轮" in txt or "占领" in txt or "前往" in txt:
            continue
        cand = cat.normalize(txt)
        if cand is not None:
            found_value = cand
            break

    # 点击安全空白区关闭物品说明浮层
    safe_click(
        ctx,
        REWARD_TOOLTIP_DISMISS_PT[0],
        REWARD_TOOLTIP_DISMISS_PT[1],
        label="treasure_loot:dismiss_reward_tooltip",
        settle_s=settle_s,
    )

    if found_value is not None and patch_bgr is not None:
        matcher.learn_template(found_value, patch_bgr)
    return found_value


@lru_cache(maxsize=1)
def get_default_reward_matcher() -> TreasureLootRewardMatcher:
    return TreasureLootRewardMatcher()
