"""基地主界面顶栏与 7 行基础原料零点击前置事实提供者（ADR-0014 / ADR-0039）。

职责边界：
- 归属基地业务域（`backend/engine/modules/island/`），单向依赖 `backend.engine.core.fact_store`、
  `backend.engine.shared.vision_io` 与基地基础原料解析模块 `backend.engine.modules.island.gather.materials`；
- 通过 `FactStore.register_provider(...)` 注入调度内核，彻底消除调度内核对基地模块的反向导入；
- 复用 `entry_gate` / `SafetyRuntime.last_clean_hud_frame` 干净帧按需零点击补齐 `hud.top_bar` 与 `hud.basic_materials`。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from backend.engine.core.contracts import FactProvision, FactScope
from backend.engine.core.fact_store import (
    BUILTIN_HUD_BASELINE_PROVIDER_ID,
    FACT_HUD_BASIC_MATERIALS,
    FACT_HUD_TOP_BAR,
    FactProvider,
    FactStore,
)
from backend.engine.modules.island.gather.materials import (
    RAW_MATERIAL_BAR_ROI,
    parse_basic_material_bar,
)
from backend.engine.pipeline_types import TopBarObservation
from backend.engine.shared.vision_io import (
    capture_frame,
    ocr_roi,
    raise_if_interrupted,
)
from backend.vision.ports import CapturedFrame, OcrLine

# 基准 894×1674 坐标系顶栏 ROI（零触碰 top_diamond_bar 等付费硬黑名单）
TOP_BAR_ROI: tuple[int, int, int, int] = (0, 88, 894, 235)


def parse_top_bar_lines(lines: list[OcrLine]) -> TopBarObservation:
    """从顶栏 OCR 文本行提取可观测等级、战力、钻石、金币与居民（兼容关键词文本与实机无汉字坐标分区）。"""
    level: int | None = None
    power_text = ""
    diamond_text = ""
    gold_text = ""
    residents_text = ""
    non_empty_lines = [line for line in lines if line.text.strip()]
    raw_texts = tuple(line.text.strip() for line in non_empty_lines)

    # 1. 优先保持对中文关键词 / LV 前缀格式的 100% 兼容
    for line in non_empty_lines:
        txt = line.text.strip()
        if level is None:
            lv_m = re.search(r"(?:LV\.?\s*(\d+)|(\d+)\s*级)", txt, flags=re.IGNORECASE)
            if lv_m:
                level = int(lv_m.group(1) or lv_m.group(2))
        if not residents_text and "居民" in txt:
            res_m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
            if res_m:
                residents_text = f"{int(res_m.group(1))}/{int(res_m.group(2))}"
        if not power_text and "战力" in txt:
            val_m = re.search(r"战力\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                power_text = val_m.group(1)
        if not diamond_text and "钻石" in txt:
            val_m = re.search(r"钻石\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                diamond_text = val_m.group(1)
        if not gold_text and "金币" in txt:
            val_m = re.search(r"金币\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                gold_text = val_m.group(1)

    # 2. 实机无汉字顶栏按相对 TOP_BAR_ROI=(0,88,894,235) 的局部 bbox 分区识别
    for line in non_empty_lines:
        if line.bbox == (0, 0, 0, 0):
            continue
        txt = line.text.strip()
        if any(kw in txt for kw in ("战力", "钻石", "金币", "居民", "级")) or re.search(
            r"LV\.?", txt, flags=re.IGNORECASE
        ):
            continue
        bx1, by1, bx2, _by2 = line.bbox
        cx = (bx1 + bx2) / 2.0 if bx2 > bx1 else float(bx1)
        if by1 < 70:
            if not residents_text:
                frac_m = re.match(r"^(\d+)\s*/\s*(\d+)$", txt)
                if frac_m:
                    residents_text = f"{int(frac_m.group(1))}/{int(frac_m.group(2))}"
                    continue
            if level is None and bx1 < 240 and re.match(r"^\d{1,3}$", txt):
                level = int(txt)
                continue
        else:
            num_m = re.match(r"^([0-9.,]+\s*[万亿kKmMbB]?)$", txt)
            if not num_m:
                continue
            cleaned_val = num_m.group(1).replace(" ", "")
            if not diamond_text and bx1 >= 310 and cx >= 310 and re.match(r"^[0-9.,]+$", cleaned_val):
                diamond_text = cleaned_val
            elif not gold_text and bx1 < 320:
                gold_text = cleaned_val

    return TopBarObservation(
        level=level,
        power_text=power_text,
        diamond_text=diamond_text,
        gold_text=gold_text,
        raw_lines=raw_texts,
        residents_text=residents_text,
    )


class HudBaselineFactProvider:
    """基地零点击主界面顶栏与 7 行基础原料水位观测提供者（复用干净 HUD 帧，严禁额外点击）。"""

    provider_id: str = BUILTIN_HUD_BASELINE_PROVIDER_ID
    provides: tuple[FactProvision, ...] = (
        FactProvision(
            fact_key=FACT_HUD_TOP_BAR,
            scope=FactScope.WAVE,
            description="主界面顶栏零点击观测（金币/电力/等级等）",
        ),
        FactProvision(
            fact_key=FACT_HUD_BASIC_MATERIALS,
            scope=FactScope.WAVE,
            description="主界面右侧 7 行基础原料水位零点击观测",
        ),
    )

    def provide(
        self,
        ctx: Any,
        *,
        hud_frame: CapturedFrame | None = None,
        fact_store: FactStore | None = None,
        force: bool = False,
    ) -> Mapping[str, Any] | None:
        _ = (fact_store, force)
        if ctx is None:
            return None

        resolved_frame = hud_frame
        if resolved_frame is None:
            resolved_frame = getattr(ctx, "last_clean_hud_frame", None)
        if resolved_frame is None:
            safety = getattr(ctx, "safety", None)
            if safety is not None:
                resolved_frame = getattr(safety, "last_clean_hud_frame", None)

        ports = getattr(ctx, "ports", None)
        if ports is None:
            return None

        raise_if_interrupted(ctx)
        active_frame = resolved_frame if resolved_frame is not None else capture_frame(ctx)

        top_lines = ocr_roi(ctx, active_frame, TOP_BAR_ROI, roi_name="top_bar")
        top_bar = parse_top_bar_lines(top_lines)

        ledger = getattr(ctx, "ledger", None)
        fallback_stock: dict[str, int] = dict(ledger.stock) if ledger is not None else {}

        bar_lines = ocr_roi(
            ctx, active_frame, RAW_MATERIAL_BAR_ROI, roi_name="basic_materials_bar"
        )
        cap_cache = getattr(ctx, "material_cap_cache", None)
        cached_caps = (
            cap_cache.get_caps(epoch=str(getattr(ctx, "epoch", "")))
            if cap_cache is not None
            else {}
        )
        statuses = parse_basic_material_bar(
            bar_lines,
            fallback_stock=fallback_stock,
            gatherable_gaps={},
            frame_bgr=active_frame.frame_bgr,
            cached_caps=cached_caps,
        )

        if ledger is not None:
            for mat_name, st in statuses.items():
                if st.owned is not None and hasattr(ledger, "observe_live_stock"):
                    ledger.observe_live_stock(mat_name, st.owned)
                if st.is_full and hasattr(ledger, "mark_stock_capped"):
                    ledger.mark_stock_capped(mat_name, is_raw_full=True)

        return {
            FACT_HUD_TOP_BAR: top_bar,
            FACT_HUD_BASIC_MATERIALS: dict(statuses),
        }


def sample_raw_owned_map(
    ctx: Any,
    frame: CapturedFrame | None,
) -> dict[str, int]:
    """零点击采样基地 7 行基础原料当前物理库存映射（供资源收集器与外海漂浮物共享复用）。"""
    if frame is None:
        return {}
    bar_lines = ocr_roi(
        ctx, frame, RAW_MATERIAL_BAR_ROI, roi_name="basic_materials_bar"
    )
    if not bar_lines:
        return {}
    cached_caps = ctx.material_cap_cache.get_caps(epoch=ctx.epoch)
    statuses = parse_basic_material_bar(
        bar_lines,
        frame_bgr=frame.frame_bgr,
        cached_caps=cached_caps,
    )
    return {
        mat: int(st.owned)
        for mat, st in statuses.items()
        if st.owned is not None
    }


def register_island_hud_fact_providers(fact_store: FactStore) -> FactStore:
    """向指定 `FactStore` 注入基地顶栏与基础原料零点击前置事实提供者。"""
    fact_store.register_provider(HudBaselineFactProvider())
    return fact_store


def build_island_hud_fact_store(
    *,
    day_key: str = "",
    epoch: str = "",
    clock_fn: Callable[[], int] | None = None,
    extra_providers: Iterable[FactProvider] = (),
) -> FactStore:
    """构造已注册基地主界面顶栏与基础原料提供者的 `FactStore`。"""
    store = FactStore(day_key=day_key, epoch=epoch, clock_fn=clock_fn)
    register_island_hud_fact_providers(store)
    store.register_providers(extra_providers)
    return store


__all__ = [
    "HudBaselineFactProvider",
    "TOP_BAR_ROI",
    "build_island_hud_fact_store",
    "parse_top_bar_lines",
    "register_island_hud_fact_providers",
    "sample_raw_owned_map",
]
