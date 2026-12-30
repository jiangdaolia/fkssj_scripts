"""联盟募兵玩法模块 `guild.order`（ADR-0006 / ADR-0007 / ADR-0009 / ADR-0014 / ADR-0027）。

职责：
- 暴露一等自治任务单元 `guild.order:recruit`（`demand_source="guild"`, `establishes_reservation=True`,
  `preemptible=True`, `finish_scope=FinishScope.DAILY`, `requires_facts=("island.factory:snapshot",)`）；
- 联盟大厅 / 城市列表（支持 3×3 网格动态定位推荐城）/ 推荐城市募兵弹窗强正交进场验真；
- 整行分数区 OCR 自适应 1/2/3/4+ 任意数量募兵槽位（不再依赖 4 张种子物品图标模板），
  配合中心核 `TM_CCOEFF_NORMED` 复核杜绝浅紫背景误匹配为「衣服」；
- 物理齐备且无高优禁耗品冲突时直接整单提交；存在未收录物品缺货时点击「募兵」唤起「所需产品不足」弹窗，
  复用 `_shortage_modal.py` 一屏按 179 词典解析 `<物品名>还需: <净缺口>` 并经 `VerifiedAnchorProof`
  安全关闭，按 ADR-0027 总需量口径写入 `ModuleDemandTable` 并进入 `waiting_schedule` 定时重检；
- 槽位分数读取失败或缺货弹窗解析失败一律返回 `degraded` 触发降级留证，绝不静默伪报「无单可交」；
- 多层弹窗自内向外幂等规范撤退（缺货弹窗 → 募兵弹窗 → 城市列表 → 联盟大厅回主界面）；
- 向「联盟」复合卡片仅贡献「联盟募兵」独立 section。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    DailyExhaustionEvidence,
    EligibilityView,
    EntryVerificationResult,
    FactRequirement,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)
from backend.engine.modules.island._fulfillment_helpers import (
    RED_BACK_PT,
    build_demand_recheck_waiting_draft,
    clear_consumer_demands,
    compute_consumer_forbidden_items,
    record_consumer_stock_spent,
    set_consumer_demands,
)
from backend.engine.modules.island._shortage_modal import (
    SHORTAGE_LIST_ROI,
    close_shortage_modal_verified,
    is_shortage_modal_open,
    parse_shortage_modal_deficits,
    save_unknown_item_crop_best_effort,
)
from backend.engine.modules.island._supply_helpers import live_now_ms
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    click_verified_modal_control,
    dismiss_shortage_modal_if_present,
    frame_mad as _frame_mad,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sync_daily_ledger_to_ctx as _sync_daily_ledger,
)
from backend.engine.pipeline_types import (
    GuildFulfillmentResult,
    GuildSlotSnapshot,
)
from backend.vision.calibration import crop_ref
from backend.vision.pipeline import (
    green_pixel_ratio,
    has_red_numerator,
    parse_fraction,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 联盟募兵专属 ROI 与点击坐标（基准 894×1674，严禁点击物品图标，100% 避开付费黑名单）
# ---------------------------------------------------------------------------

ALLIANCE_BOTTOM_TAB_PT: tuple[float, float] = (643.0, 1610.0)
ALLIANCE_CITIES_ENTRY_PT: tuple[float, float] = (290.0, 480.0)
ALLIANCE_CITIES_CLOSE_X_PT: tuple[float, float] = (826.0, 334.0)
ALLIANCE_CITIES_TITLE_ROI: tuple[int, int, int, int] = (200, 300, 700, 420)
ALLIANCE_REC_CITY_CARD_PT: tuple[float, float] = (185.0, 550.0)
ALLIANCE_REC_BADGE_ROI: tuple[int, int, int, int] = (55, 570, 115, 630)
# 联盟城市列表可见 3×3 城市卡片坐标与左侧推荐绿标 ROI（首项固定对齐左上推荐首格）
ALLIANCE_CITY_GRID_CELLS: tuple[tuple[tuple[float, float], tuple[int, int, int, int]], ...] = (
    ((185.0, 550.0), (55, 570, 115, 630)),
    ((447.0, 550.0), (323, 570, 383, 630)),
    ((710.0, 550.0), (591, 570, 651, 630)),
    ((185.0, 870.0), (55, 890, 115, 950)),
    ((447.0, 870.0), (323, 890, 383, 950)),
    ((710.0, 870.0), (591, 890, 651, 950)),
    ((185.0, 1190.0), (55, 1210, 115, 1270)),
    ((447.0, 1190.0), (323, 1210, 383, 1270)),
    ((710.0, 1190.0), (591, 1210, 651, 1270)),
)
GUILD_DEMAND_HEADER_ROI: tuple[int, int, int, int] = (70, 900, 830, 960)
GUILD_FRACTION_ROW_ROI: tuple[int, int, int, int] = (70, 1070, 825, 1140)
GUILD_SUBMIT_BTN_ROI: tuple[int, int, int, int] = (300, 1315, 595, 1425)
GUILD_SLOT_XS: tuple[int, int, int] = (256, 447, 634)
GUILD_ICON_CY = 1020
# 落在蓝色「募兵」按钮下半区（y=1380，安全半径 6px -> y>=1374），严格避开 shortage_modal_buy_diamond (y2=1350)
GUILD_SUBMIT_BTN_PT: tuple[float, float] = (447.0, 1380.0)
GUILD_TEMPLATE_CCOEFF_MIN: float = 0.45

FACT_FACTORY_SNAPSHOT: str = "island.factory:snapshot"
DEFAULT_GUILD_DAILY_LIMIT = 5

_FRACTION_TOKEN_RE = re.compile(r"(\d[\d,，]*)\s*[/／]\s*(\d[\d,，]*)")


def _dismiss_shortage_modal(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    label: str = "task:guild:shortage_modal_close",
) -> bool:
    return dismiss_shortage_modal_if_present(ctx, frame, label=label)


def _resolve_guild_settings(view_or_ctx: Any) -> dict[str, Any]:
    proj = getattr(view_or_ctx, "projection", None)
    if proj is not None and getattr(proj, "guild_recruitment", None) is not None:
        gr = proj.guild_recruitment
        return {
            "enabled": bool(gr.enabled),
            "effective_daily_limit": max(1, int(gr.effective_daily_limit)),
            "require_recommended_city": bool(gr.require_recommended_city),
            "decompose_shortage_to_factory": bool(gr.decompose_shortage_to_factory),
            "shortage_action": str(gr.shortage_action),
        }
    gcfg = view_or_ctx.get_config_slice("guild")
    if not isinstance(gcfg, Mapping):
        return {
            "enabled": False,
            "effective_daily_limit": DEFAULT_GUILD_DAILY_LIMIT,
            "require_recommended_city": True,
            "decompose_shortage_to_factory": True,
            "shortage_action": "produce",
        }
    enabled = bool(gcfg.get("enabled", False)) and bool(gcfg.get("order", False))
    try:
        raw_lim = int(gcfg.get("orderDailyLimit", 0) or 0)
    except (TypeError, ValueError):
        raw_lim = 0
    eff_lim = raw_lim if raw_lim > 0 else DEFAULT_GUILD_DAILY_LIMIT
    shortage_action = str(gcfg.get("orderShortage") or "produce").strip()
    return {
        "enabled": enabled,
        "effective_daily_limit": max(1, eff_lim),
        "require_recommended_city": bool(gcfg.get("orderRecommendedOnly", True)),
        "decompose_shortage_to_factory": shortage_action != "aid",
        "shortage_action": shortage_action,
    }


def _identify_verified_guild_item(
    ports: Any,
    frame_bgr: np.ndarray,
    icon_roi: tuple[int, int, int, int],
) -> str | None:
    """尽力匹配募兵槽位图标，并用中心 70% 核 `TM_CCOEFF_NORMED >= 0.45` 复核防误匹配。

    杜绝浅紫色募兵卡片背景被 `TM_SQDIFF_NORMED` 误判为「衣服」；模板库未收录的物品安全返回 `None`。
    """
    vision = getattr(ports, "vision", None)
    if vision is None:
        return None
    match = vision.identify_item_in_roi(frame_bgr, icon_roi, panel="guild")
    if match is None or not getattr(match, "matched", True) or not match.item_name:
        return None
    store = getattr(vision, "template_store", None)
    if store is None or not hasattr(store, "get_item_template"):
        return match.item_name
    try:
        tpl_entry = store.get_item_template(match.item_name)
    except Exception:
        return match.item_name
    tpl_bgr = getattr(tpl_entry, "image_bgr", None)
    if tpl_bgr is None or tpl_bgr.size == 0 or tpl_bgr.ndim != 3:
        return match.item_name
    th, tw = tpl_bgr.shape[:2]
    my, mx = int(round(th * 0.15)), int(round(tw * 0.15))
    core = tpl_bgr[my : th - my, mx : tw - mx]
    if core.size == 0:
        return match.item_name
    scale = float(getattr(match, "scale", 0.85) or 0.85)
    sw = max(4, int(round(core.shape[1] * scale)))
    sh = max(4, int(round(core.shape[0] * scale)))
    roi_bgr = crop_ref(frame_bgr, *icon_roi)
    if roi_bgr is None or roi_bgr.shape[0] < sh or roi_bgr.shape[1] < sw:
        return None
    scaled_core = cv2.resize(core, (sw, sh), interpolation=cv2.INTER_AREA)
    res = cv2.matchTemplate(roi_bgr, scaled_core, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(res)
    if not np.isfinite(float(max_val)) or float(max_val) < GUILD_TEMPLATE_CCOEFF_MIN:
        return None
    return match.item_name


def _read_guild_slots(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
) -> list[GuildSlotSnapshot]:
    """自适应读取联盟募兵 1/2/3/4+ 任意数量槽位的 `<拥有>/<需求>`、红字缺货态与尽力图标名。

    优先单次整行 OCR `GUILD_FRACTION_ROW_ROI`（不受槽位个数与间距变化影响）；
    若离线旧单测未注册 `guild_fraction_row`，自动回退 `guild_slot_0..2` 兼容路径。
    """
    ports = require_ports(ctx)
    row_lines = ocr_roi(
        ctx, frame, GUILD_FRACTION_ROW_ROI, roi_name="guild_fraction_row"
    )
    row_tokens: list[tuple[float, tuple[int, int, int, int], int, int]] = []
    rx1, ry1, rx2, ry2 = GUILD_FRACTION_ROW_ROI
    for line_idx, line in enumerate(row_lines):
        text = line.text or ""
        matches = list(_FRACTION_TOKEN_RE.finditer(text))
        if not matches:
            continue
        bbox = line.bbox
        if bbox is not None and len(matches) == 1:
            abs_x1 = max(rx1, rx1 + int(bbox[0]))
            abs_y1 = max(ry1, ry1 + int(bbox[1]))
            abs_x2 = min(rx2, rx1 + int(bbox[2]))
            abs_y2 = min(ry2, ry1 + int(bbox[3]))
            if abs_x2 <= abs_x1:
                abs_x1, abs_x2 = rx1, rx2
            if abs_y2 <= abs_y1:
                abs_y1, abs_y2 = ry1, ry2
            x_center_ref = (float(abs_x1) + float(abs_x2)) / 2.0
            row_tokens.append(
                (
                    x_center_ref,
                    (abs_x1, abs_y1, abs_x2, abs_y2),
                    int(matches[0].group(1).replace(",", "").replace("，", "")),
                    int(matches[0].group(2).replace(",", "").replace("，", "")),
                )
            )
        else:
            line_x1 = rx1 + int(bbox[0]) if bbox is not None else rx1
            line_x2 = rx1 + int(bbox[2]) if bbox is not None else rx2
            line_y1 = max(ry1, ry1 + int(bbox[1])) if bbox is not None else ry1
            line_y2 = min(ry2, ry1 + int(bbox[3])) if bbox is not None else ry2
            span_w = max(1.0, float(line_x2 - line_x1))
            seg_w = span_w / float(len(matches))
            for m_idx, m in enumerate(matches):
                seg_x1 = int(round(line_x1 + m_idx * seg_w))
                seg_x2 = int(round(line_x1 + (m_idx + 1) * seg_w))
                x_center_ref = (float(seg_x1) + float(seg_x2)) / 2.0
                row_tokens.append(
                    (
                        x_center_ref + line_idx * 0.01,
                        (max(rx1, seg_x1), line_y1, min(rx2, max(seg_x1 + 1, seg_x2)), line_y2),
                        int(m.group(1).replace(",", "").replace("，", "")),
                        int(m.group(2).replace(",", "").replace("，", "")),
                    )
                )

    if row_tokens:
        row_tokens.sort(key=lambda item: item[0])
        slots: list[GuildSlotSnapshot] = []
        for idx, (cx_ref, abs_box, owned, need) in enumerate(row_tokens):
            sx = int(round(max(70.0, min(824.0, cx_ref))))
            icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
            item_name = _identify_verified_guild_item(ports, frame.frame_bgr, icon_roi)
            red = has_red_numerator(crop_ref(frame.frame_bgr, *abs_box))
            sufficient = bool(need > 0 and owned >= need and not red)
            slots.append(
                GuildSlotSnapshot(
                    slot_index=idx,
                    item_name=item_name,
                    owned=owned,
                    need=need,
                    sufficient=sufficient,
                    red_numerator=red,
                )
            )
        return slots

    # 兼容回退路径：离线旧单测仅注册 guild_slot_0..2
    fallback_slots: list[GuildSlotSnapshot] = []
    for idx, sx in enumerate(GUILD_SLOT_XS):
        icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
        item_name = _identify_verified_guild_item(ports, frame.frame_bgr, icon_roi)
        frac_roi_box = (sx - 65, 1075, sx + 65, 1135)
        frac_lines = ocr_roi(ctx, frame, frac_roi_box, roi_name=f"guild_slot_{idx}")
        frac = parse_fraction("".join(line.text for line in frac_lines))
        red = has_red_numerator(crop_ref(frame.frame_bgr, *frac_roi_box))
        owned = frac[0] if frac is not None else None
        need = frac[1] if frac is not None else None
        sufficient = bool(
            owned is not None
            and need is not None
            and need > 0
            and owned >= need
            and not red
        )
        fallback_slots.append(
            GuildSlotSnapshot(
                slot_index=idx,
                item_name=item_name,
                owned=owned,
                need=need,
                sufficient=sufficient,
                red_numerator=red,
            )
        )
    return fallback_slots


def _find_recommended_city(
    ctx: TaskExecutionContext | CycleContext,
    cities_frame: CapturedFrame,
) -> tuple[bool, tuple[float, float], str]:
    """扫描联盟城市列表可见 3×3 网格，定位带推荐绿标/「推荐」字样的城市卡片坐标。"""
    first_card_pt, first_badge_roi = ALLIANCE_CITY_GRID_CELLS[0]
    first_crop = crop_ref(cities_frame.frame_bgr, *first_badge_roi)
    badge_ocr = "".join(
        line.text
        for line in ocr_roi(
            ctx, cities_frame, first_badge_roi, roi_name="guild_recommended_badge"
        )
    )
    if (green_pixel_ratio(first_crop) > 0.10) or ("推荐" in badge_ocr):
        return True, first_card_pt, badge_ocr

    for card_pt, badge_roi in ALLIANCE_CITY_GRID_CELLS[1:]:
        cell_crop = crop_ref(cities_frame.frame_bgr, *badge_roi)
        if green_pixel_ratio(cell_crop) > 0.10:
            return True, card_pt, badge_ocr

    return False, first_card_pt, badge_ocr


def _build_guild_modal_table_demands(
    ctx: TaskExecutionContext | CycleContext,
    deficits: Mapping[str, int],
) -> dict[str, int]:
    """将「所需产品不足」弹窗净缺口转为 ADR-0027 模块需求表总需量口径（与贸易/居民一致）。"""
    stock_map = ctx.ledger.stock if ctx.ledger is not None else {}
    totals: dict[str, int] = {}
    for raw_item, raw_def in deficits.items():
        item = str(raw_item or "").strip()
        deficit_qty = max(0, int(raw_def))
        if not item or deficit_qty <= 0:
            continue
        known_stock = max(0, int(stock_map.get(item, 0) or 0))
        totals[item] = known_stock + deficit_qty if known_stock > 0 else deficit_qty
    return totals


def _parse_and_close_shortage_modal(
    ctx: TaskExecutionContext | CycleContext,
    modal_frame: CapturedFrame,
    *,
    close_label: str,
) -> tuple[dict[str, int], list[str], bool]:
    """解析「所需产品不足」弹窗全部缺口官方物品名并安全关闭弹窗。"""
    list_lines = ocr_roi(
        ctx, modal_frame, SHORTAGE_LIST_ROI, roi_name="guild_shortage_list"
    )
    deficits, invalid_entries = parse_shortage_modal_deficits(list_lines)
    closed = close_shortage_modal_verified(ctx, modal_frame, label=close_label)
    if not closed:
        closed = _dismiss_shortage_modal(ctx, modal_frame, label=close_label)
    if not deficits and invalid_entries:
        save_unknown_item_crop_best_effort(
            modal_frame.frame_bgr,
            SHORTAGE_LIST_ROI,
            tag="guild_shortage",
        )
    return deficits, invalid_entries, closed


def _slots_signature(slots: list[GuildSlotSnapshot]) -> tuple[tuple[str | None, int | None, int | None], ...]:
    return tuple((s.item_name, s.owned, s.need) for s in slots)


class GuildOrderRecruitTask(BaseAutonomousTask):
    """联盟募兵（推荐城市优先）一等自治任务单元（`guild.order:recruit`）。"""

    descriptor = TaskDescriptor(
        task_id="guild.order:recruit",
        display_name="联盟募兵",
        role=TaskRole.CONSUMER,
        default_tier=PriorityTier.P1,
        default_order=20,
        finish_scope=FinishScope.DAILY,
        demand_source="guild",
        establishes_reservation=True,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("guild", "enabled"),
            ("guild", "order"),
            ("guild", "orderDailyLimit"),
            ("guild", "orderShortage"),
            ("guild", "orderRecommendedOnly"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=(
            "guild.enabled",
            "guild.order",
            "guild.orderDailyLimit",
            "guild.orderShortage",
        ),
        requires_facts=(
            FactRequirement(
                fact_key=FACT_FACTORY_SNAPSHOT,
                hard=True,
                description="需要工厂库存快照以同步最新实机库存基线",
            ),
            FactRequirement(
                fact_key="island.basic:fixed_reduction",
                hard=False,
                description="软依赖当日固定减时校准（用于秒产与长耗时缺口分账，已校准/未注册不阻塞）",
            ),
            FactRequirement(
                fact_key="island.building:collector",
                hard=False,
                description="软依赖资源收集器（若开启则先收取被动原料，关闭/降级不阻塞）",
            ),
        ),
    )

    def __init__(self, *, module_id: str = "guild.order") -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        gr = _resolve_guild_settings(view)
        if not gr["enabled"]:
            return TaskEligibility.disabled("网页配置开关未开启")
        completed_today = int(view.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        if completed_today >= gr["effective_daily_limit"]:
            return TaskEligibility.finished_daily("今日联盟募兵已达上限")
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)
        gr = _resolve_guild_settings(ctx)

        safe_click(
            ctx,
            ALLIANCE_BOTTOM_TAB_PT[0],
            ALLIANCE_BOTTOM_TAB_PT[1],
            label="task:guild:open_alliance",
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            ALLIANCE_CITIES_ENTRY_PT[0],
            ALLIANCE_CITIES_ENTRY_PT[1],
            label="task:guild:open_cities",
            settle_s=wait_s,
        )
        cities_frame = capture_frame(ctx)

        if _is_clean_hud(ctx, cities_frame):
            return EntryVerificationResult.failed(
                "联盟城市列表未打开（点击入口后仍停留在主界面）",
                target_name="联盟城市列表",
                frame_id=cities_frame.frame_id,
            )

        cities_anchors: list[str] = []
        for aname in ("red_back_btn", "modal_close_x"):
            if _match_anchor(ctx, cities_frame, aname):
                cities_anchors.append(aname)

        has_recommended, rec_city_pt, badge_ocr = _find_recommended_city(
            ctx, cities_frame
        )

        cities_title_lines = ocr_roi(
            ctx, cities_frame, ALLIANCE_CITIES_TITLE_ROI, roi_name="guild_cities_title"
        )
        cities_title = " ".join(line.text.strip() for line in cities_title_lines if line.text.strip())
        cities_title_ok = any(kw in cities_title for kw in ("联盟", "城市", "募兵", "推荐"))

        if not cities_anchors and not has_recommended and not cities_title_ok:
            return EntryVerificationResult.failed(
                "联盟大厅/城市列表未通过正交进场验真",
                target_name="联盟城市列表",
                ocr_summary=cities_title or badge_ocr,
                frame_id=cities_frame.frame_id,
            )

        if not has_recommended and gr["require_recommended_city"]:
            return EntryVerificationResult.ok(
                target_name="联盟城市列表（无推荐城）",
                matched_anchors=tuple(cities_anchors),
                ocr_summary=cities_title or "no_recommended_city",
                frame_id=cities_frame.frame_id,
                panel_session={
                    "has_recommended": False,
                    "no_recommended_skip": True,
                    "cities_frame": cities_frame,
                },
            )

        safe_click(
            ctx,
            rec_city_pt[0],
            rec_city_pt[1],
            label="task:guild:open_recommended_city",
            settle_s=wait_s,
        )
        recruit_frame = capture_frame(ctx)
        if _is_clean_hud(ctx, recruit_frame):
            return EntryVerificationResult.failed(
                "推荐城市募兵弹窗未打开（仍停留在主界面）",
                target_name="联盟募兵弹窗",
                frame_id=recruit_frame.frame_id,
            )

        recruit_anchors: list[str] = []
        for aname in ("red_back_btn", "modal_close_x"):
            if _match_anchor(ctx, recruit_frame, aname):
                recruit_anchors.append(aname)

        header_lines = ocr_roi(
            ctx, recruit_frame, GUILD_DEMAND_HEADER_ROI, roi_name="guild_demand_header"
        )
        header_text = " ".join(line.text.strip() for line in header_lines if line.text.strip())
        btn_lines = ocr_roi(
            ctx, recruit_frame, GUILD_SUBMIT_BTN_ROI, roi_name="guild_submit_btn"
        )
        btn_text = " ".join(line.text.strip() for line in btn_lines if line.text.strip())
        recruit_text_ok = any(
            kw in header_text for kw in ("物资需求", "刷新", "需求")
        ) or ("募兵" in btn_text)

        probed_slots = _read_guild_slots(ctx, recruit_frame)
        any_valid_fraction = any(
            (s.owned is not None and s.need is not None and s.need > 0)
            for s in probed_slots
        )
        any_slot_signal = any(
            (s.item_name is not None or s.owned is not None or s.need is not None)
            for s in probed_slots
        )
        if not any_valid_fraction and not recruit_text_ok and not any_slot_signal:
            return EntryVerificationResult.failed(
                "推荐城市募兵弹窗未识别到有效槽位分数或募兵标识，正交验真失败",
                target_name="联盟募兵弹窗",
                ocr_summary=header_text or btn_text,
                frame_id=recruit_frame.frame_id,
            )

        return EntryVerificationResult.ok(
            target_name="联盟募兵弹窗",
            matched_anchors=tuple(recruit_anchors),
            ocr_summary=f"slots_detected={sum(1 for s in probed_slots if s.need or s.item_name)}",
            frame_id=recruit_frame.frame_id,
            panel_session={
                "has_recommended": has_recommended,
                "no_recommended_skip": False,
                "recruit_frame": recruit_frame,
                "probed_slots": probed_slots,
            },
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        task_id = self.descriptor.task_id
        wait_s = _settle_s(ctx)
        gr = _resolve_guild_settings(ctx)

        now_ms = live_now_ms(ctx)
        if ctx.sink is not None:
            persisted_ledger = await ctx.sink.get_daily_ledger(ctx.account_id, now_ms=now_ms)
            _sync_daily_ledger(ctx, persisted_ledger)
        completed_today = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)

        if completed_today >= gr["effective_daily_limit"]:
            res_limit = GuildFulfillmentResult(
                enabled=True,
                skipped_reason="guild_daily_limit_reached",
                orders_completed_today=completed_today,
                effective_daily_limit=gr["effective_daily_limit"],
            )
            ctx.set_module_output(self._module_id, res_limit)
            clear_consumer_demands(ctx, task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="今日联盟募兵台账已达上限",
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="guild_daily_limit_reached",
                    current_count=completed_today,
                    daily_cap=gr["effective_daily_limit"],
                    verified_on_target=True,
                    source="daily_ledger",
                ),
            )

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        has_recommended = bool(ps.get("has_recommended", True))
        if ps.get("no_recommended_skip"):
            res_no_rec = GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=False,
                skipped_reason="guild_no_recommended_city",
                orders_completed_today=completed_today,
                effective_daily_limit=gr["effective_daily_limit"],
            )
            ctx.set_module_output(self._module_id, res_no_rec)
            clear_consumer_demands(ctx, task_id)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="当前联盟城市列表无推荐城市",
            )

        current_frame: CapturedFrame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        shortage_dismissed = 1 if _dismiss_shortage_modal(ctx, current_frame) else 0
        cached_slots: list[GuildSlotSnapshot] | None = (
            list(ps["probed_slots"])
            if (shortage_dismissed == 0 and isinstance(ps.get("probed_slots"), list))
            else None
        )

        submitted_in_visit = 0
        latest_slots: list[GuildSlotSnapshot] = []
        pending_needed_totals: dict[str, int] = {}
        action_evidences: list[ActionEvidence] = []
        hit_daily_limit = False
        yielded_stop = False
        wait_recheck_without_demands = False
        shortage_blocked_by_aid = False
        parse_failure_reason = ""
        preempted_now = False
        no_change_attempts = 0

        forbidden_items = compute_consumer_forbidden_items(
            ctx,
            demand_source="guild",
            source_id=task_id,
        )

        max_in_panel_rounds = max(1, gr["effective_daily_limit"] - completed_today + 1)
        for _round_idx in range(max_in_panel_rounds):
            raise_if_interrupted(ctx)
            slots = cached_slots if cached_slots is not None else _read_guild_slots(ctx, current_frame)
            cached_slots = None
            for s in slots:
                if s.item_name and s.owned is not None:
                    ctx.observe_live_stock(s.item_name, s.owned)
            latest_slots = slots

            valid_fraction_slots = [
                s
                for s in slots
                if s.owned is not None and s.need is not None and s.need > 0
            ]
            if not slots or len(valid_fraction_slots) != len(slots):
                parse_failure_reason = "联盟募兵槽位分数读取失败，未识别到有效需求行"
                pending_needed_totals = {}
                break

            known_needed_totals: dict[str, int] = {}
            all_items_identified = True
            for s in slots:
                if s.item_name and s.need is not None and s.need > 0:
                    known_needed_totals[s.item_name] = (
                        known_needed_totals.get(s.item_name, 0) + s.need
                    )
                else:
                    all_items_identified = False

            all_physically_ok = all(s.sufficient for s in slots)
            yielded_by_higher_priority = bool(forbidden_items) and (
                any(it in forbidden_items for it in known_needed_totals)
                or (not all_items_identified)
            )

            if (
                all_physically_ok
                and not yielded_by_higher_priority
                and completed_today < gr["effective_daily_limit"]
            ):
                before_sig = _slots_signature(slots)
                before_frame = current_frame
                safe_click(
                    ctx,
                    GUILD_SUBMIT_BTN_PT[0],
                    GUILD_SUBMIT_BTN_PT[1],
                    label="task:guild:submit_recruit",
                    safe_radius_px=6.0,
                    settle_s=wait_s,
                )
                post_frame = capture_frame(ctx)
                current_frame = post_frame
                if is_shortage_modal_open(ctx, post_frame):
                    if all_items_identified:
                        if _dismiss_shortage_modal(ctx, post_frame):
                            shortage_dismissed += 1
                        pending_needed_totals = dict(known_needed_totals)
                    else:
                        deficits, invalid_entries, closed = _parse_and_close_shortage_modal(
                            ctx,
                            post_frame,
                            close_label="task:guild:shortage_modal_close",
                        )
                        if closed:
                            shortage_dismissed += 1
                        modal_totals = _build_guild_modal_table_demands(ctx, deficits)
                        if modal_totals:
                            pending_needed_totals = modal_totals
                        elif gr["decompose_shortage_to_factory"]:
                            parse_failure_reason = (
                                "联盟募兵「所需产品不足」弹窗未解析出有效官方物品名"
                                + (f"（异常项={invalid_entries[:3]}）" if invalid_entries else "")
                            )
                        else:
                            shortage_blocked_by_aid = True
                            wait_recheck_without_demands = True
                    break

                # 正交状态跃迁验证：提交后库存扣减/槽位刷新变化 或 画面发生显著变化
                after_slots = _read_guild_slots(ctx, post_frame)
                after_sig = _slots_signature(after_slots)
                submit_mad = _frame_mad(before_frame.frame_bgr, post_frame.frame_bgr)
                transition_verified = bool(after_sig != before_sig or submit_mad >= 3.0)

                if not transition_verified:
                    no_change_attempts += 1
                    cached_slots = after_slots
                    if no_change_attempts >= 3:
                        break
                    continue

                for it, qty in known_needed_totals.items():
                    record_consumer_stock_spent(ctx, "guild", it, qty)
                completed_today += 1
                submitted_in_visit += 1
                if ctx.sink is not None:
                    await ctx.sink.increment_guild_orders_completed(
                        ctx.account_id,
                        1,
                        now_ms=live_now_ms(ctx),
                    )
                updated_dl = dict(ctx.daily_ledger)
                updated_dl["guildOrdersCompleted"] = completed_today
                _sync_daily_ledger(ctx, updated_dl)

                action_evidences.append(
                    ActionEvidence(
                        kind="guild_order_submitted",
                        summary=f"联盟募兵提交第 {completed_today}/{gr['effective_daily_limit']} 单",
                        before=before_sig,
                        after=after_sig,
                        delta=1,
                        verified=True,
                        frame_id=post_frame.frame_id,
                    )
                )

                if completed_today >= gr["effective_daily_limit"]:
                    hit_daily_limit = True
                    pending_needed_totals = {}
                    break

                # 单次提交落账后安全检查点：响应高优跨档软抢占
                if ctx.should_preempt():
                    preempted_now = True
                    break

                # 复用已读取的下一单槽位，避免重复识别
                cached_slots = after_slots
                continue

            if yielded_by_higher_priority:
                yielded_stop = True
                if all_items_identified:
                    pending_needed_totals = dict(known_needed_totals)
                elif (not all_physically_ok) and gr["decompose_shortage_to_factory"]:
                    # 高优礼让且物理缺货时，同样可经缺货弹窗补齐缺口登记
                    safe_click(
                        ctx,
                        GUILD_SUBMIT_BTN_PT[0],
                        GUILD_SUBMIT_BTN_PT[1],
                        label="task:guild:open_shortage_modal",
                        safe_radius_px=6.0,
                        settle_s=wait_s,
                    )
                    modal_frame = capture_frame(ctx)
                    current_frame = modal_frame
                    if is_shortage_modal_open(ctx, modal_frame):
                        deficits, _inv, closed = _parse_and_close_shortage_modal(
                            ctx,
                            modal_frame,
                            close_label="task:guild:shortage_modal_close",
                        )
                        if closed:
                            shortage_dismissed += 1
                        pending_needed_totals = _build_guild_modal_table_demands(ctx, deficits)
                    if not pending_needed_totals:
                        wait_recheck_without_demands = True
                else:
                    wait_recheck_without_demands = True
                break

            # 物理缺货路径：全部图标已知则零点击直接写表；存在未知图标时走「所需产品不足」弹窗一屏 179 词典读缺口
            if all_items_identified:
                pending_needed_totals = dict(known_needed_totals)
                break

            if not gr["decompose_shortage_to_factory"]:
                shortage_blocked_by_aid = True
                wait_recheck_without_demands = True
                break

            before_sig = _slots_signature(slots)
            before_frame = current_frame
            safe_click(
                ctx,
                GUILD_SUBMIT_BTN_PT[0],
                GUILD_SUBMIT_BTN_PT[1],
                label="task:guild:open_shortage_modal",
                safe_radius_px=6.0,
                settle_s=wait_s,
            )
            modal_frame = capture_frame(ctx)
            current_frame = modal_frame
            if is_shortage_modal_open(ctx, modal_frame):
                deficits, invalid_entries, closed = _parse_and_close_shortage_modal(
                    ctx,
                    modal_frame,
                    close_label="task:guild:shortage_modal_close",
                )
                if closed:
                    shortage_dismissed += 1
                modal_totals = _build_guild_modal_table_demands(ctx, deficits)
                if modal_totals:
                    pending_needed_totals = modal_totals
                else:
                    parse_failure_reason = (
                        "联盟募兵「所需产品不足」弹窗未解析出有效官方物品名"
                        + (f"（异常项={invalid_entries[:3]}）" if invalid_entries else "")
                    )
                break

            # 若误判缺货实际已整单提交，则按正向跃迁补记账；否则明确失败降级留证
            after_slots = _read_guild_slots(ctx, modal_frame)
            after_sig = _slots_signature(after_slots)
            submit_mad = _frame_mad(before_frame.frame_bgr, modal_frame.frame_bgr)
            if after_sig != before_sig or submit_mad >= 3.0:
                for it, qty in known_needed_totals.items():
                    record_consumer_stock_spent(ctx, "guild", it, qty)
                completed_today += 1
                submitted_in_visit += 1
                if ctx.sink is not None:
                    await ctx.sink.increment_guild_orders_completed(
                        ctx.account_id,
                        1,
                        now_ms=live_now_ms(ctx),
                    )
                updated_dl = dict(ctx.daily_ledger)
                updated_dl["guildOrdersCompleted"] = completed_today
                _sync_daily_ledger(ctx, updated_dl)
                action_evidences.append(
                    ActionEvidence(
                        kind="guild_order_submitted",
                        summary=f"联盟募兵提交第 {completed_today}/{gr['effective_daily_limit']} 单",
                        before=before_sig,
                        after=after_sig,
                        delta=1,
                        verified=True,
                        frame_id=modal_frame.frame_id,
                    )
                )
                if completed_today >= gr["effective_daily_limit"]:
                    hit_daily_limit = True
                    pending_needed_totals = {}
                    break
                if ctx.should_preempt():
                    preempted_now = True
                    break
                cached_slots = after_slots
                continue

            parse_failure_reason = "联盟募兵缺货点击后未弹出「所需产品不足」弹窗"
            break

        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}

        if (
            preempted_now
            or hit_daily_limit
            or parse_failure_reason
            or not pending_needed_totals
        ):
            if not preempted_now:
                clear_consumer_demands(ctx, task_id)
        else:
            unmet_demands = dict(pending_needed_totals)
            if not gr["decompose_shortage_to_factory"]:
                shortage_blocked_by_aid = True
                clear_consumer_demands(ctx, task_id)
            else:
                set_consumer_demands(
                    ctx,
                    task_id,
                    pending_needed_totals,
                    demand_source="guild",
                )

        skipped_reason = ""
        if hit_daily_limit:
            skipped_reason = "guild_daily_limit_reached"

        prev_res: GuildFulfillmentResult | None = ctx.get_module_output(self._module_id)
        ever_submitted = bool(
            submitted_in_visit > 0 or (prev_res is not None and prev_res.submitted_now)
        )
        ctx.set_module_output(
            self._module_id,
            GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=has_recommended,
                skipped_reason=skipped_reason,
                submitted_now=ever_submitted,
                orders_completed_today=completed_today,
                effective_daily_limit=gr["effective_daily_limit"],
                slots=tuple(latest_slots),
                unmet_demands=unmet_demands,
                reserved_inventory=reserved_inventory,
                shortage_blocked_by_aid=shortage_blocked_by_aid,
                shortage_modal_dismissed=shortage_dismissed,
            ),
        )

        made_progress = submitted_in_visit > 0
        task_event = (
            TaskEventContribution(
                module="联盟",
                title="联盟募兵提交完成",
                desc=f"联盟募兵提交 {submitted_in_visit} 次（今日累计 {completed_today}/{gr['effective_daily_limit']}）",
                status="success",
                meta={
                    "guildSubmittedCount": submitted_in_visit,
                    "guildOrdersCompletedToday": completed_today,
                },
            )
            if made_progress
            else None
        )

        if preempted_now:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                resume_context={"completed_today": completed_today},
                event=task_event,
            )

        if hit_daily_limit:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.DAILY,
                claimed_made_progress=made_progress,
                action_evidences=tuple(action_evidences),
                daily_exhaustion=DailyExhaustionEvidence(
                    kind="guild_daily_limit_reached",
                    observed_text=f"今日联盟募兵 {completed_today}/{gr['effective_daily_limit']}",
                    current_count=completed_today,
                    daily_cap=gr["effective_daily_limit"],
                    verified_on_target=entry.verified,
                    source="ui",
                ),
                event=task_event,
            )

        if parse_failure_reason and not made_progress:
            return TaskExecutionDraft.degraded(
                parse_failure_reason,
                claimed_made_progress=False,
                action_evidences=tuple(action_evidences),
                event=task_event,
            )

        if pending_needed_totals or wait_recheck_without_demands:
            return build_demand_recheck_waiting_draft(
                ctx,
                yielded=yielded_stop,
                wrote_demand_table=bool(pending_needed_totals and gr["decompose_shortage_to_factory"]),
                claimed_made_progress=made_progress,
                action_evidences=action_evidences,
                event=task_event,
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=made_progress,
            action_evidences=tuple(action_evidences),
            verified_noop=(not made_progress and no_change_attempts == 0 and not parse_failure_reason),
            verified_noop_reason=(
                "当前无可提交募兵订单" if not made_progress and no_change_attempts == 0 else ""
            ),
            unmet_goal_without_progress=(not made_progress and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= 3),
            event=task_event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        if ctx.ports is None:
            return
        wait_s = _settle_s(ctx)
        # 自内向外多层弹窗幂等撤退：缺货弹窗 → 募兵弹窗 ✕ → 城市列表 ✕ → 联盟大厅红返回
        for step_idx in range(6):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            if _dismiss_shortage_modal(ctx, frame, label=f"task:guild:withdraw_shortage_{step_idx}"):
                continue
            if _match_anchor(ctx, frame, "modal_close_x"):
                closed = click_verified_modal_control(
                    ctx,
                    frame,
                    anchor_name="modal_close_x",
                    expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                    panel_verified=True,
                    label=f"task:guild:close_recruit_{step_idx}" if step_idx > 0 else "task:guild:close_recruit",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                if closed:
                    continue
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"task:guild:exit_alliance_{step_idx}" if step_idx > 0 else "task:guild:exit_alliance",
                settle_s=wait_s,
            )


class GuildOrderModule(BaseGameplayModule):
    """联盟募兵（推荐城市优先）消费履约薄宿主模块。"""

    descriptor = ModuleDescriptor(
        module_id="guild.order",
        domain="guild",
        target_card="联盟",
        priority=20,
        demand_source="guild",
        establishes_reservation=True,
    )
    tasks = (GuildOrderRecruitTask.descriptor,)

    def __init__(self) -> None:
        self._recruit_unit = GuildOrderRecruitTask(module_id=self.descriptor.module_id)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return (self._recruit_unit,)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        """向「联盟」复合卡片仅贡献「联盟募兵」独立 section（经 CardAssembler 自动聚合 partial / connected）。"""
        now_ms = ctx.now_ms()
        gr = ctx.projection.guild_recruitment
        guild: GuildFulfillmentResult | None = ctx.get_module_output(self.descriptor.module_id)

        submitted_now = bool(guild is not None and guild.submitted_now)
        today_done = int(ctx.daily_ledger.get("guildOrdersCompleted", 0) or 0)
        if guild is not None:
            today_done = max(today_done, guild.orders_completed_today)

        has_rec = guild.has_recommended_city if guild is not None else False
        if not gr.enabled:
            sec_status = "网页配置未开启联盟募兵"
        elif submitted_now:
            sec_status = "本轮已向联盟推荐城市提交募兵"
        elif guild is not None and guild.skipped_reason:
            sec_status = f"本轮跳过：{guild.skipped_reason}"
        elif guild is not None and guild.unmet_demands:
            sec_status = (
                "物资不足（未启用需求写表），等待定时重检"
                if guild.shortage_blocked_by_aid
                else "已登记模块需求表，等待定时重检"
            )
        else:
            sec_status = "待实机同步推荐城市募兵槽位"

        requirements: list[dict[str, Any]] = []
        if guild is not None:
            if guild.slots and all(slot.item_name for slot in guild.slots):
                requirements = [
                    {
                        "name": str(slot.item_name),
                        "count": int(slot.need or 0),
                    }
                    for slot in guild.slots
                ]
            elif guild.unmet_demands:
                requirements = [
                    {"name": item_name, "count": int(qty)}
                    for item_name, qty in guild.unmet_demands.items()
                ]
            else:
                requirements = [
                    {
                        "name": slot.item_name or f"槽位#{slot.slot_index + 1}",
                        "count": int(slot.need or 0),
                    }
                    for slot in guild.slots
                ]

        sections = [
            {
                "id": "guild_order",
                "kind": "order",
                "title": "联盟募兵（推荐城市优先）",
                "known": guild is not None,
                "status": sec_status,
                "count": today_done,
                "limit": gr.effective_daily_limit,
                "targetCity": "联盟推荐城市" if has_rec else "待识别推荐城市",
                "recommended": bool(has_rec),
                "nextRefreshAt": None,
                "requirements": requirements,
            }
        ]

        kv_list = [
            {
                "label": "上限来源",
                "value": (
                    f"安全熔断兜底（日≤{gr.effective_daily_limit}）"
                    if gr.using_default_circuit_breaker
                    else f"网页设定（日≤{gr.effective_daily_limit}）"
                ),
            },
            {"label": "缺货策略", "value": gr.shortage_action},
        ]
        if not gr.guild_aid_connected:
            kv_list.append(
                {"label": "联盟互助/科技/城战", "value": "尚未实现（仅同步联盟募兵）"}
            )

        return CardContribution(
            card_name="联盟",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": (
                    "success"
                    if submitted_now
                    else ("running" if gr.enabled else "waiting")
                ),
                "title": (
                    f"联盟募兵本轮已提交（今日 {today_done}/{gr.effective_daily_limit}）"
                    if submitted_now
                    else ("联盟募兵子模块已接入" if gr.enabled else "联盟募兵未开启")
                ),
                "desc": sec_status,
            },
            overview_kind="guild",
            sections=sections,
            header_stats=[
                {
                    "label": "今日募兵",
                    "value": f"{today_done}/{gr.effective_daily_limit}",
                    "color": "green" if submitted_now else "blue",
                },
                {
                    "label": "上限来源",
                    "value": "安全熔断兜底" if gr.using_default_circuit_breaker else "网页设定",
                },
                {"label": "缺货策略", "value": gr.shortage_action},
            ],
            kv_list=kv_list,
            meta={"schedulingProjection": ctx.projection_summary["guildRecruitment"]},
        )


__all__ = [
    "ALLIANCE_BOTTOM_TAB_PT",
    "ALLIANCE_CITIES_CLOSE_X_PT",
    "ALLIANCE_CITIES_ENTRY_PT",
    "ALLIANCE_CITIES_TITLE_ROI",
    "ALLIANCE_CITY_GRID_CELLS",
    "ALLIANCE_REC_BADGE_ROI",
    "ALLIANCE_REC_CITY_CARD_PT",
    "FACT_FACTORY_SNAPSHOT",
    "GUILD_DEMAND_HEADER_ROI",
    "GUILD_FRACTION_ROW_ROI",
    "GUILD_ICON_CY",
    "GUILD_SLOT_XS",
    "GUILD_SUBMIT_BTN_PT",
    "GUILD_SUBMIT_BTN_ROI",
    "GUILD_TEMPLATE_CCOEFF_MIN",
    "GuildOrderModule",
    "GuildOrderRecruitTask",
]
