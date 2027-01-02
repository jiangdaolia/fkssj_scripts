"""世界共享舰队调度服务 `WorldFleetService`（Issue #104 / ADR-0013）。

职责：
1. 世界大地图零弹窗读数：顶栏粗汽油 + 左下「我的舰队」各槽三态（`空闲中` / 行军 `MM:SS` / `驻防中`）；
2. `选择舰队` 弹窗同屏读数：各行精确战力 / 状态 / 复选框 + 底部精确 `余额/耗量`，并按会话全量覆写惰性缓存
   （绝不为读战力逐队点开 `舰队详情`）；
3. 开窗前零弹窗预检（`500 × k` 汽油硬门禁、已知缓存战力必打不过）与三类派兵组合求解；
4. 选队防误耗双保险出征：先取消非目标默认勾选再勾选目标；点 `出征` 前强制「实测勾选数 == k」与
   「`cost == 500 × k` 且 `balance >= cost`」双校验，任一未过即点左上安全外区关闭并跳过；
5. `recall_mining_fleets` 显式扩展口：实机未标定前安全降级（绝不点击任何 `驻防中` 舰队）。

首期严禁点击任何 `维修` / `>>` 加速 / 行军 `加速`（Layer A 在场付费区由输入驱动动态硬阻断兜底）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from backend.engine.core.contracts import ActionEvidence
from backend.engine.core.context import TaskExecutionContext
from backend.engine.shared.vision_io import (
    WORLD_POST_CLICK_SETTLE_SCALE,
    WorldOcrLine,
    capture_frame,
    crop_roi,
    is_clean_hud_frame,
    ocr_lines_abs,
    ocr_lines_upscaled,
    post_click_settle_s,
    require_ports,
    safe_click_pt,
    sleep_interruptible,
)
from backend.engine.shared.world_fleet.fleet_ocr import (
    DEFAULT_MAX_FLEETS,
    PETROL_PER_FLEET,
    parse_coarse_gasoline,
    parse_fleet_power,
    parse_gasoline_ratio,
)
from backend.engine.shared.world_fleet.fleet_solver import (
    DEFAULT_POWER_MARGIN_PCT,
    DispatchMission,
    DispatchPlan,
    FleetState,
    PrecheckVerdict,
    precheck_dispatch,
    solve_dispatch,
)
from backend.engine.shared.world_fleet.fleet_state import (
    CheckboxState,
    FleetIntelCache,
    FleetSelectRow,
    FleetSelectSnapshot,
    FleetSlot,
    WorldFleetStatus,
    build_fleet_snapshot_items,
    default_fleet_name,
)
from backend.engine.shared.world_fleet.layout import (
    FLEET_SELECT_CHECKBOX_DY,
    FLEET_SELECT_CHECKBOX_X,
    FLEET_SELECT_DEPART_PT,
    FLEET_SELECT_DEPART_TOLERANCE_PX,
    FLEET_SELECT_GASOLINE_BAND,
    FLEET_SELECT_GASOLINE_FOCUSED_ROI,
    FLEET_SELECT_MAX_ROWS,
    FLEET_SELECT_ROW_HEIGHT,
    FLEET_SELECT_SAFE_CLOSE_PT,
    WORLD_FLEET_BAR_ROI,
    WORLD_FLEET_BAR_SLOT0_X,
    WORLD_FLEET_BAR_SLOT0_X_3FLEETS,
    WORLD_FLEET_BAR_SLOT_PITCH,
    WORLD_GASOLINE_ROI,
    fleet_select_checkbox_pt,
    fleet_select_power_roi,
    fleet_select_row_top,
)
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI

WORLD_POPUP_SCAN_ROI_NAME = "world_popup_scan"
WORLD_GASOLINE_ROI_NAME = "world_gasoline"
WORLD_FLEET_BAR_ROI_NAME = "world_fleet_bar"

_MMSS_RE = re.compile(r"(?<!\d)(\d{1,2})[:：](\d{2})(?!\d)")
_IDLE_TEXT_RE = re.compile(r"空.{0,2}中|空闲")
_FLEET_NAME_RE = re.compile(r"舰队[一二三四五六1-6]")
# 复选框像素判别（实测：勾选绿≈ 800~930 px；未勾选深色描边≈ 500 px；隐藏 / 空行≈ 0）
_CHECK_GREEN_HSV = ((35, 100, 120), (85, 255, 255))
_CHECK_DARK_HSV = ((0, 0, 0), (180, 255, 90))
_CHECK_GREEN_MIN_PX = 300
_CHECK_DARK_MIN_PX = 200
# 行内战力文字中心 x 带（避开左侧舰队名与右侧维修 / >> 列）
_ROW_POWER_X_BAND: tuple[float, float] = (380.0, 670.0)


def _state_from_text(text: str) -> tuple[FleetState, int | None] | None:
    if _IDLE_TEXT_RE.search(text):
        return FleetState.IDLE, None
    if "驻防" in text:
        return FleetState.GARRISONED, None
    if "交战" in text or "战斗" in text or "备战" in text:
        return FleetState.MARCHING, None
    match = _MMSS_RE.search(text)
    if match is not None:
        return FleetState.MARCHING, int(match.group(1)) * 60 + int(match.group(2))
    return None


def _select_fleet_bar_slot0_x(centers_x: list[float], *, max_fleets: int) -> float:
    """在 2 队（slot0≈130）与 3 队（slot0≈75）布局间按最小拟合残差择优，兼容单槽漏识。"""
    candidates = (WORLD_FLEET_BAR_SLOT0_X, WORLD_FLEET_BAR_SLOT0_X_3FLEETS)
    best_x = WORLD_FLEET_BAR_SLOT0_X
    best_score = float("inf")
    for anchor_x in candidates:
        residual = 0.0
        valid = True
        for cx in centers_x:
            idx = int(round((cx - anchor_x) / WORLD_FLEET_BAR_SLOT_PITCH))
            if idx < 0 or idx >= max_fleets:
                valid = False
                break
            expected = anchor_x + idx * WORLD_FLEET_BAR_SLOT_PITCH
            residual += (cx - expected) ** 2
        if valid and residual < best_score:
            best_score = residual
            best_x = anchor_x
    return best_x


# 「选择舰队」弹窗每行船图标正下方耐久度血条内槽（894×1674 实机标定，x=43..231, dy=195..201）
_DURABILITY_BAR_X: tuple[int, int] = (43, 231)
_DURABILITY_BAR_DY: tuple[int, int] = (195, 201)
_DURABILITY_CARD_BG_DY: tuple[int, int] = (208, 215)


def estimate_fleet_select_durability_ratio(
    frame_bgr: np.ndarray,
    row_index: int,
) -> float | None:
    """零点击测算「选择舰队」单行船下耐久度血条填充比例（0.0..1.0），非有效实机血条返回 None。"""
    top = fleet_select_row_top(row_index)
    bg_roi = (
        _DURABILITY_BAR_X[0],
        top + _DURABILITY_CARD_BG_DY[0],
        _DURABILITY_BAR_X[1],
        top + _DURABILITY_CARD_BG_DY[1],
    )
    bg_patch = crop_roi(frame_bgr, bg_roi)
    if bg_patch.size == 0:
        return None
    bg_hsv = cv2.cvtColor(bg_patch, cv2.COLOR_BGR2HSV)
    # 校验血条正下方为浅灰蓝卡片底色，防止纯黑/噪声合成帧假阳性误判 0%
    if float(np.mean(bg_hsv[:, :, 2] > 160)) < 0.70:
        return None

    bar_roi = (
        _DURABILITY_BAR_X[0],
        top + _DURABILITY_BAR_DY[0],
        _DURABILITY_BAR_X[1],
        top + _DURABILITY_BAR_DY[1],
    )
    bar_patch = crop_roi(frame_bgr, bar_roi)
    if bar_patch.size == 0:
        return None
    hsv = cv2.cvtColor(bar_patch, cv2.COLOR_BGR2HSV)
    filled_cols = np.mean((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 110), axis=0) > 0.5
    dark_cols = np.mean(hsv[:, :, 2] < 85, axis=0) > 0.5
    if float(np.mean(filled_cols | dark_cols)) < 0.85:
        return None
    return max(0.0, min(1.0, float(np.mean(filled_cols))))


def classify_checkbox(frame_bgr: np.ndarray, row_index: int) -> CheckboxState:
    """按行左上复选框像素判别勾选 / 未勾选 / 隐藏（行军忙碌舰队隐藏复选框）。"""
    top = fleet_select_row_top(row_index)
    roi = (
        FLEET_SELECT_CHECKBOX_X[0],
        top + FLEET_SELECT_CHECKBOX_DY[0],
        FLEET_SELECT_CHECKBOX_X[1],
        top + FLEET_SELECT_CHECKBOX_DY[1],
    )
    patch = crop_roi(frame_bgr, roi)
    if patch.size == 0:
        return CheckboxState.HIDDEN
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    green = cv2.countNonZero(cv2.inRange(hsv, np.array(_CHECK_GREEN_HSV[0]), np.array(_CHECK_GREEN_HSV[1])))
    if green >= _CHECK_GREEN_MIN_PX:
        return CheckboxState.CHECKED
    dark = cv2.countNonZero(cv2.inRange(hsv, np.array(_CHECK_DARK_HSV[0]), np.array(_CHECK_DARK_HSV[1])))
    if dark >= _CHECK_DARK_MIN_PX:
        return CheckboxState.UNCHECKED
    return CheckboxState.HIDDEN


def _in_band(line: WorldOcrLine, band: tuple[int, int, int, int]) -> bool:
    cx, cy = line.center
    return band[0] <= cx <= band[2] and band[1] <= cy <= band[3]


@dataclass(frozen=True)
class RecallAssessment:
    """`recall_mining_fleets` 评估结论：未标定前恒为不可召回，且绝不产生任何点击。"""

    available: bool
    recalled_indices: tuple[int, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class DispatchOutcome:
    """一次选队出征的结构化结论（`dispatched=False` 时必附清晰跳过原因）。"""

    dispatched: bool
    reason: str = ""
    plan: DispatchPlan | None = None
    snapshot: FleetSelectSnapshot | None = None
    closed_dialog: bool = False
    recall: RecallAssessment | None = None
    evidence: ActionEvidence | None = None
    clicks: tuple[str, ...] = field(default_factory=tuple)
    after_frame: CapturedFrame | None = None


class WorldFleetService:
    """世界玩法共享舰队调度服务（会话内持有惰性战力缓存，供硅矿 / 海盗 / 资源地 / 联盟情报等复用）。"""

    def __init__(self, *, petrol_per_fleet: int = PETROL_PER_FLEET, max_fleets: int = DEFAULT_MAX_FLEETS) -> None:
        self._petrol_per_fleet = int(petrol_per_fleet)
        self._max_fleets = int(max_fleets)
        self._cache = FleetIntelCache()

    # ------------------------------------------------------------------
    # 会话缓存
    # ------------------------------------------------------------------

    @property
    def petrol_per_fleet(self) -> int:
        return self._petrol_per_fleet

    def invalidate_cache(self) -> None:
        """新会话 / 外层护栏恢复后按需失效重采。"""
        self._cache.invalidate()

    def cached_powers(self, ctx: TaskExecutionContext) -> dict[int, int]:
        return self._cache.powers(ctx.epoch)

    def cached_gasoline(self, ctx: TaskExecutionContext) -> int | None:
        return self._cache.gasoline(ctx.epoch)

    @staticmethod
    def power_margin_pct(ctx: TaskExecutionContext) -> int:
        """读取 `world.fleet.powerMarginPct`（缺省 / 非法时回落 115）。"""
        raw = ctx.get_config_slice("world", "fleet", "powerMarginPct", default=DEFAULT_POWER_MARGIN_PCT)
        try:
            value = int(raw)
        except (TypeError, ValueError):
            return DEFAULT_POWER_MARGIN_PCT
        return value if value > 0 else DEFAULT_POWER_MARGIN_PCT

    def build_snapshot_items(
        self, ctx: TaskExecutionContext, status: WorldFleetStatus | None
    ) -> list[dict[str, Any]]:
        """诚实舰队快照投影（`world.fleet.data.current` 扁平数组，耐久未知留 `None`）。"""
        return build_fleet_snapshot_items(status, self._cache, epoch=ctx.epoch)

    # ------------------------------------------------------------------
    # 世界大地图零弹窗读数
    # ------------------------------------------------------------------

    def read_coarse_gasoline(self, ctx: TaskExecutionContext, frame: CapturedFrame) -> int | None:
        # 顶栏粗汽油字号较小（如 `65.65万`），2x 放大避免丢 `.65万` 被截断误识为 `65`
        lines = ocr_lines_upscaled(ctx, frame, WORLD_GASOLINE_ROI, roi_name=WORLD_GASOLINE_ROI_NAME, scale=2.0)
        cached = self._cache.gasoline(ctx.epoch)
        for line in lines:
            value = parse_coarse_gasoline(line.text)
            if value is None:
                continue
            # 实机防护：若顶栏偶发截断丢失 `万` 字（读出 <500 的 2~3 位残数），且同会话已有 >=10000 的真实缓存余额，绝不误报缺油
            if value < self._petrol_per_fleet and "万" not in line.text and cached is not None and cached >= 10_000:
                return cached
            return value
        return None

    def read_world_status(
        self, ctx: TaskExecutionContext, frame: CapturedFrame | None = None
    ) -> WorldFleetStatus | None:
        """读取世界大地图左下「我的舰队」三态与顶栏粗汽油；未正向识别到「我的舰队」条时返回 None。"""
        frm = frame if frame is not None else capture_frame(ctx)
        if is_clean_hud_frame(ctx, frm):
            return None
        lines = ocr_lines_abs(ctx, frm, WORLD_FLEET_BAR_ROI, roi_name=WORLD_FLEET_BAR_ROI_NAME)
        compact = "".join(line.compact for line in lines)
        if not ("我的" in compact and "舰队" in compact):
            return None
        parsed_lines: list[tuple[float, FleetState, int | None]] = []
        for line in lines:
            parsed = _state_from_text(line.compact)
            if parsed is None:
                continue
            state, remaining = parsed
            parsed_lines.append((float(line.center[0]), state, remaining))
        if not parsed_lines:
            return None
        slot0_x = _select_fleet_bar_slot0_x(
            [cx for cx, _, _ in parsed_lines],
            max_fleets=self._max_fleets,
        )
        slots: dict[int, FleetSlot] = {}
        for cx, state, remaining in parsed_lines:
            idx = int(round((cx - slot0_x) / WORLD_FLEET_BAR_SLOT_PITCH))
            if idx < 0 or idx >= self._max_fleets or idx in slots:
                continue
            slots[idx] = FleetSlot(index=idx, state=state, march_remaining_s=remaining)
        if not slots:
            return None
        ordered = tuple(
            slots.get(i, FleetSlot(index=i, state=FleetState.UNKNOWN)) for i in range(max(slots) + 1)
        )
        return WorldFleetStatus(
            frame_id=frm.frame_id, slots=ordered, coarse_gasoline=self.read_coarse_gasoline(ctx, frm)
        )

    # ------------------------------------------------------------------
    # `选择舰队` 弹窗同屏读数
    # ------------------------------------------------------------------

    def read_fleet_select(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame | None = None,
        *,
        expected_cost: int | None = None,
        refresh_cache: bool = True,
        skip_focused_power: bool = False,
    ) -> FleetSelectSnapshot | None:
        """同屏解析 `选择舰队` 弹窗；正向识别失败返回 None。识别成功默认全量覆写会话缓存。"""
        frm = frame if frame is not None else capture_frame(ctx)
        if is_clean_hud_frame(ctx, frm):
            return None
        lines = ocr_lines_abs(ctx, frm, WORLD_POPUP_SCAN_ROI, roi_name=WORLD_POPUP_SCAN_ROI_NAME)
        compacts = [line.compact for line in lines]
        title_hit = any("选择舰队" in c for c in compacts)
        # `#102` 实机：标题偶发漏识别 / 被遮挡时由底部 `舰队详情` + `出征` 双按钮同屏兜底
        footer_hit = any(c == "出征" for c in compacts) and any(c == "舰队详情" for c in compacts)
        if not (title_hit or footer_hit):
            return None

        rows: list[FleetSelectRow] = []
        for idx in range(FLEET_SELECT_MAX_ROWS):
            top = fleet_select_row_top(idx)
            band = [ln for ln in lines if top <= ln.center[1] < top + FLEET_SELECT_ROW_HEIGHT]
            name_line = next((ln for ln in band if _FLEET_NAME_RE.search(ln.compact)), None)
            power: int | None = None
            state: tuple[FleetState, int | None] | None = None
            for ln in band:
                if power is None and _ROW_POWER_X_BAND[0] <= ln.center[0] <= _ROW_POWER_X_BAND[1]:
                    power = parse_fleet_power(ln.compact)
                if state is None:
                    state = _state_from_text(ln.compact)
            checkbox = classify_checkbox(frm.frame_bgr, idx)
            if name_line is None and power is None and checkbox is CheckboxState.HIDDEN:
                continue
            if not skip_focused_power:
                focused_power = self._read_row_power_focused(ctx, frm, idx)
                if focused_power is not None:
                    power = focused_power
            name_match = _FLEET_NAME_RE.search(name_line.compact) if name_line is not None else None
            fleet_state, remaining = state if state is not None else (FleetState.UNKNOWN, None)
            rows.append(
                FleetSelectRow(
                    index=idx,
                    name=name_match.group(0) if name_match is not None else default_fleet_name(idx),
                    power=power,
                    state=fleet_state,
                    checkbox=checkbox,
                    march_remaining_s=remaining,
                    durability_ratio=estimate_fleet_select_durability_ratio(
                        frm.frame_bgr, idx
                    ),
                )
            )

        gas_text = " ".join(ln.compact for ln in lines if _in_band(ln, FLEET_SELECT_GASOLINE_BAND))
        focused_gas_text = self._read_gasoline_focused(ctx, frm)
        # 选择舰队弹窗打开时顶栏被半透明遮罩压暗，优先使用无遮罩世界大地图 / 上次精确读数缓存的汽油量级
        cached_hint = self._cache.gasoline(ctx.epoch)
        hint = cached_hint if cached_hint is not None else self.read_coarse_gasoline(ctx, frm)
        reading = None
        for cand_text in (focused_gas_text, gas_text):
            if not cand_text:
                continue
            reading = parse_gasoline_ratio(
                cand_text,
                balance_hint=hint,
                expected_cost=expected_cost,
                petrol_per_fleet=self._petrol_per_fleet,
                max_fleets=self._max_fleets,
            )
            if reading is not None:
                gas_text = cand_text
                break
        if reading is None:
            # 实机防护：6 位数汽油首位偶发丢字（如 `781234/500` -> `81234/500`）或顶栏压暗误读，
            # 只要聚焦/整弹窗文本含清晰斜杠且耗量为单队耗油合法倍数，绝不被旧 hint 一票否决导致空闲船拒发。
            for cand_text in (focused_gas_text, gas_text):
                if not cand_text or "/" not in cand_text:
                    continue
                fallback = parse_gasoline_ratio(
                    cand_text,
                    balance_hint=None,
                    expected_cost=expected_cost,
                    petrol_per_fleet=self._petrol_per_fleet,
                    max_fleets=self._max_fleets,
                )
                if (
                    fallback is not None
                    and fallback.cost % self._petrol_per_fleet == 0
                    and 1 <= (fallback.cost // self._petrol_per_fleet) <= self._max_fleets
                ):
                    reading = fallback
                    gas_text = cand_text
                    break
        depart_line = next((ln for ln in lines if ln.compact == "出征"), None)
        depart_pt: tuple[float, float] | None = None
        if depart_line is not None:
            dx, dy = depart_line.center
            if (
                abs(dx - FLEET_SELECT_DEPART_PT[0]) <= FLEET_SELECT_DEPART_TOLERANCE_PX
                and abs(dy - FLEET_SELECT_DEPART_PT[1]) <= FLEET_SELECT_DEPART_TOLERANCE_PX
            ):
                depart_pt = (dx, dy)
        snapshot = FleetSelectSnapshot(
            frame_id=frm.frame_id,
            rows=tuple(rows),
            gasoline_balance=reading.balance if reading is not None else None,
            gasoline_cost=reading.cost if reading is not None else None,
            gasoline_text=gas_text,
            depart_pt=depart_pt,
        )
        if refresh_cache and rows:
            # 防止偶发丢首位残数（如 `80734` 对比已缓存 `781234`）反向污染高量级汽油缓存
            cache_snap = snapshot
            if (
                cached_hint is not None
                and cached_hint >= 100_000
                and snapshot.gasoline_balance is not None
                and snapshot.gasoline_balance < int(cached_hint * 0.2)
            ):
                cache_snap = FleetSelectSnapshot(
                    frame_id=snapshot.frame_id,
                    rows=snapshot.rows,
                    gasoline_balance=cached_hint,
                    gasoline_cost=snapshot.gasoline_cost,
                    gasoline_text=snapshot.gasoline_text,
                    depart_pt=snapshot.depart_pt,
                )
            self._cache.overwrite_from_fleet_select(ctx.epoch, cache_snap, now_ms=ctx.now_ms())
        return snapshot

    @staticmethod
    def _read_gasoline_focused(ctx: TaskExecutionContext, frame: CapturedFrame) -> str:
        """聚焦裁切并 2x 放大底部纯汽油数字区（避开左侧油桶图标），降低 6 位数首位丢字概率。"""
        lines = ocr_lines_upscaled(
            ctx,
            frame,
            FLEET_SELECT_GASOLINE_FOCUSED_ROI,
            roi_name="fleet_select_gasoline",
            scale=2.0,
        )
        return " ".join(ln.compact for ln in lines if ln.compact)

    @staticmethod
    def _read_row_power_focused(ctx: TaskExecutionContext, frame: CapturedFrame, row_index: int) -> int | None:
        """聚焦裁切并 2x 放大单行纯战力数值区（避开左侧拳头图标与右侧状态列），避免整弹窗 OCR 粘连丢小数点。"""
        roi = fleet_select_power_roi(row_index)
        lines = ocr_lines_upscaled(
            ctx,
            frame,
            roi,
            roi_name=f"fleet_select_row_power_{int(row_index)}",
            scale=2.0,
        )
        for ln in lines:
            val = parse_fleet_power(ln.compact)
            if val is not None:
                return val
        return None

    # ------------------------------------------------------------------
    # 开窗前零弹窗预检 / 挖矿召回扩展口
    # ------------------------------------------------------------------

    def precheck(
        self, ctx: TaskExecutionContext, mission: DispatchMission, status: WorldFleetStatus
    ) -> PrecheckVerdict:
        """世界大地图零弹窗预检：粗汽油 `< 500`、无空闲队或已知缓存战力必打不过时直接跳过，不开选队窗。"""
        return precheck_dispatch(
            mission,
            slot_states=status.slot_states,
            cached_powers=self._cache.powers(ctx.epoch),
            coarse_gasoline=status.coarse_gasoline,
            petrol_per_fleet=self._petrol_per_fleet,
        )

    def recall_mining_fleets(
        self,
        ctx: TaskExecutionContext,
        *,
        required_power: int | None,
        snapshot: FleetSelectSnapshot | None = None,
    ) -> RecallAssessment:
        """评估召回最小挖矿舰队集合的显式扩展口。

        硅矿挖矿态与召回二次确认弹窗尚未实机补采标定：保持安全降级，恒返回不可召回与清晰原因，
        且本方法绝不产生任何点击（绝不盲点任何 `驻防中` 舰队）。
        """
        _ = (ctx, snapshot)
        need = f"（所需战力 {required_power}）" if required_power is not None else ""
        return RecallAssessment(
            available=False,
            reason=f"挖矿舰队召回未标定（硅矿挖矿态与召回二次确认弹窗待实机补采），安全降级不召回{need}",
        )

    # ------------------------------------------------------------------
    # 选队防误耗双保险出征
    # ------------------------------------------------------------------

    def _publish_layer_a_hazards(self, ctx: TaskExecutionContext, frame: CapturedFrame) -> None:
        world_safety = getattr(require_ports(ctx).vision, "world_safety", None)
        detector = getattr(world_safety, "detect_layer_a_hazards", None)
        if callable(detector):
            try:
                detector(frame.frame_bgr, frame_id=frame.frame_id)
            except RuntimeError:
                pass

    def _close(
        self,
        ctx: TaskExecutionContext,
        reason: str,
        clicks: list[str],
        **kwargs: Any,
    ) -> DispatchOutcome:
        label = "world_fleet:close_fleet_select_safe_outside"
        safe_click_pt(ctx, FLEET_SELECT_SAFE_CLOSE_PT, label=label, settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
        clicks.append(label)
        return DispatchOutcome(dispatched=False, reason=reason, closed_dialog=True, clicks=tuple(clicks), **kwargs)

    @staticmethod
    def _is_fleet_select_open(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
        """轻量判定「选择舰队」弹窗是否仍在屏（仅 1 次弹窗 OCR，免去 3 行战力与聚焦汽油 OCR）。"""
        if is_clean_hud_frame(ctx, frame):
            return False
        lines = ocr_lines_abs(ctx, frame, WORLD_POPUP_SCAN_ROI, roi_name=WORLD_POPUP_SCAN_ROI_NAME)
        compacts = [line.compact for line in lines]
        if any("选择舰队" in c for c in compacts):
            return True
        return any(c == "出征" for c in compacts) and any(c == "舰队详情" for c in compacts)

    def _verify_before_depart(
        self, snapshot: FleetSelectSnapshot, plan: DispatchPlan
    ) -> str | None:
        """双保险：实测勾选集合 == 目标（数量 k）且 `cost == 500 × k`、`balance >= cost`；返回失败原因或 None。"""
        k = plan.fleet_count
        checked = snapshot.checked_indices
        if len(checked) != k or set(checked) != set(plan.fleet_indices):
            return f"实测勾选舰队 {list(checked)} 与目标 {list(plan.fleet_indices)}（k={k}）不一致"
        expected_cost = self._petrol_per_fleet * k
        if snapshot.gasoline_cost is None or snapshot.gasoline_balance is None:
            return f"底部汽油未能可信解析（{snapshot.gasoline_text or '空读'}）"
        if snapshot.gasoline_cost != expected_cost:
            return f"底部汽油耗量 {snapshot.gasoline_cost} ≠ {self._petrol_per_fleet} × {k}"
        if snapshot.gasoline_balance < snapshot.gasoline_cost:
            return f"汽油余额 {snapshot.gasoline_balance} 不足耗量 {snapshot.gasoline_cost}"
        if snapshot.depart_pt is None:
            return "未正向定位 `出征` 按钮"
        return None

    def dispatch(self, ctx: TaskExecutionContext, mission: DispatchMission) -> DispatchOutcome:
        """在已打开的 `选择舰队` 弹窗内按事件类别求解并出征；任一校验未过即安全关闭弹窗并跳过。

        前置：调用方已在大地图目标弹窗点击白名单动作钮（`world_target_cta` 证明）打开选队窗。
        外层硬中断经 `_io` 原样穿透（零额外点击）。
        """
        clicks: list[str] = []
        frame = capture_frame(ctx)
        first = self.read_fleet_select(ctx, frame)
        if first is None and post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE) > 0.0:
            # 选队弹窗动画慢半拍时稳态重抓最多 4 拍（每拍 0.20s），加快首拍命中同时覆盖动画耗时
            for _ in range(4):
                sleep_interruptible(ctx, max(post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE), 0.20))
                frame = capture_frame(ctx)
                first = self.read_fleet_select(ctx, frame)
                if first is not None:
                    break
        if first is None:
            return DispatchOutcome(dispatched=False, reason="选择舰队弹窗未打开（正向识别失败），未做任何点击")
        expected_cost = self._petrol_per_fleet * max(1, len(first.checked_indices))
        if first.gasoline_cost != expected_cost:
            first = self.read_fleet_select(ctx, frame, expected_cost=expected_cost) or first
        self._publish_layer_a_hazards(ctx, frame)

        gasoline = first.gasoline_balance
        if gasoline is None:
            gasoline = self.read_coarse_gasoline(ctx, frame)
        solved = solve_dispatch(mission, first.candidates(), gasoline=gasoline, petrol_per_fleet=self._petrol_per_fleet)
        recall: RecallAssessment | None = None
        if solved.plan is None:
            reason = solved.reason
            if solved.needs_recall:
                recall = self.recall_mining_fleets(ctx, required_power=mission.power_threshold(), snapshot=first)
                reason = f"{reason}；{recall.reason}"
            return self._close(ctx, reason, clicks, snapshot=first, recall=recall)
        plan = solved.plan

        rows = {r.index: r for r in first.rows}
        if any(rows[i].checkbox is CheckboxState.HIDDEN for i in plan.fleet_indices):
            return self._close(ctx, "目标舰队复选框不可见，拒绝切队", clicks, plan=plan, snapshot=first)
        # 先取消全部非目标默认勾选，再勾选目标
        toggles = [i for i in first.checked_indices if i not in plan.fleet_indices]
        toggles += [i for i in plan.fleet_indices if rows[i].checkbox is CheckboxState.UNCHECKED]
        if toggles:
            for idx in toggles:
                label = f"world_fleet:toggle_fleet_{idx + 1}"
                safe_click_pt(ctx, fleet_select_checkbox_pt(idx), label=label, settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
                clicks.append(label)

            frame = capture_frame(ctx)
            # 切队不改变各队战力，复核勾选与耗油时跳过 3 行 2x 放大战力 OCR 并保留先验战力
            verified = self.read_fleet_select(
                ctx,
                frame,
                expected_cost=plan.cost,
                refresh_cache=False,
                skip_focused_power=True,
            )
            if verified is None:
                return DispatchOutcome(
                    dispatched=False,
                    reason="切队后选择舰队弹窗不可识别，交由规范撤退收敛",
                    plan=plan,
                    clicks=tuple(clicks),
                )
            self._publish_layer_a_hazards(ctx, frame)
        else:
            # 零切队：默认勾选已严格匹配目标舰队，免去重复截帧与 5 次重复 OCR
            if first.gasoline_cost != plan.cost:
                verified = (
                    self.read_fleet_select(
                        ctx,
                        frame,
                        expected_cost=plan.cost,
                        refresh_cache=False,
                        skip_focused_power=True,
                    )
                    or first
                )
            else:
                verified = first
        failure = self._verify_before_depart(verified, plan)
        if failure is not None:
            return self._close(ctx, failure, clicks, plan=plan, snapshot=verified)

        assert verified.depart_pt is not None
        label = "world_fleet:depart"
        safe_click_pt(ctx, verified.depart_pt, label=label, settle_scale=WORLD_POST_CLICK_SETTLE_SCALE)
        clicks.append(label)
        after = capture_frame(ctx)
        still_open = self._is_fleet_select_open(ctx, after)
        if still_open and post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE) > 0.0:
            # 实机选队弹窗关闭动画耗时 ~0.5~0.8s，缩短轮询步长（0.16s × 5 拍）加快关窗确认
            for _ in range(5):
                sleep_interruptible(ctx, max(post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE), 0.16))
                after = capture_frame(ctx)
                still_open = self._is_fleet_select_open(ctx, after)
                if not still_open:
                    break
        if still_open:
            return DispatchOutcome(
                dispatched=False,
                reason="点击出征后选择舰队弹窗仍在，未观测到状态跃迁",
                plan=plan,
                snapshot=verified,
                clicks=tuple(clicks),
            )
        # 正交证据：出征后同帧不再识别到选队窗（界面跃迁），耗油为出征前双校验实测值
        evidence = ActionEvidence(
            kind="world_fleet_dispatch",
            summary=f"出征舰队 {[i + 1 for i in plan.fleet_indices]}，耗油 {plan.cost}",
            before="fleet_select_open",
            after="fleet_select_closed",
            verified=True,
            frame_id=after.frame_id,
            meta={
                "mission": mission.kind.value,
                "fleetIndices": list(plan.fleet_indices),
                "totalPower": plan.total_power,
                "cost": plan.cost,
                "gasolineBefore": verified.gasoline_balance,
                "beforeFrameId": verified.frame_id,
            },
        )
        return DispatchOutcome(
            dispatched=True,
            reason="",
            plan=plan,
            snapshot=verified,
            evidence=evidence,
            clicks=tuple(clicks),
            after_frame=after,
        )


__all__ = [
    "DispatchOutcome",
    "RecallAssessment",
    "WorldFleetService",
    "classify_checkbox",
    "estimate_fleet_select_durability_ratio",
]
