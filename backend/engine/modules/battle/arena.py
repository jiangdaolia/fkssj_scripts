"""挑战 · 竞技场每 9 小时自动扫荡完所有挑战券模块（`battle.arena`，ADR-0009 / ADR-0014 / ADR-0025）。

职责边界（当前聚焦每 9 小时纯免费自动扫荡核心闭环）：
- 归属九大玩法域 `battle`，注册薄宿主 `BattleArenaModule(module_id="battle.arena", target_card="竞技场")`，
  能力投影标记为 `capability_status="partial"`（仅覆盖 `sweep` 定时扫荡，不含 `challenge`/`buyTickets`）；
- 暴露一等自治任务单元 `battle.arena:sweep`（`P3` / `CYCLE` / `preemptible=True` / `leaves_clean_hud=True`）；
- 配置门禁：要求 `battle.arena.enabled == True` 且 `battle.arena.sweep == True`，遵守 `battle.arena.keepTickets`
  （默认 `0`，即扫荡完所有挑战券）；
- 持久化冷却：写入 `real_engine_runtime_state.cooldowns_json["battle.arena:sweep_next_due_at"]`，
  扫完至目标留票线（含进场即 `0/10` 合法空跑）后写入下一次 9 小时冷却（默认 `keepTickets=0` 精确 9h，
  因票每小时恢复 1 张、上限 10 张，9 小时不溢出；若用户配置 `keepTickets > 0` 且余票 > 0，则按
  `min(9h, max(1h, (max_tickets - 1 - remaining)h))` 防溢出）；
- 实机标定安全链路（894×1674 基准，全部点击点 0 命中 10 类付费硬黑名单）：
  1. `底栏挑战 (505, 1610)` → `抽屉竞技场 (210, 1425)` → 稳态重抓验真「竞技场」标题与结算副标题；
  2. 读取左上角票数胶囊 `(10, 118, 185, 178)`（`cur/max`，如 `1/10` → `0/10`）与底部「我的排名」；
     - 票数无法解析或异常退回 HUD → 严禁写入 9 小时冷却，直接 `DEGRADED`；
     - 若 `cur <= keepTickets` → 0 点击直接顺延下一轮 9 小时持久化冷却；
  3. 在右侧按钮列 `(610, 350, 845, 1320)` 动态检索「扫荡」按钮（严禁匹配「挑战」「购买」「刷新对手」），
     校验 HSV 激活红色态（拒点灰色禁用态）并选用按钮左侧 0 黑名单安全点（`x ∈ [636, 725]`，避开全部 10 类禁区）
     逐票连续扫荡，每票以票数递减（主证据）或「扫荡成功」飘字 / 按钮红转灰作为正交证据；
  4. 规范撤退：幂等点击左下角 `RED_BACK_PT (75, 1565)` 退回基地干净 HUD；
  5. 严守零钻石/零挑战安全红线：绝不点击「挑战」「刷新对手」「商店」「排行」「记录」「阵容」或票数胶囊买票入口。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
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
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskOutcomeStatus,
    TaskRole,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.modules.battle._trial_layout import (
    CHALLENGE_BOTTOM_TAB_PT,
    RED_BACK_PT,
)
from backend.engine.shared.navigation import withdraw_via_red_back_to_clean_hud
from backend.engine.shared.time_utils import (
    format_shanghai_hhmmss as _format_shanghai_hhmmss,
)
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.calibration import (
    DEFAULT_FORBIDDEN_CLICK_ZONES,
    REF_WIN_H,
    REF_WIN_W,
    crop_ref,
)
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# 模块标识、9 小时冷却常量与实机标定只读 ROI / 零黑名单安全坐标（894×1674 基准）
# ---------------------------------------------------------------------------

ARENA_MODULE_ID: str = "battle.arena"
ARENA_SWEEP_TASK_ID: str = "battle.arena:sweep"
ARENA_CARD_NAME: str = "竞技场"
ARENA_SWEEP_COOLDOWN_KEY: str = "sweep_next_due_at"
ARENA_SWEEP_COOLDOWN_FULL_KEY: str = f"{ARENA_MODULE_ID}:{ARENA_SWEEP_COOLDOWN_KEY}"

ARENA_SWEEP_INTERVAL_HOURS: int = 9
ARENA_SWEEP_INTERVAL_MS: int = ARENA_SWEEP_INTERVAL_HOURS * 3600 * 1000
MAX_ARENA_SWEEPS_PER_RUN: int = 15
ARENA_NO_CHANGE_LIMIT: int = 2

ARENA_DRAWER_ENTRY_PT: tuple[float, float] = (210.0, 1425.0)
ARENA_SWEEP_CLICK_SAFE_RADIUS_PX: float = 4.0

# 实机标定只读 ROI（894×1674 基准，来自 02_arena_main / 04_arena_with_ticket / 05a_after_sweep_500ms）
ARENA_TITLE_ROI: tuple[int, int, int, int] = (280, 120, 620, 240)
ARENA_SUBTITLE_ROI: tuple[int, int, int, int] = (250, 270, 650, 325)
ARENA_TICKET_ROI: tuple[int, int, int, int] = (10, 118, 185, 178)
ARENA_OPPONENT_BTNS_ROI: tuple[int, int, int, int] = (610, 350, 845, 1320)
ARENA_SWEEP_TOAST_ROI: tuple[int, int, int, int] = (120, 580, 800, 760)
ARENA_SELF_FOOTER_ROI: tuple[int, int, int, int] = (150, 1330, 520, 1465)

# 右侧按钮本体水平跨度（实测 [626, 827]，高度约 91px）与左侧 0 黑名单安全点击 X 候选列
ARENA_BTN_X1: int = 626
ARENA_BTN_X2: int = 827
ARENA_SWEEP_SAFE_X_CANDIDATES: tuple[float, ...] = (680.0, 668.0, 660.0, 642.0, 636.0)

# 按钮 HSV 激活红色 vs 禁用灰色像素阈值（实测激活态 red_px=15297/grey_px=563，禁用态 red_px=79..90/grey_px=15469..15536）
ARENA_BTN_ACTIVE_RED_MIN_PX: int = 4_000
ARENA_BTN_ACTIVE_GREY_MAX_PX: int = 8_000
ARENA_BTN_DISABLED_RED_MAX_PX: int = 1_000
ARENA_BTN_DISABLED_GREY_MIN_PX: int = 6_000

ARENA_TITLE_KEYWORDS: tuple[str, ...] = ("竞技场",)
ARENA_SUBTITLE_KEYWORDS: tuple[str, ...] = ("结算排行奖励", "排行奖励", "23点59分")
ARENA_EXPLICIT_NOOP_KEYWORDS: tuple[str, ...] = ("暂未开启", "未解锁", "结算中", "休赛期")
ARENA_SWEEP_BTN_KEYWORD: str = "扫荡"
ARENA_SWEEP_BTN_FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "挑战",
    "购买",
    "钻石",
    "刷新",
    "商店",
    "充值",
)
ARENA_SWEEP_TOAST_KEYWORDS: tuple[str, ...] = (
    "扫荡成功",
    "今日奖励次数",
    "竞技币",
)

_TICKETS_RATIO_RE = re.compile(r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?!\d)")
_SELF_RANK_RE = re.compile(r"我的排名\s*[:：]?\s*(\d+)")
_DAILY_REWARD_COUNT_RE = re.compile(r"今日奖励次数\s*[:：]?\s*(\d+\s*/\s*\d+)")


# ---------------------------------------------------------------------------
# 纯数据模型、按钮像素三态分类、零黑名单安全点选择与 OCR 解析
# ---------------------------------------------------------------------------


class ArenaSweepButtonState(str, Enum):
    """竞技场右侧「扫荡」按钮视觉激活态。"""

    ACTIVE_RED = "active_red"
    DISABLED_GREY = "disabled_grey"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ArenaSweepButtonCandidate:
    """竞技场对手列表内检测到的单个「扫荡」按钮候选。"""

    text: str
    text_bbox: tuple[int, int, int, int]
    btn_bbox: tuple[int, int, int, int]
    click_pt: tuple[float, float]
    visual_state: ArenaSweepButtonState
    red_px: int
    grey_px: int


@dataclass(frozen=True)
class ArenaSweepResult:
    """竞技场定时扫荡单轮执行观测与回执。"""

    enabled: bool
    sweeps_done: int = 0
    tickets_before: int | None = None
    tickets_after: int | None = None
    tickets_max: int | None = None
    keep_tickets: int = 0
    rank_text: str | None = None
    daily_reward_progress: str | None = None
    next_due_at_ms: int | None = None
    preempted: bool = False
    skipped_reason: str | None = None


@dataclass(frozen=True)
class _ArenaPanelObservation:
    """竞技场主面板进场验真观测快照。"""

    still_hud: bool
    matched_anchors: tuple[str, ...]
    title_text: str
    subtitle_text: str
    panel_ready: bool


def parse_arena_tickets(text: str) -> tuple[int, int] | None:
    """解析左上角挑战券数量（如 `1/10`、`0/10`、`12/10`）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    for m in _TICKETS_RATIO_RE.finditer(cleaned):
        cur, cap = int(m.group(1)), int(m.group(2))
        if 1 <= cap <= 50 and 0 <= cur <= 99:
            return cur, cap
    return None


def parse_arena_self_rank(text: str) -> str | None:
    """解析底部个人栏「我的排名: 58」。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    m = _SELF_RANK_RE.search(cleaned)
    return m.group(1) if m else None


def parse_arena_daily_reward_progress(text: str) -> str | None:
    """解析扫荡成功飘字中的今日奖励次数（兼容实机 OCR `10/10成` 排在 `今日奖励次数:` 前的换行错序）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    m = _DAILY_REWARD_COUNT_RE.search(cleaned)
    if m:
        return re.sub(r"\s+", "", m.group(1))
    if "今日奖励次数" in cleaned:
        ratio_m = _TICKETS_RATIO_RE.search(cleaned)
        if ratio_m:
            return f"{int(ratio_m.group(1))}/{int(ratio_m.group(2))}"
    return None


def classify_arena_sweep_button(
    frame_bgr: np.ndarray,
    btn_bbox: tuple[int, int, int, int],
) -> tuple[ArenaSweepButtonState, int, int]:
    """基于 HSV 红色/灰色像素统计判断「扫荡」按钮为激活红、禁用灰或未知。"""
    crop = crop_ref(frame_bgr, *btn_bbox)
    if crop is None or crop.size == 0:
        return ArenaSweepButtonState.UNKNOWN, 0, 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    red_px = int(np.sum(((h <= 12) | (h >= 168)) & (s >= 80) & (v >= 80)))
    grey_px = int(np.sum((s < 40) & (v >= 50) & (v <= 170)))
    if red_px >= ARENA_BTN_ACTIVE_RED_MIN_PX and grey_px < ARENA_BTN_ACTIVE_GREY_MAX_PX:
        return ArenaSweepButtonState.ACTIVE_RED, red_px, grey_px
    if red_px < ARENA_BTN_DISABLED_RED_MAX_PX and grey_px >= ARENA_BTN_DISABLED_GREY_MIN_PX:
        return ArenaSweepButtonState.DISABLED_GREY, red_px, grey_px
    return ArenaSweepButtonState.UNKNOWN, red_px, grey_px


def _is_point_outside_forbidden_zones(
    x: float,
    y: float,
    *,
    safe_radius_px: float = ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
) -> bool:
    for zone in DEFAULT_FORBIDDEN_CLICK_ZONES:
        if (
            (x + safe_radius_px >= zone.x1)
            and (x - safe_radius_px <= zone.x2)
            and (y + safe_radius_px >= zone.y1)
            and (y - safe_radius_px <= zone.y2)
        ):
            return False
    return True


def pick_safe_arena_sweep_click(
    y_center: float,
    *,
    safe_radius_px: float = ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
) -> tuple[float, float] | None:
    """为任意行高的「扫荡」按钮选择按钮左侧、且半径外 0 命中全部 10 类付费硬黑名单的安全点击点。"""
    clamped_y = max(360.0, min(float(REF_WIN_H - 120), float(y_center)))
    for x in ARENA_SWEEP_SAFE_X_CANDIDATES:
        if _is_point_outside_forbidden_zones(x, clamped_y, safe_radius_px=safe_radius_px):
            return (x, clamped_y)
    return None


def _to_full_frame_bbox(
    line_bbox: tuple[int, int, int, int],
    roi: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    rx1, ry1, rx2, ry2 = roi
    bx1, by1, bx2, by2 = line_bbox
    if bx2 <= (rx2 - rx1 + 8) and by2 <= (ry2 - ry1 + 8):
        return (rx1 + bx1, ry1 + by1, rx1 + bx2, ry1 + by2)
    return (bx1, by1, bx2, by2)


def find_arena_sweep_buttons(
    lines: Sequence[OcrLine],
    roi: tuple[int, int, int, int],
    frame_bgr: np.ndarray,
) -> tuple[ArenaSweepButtonCandidate, ...]:
    """从右侧按钮列 OCR 结果中定位全部「扫荡」按钮并附带安全点击点与视觉激活态。"""
    candidates: list[ArenaSweepButtonCandidate] = []
    for line in lines:
        txt = str(line.text or "").strip()
        if not txt or ARENA_SWEEP_BTN_KEYWORD not in txt:
            continue
        if any(bad in txt for bad in ARENA_SWEEP_BTN_FORBIDDEN_KEYWORDS):
            continue
        tx1, ty1, tx2, ty2 = _to_full_frame_bbox(line.bbox, roi)
        if tx2 < ARENA_BTN_X1 - 20 or ty1 < 340 or ty2 > 1330:
            continue
        btn_y1 = max(350, min(REF_WIN_H - 2, ty1 - 13))
        btn_y2 = max(btn_y1 + 40, min(1320, ty1 + 78))
        btn_bbox = (
            max(0, ARENA_BTN_X1),
            btn_y1,
            min(REF_WIN_W, ARENA_BTN_X2),
            btn_y2,
        )
        raw_y_mid = (ty1 + ty2) / 2.0 + 12.0
        y_mid = max(float(btn_y1 + 14), min(float(btn_y2 - 14), raw_y_mid))
        click_pt = pick_safe_arena_sweep_click(y_mid)
        if click_pt is None:
            continue
        vis_state, red_px, grey_px = classify_arena_sweep_button(frame_bgr, btn_bbox)
        candidates.append(
            ArenaSweepButtonCandidate(
                text=txt,
                text_bbox=(tx1, ty1, tx2, ty2),
                btn_bbox=btn_bbox,
                click_pt=click_pt,
                visual_state=vis_state,
                red_px=red_px,
                grey_px=grey_px,
            )
        )
    return tuple(candidates)


def compute_next_arena_sweep_due_ms(
    now_ms: int,
    *,
    remaining_tickets: int | None = None,
    max_tickets: int | None = None,
) -> int:
    """计算下一次竞技场扫荡到期时间戳（默认 0 余票时精确 9 小时；留票 >0 时防满 10 溢出）。"""
    now_i = int(now_ms)
    if (
        remaining_tickets is not None
        and max_tickets is not None
        and not isinstance(remaining_tickets, bool)
        and not isinstance(max_tickets, bool)
        and int(remaining_tickets) > 0
        and int(max_tickets) >= 2
    ):
        safe_hours = max(
            1,
            min(ARENA_SWEEP_INTERVAL_HOURS, int(max_tickets) - 1 - int(remaining_tickets)),
        )
        return now_i + safe_hours * 3600 * 1000
    return now_i + ARENA_SWEEP_INTERVAL_MS


def _is_arena_sweep_enabled(cfg_source: Any) -> bool:
    arena_cfg = cfg_source.get_config_slice("battle", "arena")
    if not isinstance(arena_cfg, Mapping):
        return False
    return bool(arena_cfg.get("enabled", False)) and bool(arena_cfg.get("sweep", False))


def _read_arena_keep_tickets(cfg_source: Any) -> int:
    arena_cfg = cfg_source.get_config_slice("battle", "arena")
    if not isinstance(arena_cfg, Mapping):
        return 0
    raw = arena_cfg.get("keepTickets", 0)
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def _extract_positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def read_arena_sweep_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = ARENA_MODULE_ID,
) -> int | None:
    """读取持久化或内存态中的竞技场扫荡下次到期时间戳（ms）。"""
    if not isinstance(runtime_state, Mapping):
        return None
    candidates: list[int] = []
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        val = _extract_positive_int(cooldowns.get(f"{module_id}:{ARENA_SWEEP_COOLDOWN_KEY}"))
        if val is not None:
            candidates.append(val)
    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        arena_cd = mod_cds.get(module_id)
        if isinstance(arena_cd, Mapping):
            val = _extract_positive_int(arena_cd.get(ARENA_SWEEP_COOLDOWN_KEY))
            if val is not None:
                candidates.append(val)
    if not candidates:
        return None
    return max(candidates)


async def _persist_arena_sweep_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
) -> None:
    """将下次竞技场扫荡冷却时间戳持久化写入 `cooldowns_json` 并同步上下文。"""
    namespaced_key = f"{module_id}:{ARENA_SWEEP_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = int(next_due_at_ms)
    mod_cds = dict(ctx.runtime_state.get("moduleCooldowns") or {})
    arena_cd = dict(mod_cds.get(module_id) or {})
    arena_cd[ARENA_SWEEP_COOLDOWN_KEY] = int(next_due_at_ms)
    mod_cds[module_id] = arena_cd

    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns
    updated_rt["moduleCooldowns"] = mod_cds
    ctx.runtime_state = updated_rt

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {ARENA_SWEEP_COOLDOWN_KEY: int(next_due_at_ms)},
            )
            if ctx.sink is None:
                rt_after = dict(ctx.runtime_state)
                flat_after = dict(rt_after.get("cooldowns") or {})
                flat_after[namespaced_key] = int(next_due_at_ms)
                rt_after["cooldowns"] = flat_after
                ctx.runtime_state = rt_after


# ---------------------------------------------------------------------------
# 一等自治任务单元：battle.arena:sweep
# ---------------------------------------------------------------------------


class BattleArenaSweepTask(BaseAutonomousTask):
    """竞技场每 9 小时扫荡完所有挑战券一等自治任务单元（零钻石、不点挑战）。"""

    descriptor = TaskDescriptor(
        task_id=ARENA_SWEEP_TASK_ID,
        display_name="竞技场定时扫荡",
        group_display_name=ARENA_CARD_NAME,
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=36,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("battle", "arena", "enabled"),
            ("battle", "arena", "sweep"),
            ("battle", "arena", "keepTickets"),
        ),
        implemented_config_paths=(
            "battle.arena.enabled",
            "battle.arena.sweep",
            "battle.arena.keepTickets",
        ),
    )

    def __init__(self, *, module_id: str = ARENA_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_arena_sweep_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = read_arena_sweep_next_due_ms(view.runtime_state, module_id=self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="cooldown_active",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报竞技场定时扫荡下次最早唤醒时刻（合并内存输出与双源持久化冷却）。"""
        if not _is_arena_sweep_enabled(view):
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self._module_id)
        due_out = _extract_positive_int(getattr(raw_out, "next_due_at_ms", None))
        if due_out is not None:
            candidates.append(due_out)

        rt_due = read_arena_sweep_next_due_ms(view.runtime_state, module_id=self._module_id)
        if rt_due is not None:
            candidates.append(rt_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="arena_sweep_due",
            reason="竞技场定时扫荡冷却到期",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

    def _inspect_arena_panel(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
    ) -> _ArenaPanelObservation:
        if _is_clean_hud(ctx, frame):
            return _ArenaPanelObservation(
                still_hud=True,
                matched_anchors=(),
                title_text="",
                subtitle_text="",
                panel_ready=False,
            )
        matched_anchors: list[str] = []
        if _match_anchor(ctx, frame, "red_back_btn"):
            matched_anchors.append("red_back_btn")

        title_lines = ocr_roi(ctx, frame, ARENA_TITLE_ROI, roi_name="arena_title")
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        subtitle_lines = ocr_roi(ctx, frame, ARENA_SUBTITLE_ROI, roi_name="arena_subtitle")
        subtitle_text = " ".join(ln.text.strip() for ln in subtitle_lines if ln.text.strip())

        title_matched = any(kw in title_text for kw in ARENA_TITLE_KEYWORDS)
        subtitle_matched = any(kw in subtitle_text for kw in ARENA_SUBTITLE_KEYWORDS)
        panel_ready = bool(title_matched or (subtitle_matched and matched_anchors))
        return _ArenaPanelObservation(
            still_hud=False,
            matched_anchors=tuple(matched_anchors),
            title_text=title_text,
            subtitle_text=subtitle_text,
            panel_ready=panel_ready,
        )

    def _read_tickets(
        self,
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        *,
        roi_name: str = "arena_tickets",
    ) -> tuple[int, int] | None:
        lines = ocr_roi(ctx, frame, ARENA_TICKET_ROI, roi_name=roi_name)
        text = " ".join(ln.text.strip() for ln in lines if ln.text.strip())
        return parse_arena_tickets(text)

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        wait_s = _settle_s(ctx)

        safe_click(
            ctx,
            CHALLENGE_BOTTOM_TAB_PT[0],
            CHALLENGE_BOTTOM_TAB_PT[1],
            label="battle:arena:open_challenge_drawer",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            ARENA_DRAWER_ENTRY_PT[0],
            ARENA_DRAWER_ENTRY_PT[1],
            label="battle:arena:open_arena_panel",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )

        # 稳态重抓最多 4 次，规避抽屉过渡帧
        entry_frame = capture_frame(ctx)
        obs = self._inspect_arena_panel(ctx, entry_frame)
        retry_sleep_s = min(0.25, max(0.0, wait_s))
        for _attempt in range(1, 4):
            if (not obs.still_hud) and obs.panel_ready:
                break
            raise_if_interrupted(ctx)
            if retry_sleep_s > 0.0:
                sleep_interruptible(ctx, retry_sleep_s)
            entry_frame = capture_frame(ctx)
            obs = self._inspect_arena_panel(ctx, entry_frame)

        if obs.still_hud:
            return EntryVerificationResult.failed(
                "竞技场面板未打开（仍停留在主界面）",
                target_name="竞技场面板",
                frame_id=entry_frame.frame_id,
            )
        if not obs.panel_ready:
            return EntryVerificationResult.failed(
                "未识别到「竞技场」标题或结算副标题，正交进场验真失败",
                target_name="竞技场面板",
                ocr_summary=f"{obs.title_text} {obs.subtitle_text}".strip(),
                frame_id=entry_frame.frame_id,
            )

        tickets = self._read_tickets(ctx, entry_frame, roi_name="arena_tickets")
        footer_lines = ocr_roi(ctx, entry_frame, ARENA_SELF_FOOTER_ROI, roi_name="arena_self_footer")
        rank_text = parse_arena_self_rank(
            " ".join(ln.text.strip() for ln in footer_lines if ln.text.strip())
        )

        return EntryVerificationResult.ok(
            target_name="竞技场面板",
            matched_anchors=obs.matched_anchors,
            ocr_summary=f"{obs.title_text} {obs.subtitle_text}".strip(),
            frame_id=entry_frame.frame_id,
            panel_session={
                "entry_frame": entry_frame,
                "subtitle_text": obs.subtitle_text,
                "tickets": tickets,
                "rank_text": rank_text,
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
        wait_s = _settle_s(ctx)
        sweep_settle_s = max(wait_s, 0.55) if wait_s > 0.0 else 0.0
        keep_tickets = _read_arena_keep_tickets(ctx)

        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["entry_frame"]
            if isinstance(ps.get("entry_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        rank_text: str | None = ps.get("rank_text")
        subtitle_text: str = str(ps.get("subtitle_text") or "")
        initial_tickets: tuple[int, int] | None = (
            ps["tickets"] if isinstance(ps.get("tickets"), tuple) else None
        )
        if (
            subtitle_text
            and any(kw in subtitle_text for kw in ARENA_EXPLICIT_NOOP_KEYWORDS)
            and (initial_tickets is None or initial_tickets[0] <= keep_tickets)
        ):
            res_noop = ArenaSweepResult(
                enabled=True,
                sweeps_done=0,
                tickets_before=initial_tickets[0] if initial_tickets is not None else None,
                tickets_after=initial_tickets[0] if initial_tickets is not None else None,
                tickets_max=initial_tickets[1] if initial_tickets is not None else None,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                skipped_reason="arena_unavailable_noop",
            )
            ctx.set_module_output(self._module_id, res_noop)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="竞技场面板已验真且当前处于结算/未开放状态",
            )

        if initial_tickets is None:
            initial_tickets = self._read_tickets(ctx, cur_frame, roi_name="arena_tickets")
            if initial_tickets is None and wait_s > 0.0:
                sleep_interruptible(ctx, min(0.3, wait_s))
                cur_frame = capture_frame(ctx)
                initial_tickets = self._read_tickets(ctx, cur_frame, roi_name="arena_tickets")

        # 严格防假阳性红线：票数 OCR 空读或格式无法解析时，绝不盲点、绝不写 9 小时冷却！
        if initial_tickets is None:
            res_err = ArenaSweepResult(
                enabled=True,
                sweeps_done=0,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                skipped_reason="tickets_ocr_unreadable",
            )
            ctx.set_module_output(self._module_id, res_err)
            return TaskExecutionDraft(
                status=TaskOutcomeStatus.DEGRADED,
                claimed_made_progress=False,
                error_reason="竞技场挑战券数量 OCR 空读或格式异常，禁止盲点或误写 9 小时冷却",
            )

        tickets_before, tickets_max = initial_tickets
        cur_tickets = tickets_before
        sweeps_done = 0
        no_change_attempts = 0
        was_preempted = False
        fatal_error: str = ""
        daily_reward_progress: str | None = None
        action_evidences: list[ActionEvidence] = []

        # 进场已无待扫荡余票（如 0/10 或 <= keepTickets）：零点击合法顺延下一轮 9 小时冷却
        if cur_tickets <= keep_tickets:
            now_ts = ctx.now_ms()
            next_due = compute_next_arena_sweep_due_ms(
                now_ts,
                remaining_tickets=cur_tickets,
                max_tickets=tickets_max,
            )
            await _persist_arena_sweep_cooldown(
                ctx, module_id=self._module_id, next_due_at_ms=next_due
            )
            res_empty = ArenaSweepResult(
                enabled=True,
                sweeps_done=0,
                tickets_before=tickets_before,
                tickets_after=cur_tickets,
                tickets_max=tickets_max,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                next_due_at_ms=next_due,
                skipped_reason="no_tickets_to_sweep",
            )
            ctx.set_module_output(self._module_id, res_empty)
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"当前余票 {cur_tickets}/{tickets_max}（留票线 {keep_tickets}），"
                    f"下次扫荡 {_format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=False,
            )

        def _sample_post_sweep(
            btn_bbox: tuple[int, int, int, int],
        ) -> tuple[
            CapturedFrame,
            tuple[int, int] | None,
            str,
            bool,
            ArenaSweepButtonState,
        ]:
            frame_s = capture_frame(ctx)
            tickets_s = self._read_tickets(ctx, frame_s, roi_name="arena_tickets")
            toast_lines_s = ocr_roi(
                ctx, frame_s, ARENA_SWEEP_TOAST_ROI, roi_name="arena_sweep_toast"
            )
            toast_text_s = " ".join(
                ln.text.strip() for ln in toast_lines_s if ln.text.strip()
            )
            toast_ok_s = any(kw in toast_text_s for kw in ARENA_SWEEP_TOAST_KEYWORDS)
            btn_state_s, _, _ = classify_arena_sweep_button(frame_s.frame_bgr, btn_bbox)
            return frame_s, tickets_s, toast_text_s, toast_ok_s, btn_state_s

        def _is_verified_transition(
            *,
            before_tickets: int,
            before_btn_state: ArenaSweepButtonState,
            tickets_s: tuple[int, int] | None,
            btn_state_s: ArenaSweepButtonState,
        ) -> tuple[bool, bool, bool]:
            # 票数可读时仅以票数严格递减为权威依据，绝不被上一票残留飘字掩盖未扣票；
            # 票数 OCR 暂空读时仅在最后一票（before==1）且观测到按钮红转灰正交跃迁时放行。
            t_dec = bool(tickets_s is not None and tickets_s[0] < before_tickets)
            b_grey = bool(
                before_btn_state is ArenaSweepButtonState.ACTIVE_RED
                and btn_state_s is ArenaSweepButtonState.DISABLED_GREY
            )
            if tickets_s is not None:
                return t_dec, t_dec, b_grey
            return bool(b_grey and before_tickets == 1), False, b_grey

        while sweeps_done < MAX_ARENA_SWEEPS_PER_RUN and cur_tickets > keep_tickets:
            raise_if_interrupted(ctx)
            if _is_clean_hud(ctx, cur_frame):
                fatal_error = "竞技场扫荡途中意外退回主界面"
                break

            btn_lines = ocr_roi(
                ctx, cur_frame, ARENA_OPPONENT_BTNS_ROI, roi_name="arena_opponent_btns"
            )
            candidates = find_arena_sweep_buttons(
                btn_lines, ARENA_OPPONENT_BTNS_ROI, cur_frame.frame_bgr
            )
            if not candidates:
                fatal_error = "竞技场未检测到可扫荡对手行（严禁改点挑战或刷新对手）"
                break

            active_cands = [
                c
                for c in candidates
                if c.visual_state is ArenaSweepButtonState.ACTIVE_RED
            ]
            if not active_cands:
                # 严格 HSV 激活红态守卫：按钮呈灰色禁用或被遮挡/错位呈未知态时严禁点击（防误弹买票或盲点）
                seen_states = ",".join(c.visual_state.value for c in candidates)
                fatal_error = (
                    f"竞技场扫荡按钮未通过 HSV 激活红态守卫（states={seen_states}, "
                    f"OCR={cur_tickets}/{tickets_max}），已中止并禁止写入冷却"
                )
                break

            chosen = active_cands[0]
            safe_click(
                ctx,
                chosen.click_pt[0],
                chosen.click_pt[1],
                label=f"battle:arena:sweep_{sweeps_done + 1}",
                safe_radius_px=ARENA_SWEEP_CLICK_SAFE_RADIUS_PX,
                settle_s=sweep_settle_s,
            )

            (
                after_frame,
                after_tickets,
                toast_text,
                toast_matched,
                after_btn_state,
            ) = _sample_post_sweep(chosen.btn_bbox)
            transition_verified, ticket_decreased, button_turned_grey = _is_verified_transition(
                before_tickets=cur_tickets,
                before_btn_state=chosen.visual_state,
                tickets_s=after_tickets,
                btn_state_s=after_btn_state,
            )

            # 若实机网络略慢（550ms 尚未刷新票数也未发生红转灰），补采一次稳态帧再裁决
            if wait_s > 0.0 and not transition_verified:
                sleep_interruptible(ctx, min(0.4, wait_s))
                (
                    after_frame,
                    after_tickets,
                    toast_text,
                    toast_matched,
                    after_btn_state,
                ) = _sample_post_sweep(chosen.btn_bbox)
                (
                    transition_verified,
                    ticket_decreased,
                    button_turned_grey,
                ) = _is_verified_transition(
                    before_tickets=cur_tickets,
                    before_btn_state=chosen.visual_state,
                    tickets_s=after_tickets,
                    btn_state_s=after_btn_state,
                )

            if not transition_verified:
                no_change_attempts += 1
                cur_frame = after_frame
                if after_tickets is not None:
                    cur_tickets = after_tickets[0]
                if no_change_attempts >= ARENA_NO_CHANGE_LIMIT:
                    break
                continue

            no_change_attempts = 0
            prev_tickets = cur_tickets
            if after_tickets is not None:
                cur_tickets = after_tickets[0]
                tickets_max = after_tickets[1]
            else:
                # 仅在 cur_tickets == 1 且观测到红转灰时抵达此分支
                cur_tickets = 0

            sweeps_done += 1
            parsed_daily = parse_arena_daily_reward_progress(toast_text)
            if parsed_daily:
                daily_reward_progress = parsed_daily

            delta = max(1, prev_tickets - cur_tickets)
            action_evidences.append(
                ActionEvidence(
                    kind="arena_sweep",
                    summary=(
                        f"竞技场扫荡成功（余票 {prev_tickets}->{cur_tickets}/{tickets_max}"
                        + (f"，{toast_text}" if toast_matched else "")
                        + "）"
                    ),
                    before=prev_tickets,
                    after=cur_tickets,
                    delta=delta,
                    verified=True,
                    frame_id=after_frame.frame_id,
                    meta={
                        "ticketDecreased": ticket_decreased,
                        "toastMatched": toast_matched,
                        "buttonTurnedGrey": button_turned_grey,
                        "clickPt": [round(chosen.click_pt[0], 1), round(chosen.click_pt[1], 1)],
                    },
                )
            )
            cur_frame = after_frame

            if cur_tickets <= keep_tickets:
                break
            if ctx.should_preempt():
                was_preempted = True
                break

        def _build_sweep_event(*, next_due_at_ms: int | None = None) -> TaskEventContribution | None:
            if sweeps_done <= 0:
                return None
            desc = (
                f"扫荡 {sweeps_done} 次（余票 {tickets_before}→{cur_tickets}/{tickets_max}）"
                + (f" · 排名 #{rank_text}" if rank_text else "")
            )
            meta: dict[str, Any] = {
                "sweepsDone": sweeps_done,
                "ticketsBefore": tickets_before,
                "ticketsAfter": cur_tickets,
                "ticketsMax": tickets_max,
                "keepTickets": keep_tickets,
                "rankText": rank_text,
                "dailyRewardProgress": daily_reward_progress,
                "preempted": was_preempted,
            }
            if next_due_at_ms is not None:
                desc += f" · 下次扫荡 {_format_shanghai_hhmmss(next_due_at_ms)}"
                meta["nextDueAt"] = next_due_at_ms
            return TaskEventContribution(
                module=ARENA_CARD_NAME,
                title=("竞技场扫荡让权撤回" if was_preempted else "竞技场挑战券扫荡完成"),
                desc=desc,
                status="success",
                meta=meta,
            )

        # 异常降级：绝不写入 9 小时冷却
        if fatal_error:
            res_deg = ArenaSweepResult(
                enabled=True,
                sweeps_done=sweeps_done,
                tickets_before=tickets_before,
                tickets_after=cur_tickets,
                tickets_max=tickets_max,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                daily_reward_progress=daily_reward_progress,
                skipped_reason=fatal_error,
            )
            ctx.set_module_output(self._module_id, res_deg)
            return TaskExecutionDraft(
                status=TaskOutcomeStatus.DEGRADED,
                claimed_made_progress=sweeps_done > 0,
                action_evidences=tuple(action_evidences),
                error_reason=fatal_error,
                event=_build_sweep_event(),
            )

        # 软抢占撤回（余票尚未扫完）：严禁写入 9 小时冷却，待高优任务完成后继续扫完剩余票
        if was_preempted:
            res_preempt = ArenaSweepResult(
                enabled=True,
                sweeps_done=sweeps_done,
                tickets_before=tickets_before,
                tickets_after=cur_tickets,
                tickets_max=tickets_max,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                daily_reward_progress=daily_reward_progress,
                preempted=True,
            )
            ctx.set_module_output(self._module_id, res_preempt)
            return TaskExecutionDraft.preempted(
                claimed_made_progress=sweeps_done > 0,
                action_evidences=tuple(action_evidences),
                resume_context={
                    "sweepsDone": sweeps_done,
                    "ticketsRemaining": cur_tickets,
                },
                event=_build_sweep_event(),
            )

        # 目标达成（已扫完至留票线）：持久化写入下一轮 9 小时冷却
        if cur_tickets <= keep_tickets:
            now_ts = ctx.now_ms()
            next_due = compute_next_arena_sweep_due_ms(
                now_ts,
                remaining_tickets=cur_tickets,
                max_tickets=tickets_max,
            )
            await _persist_arena_sweep_cooldown(
                ctx, module_id=self._module_id, next_due_at_ms=next_due
            )
            res_ok = ArenaSweepResult(
                enabled=True,
                sweeps_done=sweeps_done,
                tickets_before=tickets_before,
                tickets_after=cur_tickets,
                tickets_max=tickets_max,
                keep_tickets=keep_tickets,
                rank_text=rank_text,
                daily_reward_progress=daily_reward_progress,
                next_due_at_ms=next_due,
            )
            ctx.set_module_output(self._module_id, res_ok)
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=(
                    f"竞技场扫荡 {sweeps_done} 次完成（余票 {cur_tickets}/{tickets_max}），"
                    f"下次 {_format_shanghai_hhmmss(next_due)}"
                ),
                claimed_made_progress=sweeps_done > 0,
                action_evidences=tuple(action_evidences),
                event=_build_sweep_event(next_due_at_ms=next_due),
            )

        # 未扫完（例如连续无变化或触及单轮安全上限）：严禁写入 9 小时冷却
        res_incomplete = ArenaSweepResult(
            enabled=True,
            sweeps_done=sweeps_done,
            tickets_before=tickets_before,
            tickets_after=cur_tickets,
            tickets_max=tickets_max,
            keep_tickets=keep_tickets,
            rank_text=rank_text,
            daily_reward_progress=daily_reward_progress,
            skipped_reason=(
                "sweep_no_observable_change"
                if no_change_attempts >= ARENA_NO_CHANGE_LIMIT
                else "max_sweeps_per_run_reached"
            ),
        )
        ctx.set_module_output(self._module_id, res_incomplete)
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=sweeps_done > 0,
            action_evidences=tuple(action_evidences),
            unmet_goal_without_progress=(sweeps_done == 0 and no_change_attempts > 0),
            no_change_attempts=no_change_attempts,
            no_change_limit_hit=(no_change_attempts >= ARENA_NO_CHANGE_LIMIT),
            event=_build_sweep_event(),
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        withdraw_via_red_back_to_clean_hud(
            ctx,
            label_prefix="battle:arena:exit",
            max_steps=3,
            back_pt=RED_BACK_PT,
            safe_radius_px=4.0,
        )


# ---------------------------------------------------------------------------
# 薄宿主模块：BattleArenaModule 与「竞技场」日志卡片投影
# ---------------------------------------------------------------------------


def _build_arena_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: ArenaSweepResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """构建「竞技场」日志卡片投影。"""
    stored_due = read_arena_sweep_next_due_ms(ctx.runtime_state, module_id=module_id)
    next_due = (
        result.next_due_at_ms
        if result is not None and result.next_due_at_ms is not None
        else stored_due
    )

    if not enabled:
        return CardContribution(
            card_name=ARENA_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": "竞技场定时扫荡未开启",
                "desc": "可在「挑战 → 竞技场」开启总开关与「自动扫荡」（每 9 小时扫荡完所有挑战券）",
            },
            header_stats=[
                {"label": "自动扫荡", "value": "已关闭", "color": "gray"},
                {"label": "付费门禁", "value": "零钻石纯扫荡"},
            ],
            kv_list=[
                {"label": "自动扫荡", "value": "关闭"},
                {"label": "扫荡周期", "value": f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时"},
            ],
        )

    in_cooldown = next_due is not None and now_ms < next_due
    rank_label = f"#{result.rank_text}" if (result and result.rank_text) else "--"
    if result is not None and result.tickets_after is not None and result.tickets_max is not None:
        ticket_label = f"{result.tickets_after}/{result.tickets_max}"
    elif result is not None and result.tickets_before is not None and result.tickets_max is not None:
        ticket_label = f"{result.tickets_before}/{result.tickets_max}"
    else:
        ticket_label = "--"

    if result is None:
        return CardContribution(
            card_name=ARENA_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting" if in_cooldown else "info",
                "title": (
                    f"冷却中，下次扫荡 {_format_shanghai_hhmmss(next_due)}"
                    if in_cooldown
                    else "等待本轮进入竞技场扫荡挑战券"
                ),
                "desc": f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时自动扫荡完所有挑战券（零钻石、不买票、不点挑战）",
            },
            header_stats=[
                {
                    "label": "下次扫荡",
                    "value": _format_shanghai_hhmmss(next_due) if in_cooldown else "待巡检",
                    "color": "blue" if in_cooldown else "gray",
                },
                {"label": "付费门禁", "value": "零钻石纯扫荡"},
            ],
            kv_list=[
                {"label": "扫荡周期", "value": f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时"},
                {"label": "下次扫荡", "value": _format_shanghai_hhmmss(next_due)},
            ],
        )

    if result.sweeps_done > 0 and not result.preempted and not result.skipped_reason:
        latest = {
            "ts": now_ms,
            "status": "success",
            "title": f"竞技场扫荡完成（本轮 {result.sweeps_done} 次，余票 {ticket_label}）",
            "desc": f"当前排名 {rank_label} · 下次扫荡 {_format_shanghai_hhmmss(next_due)}",
        }
    elif result.skipped_reason == "no_tickets_to_sweep":
        latest = {
            "ts": now_ms,
            "status": "waiting",
            "title": f"当前余票 {ticket_label} 无需扫荡，顺延至 {_format_shanghai_hhmmss(next_due)}",
            "desc": f"当前排名 {rank_label} · 保留线 {result.keep_tickets} 张",
        }
    elif result.preempted:
        latest = {
            "ts": now_ms,
            "status": "info",
            "title": f"竞技场扫荡让权撤回（已扫 {result.sweeps_done} 次，余票 {ticket_label}）",
            "desc": "高优任务完成后将继续扫完剩余挑战券",
        }
    else:
        latest = {
            "ts": now_ms,
            "status": "warning",
            "title": "竞技场扫荡未全部完成",
            "desc": f"原因：{result.skipped_reason or 'unknown'}（余票 {ticket_label}）",
        }

    header_stats: list[dict[str, Any]] = [
        {"label": "当前排名", "value": rank_label, "color": "blue" if rank_label != "--" else "gray"},
        {"label": "本轮扫荡", "value": f"{result.sweeps_done} 次", "color": "green" if result.sweeps_done > 0 else "gray"},
        {"label": "剩余挑战券", "value": ticket_label},
        {
            "label": "下次扫荡",
            "value": _format_shanghai_hhmmss(next_due),
            "color": "green" if result.sweeps_done > 0 else "blue",
        },
    ]
    kv_list: list[dict[str, Any]] = [
        {"label": "当前排名", "value": rank_label},
        {"label": "剩余挑战券", "value": ticket_label},
        {"label": "保留挑战券", "value": f"{result.keep_tickets} 张"},
        {"label": "扫荡周期", "value": f"每 {ARENA_SWEEP_INTERVAL_HOURS} 小时"},
        {"label": "下次扫荡", "value": _format_shanghai_hhmmss(next_due)},
        {"label": "安全红线", "value": "仅点击纯免费扫荡，严禁触碰买票与挑战按钮"},
    ]
    if result.daily_reward_progress:
        kv_list.insert(3, {"label": "今日奖励次数", "value": result.daily_reward_progress})

    return CardContribution(
        card_name=ARENA_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest=latest,
        header_stats=header_stats,
        kv_list=kv_list,
    )


class BattleArenaModule(BaseGameplayModule):
    """竞技场玩法模块薄宿主（`battle.arena`，每 9 小时自动扫荡完所有挑战券）。"""

    descriptor = ModuleDescriptor(
        module_id=ARENA_MODULE_ID,
        target_card=ARENA_CARD_NAME,
        domain="battle",
        priority=34,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._sweep_task = BattleArenaSweepTask(module_id=ARENA_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._sweep_task,)

    def build_role_card_contribution(self, ctx: CycleContext) -> dict[str, Any]:
        arena_out = ctx.get_module_output(ARENA_MODULE_ID)
        arena_rank_raw = (
            str(getattr(arena_out, "rank_text", "") or "").strip()
            if arena_out is not None
            else ""
        )
        arena_rank: int | str = int(arena_rank_raw) if arena_rank_raw.isdigit() else "--"
        return {"arenaRank": arena_rank}

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        raw_out = ctx.get_module_output(ARENA_MODULE_ID)
        result = raw_out if isinstance(raw_out, ArenaSweepResult) else None
        enabled = _is_arena_sweep_enabled(ctx)
        return _build_arena_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=result,
            enabled=enabled,
            now_ms=ctx.now_ms(),
        )


__all__ = [
    "ARENA_BTN_ACTIVE_GREY_MAX_PX",
    "ARENA_BTN_ACTIVE_RED_MIN_PX",
    "ARENA_BTN_DISABLED_GREY_MIN_PX",
    "ARENA_BTN_DISABLED_RED_MAX_PX",
    "ARENA_BTN_X1",
    "ARENA_BTN_X2",
    "ARENA_CARD_NAME",
    "ARENA_DRAWER_ENTRY_PT",
    "ARENA_EXPLICIT_NOOP_KEYWORDS",
    "ARENA_MODULE_ID",
    "ARENA_NO_CHANGE_LIMIT",
    "ARENA_OPPONENT_BTNS_ROI",
    "ARENA_SELF_FOOTER_ROI",
    "ARENA_SUBTITLE_KEYWORDS",
    "ARENA_SUBTITLE_ROI",
    "ARENA_SWEEP_BTN_FORBIDDEN_KEYWORDS",
    "ARENA_SWEEP_BTN_KEYWORD",
    "ARENA_SWEEP_CLICK_SAFE_RADIUS_PX",
    "ARENA_SWEEP_COOLDOWN_FULL_KEY",
    "ARENA_SWEEP_COOLDOWN_KEY",
    "ARENA_SWEEP_INTERVAL_HOURS",
    "ARENA_SWEEP_INTERVAL_MS",
    "ARENA_SWEEP_SAFE_X_CANDIDATES",
    "ARENA_SWEEP_TASK_ID",
    "ARENA_SWEEP_TOAST_KEYWORDS",
    "ARENA_SWEEP_TOAST_ROI",
    "ARENA_TICKET_ROI",
    "ARENA_TITLE_KEYWORDS",
    "ARENA_TITLE_ROI",
    "ArenaSweepButtonCandidate",
    "ArenaSweepButtonState",
    "ArenaSweepResult",
    "BattleArenaModule",
    "BattleArenaSweepTask",
    "MAX_ARENA_SWEEPS_PER_RUN",
    "classify_arena_sweep_button",
    "compute_next_arena_sweep_due_ms",
    "find_arena_sweep_buttons",
    "parse_arena_daily_reward_progress",
    "parse_arena_self_rank",
    "parse_arena_tickets",
    "pick_safe_arena_sweep_click",
    "read_arena_sweep_next_due_ms",
]
