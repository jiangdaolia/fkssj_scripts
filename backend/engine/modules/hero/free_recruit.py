"""英雄 · 纯免费倒计时招募自治任务模块与英雄/藏品共享纯免费探针/卡片构建器（`hero.recruit` → `hero.recruit:free`，Issue #196）。

架构与安全契约：
- 英雄纯免费招募（`hero.recruit`）与藏品纯免费搜集（`antique.recruit`）为彼此独立的细粒度模块，
  各自独立维护冷却倒计时（`runtime_state["cooldowns"]`），分别原生投影至「英雄」与「藏品」日志卡片；
- 复用 `backend.engine.modules.hero.ad_recruit` 的共享进出场导航、双锚点验真与撤退 helper（遵循
  `CODING_STANDARDS.md` 第 3 条去重）；
- 绝不触发激励广告、绝不消耗招募卡/藏品券：仅当左按钮同时满足「绿色像素占绝对主导 + OCR 含 `免费`
  且无耗券/倒计时文案」时才点击左半区安全点 `(230.0, 1260.0)`（距最近 10 类硬黑名单 `85px`，0 命中）；
- 领取完成或冷却态零点击观测到 `HH:MM:SS后免费` 后，以实测 OCR 倒计时持久化写入 `next_due_at_ms`
  并返回 `WAITING_SCHEDULE`，冷却期零切屏，到点自动唤醒。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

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
    TaskRole,
    WithdrawReason,
)
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.hero.ad_recruit import (
    HERO_TAB_SAFE_PT,
    RecruitTarget,
    enter_recruit_panel,
    verify_recruit_panel_context,
    withdraw_recruit_panel,
)
from backend.engine.modules.hero.batch_recruit import (
    HERO_BATCH_RECRUIT_TASK_ID,
    HeroBatchRecruitTask,
    is_hero_paid_recruit_enabled,
    merge_batch_recruit_into_card,
)
from backend.engine.modules.island._vision_helpers import (
    capture_frame,
    is_clean_hud_frame as _is_clean_hud,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

# ---------------------------------------------------------------------------
# 纯免费倒计时实机标定真值（894×1674 基准，全部 0 命中 10 类付费硬黑名单）
# ---------------------------------------------------------------------------

HERO_FREE_RECRUIT_MODULE_ID: str = "hero.recruit"
HERO_FREE_RECRUIT_TASK_ID: str = "hero.recruit:free"
FREE_RECRUIT_COOLDOWN_KEY: str = "free_next_due_at"

# 左按钮区域与上方 `HH:MM:SS后免费` 胶囊条 ROI
RECRUIT_LEFT_BTN_ROI: tuple[int, int, int, int] = (120, 1180, 420, 1340)
RECRUIT_FREE_COUNTDOWN_ROI: tuple[int, int, int, int] = (130, 1135, 410, 1205)

# 左按钮范围 (145, 1208, 389, 1312)；右半区 x>=315 与 shortage_modal_buy_diamond(315..585, 1215..1350) 重叠，
# 左半区安全点 (230.0, 1260.0) 完整落在绿色按钮内部且距最近黑名单净余量 85.0px，0 命中零豁免。
RECRUIT_FREE_CLICK_SAFE_PT: tuple[float, float] = (230.0, 1260.0)

# 按 894×1674 面积归一化后的绿/蓝像素判定阈值（实机绿按钮 ≈ 21500px，蓝按钮 ≈ 21400~22700px）
FREE_BTN_GREEN_PX_MIN: float = 8000.0
FREE_BTN_BLUE_PX_MAX_FOR_READY: float = 4000.0
COOLING_BTN_BLUE_PX_MIN: float = 8000.0
COOLING_BTN_GREEN_PX_MAX: float = 3000.0

# 冷却唤醒缓冲与倒计时 OCR 偶发缺失时的短保底重检间隔（绝不硬编码 12h/24h）
FREE_RECRUIT_COOLDOWN_BUFFER_MS: int = 5_000
FREE_RECRUIT_FALLBACK_RECHECK_S: int = 300

# 耗券/非免费态排斥词（对去空格后的按钮 OCR 执行子串拦截）：
# - "招募1次"/"搜集1次"/"1次"：蓝按钮耗券文案；
# - "ROTH"：英雄抽卡券图标正面英文标识（实机 Apple Vision 稳定识作 "ROTH 1"）；
# - "后免费"：防止左按钮 ROI 上沿与上方倒计时条 ROI 纵向重叠(y=1180..1205)时将 "HH:MM:SS后免费" 误判为 "免费"。
_PAID_OR_COUNTDOWN_BTN_KEYWORDS: tuple[str, ...] = (
    "招募1次",
    "搜集1次",
    "1次",
    "ROTH",
    "后免费",
)
_HMS_COUNTDOWN_RE = re.compile(
    r"(?<![0-9])([0-9Il|Oo]{1,3})(?:\s*[:：]\s*([0-9Il|Oo]{2})\s*[:：.\s]\s*|\s+([0-9Il|Oo]{2})\s*[:：]\s*)([0-9Il|Oo]{2})(?![0-9])"
)
_MS_COUNTDOWN_RE = re.compile(r"([0-9Il|Oo]{1,2})\s*[:：]\s*([0-9Il|Oo]{2})\s*(?:后\s*免费|免费)")
_MAX_REASONABLE_COUNTDOWN_S: int = 168 * 3600  # 最多 7 天，拦截无关大数字误识

FreeRecruitState = Literal["ready", "cooling", "unknown"]


@dataclass(frozen=True)
class FreeRecruitProbe:
    """左按钮纯免费就绪/冷却三态视觉+OCR探针结果。"""

    state: FreeRecruitState
    green_px_ref: float
    blue_px_ref: float
    countdown_s: int | None
    countdown_ocr: str
    btn_ocr: str


@dataclass(frozen=True)
class FreeRecruitOutcomeSnapshot:
    """当轮纯免费招募/搜集执行结果快照（供卡片投影消费）。"""

    verified: bool
    claimed: bool
    state: FreeRecruitState
    countdown_s: int | None
    next_due_at_ms: int | None
    summary: str = ""
    fallback_recheck: bool = False


def _clean_ocr_digits(raw: str) -> int:
    fixed = (
        raw.replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("O", "0")
        .replace("o", "0")
    )
    return int(fixed)


def parse_free_recruit_countdown_s(ocr_text: str) -> int | None:
    """解析按钮上方 `HH:MM:SS后免费`（或 `MM:SS后免费`）倒计时秒数。"""
    text = str(ocr_text or "").strip()
    if not text:
        return None

    m = _HMS_COUNTDOWN_RE.search(text)
    if m is not None:
        hours = _clean_ocr_digits(m.group(1))
        raw_min = m.group(2) if m.group(2) is not None else m.group(3)
        minutes = _clean_ocr_digits(raw_min)
        seconds = _clean_ocr_digits(m.group(4))
        if minutes >= 60 or seconds >= 60:
            return None
        total = hours * 3600 + minutes * 60 + seconds
        if 0 < total <= _MAX_REASONABLE_COUNTDOWN_S:
            return total
        return None

    m_ms = _MS_COUNTDOWN_RE.search(text)
    if m_ms is not None:
        minutes = _clean_ocr_digits(m_ms.group(1))
        seconds = _clean_ocr_digits(m_ms.group(2))
        if minutes >= 60 or seconds >= 60:
            return None
        total = minutes * 60 + seconds
        if 0 < total <= _MAX_REASONABLE_COUNTDOWN_S:
            return total
    return None


def measure_recruit_left_btn_colors(frame_bgr: np.ndarray) -> tuple[float, float]:
    """统计左按钮 ROI 归一化至 894×1674 等效画布面积的 `(green_px_ref, blue_px_ref)`。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0.0, 0.0
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = RECRUIT_LEFT_BTN_ROI
    if w == REF_WIN_W and h == REF_WIN_H:
        crop = crop_ref(frame_bgr, x1, y1, x2, y2)
        scale_area = 1.0
    else:
        sx = w / float(REF_WIN_W)
        sy = h / float(REF_WIN_H)
        crop = crop_ref(
            frame_bgr,
            int(round(x1 * sx)),
            int(round(y1 * sy)),
            int(round(x2 * sx)),
            int(round(y2 * sy)),
        )
        scale_area = max(sx * sy, 1e-6)
    if crop.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    green_mask = (
        (hsv[:, :, 0] >= 35)
        & (hsv[:, :, 0] <= 85)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 100)
    )
    blue_mask = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 130)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 100)
    )
    green_ref = round(float(int(green_mask.sum())) / scale_area, 1)
    blue_ref = round(float(int(blue_mask.sum())) / scale_area, 1)
    return green_ref, blue_ref


def probe_free_recruit_state(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> FreeRecruitProbe:
    """结合左按钮绿/蓝 HSV 颜色分布与按钮/倒计时条 OCR，给出严格防误耗券的三态分类。"""
    green_px, blue_px = measure_recruit_left_btn_colors(frame.frame_bgr)
    cd_lines = ocr_roi(ctx, frame, RECRUIT_FREE_COUNTDOWN_ROI, roi_name="recruit_free_countdown")
    btn_lines = ocr_roi(ctx, frame, RECRUIT_LEFT_BTN_ROI, roi_name="recruit_left_btn")
    cd_text = " ".join(ln.text.strip() for ln in cd_lines if ln.text.strip())
    btn_text = " ".join(ln.text.strip() for ln in btn_lines if ln.text.strip())

    countdown_s = parse_free_recruit_countdown_s(cd_text)
    btn_countdown_s = parse_free_recruit_countdown_s(btn_text)
    if countdown_s is None and btn_countdown_s is not None:
        countdown_s = btn_countdown_s
    btn_compact = re.sub(r"\s+", "", btn_text)
    has_free_kw = "免费" in btn_compact
    has_paid_or_cd_kw = any(kw in btn_compact for kw in _PAID_OR_COUNTDOWN_BTN_KEYWORDS)

    is_strong_green = (
        green_px >= FREE_BTN_GREEN_PX_MIN
        and blue_px <= FREE_BTN_BLUE_PX_MAX_FOR_READY
        and green_px >= blue_px * 3.0
    )
    is_strong_blue = (
        blue_px >= COOLING_BTN_BLUE_PX_MIN
        and green_px <= COOLING_BTN_GREEN_PX_MAX
        and blue_px >= green_px * 2.0
    )

    # 1. 优先拦截冷却态（强蓝按钮，或存在明确倒计时且非强绿按钮），100% 防止误耗抽卡券/藏品券
    if is_strong_blue or (countdown_s is not None and not is_strong_green):
        return FreeRecruitProbe(
            state="cooling",
            green_px_ref=green_px,
            blue_px_ref=blue_px,
            countdown_s=countdown_s,
            countdown_ocr=cd_text,
            btn_ocr=btn_text,
        )

    # 2. 强绿按钮 + OCR 含「免费」+ 无倒计时 + 无耗券/倒计时后缀词 -> 确凿免费就绪
    if is_strong_green and has_free_kw and not has_paid_or_cd_kw and countdown_s is None:
        return FreeRecruitProbe(
            state="ready",
            green_px_ref=green_px,
            blue_px_ref=blue_px,
            countdown_s=None,
            countdown_ocr=cd_text,
            btn_ocr=btn_text,
        )

    return FreeRecruitProbe(
        state="unknown",
        green_px_ref=green_px,
        blue_px_ref=blue_px,
        countdown_s=countdown_s,
        countdown_ocr=cd_text,
        btn_ocr=btn_text,
    )


def is_hero_free_recruit_enabled(cfg_or_view: Any) -> bool:
    """校验「英雄 › 免费招募」纯免费开关 `hero.recruit.enabled`。"""
    desired = (
        cfg_or_view
        if isinstance(cfg_or_view, Mapping)
        else getattr(cfg_or_view, "desired_config", None)
    )
    if not isinstance(desired, Mapping):
        return False
    hero_cfg = desired.get("hero")
    if not isinstance(hero_cfg, Mapping):
        return False
    recruit_cfg = hero_cfg.get("recruit")
    return isinstance(recruit_cfg, Mapping) and bool(recruit_cfg.get("enabled", False))


def compute_free_recruit_next_due_ms(
    now_ms: int,
    countdown_s: int | None,
) -> tuple[int, bool]:
    """计算纯免费下次唤醒毫秒时间戳；返回 `(next_due_at_ms, is_fallback_recheck)`。"""
    fallback_recheck = countdown_s is None
    effective_s = countdown_s if countdown_s is not None else FREE_RECRUIT_FALLBACK_RECHECK_S
    buffer_ms = 0 if fallback_recheck else FREE_RECRUIT_COOLDOWN_BUFFER_MS
    return int(now_ms) + int(effective_s) * 1000 + buffer_ms, fallback_recheck


def read_free_recruit_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    """从 `runtime_state['cooldowns']` 或 `moduleCooldowns` 读取纯免费倒计时下次到期毫秒时间戳。"""
    if not isinstance(runtime_state, Mapping):
        return None
    namespaced_key = f"{module_id}:{FREE_RECRUIT_COOLDOWN_KEY}"
    candidates: list[int] = []

    flat_cds = runtime_state.get("cooldowns")
    if isinstance(flat_cds, Mapping):
        raw = flat_cds.get(namespaced_key)
        if raw is not None and not isinstance(raw, bool):
            try:
                val = int(raw)
                if val > 0:
                    candidates.append(val)
            except (TypeError, ValueError):
                pass

    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        m_cd = mod_cds.get(module_id)
        if isinstance(m_cd, Mapping):
            raw_m = m_cd.get(FREE_RECRUIT_COOLDOWN_KEY)
            if raw_m is not None and not isinstance(raw_m, bool):
                try:
                    val = int(raw_m)
                    if val > 0:
                        candidates.append(val)
                except (TypeError, ValueError):
                    pass

    return max(candidates) if candidates else None


async def persist_free_recruit_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
) -> None:
    """将纯免费下次到期时间戳持久化写入 `runtime_state['cooldowns']` 与底层存储。"""
    namespaced_key = f"{module_id}:{FREE_RECRUIT_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = int(next_due_at_ms)
    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns
    mod_cds_raw = updated_rt.get("moduleCooldowns")
    mod_cds = dict(mod_cds_raw) if isinstance(mod_cds_raw, Mapping) else {}
    cur_mod_cd = dict(mod_cds.get(module_id) or {}) if isinstance(mod_cds.get(module_id), Mapping) else {}
    cur_mod_cd[FREE_RECRUIT_COOLDOWN_KEY] = int(next_due_at_ms)
    mod_cds[module_id] = cur_mod_cd
    updated_rt["moduleCooldowns"] = mod_cds
    ctx.runtime_state = updated_rt

    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {FREE_RECRUIT_COOLDOWN_KEY: int(next_due_at_ms)},
            )


def _format_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def _format_duration_hhmmss(remaining_s: int | None) -> str:
    if remaining_s is None or remaining_s <= 0:
        return "--"
    hours, rem = divmod(int(remaining_s), 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def build_free_recruit_card(
    ctx: CycleContext,
    *,
    module_id: str,
    task_id: str,
    card_name: str,
    target_label: str,
    switch_hint: str,
    enabled: bool,
) -> CardContribution:
    """构建「英雄」/「藏品」纯免费倒计时卡片投影。"""
    now_ms = ctx.now_ms()
    raw_out = ctx.get_module_output(task_id)
    snap = raw_out if isinstance(raw_out, FreeRecruitOutcomeSnapshot) else None
    stored_due_ms = read_free_recruit_next_due_ms(ctx.runtime_state, module_id)
    next_due_ms = (
        snap.next_due_at_ms
        if snap is not None and snap.next_due_at_ms is not None
        else stored_due_ms
    )

    if not enabled:
        return CardContribution(
            card_name=card_name,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": f"{target_label}未开启",
                "desc": f"可在「{switch_hint}」启用纯免费倒计时自动领取（绝不消耗抽卡券或触发广告）",
            },
            header_stats=[
                {"label": target_label, "value": "已关闭", "color": "gray"},
            ],
            kv_list=[
                {"label": target_label, "value": "关闭"},
            ],
        )

    in_cooldown = next_due_ms is not None and now_ms < next_due_ms
    rem_s = max(0, (int(next_due_ms) - now_ms) // 1000) if in_cooldown and next_due_ms else None

    if snap is None:
        return CardContribution(
            card_name=card_name,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting" if in_cooldown else "info",
                "title": (
                    f"{target_label}冷却中，预计 {_format_hhmmss(next_due_ms)} 免费"
                    if in_cooldown
                    else f"等待巡检{target_label}免费倒计时"
                ),
                "desc": (
                    f"剩余约 {_format_duration_hhmmss(rem_s)}，到点后自动唤醒领取"
                    if in_cooldown
                    else "仅执行纯免费倒计时领取，绝不耗券或触发激励广告"
                ),
            },
            header_stats=[
                {
                    "label": "下次免费",
                    "value": _format_hhmmss(next_due_ms) if in_cooldown else "待巡检",
                    "color": "blue" if in_cooldown else "gray",
                },
            ],
            kv_list=[
                {"label": "运行模式", "value": "纯免费倒计时驱动"},
                {"label": "下次免费", "value": _format_hhmmss(next_due_ms)},
            ],
        )

    if not snap.verified:
        status = "warning"
        title = f"{target_label}界面状态异常"
        desc = snap.summary or "面板未通过正交验真，已安全退回主界面"
    elif snap.claimed:
        status = "success"
        title = f"{target_label}已领取 1 次"
        desc = (
            f"下次免费预计 {_format_hhmmss(next_due_ms)}（倒计时 {_format_duration_hhmmss(snap.countdown_s)}）"
            if next_due_ms is not None and snap.countdown_s is not None
            else (
                f"已领取，将于 {_format_hhmmss(next_due_ms)} 复检下次免费倒计时"
                if next_due_ms is not None
                else "已领取 1 次免费"
            )
        )
    else:
        status = "waiting"
        title = (
            f"{target_label}冷却中，预计 {_format_hhmmss(next_due_ms)} 免费"
            if next_due_ms is not None
            else f"{target_label}冷却中"
        )
        desc = (
            snap.summary
            or (
                f"实测剩余 {_format_duration_hhmmss(snap.countdown_s)}，已休眠等待到点唤醒"
                if snap.countdown_s is not None
                else "冷却倒计时读数暂未命中，已设置 5 分钟后复检"
            )
        )

    return CardContribution(
        card_name=card_name,
        module_id=module_id,
        updated_at=now_ms,
        latest={
            "ts": now_ms,
            "status": status,
            "title": title,
            "desc": desc,
        },
        header_stats=[
            {
                "label": "下次免费",
                "value": _format_hhmmss(next_due_ms) if next_due_ms else "--",
                "color": "green" if snap.claimed else ("blue" if in_cooldown else "gray"),
            },
        ],
        kv_list=[
            {"label": "运行模式", "value": "纯免费倒计时驱动"},
            {"label": "当前状态", "value": "已领取" if snap.claimed else "冷却等待"},
            {"label": "下次免费", "value": _format_hhmmss(next_due_ms)},
        ],
    )


# ---------------------------------------------------------------------------
# 英雄 & 藏品共享纯免费倒计时自治任务基类
# ---------------------------------------------------------------------------


class _BaseFreeRecruitTask(BaseAutonomousTask):
    """英雄免费招募与藏品免费搜集共享的倒计时自治任务基类。"""

    recruit_target: RecruitTarget
    target_label: str
    card_name: str
    tab_safe_pt: tuple[float, float]

    def __init__(self, *, module_id: str) -> None:
        self._module_id = module_id

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        raise NotImplementedError

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not self._is_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = read_free_recruit_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason=f"{self._module_id}_free_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        return enter_recruit_panel(
            ctx,
            target=self.recruit_target,
            tab_safe_pt=self.tab_safe_pt,
            module_id=self._module_id,
            target_label=self.target_label,
        )

    def _settle_and_verify_post_claim(
        self,
        ctx: TaskExecutionContext,
        *,
        wait_s: float,
        max_attempts: int = 6,
    ) -> tuple[CapturedFrame, bool, FreeRecruitProbe | None, bool]:
        """点击绿色「免费」后等待抽卡动画与「恭喜获得」结算层，安全消解并回面板复核冷却态。"""
        ports = require_ports(ctx)
        poll_delay_s = max(wait_s, 0.7) if wait_s > 0.0 else 0.0
        dismiss_settle_s = max(wait_s, 0.5) if wait_s > 0.0 else 0.0
        settlement_dismissed = False
        dismissed_last_step = False
        non_panel_frames = 0

        last_frame: CapturedFrame | None = None
        last_verified = False
        last_probe: FreeRecruitProbe | None = None

        for attempt in range(max(1, int(max_attempts))):
            raise_if_interrupted(ctx)
            dismissed_last_step = False
            if attempt == 0 and poll_delay_s > 0.0:
                sleep_interruptible(ctx, poll_delay_s)
            last_frame = capture_frame(ctx)
            panel_ver = verify_recruit_panel_context(ctx, last_frame, target=self.recruit_target)
            last_verified = panel_ver.verified

            if panel_ver.verified:
                last_probe = probe_free_recruit_state(ctx, last_frame)
                if last_probe.state == "cooling":
                    # 若按钮已变蓝且读到倒计时，立即结束；若暂未刷出倒计时再补采 1 帧
                    if last_probe.countdown_s is not None or attempt + 1 >= max_attempts:
                        return last_frame, True, last_probe, settlement_dismissed
                elif last_probe.state == "ready" and settlement_dismissed:
                    return last_frame, True, last_probe, settlement_dismissed
            else:
                last_probe = None
                non_panel_frames += 1
                ad_sig = probe_ad_frame(ports, last_frame, include_settlement=True)
                should_dismiss = (
                    ad_sig.settlement_modal_detected and not ad_sig.has_ad_chrome
                ) or (
                    non_panel_frames >= 2
                    and not ad_sig.has_ad_chrome
                    and not _is_clean_hud(ctx, last_frame)
                )
                if should_dismiss:
                    settlement_dismissed = True
                    dismissed_last_step = True
                    safe_click(
                        ctx,
                        CONGRATS_SAFE_BLANK_PT[0],
                        CONGRATS_SAFE_BLANK_PT[1],
                        label=f"{self._module_id}:dismiss_free_settlement_{attempt}",
                        safe_radius_px=4.0,
                        settle_s=dismiss_settle_s,
                    )
                    continue

            if attempt + 1 < max_attempts and poll_delay_s > 0.0:
                sleep_interruptible(ctx, poll_delay_s)

        # 若末次迭代刚执行了弹窗消解，补抓 1 帧复核目标面板与新倒计时，防止误降级并漏写冷却
        if dismissed_last_step or last_frame is None:
            raise_if_interrupted(ctx)
            last_frame = capture_frame(ctx)
            panel_ver = verify_recruit_panel_context(ctx, last_frame, target=self.recruit_target)
            last_verified = panel_ver.verified
            last_probe = probe_free_recruit_state(ctx, last_frame) if last_verified else None

        return last_frame, last_verified, last_probe, settlement_dismissed

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)
        if ctx.dry_run:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="dry_run: 零业务点击",
            )

        wait_s = _settle_s(ctx)
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        cur_frame: CapturedFrame = (
            ps["recruit_frame"]
            if isinstance(ps.get("recruit_frame"), CapturedFrame)
            else capture_frame(ctx)
        )

        probe = probe_free_recruit_state(ctx, cur_frame)
        if probe.state == "unknown":
            if wait_s > 0.0:
                sleep_interruptible(ctx, wait_s)
            retry_frame = capture_frame(ctx)
            retry_ver = verify_recruit_panel_context(ctx, retry_frame, target=self.recruit_target)
            if retry_ver.verified:
                cur_frame = retry_frame
                probe = probe_free_recruit_state(ctx, cur_frame)

        # 路径 A：已在冷却中 -> 零点击读取倒计时并持久化休眠
        if probe.state == "cooling":
            countdown_s = probe.countdown_s
            if countdown_s is None:
                if wait_s > 0.0:
                    sleep_interruptible(ctx, max(wait_s, 0.35))
                retry_frame = capture_frame(ctx)
                if verify_recruit_panel_context(ctx, retry_frame, target=self.recruit_target).verified:
                    retry_probe = probe_free_recruit_state(ctx, retry_frame)
                    if retry_probe.countdown_s is not None:
                        countdown_s = retry_probe.countdown_s
                        probe = retry_probe

            now_ms = ctx.now_ms()
            next_due_ms, fallback_recheck = compute_free_recruit_next_due_ms(now_ms, countdown_s)

            await persist_free_recruit_cooldown(
                ctx,
                module_id=self._module_id,
                next_due_at_ms=next_due_ms,
            )
            summary = (
                f"{self.target_label}处于冷却中，实测剩余 {_format_duration_hhmmss(countdown_s)}，预计 {_format_hhmmss(next_due_ms)} 唤醒"
                if not fallback_recheck
                else f"{self.target_label}左按钮处于冷却态但未识别到倒计时，已设定 5 分钟后复检"
            )
            ctx.set_module_output(
                self.descriptor.task_id,
                FreeRecruitOutcomeSnapshot(
                    verified=True,
                    claimed=False,
                    state="cooling",
                    countdown_s=countdown_s,
                    next_due_at_ms=next_due_ms,
                    summary=summary,
                    fallback_recheck=fallback_recheck,
                ),
            )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=summary,
            )

        # 路径 B：无法确凿分类 -> 拒绝盲点与长休眠，安全降级
        if probe.state != "ready":
            summary = (
                f"{self.target_label}左按钮状态无法分类"
                f"(green={probe.green_px_ref}, blue={probe.blue_px_ref}, "
                f"btn={probe.btn_ocr!r}, cd={probe.countdown_ocr!r})，拒绝盲点防误耗券"
            )
            ctx.set_module_output(
                self.descriptor.task_id,
                FreeRecruitOutcomeSnapshot(
                    verified=False,
                    claimed=False,
                    state="unknown",
                    countdown_s=probe.countdown_s,
                    next_due_at_ms=None,
                    summary=summary,
                ),
            )
            return TaskExecutionDraft.degraded(
                summary,
                claimed_made_progress=False,
            )

        # 路径 C：绿色免费强门禁通过 -> 点击前检查软抢占 -> 点击左半区安全点 (230.0, 1260.0) -> 消解结算层 -> 读取新倒计时
        if ctx.should_preempt():
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={"stage": "before_free_click"},
            )
        safe_click(
            ctx,
            RECRUIT_FREE_CLICK_SAFE_PT[0],
            RECRUIT_FREE_CLICK_SAFE_PT[1],
            label=f"{self._module_id}:click_free",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        after_frame, back_verified, after_probe, _dismissed = self._settle_and_verify_post_claim(
            ctx,
            wait_s=wait_s,
        )
        if not back_verified or after_probe is None:
            summary = f"{self.target_label}点击免费后未稳定返回目标面板，交由规范撤退收敛"
            ctx.set_module_output(
                self.descriptor.task_id,
                FreeRecruitOutcomeSnapshot(
                    verified=False,
                    claimed=False,
                    state="unknown",
                    countdown_s=None,
                    next_due_at_ms=None,
                    summary=summary,
                ),
            )
            return TaskExecutionDraft.degraded(
                summary,
                claimed_made_progress=False,
            )

        if after_probe.state != "cooling":
            summary = (
                f"{self.target_label}点击免费后左按钮未转为冷却态"
                f"(state={after_probe.state}, green={after_probe.green_px_ref}, "
                f"blue={after_probe.blue_px_ref}, btn={after_probe.btn_ocr!r})"
            )
            ctx.set_module_output(
                self.descriptor.task_id,
                FreeRecruitOutcomeSnapshot(
                    verified=False,
                    claimed=False,
                    state=after_probe.state,
                    countdown_s=after_probe.countdown_s,
                    next_due_at_ms=None,
                    summary=summary,
                ),
            )
            return TaskExecutionDraft.degraded(
                summary,
                claimed_made_progress=False,
            )

        now_ms = ctx.now_ms()
        countdown_s = after_probe.countdown_s
        next_due_ms, fallback_recheck = compute_free_recruit_next_due_ms(now_ms, countdown_s)

        await persist_free_recruit_cooldown(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=next_due_ms,
        )

        evidence = ActionEvidence(
            kind=f"{self.recruit_target}_free_recruit_claimed",
            summary=f"{self.target_label}领取 1 次纯免费",
            before=f"ready(green={probe.green_px_ref}, ocr={probe.btn_ocr!r})",
            after=(
                f"cooling(blue={after_probe.blue_px_ref}, cd={after_probe.countdown_ocr!r})"
            ),
            delta=1,
            verified=True,
            frame_id=after_frame.frame_id,
            meta={
                "countdownSeconds": countdown_s,
                "nextDueAtMs": next_due_ms,
                "fallbackRecheck": fallback_recheck,
            },
        )
        desc = (
            f"下次免费倒计时 {_format_duration_hhmmss(countdown_s)}（预计 {_format_hhmmss(next_due_ms)} 唤醒）"
            if not fallback_recheck
            else "已领取 1 次免费，新倒计时暂未识出，已设定 5 分钟后复检"
        )
        event = TaskEventContribution(
            module=self.card_name,
            title=f"{self.target_label}领取 1 次",
            desc=desc,
            status="success",
            meta={
                "taskId": self.descriptor.task_id,
                "countdownSeconds": countdown_s,
                "nextDueAtMs": next_due_ms,
            },
        )
        ctx.set_module_output(
            self.descriptor.task_id,
            FreeRecruitOutcomeSnapshot(
                verified=True,
                claimed=True,
                state="cooling",
                countdown_s=countdown_s,
                next_due_at_ms=next_due_ms,
                summary=desc,
                fallback_recheck=fallback_recheck,
            ),
        )
        return TaskExecutionDraft.waiting_schedule(
            next_due_ms,
            persistent=True,
            wait_summary=desc,
            claimed_made_progress=True,
            action_evidences=(evidence,),
            event=event,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        withdraw_recruit_panel(
            ctx,
            module_id=self._module_id,
            check_ad_overlay=False,
            dismiss_settlement_modal=True,
        )


# ---------------------------------------------------------------------------
# 英雄 · 纯免费倒计时招募自治任务与独立薄宿主模块（hero.recruit）
# ---------------------------------------------------------------------------


class HeroFreeRecruitTask(_BaseFreeRecruitTask):
    """英雄 · 纯免费倒计时招募自治任务单元（`hero.recruit:free`）。"""

    recruit_target: RecruitTarget = "hero"
    target_label: str = "英雄免费招募"
    card_name: str = "英雄"
    tab_safe_pt: tuple[float, float] = HERO_TAB_SAFE_PT

    descriptor = TaskDescriptor(
        task_id=HERO_FREE_RECRUIT_TASK_ID,
        display_name="英雄免费招募",
        group_display_name="英雄免费招募",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=56,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(("hero", "recruit", "enabled"),),
        implemented_config_paths=("hero.recruit.enabled",),
    )

    def __init__(self, *, module_id: str = HERO_FREE_RECRUIT_MODULE_ID) -> None:
        super().__init__(module_id=module_id)

    def _is_enabled(self, cfg_or_view: Any) -> bool:
        return is_hero_free_recruit_enabled(cfg_or_view)


class HeroFreeRecruitModule(BaseGameplayModule):
    """英雄 · 纯免费倒计时招募独立薄宿主模块（投影至「英雄」卡片）。"""

    descriptor = ModuleDescriptor(
        module_id=HERO_FREE_RECRUIT_MODULE_ID,
        domain="hero",
        target_card="英雄",
        priority=56,
    )
    tasks: tuple[TaskDescriptor, ...] = (
        HeroFreeRecruitTask.descriptor,
        HeroBatchRecruitTask.descriptor,
    )

    def __init__(self) -> None:
        self._free_unit = HeroFreeRecruitTask(module_id=self.descriptor.module_id)
        self._batch_unit = HeroBatchRecruitTask(module_id=self.descriptor.module_id)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._free_unit, self._batch_unit)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        base_card = build_free_recruit_card(
            ctx,
            module_id=self.descriptor.module_id,
            task_id=self._free_unit.descriptor.task_id,
            card_name=self.descriptor.target_card,
            target_label="英雄免费招募",
            switch_hint="英雄 › 英雄 › 免费招募",
            enabled=is_hero_free_recruit_enabled(ctx),
        )
        return merge_batch_recruit_into_card(
            base_card,
            ctx,
            target="hero",
            module_id=self.descriptor.module_id,
            task_id=HERO_BATCH_RECRUIT_TASK_ID,
            paid_enabled=is_hero_paid_recruit_enabled(ctx),
        )


__all__ = [
    "COOLING_BTN_BLUE_PX_MIN",
    "COOLING_BTN_GREEN_PX_MAX",
    "FREE_BTN_BLUE_PX_MAX_FOR_READY",
    "FREE_BTN_GREEN_PX_MIN",
    "FREE_RECRUIT_COOLDOWN_BUFFER_MS",
    "FREE_RECRUIT_COOLDOWN_KEY",
    "FREE_RECRUIT_FALLBACK_RECHECK_S",
    "FreeRecruitOutcomeSnapshot",
    "FreeRecruitProbe",
    "FreeRecruitState",
    "HERO_FREE_RECRUIT_MODULE_ID",
    "HERO_FREE_RECRUIT_TASK_ID",
    "HeroFreeRecruitModule",
    "HeroFreeRecruitTask",
    "RECRUIT_FREE_CLICK_SAFE_PT",
    "RECRUIT_FREE_COUNTDOWN_ROI",
    "RECRUIT_LEFT_BTN_ROI",
    "_BaseFreeRecruitTask",
    "build_free_recruit_card",
    "compute_free_recruit_next_due_ms",
    "is_hero_free_recruit_enabled",
    "measure_recruit_left_btn_colors",
    "parse_free_recruit_countdown_s",
    "persist_free_recruit_cooldown",
    "probe_free_recruit_state",
    "read_free_recruit_next_due_ms",
]
