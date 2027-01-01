"""英雄/藏品纯免费倒计时招募共享探针、冷却读写、卡片构建与显式公开基类 `BaseFreeRecruitTask`（ADR-0039）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any, Literal

import cv2
import numpy as np

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    BaseAutonomousTask,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    WakeupCandidate,
    WakeupQueryView,
    WithdrawReason,
)
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.shared.recruit.panel import (
    RecruitTarget,
    enter_recruit_panel,
    verify_recruit_panel_context,
    withdraw_recruit_panel,
)
from backend.engine.shared.time_utils import format_duration_hhmmss, format_shanghai_hhmmss
from backend.engine.shared.vision_io import (
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)
from backend.vision.calibration import REF_WIN_H, REF_WIN_W, crop_ref
from backend.vision.ports import CapturedFrame
from backend.vision.rewarded_ad import CONGRATS_SAFE_BLANK_PT, probe_ad_frame

FREE_RECRUIT_COOLDOWN_KEY: str = "free_next_due_at"

RECRUIT_LEFT_BTN_ROI: tuple[int, int, int, int] = (120, 1180, 420, 1340)
RECRUIT_FREE_COUNTDOWN_ROI: tuple[int, int, int, int] = (130, 1135, 410, 1205)
RECRUIT_FREE_CLICK_SAFE_PT: tuple[float, float] = (230.0, 1260.0)

FREE_BTN_GREEN_PX_MIN: float = 8000.0
FREE_BTN_BLUE_PX_MAX_FOR_READY: float = 4000.0
COOLING_BTN_BLUE_PX_MIN: float = 8000.0
COOLING_BTN_GREEN_PX_MAX: float = 3000.0

FREE_RECRUIT_COOLDOWN_BUFFER_MS: int = 5_000
FREE_RECRUIT_FALLBACK_RECHECK_S: int = 300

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
_MAX_REASONABLE_COUNTDOWN_S: int = 168 * 3600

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

    if is_strong_blue or (countdown_s is not None and not is_strong_green):
        return FreeRecruitProbe(
            state="cooling",
            green_px_ref=green_px,
            blue_px_ref=blue_px,
            countdown_s=countdown_s,
            countdown_ocr=cd_text,
            btn_ocr=btn_text,
        )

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
    cur_mod_cd = (
        dict(mod_cds.get(module_id) or {}) if isinstance(mod_cds.get(module_id), Mapping) else {}
    )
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

    builder = CardBuilder(card_name, module_id=module_id, updated_at=now_ms)
    if not enabled:
        return (
            builder.latest(
                "waiting",
                f"{target_label}未开启",
                f"可在「{switch_hint}」启用纯免费倒计时自动领取（绝不消耗抽卡券或触发广告）",
            )
            .add_header_stat(target_label, "已关闭", color="gray")
            .add_kv(target_label, "关闭")
            .build()
        )

    in_cooldown = next_due_ms is not None and now_ms < next_due_ms
    rem_s = max(0, (int(next_due_ms) - now_ms) // 1000) if in_cooldown and next_due_ms else None

    if snap is None:
        return (
            builder.latest(
                "waiting" if in_cooldown else "info",
                (
                    f"{target_label}冷却中，预计 {format_shanghai_hhmmss(next_due_ms)} 免费"
                    if in_cooldown
                    else f"等待巡检{target_label}免费倒计时"
                ),
                (
                    f"剩余约 {format_duration_hhmmss(rem_s)}，到点后自动唤醒领取"
                    if in_cooldown
                    else "仅执行纯免费倒计时领取，绝不耗券或触发激励广告"
                ),
            )
            .add_header_stat(
                "下次免费",
                format_shanghai_hhmmss(next_due_ms) if in_cooldown else "待巡检",
                color="blue" if in_cooldown else "gray",
            )
            .add_kv("运行模式", "纯免费倒计时驱动")
            .add_kv("下次免费", format_shanghai_hhmmss(next_due_ms))
            .build()
        )

    if not snap.verified:
        status = "warning"
        title = f"{target_label}界面状态异常"
        desc = snap.summary or "面板未通过正交验真，已安全退回主界面"
    elif snap.claimed:
        status = "success"
        title = f"{target_label}已领取 1 次"
        desc = (
            f"下次免费预计 {format_shanghai_hhmmss(next_due_ms)}（倒计时 {format_duration_hhmmss(snap.countdown_s)}）"
            if next_due_ms is not None and snap.countdown_s is not None
            else (
                f"已领取，将于 {format_shanghai_hhmmss(next_due_ms)} 复检下次免费倒计时"
                if next_due_ms is not None
                else "已领取 1 次免费"
            )
        )
    else:
        status = "waiting"
        title = (
            f"{target_label}冷却中，预计 {format_shanghai_hhmmss(next_due_ms)} 免费"
            if next_due_ms is not None
            else f"{target_label}冷却中"
        )
        desc = (
            snap.summary
            or (
                f"实测剩余 {format_duration_hhmmss(snap.countdown_s)}，已休眠等待到点唤醒"
                if snap.countdown_s is not None
                else "冷却倒计时读数暂未命中，已设置 5 分钟后复检"
            )
        )

    return (
        builder.latest(status, title, desc)
        .add_header_stat(
            "下次免费",
            format_shanghai_hhmmss(next_due_ms) if next_due_ms else "--",
            color="green" if snap.claimed else ("blue" if in_cooldown else "gray"),
        )
        .add_kv("运行模式", "纯免费倒计时驱动")
        .add_kv("当前状态", "已领取" if snap.claimed else "冷却等待")
        .add_kv("下次免费", format_shanghai_hhmmss(next_due_ms))
        .build()
    )


class BaseFreeRecruitTask(BaseAutonomousTask):
    """英雄免费招募与藏品免费搜集共享的显式公开倒计时自治任务基类。"""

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

    def resolve_next_wakeup(self, view: WakeupQueryView) -> WakeupCandidate | None:
        """只读申报纯免费倒计时招募下次最早唤醒时刻（合并内存输出与持久化冷却）。"""
        if not self._is_enabled(view.desired_config):
            return None

        candidates: list[int] = []
        raw_out = view.get_module_output(self.descriptor.task_id)
        raw_due = getattr(raw_out, "next_due_at_ms", None)
        if raw_due is not None and not isinstance(raw_due, bool):
            try:
                due_out = int(raw_due)
            except (TypeError, ValueError):
                due_out = 0
            if due_out > 0:
                candidates.append(due_out)

        stored_due = read_free_recruit_next_due_ms(view.runtime_state, self._module_id)
        if stored_due is not None:
            candidates.append(stored_due)

        future = [ts for ts in candidates if ts > view.now_ms]
        if not future:
            return None
        return WakeupCandidate(
            wake_at_ms=min(future),
            source="free_recruit_due",
            reason=f"{self.target_label}倒计时到期",
            module_id=self._module_id,
            task_id=self.descriptor.task_id,
        )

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
                    and not is_clean_hud_frame(ctx, last_frame)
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

        wait_s = post_click_settle_s(ctx)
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
                f"{self.target_label}处于冷却中，实测剩余 {format_duration_hhmmss(countdown_s)}，预计 {format_shanghai_hhmmss(next_due_ms)} 唤醒"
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
            after=f"cooling(blue={after_probe.blue_px_ref}, cd={after_probe.countdown_ocr!r})",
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
            f"下次免费倒计时 {format_duration_hhmmss(countdown_s)}（预计 {format_shanghai_hhmmss(next_due_ms)} 唤醒）"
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


__all__ = [
    "BaseFreeRecruitTask",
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
    "RECRUIT_FREE_CLICK_SAFE_PT",
    "RECRUIT_FREE_COUNTDOWN_ROI",
    "RECRUIT_LEFT_BTN_ROI",
    "build_free_recruit_card",
    "compute_free_recruit_next_due_ms",
    "measure_recruit_left_btn_colors",
    "parse_free_recruit_countdown_s",
    "persist_free_recruit_cooldown",
    "probe_free_recruit_state",
    "read_free_recruit_next_due_ms",
]
