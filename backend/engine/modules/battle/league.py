"""挑战 · 跨服积分赛挂机奖励 5h±20% 自动领取模块（`battle.league`，ADR-0009 / ADR-0014 / ADR-0025）。

职责边界（当前聚焦每 5 小时左右挂机积分币领取核心闭环）：
- 归属九大玩法域 `battle`，注册薄宿主 `BattleLeagueModule(module_id="battle.league", target_card="积分赛")`，
  能力投影标记为 `capability_status="partial"`（仅覆盖 `hangupReward`，不含 `challenge`/`danReward`/`passReward`）；
- 暴露一等自治任务单元 `battle.league:hangup_reward`（`P3` / `CYCLE` / `<3s` 短原子动作 `preemptible=False` /
  `leaves_clean_hud=True`）；
- 配置门禁：要求 `battle.league.enabled == True` 且 `battle.league.hangupReward == True`；
- 持久化冷却：写入 `real_engine_runtime_state.cooldowns_json["battle.league:hangup_next_due_at"]`，
  每次领取或确认当前 `累积收益 == 0` 后顺延 `5h ± 20%`（4~6 小时，重启保留）；
- 实机标定安全链路（894×1674 基准，全部坐标 0 命中 10 类付费硬黑名单）：
  1. `底栏挑战 (505, 1610)` → `抽屉积分赛 (590, 1430)` → 稳态重抓验真「跨服积分赛」标题 ROI 与收益横幅；
  2. 解析当前段位、排名、积分、收益速率与「累积收益：`cur/cap`」：
     - 若 `cur == 0`：不盲点、不降级报错，直接顺延下一次 `5h ± 20%` 持久化冷却；
     - 若 `cur > 0`（或 OCR 仅识别到横幅未读出精确数字）：点击左侧蓝色挂机奖励箱 `(130, 545)`；
       - 若弹出「【奖励规则】」提示浮层：说明实际无待领收益，点击上方安全区 `(447, 300)` 关闭浮层并顺延下一次 `5h ± 20%` 冷却；
       - 若弹出「恭喜获得」或观测到累积收益下降/归零、顶部积分币增长或画面显著变化：消解「恭喜获得」并持久化写入下一次 `5h ± 20%` 冷却；
       - 若点击后毫无变化：严禁写入 5h 冷却，按 `unmet_goal_without_progress` 收口；
  3. 规范撤退：先关闭可能残留的规则浮层或「恭喜获得」，再点击左下角 `RED_BACK_PT (75, 1565)` 退回干净主界面；
  4. 严守安全红线：绝不点击「开始匹配」「商店」「战令」「擂台之王」或任何钻石/付费按钮。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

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
from backend.engine.modules.battle._trial_layout import (
    CHALLENGE_BOTTOM_TAB_PT,
    RED_BACK_PT,
)
from backend.engine.modules.island._vision_helpers import (
    SAFE_MODAL_DISMISS_PT,
    capture_frame,
    frame_mad as _frame_mad,
    is_clean_hud_frame as _is_clean_hud,
    match_ui_anchor as _match_anchor,
    ocr_roi,
    post_click_settle_s as _settle_s,
    raise_if_interrupted,
    safe_click,
    sleep_interruptible,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 模块标识、冷却常量与实机标定只读 ROI / 零黑名单安全坐标（894×1674 基准）
# ---------------------------------------------------------------------------

LEAGUE_MODULE_ID: str = "battle.league"
LEAGUE_HANGUP_TASK_ID: str = "battle.league:hangup_reward"
LEAGUE_CARD_NAME: str = "积分赛"
LEAGUE_HANGUP_COOLDOWN_KEY: str = "hangup_next_due_at"
LEAGUE_HANGUP_COOLDOWN_FULL_KEY: str = f"{LEAGUE_MODULE_ID}:{LEAGUE_HANGUP_COOLDOWN_KEY}"

LEAGUE_FIVE_HOUR_BASE_MS: int = 5 * 3600 * 1000
LEAGUE_FIVE_HOUR_JITTER_RATIO: float = 0.20

LEAGUE_DRAWER_ENTRY_PT: tuple[float, float] = (590.0, 1430.0)
LEAGUE_HANGUP_CHEST_PT: tuple[float, float] = (130.0, 545.0)
LEAGUE_TOOLTIP_DISMISS_PT: tuple[float, float] = (447.0, 300.0)
LEAGUE_CONGRATS_DISMISS_PT: tuple[float, float] = SAFE_MODAL_DISMISS_PT  # (447.0, 1480.0)

LEAGUE_TITLE_ROI: tuple[int, int, int, int] = (240, 120, 660, 220)
LEAGUE_COIN_ROI: tuple[int, int, int, int] = (40, 120, 190, 175)
LEAGUE_BANNER_ROI: tuple[int, int, int, int] = (45, 355, 680, 585)
LEAGUE_ACCUMULATED_ROI: tuple[int, int, int, int] = (180, 480, 620, 585)
LEAGUE_SELF_FOOTER_ROI: tuple[int, int, int, int] = (160, 1310, 620, 1450)
LEAGUE_OVERLAY_ROI: tuple[int, int, int, int] = (100, 220, 790, 1620)

LEAGUE_TITLE_KEYWORDS: tuple[str, ...] = ("跨服积分赛", "积分赛")
LEAGUE_BANNER_KEYWORDS: tuple[str, ...] = ("本组段位", "收益速率", "累积收益")
LEAGUE_EMPTY_EXPLICIT_KEYWORDS: tuple[str, ...] = ("暂无可领", "暂无奖励", "未解锁", "暂未开启")
LEAGUE_RULE_TOOLTIP_KEYWORDS: tuple[str, ...] = (
    "奖励规则",
    "每小时结算一次",
    "积分币收益需要手动领取",
)
# 兼容实机艺术字「恭喜获得」因右上星芒遮挡被 Apple Vision 识为「燕喜获谈」，以及底部清晰白字「点击空白区域关闭」
LEAGUE_CONGRATS_KEYWORDS: tuple[str, ...] = (
    "恭喜获得",
    "恭喜",
    "喜获",
    "点击空白区域关闭",
    "点击任意区域关闭",
    "点击空白",
    "点击任意",
    "获得积分币",
)

_ACCUMULATED_LABELED_RE = re.compile(r"累积收益\s*[:：]?\s*(\d+)\s*/\s*(\d+)")
_ACCUMULATED_RATIO_RE = re.compile(r"(?<!\d)(\d+)\s*/\s*(\d{3,})(?!\d)")
_HOURLY_RATE_RE = re.compile(r"(\d+)\s*/\s*小时")
_COIN_INT_RE = re.compile(r"(?<!\d)(\d{1,9})(?!\d)")
_DAN_RE = re.compile(r"本组段位\s*[:：]\s*([^\s:：/]+)")
_SELF_RANK_RE = re.compile(r"我的排名\s*[:：]?\s*(\d+)")
_SELF_SCORE_RE = re.compile(r"积分\s*[:：]?\s*(\d+)")


# ---------------------------------------------------------------------------
# 纯数据模型与 OCR 解析函数
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeagueHangupResult:
    """跨服积分赛挂机奖励单轮执行观测与领奖回执。"""

    enabled: bool
    claimed: bool = False
    claimed_amount: int | None = None
    accumulated_before: int | None = None
    accumulated_after: int | None = None
    accumulated_cap: int | None = None
    hourly_rate: int | None = None
    coins_before: int | None = None
    coins_after: int | None = None
    dan_text: str | None = None
    rank_text: str | None = None
    score_text: str | None = None
    next_due_at_ms: int | None = None
    skipped_reason: str | None = None


@dataclass(frozen=True)
class _LeaguePanelObservation:
    """跨服积分赛主面板进场验真观测快照。"""

    still_hud: bool
    matched_anchors: tuple[str, ...]
    title_text: str
    banner_text: str
    panel_ready: bool


def parse_league_accumulated(text: str) -> tuple[int, int] | None:
    """解析「累积收益: cur/cap」；忽略 `0/10` 挑战券等小分母比例。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    m = _ACCUMULATED_LABELED_RE.search(cleaned)
    if m:
        cur, cap = int(m.group(1)), int(m.group(2))
        if cap > 0:
            return cur, cap
    for m in _ACCUMULATED_RATIO_RE.finditer(cleaned):
        cur, cap = int(m.group(1)), int(m.group(2))
        if cap >= 100:
            return cur, cap
    return None


def parse_league_hourly_rate(text: str) -> int | None:
    """解析「收益速率: 502/小时」中的每小时产出数值。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    m = _HOURLY_RATE_RE.search(cleaned)
    return int(m.group(1)) if m else None


def parse_league_coin_balance(text: str) -> int | None:
    """解析左上角积分币余额（例如 `68248`）。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    m = _COIN_INT_RE.search(cleaned)
    return int(m.group(1)) if m else None


def parse_league_dan(text: str) -> str | None:
    """解析「本组段位: 咸鱼」中的段位名称。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    forbidden_prefixes = ("保持", "收益", "累积", "每周", "排名", "结算")
    m = _DAN_RE.search(cleaned)
    if m:
        val = m.group(1).strip()
        if (
            val
            and len(val) <= 6
            and not any(ch.isdigit() for ch in val)
            and not val.startswith(forbidden_prefixes)
        ):
            return val
    # 兼容 Apple Vision 将「咸鱼」和「本组段位:」分成前后两行的实机顺序
    tokens = [tok.strip() for tok in cleaned.split() if tok.strip()]
    for idx, tok in enumerate(tokens):
        if "本组段位" in tok:
            for cand_idx in (idx - 1, idx + 1):
                if 0 <= cand_idx < len(tokens):
                    cand = tokens[cand_idx].strip(":：")
                    if (
                        cand
                        and len(cand) <= 6
                        and not any(ch.isdigit() for ch in cand)
                        and not cand.startswith(forbidden_prefixes)
                    ):
                        return cand
    return None


def parse_league_self_rank_and_score(text: str) -> tuple[str | None, str | None]:
    """解析底部个人栏「我的排名: 10」与「积分 1255」。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None, None
    rank_m = _SELF_RANK_RE.search(cleaned)
    rank_text = rank_m.group(1) if rank_m else None
    score_m = _SELF_SCORE_RE.search(cleaned)
    score_text = score_m.group(1) if score_m else None
    if score_text is None and "积分" in cleaned:
        # 兼容实机 OCR 将「积分」与数字隔开（如「我的排名:10 积分 开始匹配 1255」）
        tail = cleaned.split("积分", 1)[1]
        for tok in re.findall(r"(?<!\d)(\d+)(?!\d|\.|万)", tail):
            if rank_text is not None and tok == rank_text:
                continue
            score_text = tok
            break
    return rank_text, score_text


def _is_league_hangup_enabled(cfg_source: Any) -> bool:
    league_cfg = cfg_source.get_config_slice("battle", "league")
    if not isinstance(league_cfg, Mapping):
        return False
    return bool(league_cfg.get("enabled", False)) and bool(league_cfg.get("hangupReward", True))


def _extract_positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def read_league_hangup_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    module_id: str = LEAGUE_MODULE_ID,
) -> int | None:
    """读取持久化或内存态中的积分赛挂机奖励下次到期时间戳（ms）。"""
    if not isinstance(runtime_state, Mapping):
        return None
    candidates: list[int] = []
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        val = _extract_positive_int(cooldowns.get(f"{module_id}:{LEAGUE_HANGUP_COOLDOWN_KEY}"))
        if val is not None:
            candidates.append(val)
    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        league_cd = mod_cds.get(module_id)
        if isinstance(league_cd, Mapping):
            val = _extract_positive_int(league_cd.get(LEAGUE_HANGUP_COOLDOWN_KEY))
            if val is not None:
                candidates.append(val)
    if not candidates:
        return None
    # 同键双源（cooldowns / moduleCooldowns）并存时取最新值 max，避免一侧残留过期旧值误判提前到期
    return max(candidates)


def _sample_5h_cooldown_ms(ctx: TaskExecutionContext | CycleContext) -> int:
    factor = ctx.rng.uniform(
        1.0 - LEAGUE_FIVE_HOUR_JITTER_RATIO,
        1.0 + LEAGUE_FIVE_HOUR_JITTER_RATIO,
    )
    return int(round(LEAGUE_FIVE_HOUR_BASE_MS * factor))


def _format_shanghai_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


async def _persist_league_hangup_cooldown(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
) -> None:
    """将下次 5h±20% 积分赛挂机领奖时间戳持久化写入 `cooldowns_json` 并同步上下文。"""
    namespaced_key = f"{module_id}:{LEAGUE_HANGUP_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = int(next_due_at_ms)
    mod_cds = dict(ctx.runtime_state.get("moduleCooldowns") or {})
    league_cd = dict(mod_cds.get(module_id) or {})
    league_cd[LEAGUE_HANGUP_COOLDOWN_KEY] = int(next_due_at_ms)
    mod_cds[module_id] = league_cd

    updated_rt = dict(ctx.runtime_state)
    updated_rt["cooldowns"] = cooldowns
    updated_rt["moduleCooldowns"] = mod_cds
    ctx.runtime_state = updated_rt
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {LEAGUE_HANGUP_COOLDOWN_KEY: int(next_due_at_ms)},
            )
            # 当 ctx.sink 为空时，context.update_module_cooldowns 仅写 moduleCooldowns，补齐扁平 cooldowns 键
            if ctx.sink is None:
                rt_after = dict(ctx.runtime_state)
                flat_after = dict(rt_after.get("cooldowns") or {})
                flat_after[namespaced_key] = int(next_due_at_ms)
                rt_after["cooldowns"] = flat_after
                ctx.runtime_state = rt_after
                if legacy is not None:
                    legacy.runtime_state = dict(rt_after)


# ---------------------------------------------------------------------------
# 一等自治任务单元：battle.league:hangup_reward
# ---------------------------------------------------------------------------


class BattleLeagueHangupRewardTask(BaseAutonomousTask):
    """跨服积分赛挂机奖励 5h±20% 领取一等自治任务单元（`<3s` 短原子动作）。"""

    descriptor = TaskDescriptor(
        task_id=LEAGUE_HANGUP_TASK_ID,
        display_name="积分赛挂机奖励",
        group_display_name=LEAGUE_CARD_NAME,
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=35,
        finish_scope=FinishScope.CYCLE,
        preemptible=False,
        leaves_clean_hud=True,
        watched_config_paths=(("battle", "league"),),
    )

    def __init__(self, *, module_id: str = LEAGUE_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not _is_league_hangup_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = read_league_hangup_next_due_ms(view.runtime_state, module_id=self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="cooldown_active",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def _inspect_league_panel(
        self, ctx: TaskExecutionContext, frame: CapturedFrame
    ) -> _LeaguePanelObservation:
        if _is_clean_hud(ctx, frame):
            return _LeaguePanelObservation(
                still_hud=True,
                matched_anchors=(),
                title_text="",
                banner_text="",
                panel_ready=False,
            )
        matched_anchors: list[str] = []
        if _match_anchor(ctx, frame, "red_back_btn"):
            matched_anchors.append("red_back_btn")

        title_lines = ocr_roi(ctx, frame, LEAGUE_TITLE_ROI, roi_name="league_title")
        title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
        banner_lines = ocr_roi(ctx, frame, LEAGUE_BANNER_ROI, roi_name="league_banner")
        banner_text = " ".join(ln.text.strip() for ln in banner_lines if ln.text.strip())

        title_matched = any(kw in title_text for kw in LEAGUE_TITLE_KEYWORDS)
        banner_matched = any(kw in banner_text for kw in LEAGUE_BANNER_KEYWORDS)
        panel_ready = bool(title_matched or (banner_matched and matched_anchors))
        return _LeaguePanelObservation(
            still_hud=False,
            matched_anchors=tuple(matched_anchors),
            title_text=title_text,
            banner_text=banner_text,
            panel_ready=panel_ready,
        )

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
            label="battle:league:open_challenge_drawer",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        safe_click(
            ctx,
            LEAGUE_DRAWER_ENTRY_PT[0],
            LEAGUE_DRAWER_ENTRY_PT[1],
            label="battle:league:open_league_panel",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )

        # 稳态重抓最多 4 次，规避子界面加载过渡帧
        entry_frame = capture_frame(ctx)
        obs = self._inspect_league_panel(ctx, entry_frame)
        retry_sleep_s = min(0.25, max(0.0, wait_s))
        for _attempt in range(1, 4):
            if (not obs.still_hud) and obs.panel_ready:
                break
            raise_if_interrupted(ctx)
            if retry_sleep_s > 0.0:
                sleep_interruptible(ctx, retry_sleep_s)
            entry_frame = capture_frame(ctx)
            obs = self._inspect_league_panel(ctx, entry_frame)

        if obs.still_hud:
            return EntryVerificationResult.failed(
                "跨服积分赛面板未打开（仍停留在主界面）",
                target_name="跨服积分赛面板",
                frame_id=entry_frame.frame_id,
            )
        if not obs.panel_ready:
            return EntryVerificationResult.failed(
                "未识别到「跨服积分赛」标题或挂机收益横幅，正交进场验真失败",
                target_name="跨服积分赛面板",
                ocr_summary=f"{obs.title_text} {obs.banner_text}".strip(),
                frame_id=entry_frame.frame_id,
            )

        accumulated = parse_league_accumulated(obs.banner_text)
        hourly_rate = parse_league_hourly_rate(obs.banner_text)
        dan_text = parse_league_dan(obs.banner_text)

        coin_lines = ocr_roi(ctx, entry_frame, LEAGUE_COIN_ROI, roi_name="league_coins")
        coins_before = parse_league_coin_balance(
            " ".join(ln.text.strip() for ln in coin_lines if ln.text.strip())
        )
        footer_lines = ocr_roi(ctx, entry_frame, LEAGUE_SELF_FOOTER_ROI, roi_name="league_self_footer")
        rank_text, score_text = parse_league_self_rank_and_score(
            " ".join(ln.text.strip() for ln in footer_lines if ln.text.strip())
        )

        return EntryVerificationResult.ok(
            target_name="跨服积分赛面板",
            matched_anchors=obs.matched_anchors,
            ocr_summary=f"{obs.title_text} {obs.banner_text}".strip(),
            frame_id=entry_frame.frame_id,
            panel_session={
                "entry_frame": entry_frame,
                "banner_text": obs.banner_text,
                "accumulated_before": accumulated[0] if accumulated is not None else None,
                "accumulated_cap": accumulated[1] if accumulated is not None else None,
                "hourly_rate": hourly_rate,
                "coins_before": coins_before,
                "dan_text": dan_text,
                "rank_text": rank_text,
                "score_text": score_text,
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
        ps = entry.panel_session if isinstance(entry.panel_session, Mapping) else {}
        entry_frame: CapturedFrame = (
            ps["entry_frame"]
            if isinstance(ps.get("entry_frame"), CapturedFrame)
            else capture_frame(ctx)
        )
        accumulated_before: int | None = ps.get("accumulated_before")
        accumulated_cap: int | None = ps.get("accumulated_cap")
        hourly_rate: int | None = ps.get("hourly_rate")
        coins_before: int | None = ps.get("coins_before")
        dan_text: str | None = ps.get("dan_text")
        rank_text: str | None = ps.get("rank_text")
        score_text: str | None = ps.get("score_text")

        async def _defer_empty_to_next_5h(*, reason_tag: str) -> TaskExecutionDraft:
            now_ts = ctx.now_ms()
            next_due = now_ts + _sample_5h_cooldown_ms(ctx)
            await _persist_league_hangup_cooldown(
                ctx, module_id=self._module_id, next_due_at_ms=next_due
            )
            res_empty = LeagueHangupResult(
                enabled=True,
                claimed=False,
                accumulated_before=accumulated_before,
                accumulated_after=accumulated_before,
                accumulated_cap=accumulated_cap,
                hourly_rate=hourly_rate,
                coins_before=coins_before,
                coins_after=coins_before,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                next_due_at_ms=next_due,
                skipped_reason=reason_tag,
            )
            ctx.set_module_output(self._module_id, res_empty)
            return TaskExecutionDraft.waiting_schedule(
                next_due,
                persistent=True,
                wait_summary=f"当前无可领积分币，下次 {_format_shanghai_hhmmss(next_due)}",
                claimed_made_progress=False,
            )

        banner_text = str(ps.get("banner_text") or "")
        # 已验真进入面板但显式声明暂无可领/未解锁且未见正数累积 -> 合法静默完结（ADR-0014 不变量 ②）
        if (
            banner_text
            and any(kw in banner_text for kw in LEAGUE_EMPTY_EXPLICIT_KEYWORDS)
            and (accumulated_before is None or accumulated_before <= 0)
        ):
            res_noop = LeagueHangupResult(
                enabled=True,
                claimed=False,
                accumulated_before=accumulated_before,
                accumulated_cap=accumulated_cap,
                hourly_rate=hourly_rate,
                coins_before=coins_before,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason="no_reward_available",
            )
            ctx.set_module_output(self._module_id, res_noop)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason="跨服积分赛面板已验真且当前显式无可领奖励",
            )

        # 实机验证：当「累积收益: 0/cap」时点击蓝箱仅弹出【奖励规则】浮层；
        # 不盲点、不报错降级，直接顺延下一次 5h±20% 持久化冷却
        if accumulated_before is not None and accumulated_before <= 0:
            return await _defer_empty_to_next_5h(reason_tag="accumulated_zero")

        # 点击左侧蓝色挂机奖励箱 (130, 545)，绝不点击「开始匹配」「商店」「战令」等入口
        safe_click(
            ctx,
            LEAGUE_HANGUP_CHEST_PT[0],
            LEAGUE_HANGUP_CHEST_PT[1],
            label="battle:league:claim_hangup_chest",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )
        after_click_frame = capture_frame(ctx)
        overlay_lines = ocr_roi(
            ctx, after_click_frame, LEAGUE_OVERLAY_ROI, roi_name="league_claim_overlay"
        )
        overlay_text = " ".join(ln.text.strip() for ln in overlay_lines if ln.text.strip())

        # 先判【奖励规则】浮层（说明实际无待领积分币）：关闭浮层并顺延 5h±20% 冷却
        if any(kw in overlay_text for kw in LEAGUE_RULE_TOOLTIP_KEYWORDS):
            safe_click(
                ctx,
                LEAGUE_TOOLTIP_DISMISS_PT[0],
                LEAGUE_TOOLTIP_DISMISS_PT[1],
                label="battle:league:dismiss_rule_tooltip",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            return await _defer_empty_to_next_5h(reason_tag="rule_tooltip_no_reward")

        congrats_matched = any(kw in overlay_text for kw in LEAGUE_CONGRATS_KEYWORDS)
        claim_mad = _frame_mad(entry_frame.frame_bgr, after_click_frame.frame_bgr)

        post_frame = after_click_frame
        if congrats_matched:
            safe_click(
                ctx,
                LEAGUE_CONGRATS_DISMISS_PT[0],
                LEAGUE_CONGRATS_DISMISS_PT[1],
                label="battle:league:dismiss_congrats",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            post_frame = capture_frame(ctx)
            residual_lines = ocr_roi(
                ctx, post_frame, LEAGUE_OVERLAY_ROI, roi_name="league_claim_overlay"
            )
            residual_text = " ".join(ln.text.strip() for ln in residual_lines if ln.text.strip())
            if any(kw in residual_text for kw in LEAGUE_CONGRATS_KEYWORDS):
                safe_click(
                    ctx,
                    LEAGUE_CONGRATS_DISMISS_PT[0],
                    LEAGUE_CONGRATS_DISMISS_PT[1],
                    label="battle:league:dismiss_congrats_1",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                post_frame = capture_frame(ctx)

        after_acc_lines = ocr_roi(
            ctx, post_frame, LEAGUE_ACCUMULATED_ROI, roi_name="league_accumulated_after"
        )
        after_acc_text = " ".join(ln.text.strip() for ln in after_acc_lines if ln.text.strip())
        after_acc = parse_league_accumulated(after_acc_text)
        accumulated_after = after_acc[0] if after_acc is not None else None

        after_coin_lines = ocr_roi(ctx, post_frame, LEAGUE_COIN_ROI, roi_name="league_coins_after")
        coins_after = parse_league_coin_balance(
            " ".join(ln.text.strip() for ln in after_coin_lines if ln.text.strip())
        )
        post_mad = _frame_mad(entry_frame.frame_bgr, post_frame.frame_bgr)

        accumulated_decreased = bool(
            accumulated_before is not None
            and accumulated_after is not None
            and accumulated_after < accumulated_before
        )
        coins_increased = bool(
            coins_before is not None
            and coins_after is not None
            and coins_after > coins_before
        )
        transition_verified = bool(
            congrats_matched
            or accumulated_decreased
            or coins_increased
            or (
                accumulated_before is not None
                and accumulated_before > 0
                and max(claim_mad, post_mad) >= 3.0
            )
        )

        if not transition_verified:
            res_nc = LeagueHangupResult(
                enabled=True,
                claimed=False,
                accumulated_before=accumulated_before,
                accumulated_after=accumulated_after,
                accumulated_cap=accumulated_cap,
                hourly_rate=hourly_rate,
                coins_before=coins_before,
                coins_after=coins_after,
                dan_text=dan_text,
                rank_text=rank_text,
                score_text=score_text,
                skipped_reason="claim_no_observable_change",
            )
            ctx.set_module_output(self._module_id, res_nc)
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                unmet_goal_without_progress=True,
                no_change_attempts=1,
            )

        claimed_amount: int | None = None
        if coins_increased and coins_before is not None and coins_after is not None:
            claimed_amount = coins_after - coins_before
        elif (
            accumulated_decreased
            and accumulated_before is not None
            and accumulated_after is not None
        ):
            claimed_amount = accumulated_before - accumulated_after
        elif accumulated_before is not None and accumulated_before > 0:
            claimed_amount = accumulated_before

        now_ts = ctx.now_ms()
        next_due = now_ts + _sample_5h_cooldown_ms(ctx)
        await _persist_league_hangup_cooldown(
            ctx, module_id=self._module_id, next_due_at_ms=next_due
        )

        res_ok = LeagueHangupResult(
            enabled=True,
            claimed=True,
            claimed_amount=claimed_amount,
            accumulated_before=accumulated_before,
            accumulated_after=accumulated_after,
            accumulated_cap=accumulated_cap,
            hourly_rate=hourly_rate,
            coins_before=coins_before,
            coins_after=coins_after,
            dan_text=dan_text,
            rank_text=rank_text,
            score_text=score_text,
            next_due_at_ms=next_due,
        )
        ctx.set_module_output(self._module_id, res_ok)

        amount_label = f" +{claimed_amount} 积分币" if claimed_amount is not None else ""
        desc_parts = [f"领取跨服积分赛挂机奖励{amount_label}"]
        if dan_text:
            desc_parts.append(f"段位 {dan_text}")
        desc_parts.append(f"下次领奖 {_format_shanghai_hhmmss(next_due)}")

        return TaskExecutionDraft.waiting_schedule(
            next_due,
            persistent=True,
            wait_summary=f"已领取积分赛挂机奖励{amount_label}，下次 {_format_shanghai_hhmmss(next_due)}",
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="league_hangup_claim",
                    summary=(
                        f"congrats={congrats_matched} acc={accumulated_before}->{accumulated_after} "
                        f"coins={coins_before}->{coins_after} mad={max(claim_mad, post_mad):.2f}"
                    ),
                    before=accumulated_before if accumulated_before is not None else coins_before,
                    after=accumulated_after if accumulated_after is not None else coins_after,
                    delta=claimed_amount,
                    verified=True,
                    frame_id=post_frame.frame_id,
                    meta={
                        "beforeFrameId": entry_frame.frame_id,
                        "deltaMad": round(max(claim_mad, post_mad), 2),
                        "congratsMatched": congrats_matched,
                        "accumulatedDecreased": accumulated_decreased,
                        "coinsIncreased": coins_increased,
                    },
                ),
            ),
            event=TaskEventContribution(
                module=LEAGUE_CARD_NAME,
                title="领取积分赛挂机奖励",
                desc=" · ".join(desc_parts),
                status="success",
                meta={
                    "claimedAmount": claimed_amount,
                    "accumulatedBefore": accumulated_before,
                    "accumulatedAfter": accumulated_after,
                    "hourlyRate": hourly_rate,
                    "danText": dan_text,
                    "rankText": rank_text,
                    "scoreText": score_text,
                    "nextDueAt": next_due,
                },
            ),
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
        for step_idx in range(4):
            raise_if_interrupted(ctx)
            frame = capture_frame(ctx)
            if _is_clean_hud(ctx, frame):
                return
            overlay_lines = ocr_roi(ctx, frame, LEAGUE_OVERLAY_ROI, roi_name="league_withdraw_overlay")
            overlay_text = " ".join(ln.text.strip() for ln in overlay_lines if ln.text.strip())
            if any(kw in overlay_text for kw in LEAGUE_RULE_TOOLTIP_KEYWORDS):
                safe_click(
                    ctx,
                    LEAGUE_TOOLTIP_DISMISS_PT[0],
                    LEAGUE_TOOLTIP_DISMISS_PT[1],
                    label=f"battle:league:withdraw_tooltip_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                continue
            if any(kw in overlay_text for kw in LEAGUE_CONGRATS_KEYWORDS):
                safe_click(
                    ctx,
                    LEAGUE_CONGRATS_DISMISS_PT[0],
                    LEAGUE_CONGRATS_DISMISS_PT[1],
                    label=f"battle:league:withdraw_congrats_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                continue
            safe_click(
                ctx,
                RED_BACK_PT[0],
                RED_BACK_PT[1],
                label=f"battle:league:exit_{step_idx}" if step_idx > 0 else "battle:league:exit",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )


# ---------------------------------------------------------------------------
# 薄宿主模块：BattleLeagueModule
# ---------------------------------------------------------------------------


def _build_league_card(
    ctx: CycleContext,
    *,
    module_id: str,
    result: LeagueHangupResult | None,
    enabled: bool,
    now_ms: int,
) -> CardContribution:
    """构建「积分赛」日志卡片投影。"""
    stored_due = read_league_hangup_next_due_ms(ctx.runtime_state, module_id=module_id)
    next_due = (
        result.next_due_at_ms
        if result is not None and result.next_due_at_ms is not None
        else stored_due
    )

    if not enabled:
        return CardContribution(
            card_name=LEAGUE_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting",
                "title": "积分赛挂机奖励自动领取未开启",
                "desc": "可在「挑战 → 积分赛」开启总开关与「挂机奖励领取」（约 5 小时周期）",
            },
            header_stats=[
                {"label": "挂机领奖", "value": "已关闭", "color": "gray"},
            ],
            kv_list=[
                {"label": "挂机领奖", "value": "关闭"},
            ],
        )

    in_cooldown = next_due is not None and now_ms < next_due
    dan_label = (result.dan_text if result and result.dan_text else "--")
    rank_label = (f"#{result.rank_text}" if result and result.rank_text else "--")
    score_label = (result.score_text if result and result.score_text else "--")
    rate_label = (f"{result.hourly_rate}/小时" if result and result.hourly_rate is not None else "--")
    acc_val = (
        result.accumulated_after
        if (result is not None and result.accumulated_after is not None)
        else (result.accumulated_before if result is not None else None)
    )
    if acc_val is not None and result is not None and result.accumulated_cap is not None:
        accumulated_label = f"{acc_val}/{result.accumulated_cap}"
    elif acc_val is not None:
        accumulated_label = str(acc_val)
    else:
        accumulated_label = "--"

    if result is None:
        return CardContribution(
            card_name=LEAGUE_CARD_NAME,
            module_id=module_id,
            updated_at=now_ms,
            latest={
                "ts": now_ms,
                "status": "waiting" if in_cooldown else "info",
                "title": (
                    f"冷却中，下次领奖 {_format_shanghai_hhmmss(next_due)}"
                    if in_cooldown
                    else "等待本轮进入跨服积分赛领取挂机奖励"
                ),
                "desc": "每 5 小时左右（4~6h 抖动）自动领取跨服积分赛挂机积分币",
            },
            header_stats=[
                {
                    "label": "下次领奖",
                    "value": _format_shanghai_hhmmss(next_due) if in_cooldown else "待巡检",
                    "color": "blue" if in_cooldown else "gray",
                },
            ],
            kv_list=[
                {"label": "领奖周期", "value": "5h ± 20%（4~6 小时）"},
                {"label": "下次领奖", "value": _format_shanghai_hhmmss(next_due)},
            ],
        )

    if result.claimed:
        amount_str = f"+{result.claimed_amount} 积分币" if result.claimed_amount is not None else "已领取"
        latest = {
            "ts": now_ms,
            "status": "success",
            "title": f"已领取积分赛挂机奖励（{amount_str}）",
            "desc": f"段位 {dan_label} · 排名 {rank_label} · 下次领奖 {_format_shanghai_hhmmss(next_due)}",
        }
    elif result.skipped_reason in ("accumulated_zero", "rule_tooltip_no_reward"):
        latest = {
            "ts": now_ms,
            "status": "waiting",
            "title": f"当前无可领积分币，顺延至 {_format_shanghai_hhmmss(next_due)}",
            "desc": f"段位 {dan_label} · 收益速率 {rate_label}",
        }
    elif result.skipped_reason == "no_reward_available":
        latest = {
            "ts": now_ms,
            "status": "info",
            "title": "当前暂无可领积分赛挂机奖励",
            "desc": f"段位 {dan_label} · 收益速率 {rate_label}",
        }
    else:
        latest = {
            "ts": now_ms,
            "status": "warning",
            "title": "积分赛挂机领奖未观测到变化",
            "desc": f"跳过原因：{result.skipped_reason or 'unknown'}",
        }

    header_stats: list[dict[str, Any]] = [
        {"label": "段位", "value": dan_label, "color": "blue" if dan_label != "--" else "gray"},
        {"label": "积分", "value": score_label},
        {
            "label": "下次领奖",
            "value": _format_shanghai_hhmmss(next_due),
            "color": "green" if result.claimed else "blue",
        },
    ]
    kv_list: list[dict[str, Any]] = [
        {"label": "当前段位", "value": dan_label},
        {"label": "当前排名", "value": rank_label},
        {"label": "当前积分", "value": score_label},
        {"label": "收益速率", "value": rate_label},
        {"label": "累积收益", "value": accumulated_label},
        {"label": "下次领奖", "value": _format_shanghai_hhmmss(next_due)},
    ]
    return CardContribution(
        card_name=LEAGUE_CARD_NAME,
        module_id=module_id,
        updated_at=now_ms,
        latest=latest,
        header_stats=header_stats,
        kv_list=kv_list,
    )


class BattleLeagueModule(BaseGameplayModule):
    """跨服积分赛玩法模块薄宿主（`battle.league`，挂机奖励 5h±20% 自动领取）。"""

    descriptor = ModuleDescriptor(
        module_id=LEAGUE_MODULE_ID,
        target_card=LEAGUE_CARD_NAME,
        domain="battle",
        priority=35,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._hangup_task = BattleLeagueHangupRewardTask(module_id=LEAGUE_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._hangup_task,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        raw_out = ctx.get_module_output(LEAGUE_MODULE_ID)
        result = raw_out if isinstance(raw_out, LeagueHangupResult) else None
        enabled = _is_league_hangup_enabled(ctx)
        return _build_league_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=result,
            enabled=enabled,
            now_ms=ctx.now_ms(),
        )


__all__ = [
    "BattleLeagueHangupRewardTask",
    "BattleLeagueModule",
    "LEAGUE_ACCUMULATED_ROI",
    "LEAGUE_BANNER_KEYWORDS",
    "LEAGUE_BANNER_ROI",
    "LEAGUE_CARD_NAME",
    "LEAGUE_COIN_ROI",
    "LEAGUE_CONGRATS_DISMISS_PT",
    "LEAGUE_CONGRATS_KEYWORDS",
    "LEAGUE_DRAWER_ENTRY_PT",
    "LEAGUE_FIVE_HOUR_BASE_MS",
    "LEAGUE_FIVE_HOUR_JITTER_RATIO",
    "LEAGUE_HANGUP_CHEST_PT",
    "LEAGUE_HANGUP_COOLDOWN_FULL_KEY",
    "LEAGUE_HANGUP_COOLDOWN_KEY",
    "LEAGUE_HANGUP_TASK_ID",
    "LEAGUE_MODULE_ID",
    "LEAGUE_OVERLAY_ROI",
    "LEAGUE_RULE_TOOLTIP_KEYWORDS",
    "LEAGUE_SELF_FOOTER_ROI",
    "LEAGUE_TITLE_KEYWORDS",
    "LEAGUE_TITLE_ROI",
    "LEAGUE_TOOLTIP_DISMISS_PT",
    "LeagueHangupResult",
    "parse_league_accumulated",
    "parse_league_coin_balance",
    "parse_league_dan",
    "parse_league_hourly_rate",
    "parse_league_self_rank_and_score",
    "read_league_hangup_next_due_ms",
]
