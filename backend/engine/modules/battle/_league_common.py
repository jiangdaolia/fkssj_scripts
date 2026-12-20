"""跨服积分赛（`battle.league`）共享视觉常量、纯 OCR 解析、冷却持久化与进出场 helper（ADR-0025 / CODING_STANDARDS #3）。

供 `battle.league:hangup_reward`（Issue #199）与 `battle.league:challenge`（Issue #200）共用，
确保同面板的进场门禁、主面板状态观测与规范撤退只有单一真源，避免双份坐标漂移。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.battle._trial_layout import (
    CHALLENGE_BOTTOM_TAB_PT,
    RED_BACK_PT,
)
from backend.engine.modules.island._vision_helpers import (
    SAFE_MODAL_DISMISS_PT,
    capture_frame,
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
# 共享标识与实机标定 ROI / 零黑名单安全坐标（894×1674 基准）
# ---------------------------------------------------------------------------

LEAGUE_MODULE_ID: str = "battle.league"
LEAGUE_CARD_NAME: str = "积分赛"

LEAGUE_DRAWER_ENTRY_PT: tuple[float, float] = (590.0, 1430.0)
LEAGUE_HANGUP_CHEST_PT: tuple[float, float] = (130.0, 545.0)
LEAGUE_TOOLTIP_DISMISS_PT: tuple[float, float] = (447.0, 300.0)
LEAGUE_CONGRATS_DISMISS_PT: tuple[float, float] = SAFE_MODAL_DISMISS_PT  # (447.0, 1480.0)
LEAGUE_BATTLE_RETURN_PT: tuple[float, float] = (452.0, 1465.0)

LEAGUE_TITLE_ROI: tuple[int, int, int, int] = (240, 120, 660, 220)
LEAGUE_COIN_ROI: tuple[int, int, int, int] = (40, 120, 190, 175)
LEAGUE_TICKET_ROI: tuple[int, int, int, int] = (45, 170, 175, 222)
LEAGUE_BANNER_ROI: tuple[int, int, int, int] = (45, 355, 680, 585)
LEAGUE_ACCUMULATED_ROI: tuple[int, int, int, int] = (180, 480, 620, 585)
LEAGUE_SELF_FOOTER_ROI: tuple[int, int, int, int] = (160, 1310, 620, 1450)
LEAGUE_SELF_POWER_ROI: tuple[int, int, int, int] = (175, 1370, 405, 1438)
LEAGUE_OVERLAY_ROI: tuple[int, int, int, int] = (100, 220, 790, 1620)
LEAGUE_BATTLE_RETURN_ROI: tuple[int, int, int, int] = (325, 1410, 580, 1535)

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
_TICKET_RATIO_RE = re.compile(r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?!\d)")
_POWER_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(亿|万)?")
_HOURLY_RATE_RE = re.compile(r"(\d+)\s*/\s*小时")
_COIN_INT_RE = re.compile(r"(?<!\d)(\d{1,9})(?!\d)")
_DAN_RE = re.compile(r"本组段位\s*[:：]\s*([^\s:：/]+)")
_SELF_RANK_RE = re.compile(r"我的排名\s*[:：]?\s*(\d+)")
_SELF_SCORE_RE = re.compile(r"积分\s*[:：]?\s*(\d+)")


# ---------------------------------------------------------------------------
# 纯数据模型与 OCR 解析函数
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeaguePanelObservation:
    """跨服积分赛主面板进场验真观测快照。"""

    still_hud: bool
    matched_anchors: tuple[str, ...]
    title_text: str
    banner_text: str
    panel_ready: bool


@dataclass(frozen=True)
class LeagueMainPanelFields:
    """跨服积分赛主面板底部与顶部通用字段观测快照（供进场与战后复检共享）。"""

    panel_ready: bool
    dan_text: str | None = None
    rank_text: str | None = None
    score_text: str | None = None
    accumulated_cur: int | None = None
    accumulated_cap: int | None = None
    hourly_rate: int | None = None
    coins: int | None = None
    tickets_cur: int | None = None
    tickets_cap: int | None = None
    my_power: int | None = None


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


def parse_league_tickets(text: str) -> tuple[int, int] | None:
    """解析跨服积分赛挑战券比例（例如 `0/10`、`1/10`、`10/10`）。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").strip()
    if not cleaned:
        return None
    for m in _TICKET_RATIO_RE.finditer(cleaned):
        cur, cap = int(m.group(1)), int(m.group(2))
        if 1 <= cap <= 50 and 0 <= cur <= cap:
            return cur, cap
    return None


def parse_league_power(text: str) -> int | None:
    """解析战力数值（支持纯数字、`万`、`亿`，返回整型战力值）。"""
    cleaned = str(text or "").replace(",", "").replace("，", "").replace(" ", "").strip()
    if not cleaned:
        return None
    m = _POWER_RE.search(cleaned)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    if val <= 0:
        return None
    unit = m.group(2)
    if unit == "亿":
        return int(round(val * 100_000_000))
    if unit == "万":
        return int(round(val * 10_000))
    return int(round(val))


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


def extract_positive_int(raw: Any) -> int | None:
    """安全提取正整数（排除 bool）。"""
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def format_shanghai_hhmmss(ts_ms: int | None) -> str:
    """格式化 Asia/Shanghai `HH:MM:SS` 展示时间。"""
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def format_power_display(power: int | None) -> str:
    """格式化战力展示文本（如 `489.73万`）。"""
    if power is None or power <= 0:
        return "--"
    if power >= 100_000_000:
        return f"{power / 100_000_000:.2f}亿"
    if power >= 10_000:
        return f"{power / 10_000:.2f}万"
    return str(power)


# ---------------------------------------------------------------------------
# 共享冷却读写与持久化（同时兼容 cooldowns / moduleCooldowns 双结构）
# ---------------------------------------------------------------------------


def read_league_cooldown_ms(
    runtime_state: Mapping[str, Any] | None,
    *,
    cooldown_key: str,
    module_id: str = LEAGUE_MODULE_ID,
) -> int | None:
    """读取积分赛模块下指定冷却时间戳（ms）；双源并存时取最新值 max 避免旧值提前到期。"""
    if not isinstance(runtime_state, Mapping):
        return None
    candidates: list[int] = []
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        val = extract_positive_int(cooldowns.get(f"{module_id}:{cooldown_key}"))
        if val is not None:
            candidates.append(val)
    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        league_cd = mod_cds.get(module_id)
        if isinstance(league_cd, Mapping):
            val = extract_positive_int(league_cd.get(cooldown_key))
            if val is not None:
                candidates.append(val)
    return max(candidates) if candidates else None


def format_shanghai_day_int(day_str: str) -> int:
    """将 `YYYY-MM-DD` 转为与 `update_module_cooldowns(int)` 兼容的 `YYYYMMDD` 整型日期码。"""
    digits = "".join(ch for ch in str(day_str or "") if ch.isdigit())
    if len(digits) != 8:
        raise ValueError(f"Invalid Shanghai day string: {day_str!r}")
    return int(digits)


def normalize_shanghai_day_token(raw: Any) -> str | None:
    """将持久化日期标记（整型 `20261220` 或字符串 `'2026-12-20'`）统一归一化为 `'YYYY-MM-DD'`。"""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        s = str(raw)
        if len(s) == 8:
            return f"{s[0:4]}-{s[4:6]}-{s[6:8]}"
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        if len(cleaned) == 10 and cleaned[4] == "-" and cleaned[7] == "-":
            return cleaned
        if len(cleaned) == 8 and cleaned.isdigit():
            return f"{cleaned[0:4]}-{cleaned[4:6]}-{cleaned[6:8]}"
    return None


def read_league_cooldown_str(
    runtime_state: Mapping[str, Any] | None,
    *,
    cooldown_key: str,
    module_id: str = LEAGUE_MODULE_ID,
) -> str | None:
    """读取积分赛模块下指定自然日标记（兼容整型 `YYYYMMDD` 与字符串 `'YYYY-MM-DD'`）。"""
    if not isinstance(runtime_state, Mapping):
        return None
    candidates: list[str] = []
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        norm = normalize_shanghai_day_token(cooldowns.get(f"{module_id}:{cooldown_key}"))
        if norm is not None:
            candidates.append(norm)
    mod_cds = runtime_state.get("moduleCooldowns")
    if isinstance(mod_cds, Mapping):
        league_cd = mod_cds.get(module_id)
        if isinstance(league_cd, Mapping):
            norm = normalize_shanghai_day_token(league_cd.get(cooldown_key))
            if norm is not None:
                candidates.append(norm)
    return max(candidates) if candidates else None


async def persist_league_cooldowns(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    updates: Mapping[str, Any],
) -> None:
    """批量持久化积分赛模块冷却/状态键并同步 `cooldowns` 与 `moduleCooldowns`。"""
    if not updates:
        return
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    mod_cds = dict(ctx.runtime_state.get("moduleCooldowns") or {})
    league_cd = dict(mod_cds.get(module_id) or {})

    for key, val in updates.items():
        namespaced_key = f"{module_id}:{key}"
        cooldowns[namespaced_key] = val
        league_cd[key] = val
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
            await ctx.update_module_cooldowns(module_id, dict(updates))
            if ctx.sink is None:
                rt_after = dict(ctx.runtime_state)
                flat_after = dict(rt_after.get("cooldowns") or {})
                for key, val in updates.items():
                    flat_after[f"{module_id}:{key}"] = val
                rt_after["cooldowns"] = flat_after
                ctx.runtime_state = rt_after
                if legacy is not None:
                    legacy.runtime_state = dict(rt_after)


# ---------------------------------------------------------------------------
# 共享进场门禁、主面板观测与规范撤退（CODING_STANDARDS #3 去重单一真源）
# ---------------------------------------------------------------------------


def inspect_league_main_panel(
    ctx: TaskExecutionContext, frame: CapturedFrame
) -> LeaguePanelObservation:
    """对当前帧执行「跨服积分赛」主面板正交观测（绝不把干净 HUD 误判为面板已打开）。"""
    if _is_clean_hud(ctx, frame):
        return LeaguePanelObservation(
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
    return LeaguePanelObservation(
        still_hud=False,
        matched_anchors=tuple(matched_anchors),
        title_text=title_text,
        banner_text=banner_text,
        panel_ready=panel_ready,
    )


def read_league_main_panel_fields(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    obs: LeaguePanelObservation | None = None,
    include_hangup_fields: bool = False,
    include_tickets_and_power: bool = False,
) -> LeagueMainPanelFields:
    """统一解析跨服积分赛主面板顶部/底部字段（消除进场与战后复检重复 OCR 链路）。"""
    resolved_obs = obs if obs is not None else inspect_league_main_panel(ctx, frame)
    accumulated = (
        parse_league_accumulated(resolved_obs.banner_text) if include_hangup_fields else None
    )
    hourly_rate = (
        parse_league_hourly_rate(resolved_obs.banner_text) if include_hangup_fields else None
    )
    dan_text = parse_league_dan(resolved_obs.banner_text)

    coins: int | None = None
    if include_hangup_fields:
        coin_lines = ocr_roi(ctx, frame, LEAGUE_COIN_ROI, roi_name="league_coins")
        coins = parse_league_coin_balance(
            " ".join(ln.text.strip() for ln in coin_lines if ln.text.strip())
        )

    footer_lines = ocr_roi(ctx, frame, LEAGUE_SELF_FOOTER_ROI, roi_name="league_self_footer")
    footer_text = " ".join(ln.text.strip() for ln in footer_lines if ln.text.strip())
    rank_text, score_text = parse_league_self_rank_and_score(footer_text)

    tickets_cur: int | None = None
    tickets_cap: int | None = None
    my_power: int | None = None
    if include_tickets_and_power:
        ticket_lines = ocr_roi(ctx, frame, LEAGUE_TICKET_ROI, roi_name="league_tickets")
        ticket_text = " ".join(ln.text.strip() for ln in ticket_lines if ln.text.strip())
        tickets = parse_league_tickets(ticket_text)
        if tickets is not None:
            tickets_cur, tickets_cap = tickets
        power_lines = ocr_roi(ctx, frame, LEAGUE_SELF_POWER_ROI, roi_name="league_self_power")
        power_text = " ".join(ln.text.strip() for ln in power_lines if ln.text.strip())
        my_power = parse_league_power(power_text)
        if my_power is None:
            my_power = parse_league_power(footer_text)

    return LeagueMainPanelFields(
        panel_ready=resolved_obs.panel_ready,
        dan_text=dan_text,
        rank_text=rank_text,
        score_text=score_text,
        accumulated_cur=accumulated[0] if accumulated is not None else None,
        accumulated_cap=accumulated[1] if accumulated is not None else None,
        hourly_rate=hourly_rate,
        coins=coins,
        tickets_cur=tickets_cur,
        tickets_cap=tickets_cap,
        my_power=my_power,
    )


async def enter_league_main_panel(
    ctx: TaskExecutionContext,
    *,
    label_prefix: str = "battle:league",
    include_tickets_and_power: bool = False,
) -> EntryVerificationResult:
    """经「底栏挑战 → 抽屉积分赛」进入并稳态验真跨服积分赛主面板。"""
    raise_if_interrupted(ctx)
    wait_s = _settle_s(ctx)

    safe_click(
        ctx,
        CHALLENGE_BOTTOM_TAB_PT[0],
        CHALLENGE_BOTTOM_TAB_PT[1],
        label=f"{label_prefix}:open_challenge_drawer",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )
    safe_click(
        ctx,
        LEAGUE_DRAWER_ENTRY_PT[0],
        LEAGUE_DRAWER_ENTRY_PT[1],
        label=f"{label_prefix}:open_league_panel",
        safe_radius_px=4.0,
        settle_s=wait_s,
    )

    # 稳态重抓最多 4 次，规避子界面加载过渡帧
    entry_frame = capture_frame(ctx)
    obs = inspect_league_main_panel(ctx, entry_frame)
    retry_sleep_s = min(0.25, max(0.0, wait_s))
    for _attempt in range(1, 4):
        if (not obs.still_hud) and obs.panel_ready:
            break
        raise_if_interrupted(ctx)
        if retry_sleep_s > 0.0:
            sleep_interruptible(ctx, retry_sleep_s)
        entry_frame = capture_frame(ctx)
        obs = inspect_league_main_panel(ctx, entry_frame)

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

    fields = read_league_main_panel_fields(
        ctx,
        entry_frame,
        obs=obs,
        include_hangup_fields=True,
        include_tickets_and_power=include_tickets_and_power,
    )

    panel_session: dict[str, Any] = {
        "entry_frame": entry_frame,
        "banner_text": obs.banner_text,
        "accumulated_before": fields.accumulated_cur,
        "accumulated_cap": fields.accumulated_cap,
        "hourly_rate": fields.hourly_rate,
        "coins_before": fields.coins,
        "dan_text": fields.dan_text,
        "rank_text": fields.rank_text,
        "score_text": fields.score_text,
    }
    if include_tickets_and_power:
        panel_session["tickets_before"] = fields.tickets_cur
        panel_session["tickets_cap"] = fields.tickets_cap
        panel_session["my_power"] = fields.my_power

    return EntryVerificationResult.ok(
        target_name="跨服积分赛面板",
        matched_anchors=obs.matched_anchors,
        ocr_summary=f"{obs.title_text} {obs.banner_text}".strip(),
        frame_id=entry_frame.frame_id,
        panel_session=panel_session,
    )


async def withdraw_league_panel(
    ctx: TaskExecutionContext,
    *,
    label_prefix: str = "battle:league",
    max_steps: int = 6,
    handle_battle_return: bool = False,
) -> None:
    """跨服积分赛统一幂等规范撤退：自内向外清理弹窗/结算页并经左下红返回退回干净主界面。"""
    if ctx.ports is None:
        return
    wait_s = _settle_s(ctx)
    modal_dismissed = False
    for step_idx in range(max_steps):
        raise_if_interrupted(ctx)
        frame = capture_frame(ctx)
        if _is_clean_hud(ctx, frame):
            return
        if handle_battle_return:
            ret_lines = ocr_roi(
                ctx, frame, LEAGUE_BATTLE_RETURN_ROI, roi_name="league_withdraw_battle_return"
            )
            ret_text = " ".join(ln.text.strip() for ln in ret_lines if ln.text.strip())
            if "返回" in ret_text:
                safe_click(
                    ctx,
                    LEAGUE_BATTLE_RETURN_PT[0],
                    LEAGUE_BATTLE_RETURN_PT[1],
                    label=f"{label_prefix}:withdraw_battle_return_{step_idx}",
                    safe_radius_px=4.0,
                    settle_s=wait_s,
                )
                continue
            if not modal_dismissed:
                # 若中止于「敌方阵容」或「挑战」匹配二级弹窗：优先通过合法 VerifiedAnchorProof 点右上角 X，
                # 无证明时先点弹窗外顶部安全暗区 (447, 300) 收起遮罩，随后再走左下红返回
                modal_hdr_lines = ocr_roi(
                    ctx, frame, (310, 385, 585, 480), roi_name="league_withdraw_modal_title"
                )
                modal_hdr = " ".join(ln.text.strip() for ln in modal_hdr_lines if ln.text.strip())
                if any(kw in modal_hdr for kw in ("敌方阵容", "挑战")):
                    modal_dismissed = True
                    vision = getattr(ctx.ports, "vision", None)
                    issuer = getattr(vision, "issue_verified_anchor_proof", None)
                    proof = None
                    if callable(issuer):
                        try:
                            proof = issuer(frame, "modal_close_x")
                        except Exception:
                            proof = None
                    if proof is not None and hasattr(ctx.ports.input_driver, "click_verified_anchor"):
                        ctx.ports.input_driver.click_verified_anchor(
                            proof,
                            safe_radius_px=4.0,
                            label=f"{label_prefix}:withdraw_modal_close_x_{step_idx}",
                        )
                        if wait_s > 0.0:
                            sleep_interruptible(ctx, wait_s)
                        continue
                    safe_click(
                        ctx,
                        LEAGUE_TOOLTIP_DISMISS_PT[0],
                        LEAGUE_TOOLTIP_DISMISS_PT[1],
                        label=f"{label_prefix}:withdraw_modal_backdrop_{step_idx}",
                        safe_radius_px=4.0,
                        settle_s=wait_s,
                    )
                    continue
        overlay_lines = ocr_roi(ctx, frame, LEAGUE_OVERLAY_ROI, roi_name="league_withdraw_overlay")
        overlay_text = " ".join(ln.text.strip() for ln in overlay_lines if ln.text.strip())
        if any(kw in overlay_text for kw in LEAGUE_RULE_TOOLTIP_KEYWORDS):
            safe_click(
                ctx,
                LEAGUE_TOOLTIP_DISMISS_PT[0],
                LEAGUE_TOOLTIP_DISMISS_PT[1],
                label=f"{label_prefix}:withdraw_tooltip_{step_idx}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            continue
        if any(kw in overlay_text for kw in LEAGUE_CONGRATS_KEYWORDS):
            safe_click(
                ctx,
                LEAGUE_CONGRATS_DISMISS_PT[0],
                LEAGUE_CONGRATS_DISMISS_PT[1],
                label=f"{label_prefix}:withdraw_congrats_{step_idx}",
                safe_radius_px=4.0,
                settle_s=wait_s,
            )
            continue
        safe_click(
            ctx,
            RED_BACK_PT[0],
            RED_BACK_PT[1],
            label=f"{label_prefix}:exit_{step_idx}" if step_idx > 0 else f"{label_prefix}:exit",
            safe_radius_px=4.0,
            settle_s=wait_s,
        )


__all__ = [
    "LEAGUE_ACCUMULATED_ROI",
    "LEAGUE_BANNER_KEYWORDS",
    "LEAGUE_BANNER_ROI",
    "LEAGUE_BATTLE_RETURN_PT",
    "LEAGUE_BATTLE_RETURN_ROI",
    "LEAGUE_CARD_NAME",
    "LEAGUE_COIN_ROI",
    "LEAGUE_CONGRATS_DISMISS_PT",
    "LEAGUE_CONGRATS_KEYWORDS",
    "LEAGUE_DRAWER_ENTRY_PT",
    "LEAGUE_EMPTY_EXPLICIT_KEYWORDS",
    "LEAGUE_HANGUP_CHEST_PT",
    "LEAGUE_MODULE_ID",
    "LEAGUE_OVERLAY_ROI",
    "LEAGUE_RULE_TOOLTIP_KEYWORDS",
    "LEAGUE_SELF_FOOTER_ROI",
    "LEAGUE_SELF_POWER_ROI",
    "LEAGUE_TICKET_ROI",
    "LEAGUE_TITLE_KEYWORDS",
    "LEAGUE_TITLE_ROI",
    "LEAGUE_TOOLTIP_DISMISS_PT",
    "LeagueMainPanelFields",
    "LeaguePanelObservation",
    "enter_league_main_panel",
    "extract_positive_int",
    "format_power_display",
    "format_shanghai_day_int",
    "format_shanghai_hhmmss",
    "inspect_league_main_panel",
    "normalize_shanghai_day_token",
    "parse_league_accumulated",
    "parse_league_coin_balance",
    "parse_league_dan",
    "parse_league_hourly_rate",
    "parse_league_power",
    "parse_league_self_rank_and_score",
    "parse_league_tickets",
    "persist_league_cooldowns",
    "read_league_cooldown_ms",
    "read_league_cooldown_str",
    "read_league_main_panel_fields",
    "withdraw_league_panel",
]
