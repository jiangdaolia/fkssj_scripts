"""搁浅的货轮（`world.treasureLoot`）一期视觉常量、状态观测与选船策略。

基于 894×1674 基准坐标系实机标定（夹具目录 `data/runtime-artifacts/fixtures/treasure_loot_live/`）：
- 入口：右侧活动栏内动态位移的货轮小船图标，经 `OpenCVVisionPipeline.verify_world_treasure_loot_entry`
  与 `verify_world_right_col_scroll` 正向模板匹配 + 有界滚动签发 `StrongContextProof` 安全点击；
- 「搁浅的货轮」总览弹窗：标题 `(60, 165, 380, 250)`、下次刷新时间 `(65, 345, 460, 415)`、
  三档货轮剩余数、今日可领奖次数 `(260, 1360, 620, 1425)`、底部「货轮列表」主按钮 `(430, 1468)`；
- 「货轮列表」弹窗：每行高度 252px（行 0/1/3 的「前往」安全左偏点击点 `x=720` 严格 0 命中黑名单；
  行 2 落在 `material_selectable_pack_use` 时先向上轻滑列表将目标移出该区再点击）；
- 世界大地图货轮详情弹窗：标题 `(280, 320, 620, 385)`、占领舰队数、占领总进度 `N%`，
  底部三圆环按钮「排行 `(306, 1200)` / 守军 `(444, 1200)` / 前往 `(580, 1200)`」全部零命中黑名单。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from typing import Any

from backend.engine.core.context import TaskExecutionContext
from backend.engine.shared.time_utils import (
    SHANGHAI_TZ,
    next_shanghai_midnight_ms as _shared_next_shanghai_midnight_ms,
)
from backend.engine.shared.vision_io import ocr_roi
from backend.engine.shared.world_fleet.layout import (
    FLEET_MAX_DURABILITY_MAX as FLEET_MAX_DURABILITY_MAX,
    FLEET_MAX_DURABILITY_MIN as FLEET_MAX_DURABILITY_MIN,
)
from backend.engine.modules.world.treasure_loot.rewards import (
    TreasureLootRewardMatcher,
    default_cargo_reward_catalog,
    evaluate_reward_filter,
    get_default_reward_matcher,
)
from backend.vision.ports import CapturedFrame, OcrLine

# ---------------------------------------------------------------------------
# 1. 实机标定坐标与 ROI（894×1674 基准坐标系）
# ---------------------------------------------------------------------------

# 「搁浅的货轮」总览弹窗
LOOT_OVERVIEW_TITLE_ROI: tuple[int, int, int, int] = (60, 165, 420, 255)
LOOT_REFRESH_TIMER_ROI: tuple[int, int, int, int] = (65, 345, 480, 415)
LOOT_MEGA_REMAIN_ROI: tuple[int, int, int, int] = (320, 625, 580, 765)
LOOT_MEDIUM_REMAIN_ROI: tuple[int, int, int, int] = (150, 930, 380, 1055)
LOOT_SMALL_REMAIN_ROI: tuple[int, int, int, int] = (520, 930, 750, 1055)
LOOT_DAILY_REWARDS_ROI: tuple[int, int, int, int] = (240, 1360, 640, 1425)
LOOT_OPEN_LIST_BTN_PT: tuple[float, float] = (430.0, 1468.0)
LOOT_OPEN_LIST_BTN_ROI: tuple[int, int, int, int] = (260, 1400, 620, 1540)
LOOT_OPEN_LIST_BTN_SAFE_BOUNDS: tuple[float, float, float, float] = (
    300.0,
    1420.0,
    560.0,
    1515.0,
)

# 「货轮列表」弹窗（行 0/1/3 安全点击点严格避开全部黑名单；行 2 需滚动移入行 1）
LOOT_LIST_TITLE_ROI: tuple[int, int, int, int] = (300, 290, 600, 365)
# 列表右侧「前往」按钮列 ROI（供顶部全服广播横幅压住标题时的正交结构兜底与排他守卫复用）
LOOT_LIST_GO_COL_ROI: tuple[int, int, int, int] = (670, 390, 810, 1275)
LOOT_LIST_ROWS: tuple[dict[str, Any], ...] = (
    {
        "row_index": 0,
        "roi": (220, 390, 680, 520),
        "go_pt": (720.0, 450.0),
        "safe_direct_click": True,
    },
    {
        "row_index": 1,
        "roi": (220, 640, 680, 770),
        "go_pt": (720.0, 718.0),
        "safe_direct_click": True,
    },
    {
        "row_index": 2,
        "roi": (220, 895, 680, 1025),
        "go_pt": (720.0, 955.0),
        "safe_direct_click": False,  # 与 material_selectable_pack_use (650..825, 910..1005) 重叠，须先滚动
    },
    {
        "row_index": 3,
        "roi": (220, 1145, 680, 1275),
        "go_pt": (720.0, 1207.0),
        "safe_direct_click": True,
    },
)
LOOT_LIST_SWIPE_UP_START: tuple[float, float] = (447.0, 1080.0)
LOOT_LIST_SWIPE_UP_END: tuple[float, float] = (447.0, 780.0)

# 世界大地图货轮目标详情弹窗
LOOT_TARGET_TITLE_ROI: tuple[int, int, int, int] = (260, 320, 640, 385)
LOOT_TARGET_FLEETS_ROI: tuple[int, int, int, int] = (310, 382, 580, 435)
LOOT_TARGET_PROGRESS_ROI: tuple[int, int, int, int] = (150, 435, 640, 485)
LOOT_TARGET_RANK_BTN_PT: tuple[float, float] = (306.0, 1200.0)
LOOT_TARGET_GARRISON_BTN_PT: tuple[float, float] = (444.0, 1200.0)
LOOT_TARGET_GO_BTN_PT: tuple[float, float] = (580.0, 1200.0)

# 占领进度排行弹窗
LOOT_RANK_TITLE_ROI: tuple[int, int, int, int] = (260, 350, 640, 430)
LOOT_RANK_BODY_ROI: tuple[int, int, int, int] = (140, 440, 760, 1260)

# 「搁浅的货轮」总览弹窗右上角红 X（实机 bbox x=[753..801], y=[177..230]；取上半区 y=196 严格避开 right_shop_and_packs_col y1=210）
LOOT_OVERVIEW_CLOSE_PT: tuple[float, float] = (778.0, 196.0)
# 「货轮列表」弹窗右上角白色 X（实机 bbox x=[801..849], y=[299..347]；经 verify_world_treasure_loot_list_close 签发 StrongContextProof 豁免 right_shop_and_packs_col）
LOOT_LIST_CLOSE_PT: tuple[float, float] = (825.0, 323.0)

# 弹窗外部安全关闭区（严格左侧零黑名单，用于关闭排行/目标详情等支持点空白退出的弹窗）
LOOT_MODAL_SAFE_DISMISS_PT: tuple[float, float] = (32.0, 800.0)

LOOT_COOLDOWN_KEY = "loot_next_due_at"
LOOT_REPAIR_DUE_AT_KEY = "loot_repair_due_at"
LOOT_REPAIR_MID_RUN_MASK_KEY = "loot_repair_mid_run_mask"
LOOT_REPAIR_TRIGGER_HOUR_KEY = "loot_repair_trigger_hour"
LOOT_REPAIR_DONE_HOUR_KEY = "loot_repair_done_hour"
LOOT_FLEET_MAX_DUR_KEY_PREFIX = "fleet_max_dur_"
DEFAULT_FLEET_MAX_DURABILITY = 2500
MAX_WORLD_FLEETS = 3
LOOT_DEFAULT_RETRY_COOLDOWN_S = 600
LOOT_REFRESH_BUFFER_MS = 5_000
LOOT_TRUNCATED_COUNTDOWN_PAD_MS = 60_000
LOOT_REPEAT_RECHECK_S = 60
LOOT_TRANSIENT_RETRY_S = 30
LOOT_MIN_RETURN_RECHECK_S = 15
LOOT_DEPART_ARRIVAL_BUFFER_S = 0
LOOT_MAX_ARRIVAL_RECHECK_S = 120
LOOT_BATTLE_POLL_INTERVAL_S = 5
LOOT_BATTLE_POLL_MAX_DWELL_S = 90
LOOT_RETURN_EXACT_MIN_S = 10
LOOT_IDLE_RECHECK_MIN_S = 2
# 选队血条像素测算容差（±1.5%）：确保恰达阈值（如 1100/2500=44.0% 测出 44.3%）立即修船不多送一趟
LOOT_DURABILITY_RATIO_TOLERANCE = 0.015

# 档位标准编码（与 schema.json `lootLevels` 对齐）
LOOT_LEVEL_SMALL = "small"
LOOT_LEVEL_MEDIUM = "medium"
LOOT_LEVEL_MEGA1 = "mega1"
LOOT_LEVEL_MEGA2 = "mega2"
LOOT_LEVEL_MEGA_BOTH = "mega1_2"

LOOT_LEVEL_LABELS: dict[str, str] = {
    LOOT_LEVEL_SMALL: "小型货轮",
    LOOT_LEVEL_MEDIUM: "中型货轮",
    LOOT_LEVEL_MEGA1: "万吨货轮1",
    LOOT_LEVEL_MEGA2: "万吨货轮2(黑潮)",
    LOOT_LEVEL_MEGA_BOTH: "万吨货轮1和2(黑潮)",
}


# ---------------------------------------------------------------------------
# 2. 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TreasureLootOverview:
    """「搁浅的货轮」总览弹窗结构化观测。"""

    is_overview_panel: bool
    refresh_in_s: int | None = None
    refresh_has_seconds: bool = True
    mega_remaining: int | None = None
    medium_remaining: int | None = None
    small_remaining: int | None = None
    daily_rewards_remaining: int | None = None
    open_list_btn_pt: tuple[float, float] | None = None
    raw_texts: tuple[str, ...] = ()

    @property
    def total_remaining(self) -> int:
        return (
            int(self.mega_remaining or 0)
            + int(self.medium_remaining or 0)
            + int(self.small_remaining or 0)
        )


@dataclass(frozen=True)
class TreasureLootListRow:
    """「货轮列表」单条货轮观测。"""

    row_index: int
    name: str
    level_code: str  # "small" | "medium" | "mega1" | "mega2" | "unknown"
    occupying_fleets: int | None = None
    go_pt: tuple[float, float] = (720.0, 450.0)
    safe_direct_click: bool = True
    row_roi: tuple[int, int, int, int] = (220, 390, 680, 520)
    rewards: tuple[str, ...] = ()
    reward_labels: tuple[str, ...] = ()
    has_unknown_reward: bool = False


@dataclass(frozen=True)
class TreasureLootListObservation:
    """「货轮列表」弹窗单帧观测。"""

    is_list_panel: bool
    rows: tuple[TreasureLootListRow, ...] = ()


@dataclass(frozen=True)
class TreasureLootTargetObservation:
    """世界大地图货轮目标详情弹窗观测。"""

    is_target_popup: bool
    name: str = ""
    level_code: str = "unknown"
    occupying_fleets: int | None = None
    total_progress_pct: int | None = None
    raw_texts: tuple[str, ...] = ()
    rewards: tuple[str, ...] = ()
    reward_labels: tuple[str, ...] = ()
    has_unknown_reward: bool = False


@dataclass(frozen=True)
class TreasureLootFleetPlan:
    """单支舰队的搁浅货轮有效配置视图（含奖励筛选规则）。"""

    fleet_index: int  # 0, 1, 2
    enabled: bool
    levels: frozenset[str]
    hours: frozenset[int]
    participation_mode: str  # "stop_when_full" | "always"
    departure_progress_max: int  # 0..100
    max_personal_progress: int  # 0..100
    repeat_attack: bool
    filter_reward: bool = False
    reward_match_mode: str = "all"  # "all" | "any" | "count"
    reward_match_count: int = 2
    reward_filter: frozenset[str] = frozenset()
    required_reward: str | None = None
    excluded_rewards: frozenset[str] = frozenset()


@dataclass(frozen=True)
class TreasureLootResult:
    """单轮搁浅的货轮执行结果（供「世界」卡片投影与事件记录使用）。"""

    verified: bool
    dispatched_count: int = 0
    dispatched_entries: tuple[dict[str, Any], ...] = ()
    daily_rewards_remaining: int | None = None
    mega_remaining: int | None = None
    medium_remaining: int | None = None
    small_remaining: int | None = None
    refresh_in_s: int | None = None
    next_due_at_ms: int | None = None
    skipped_reason: str = ""
    recent_ops: tuple[dict[str, Any], ...] = ()


# ---------------------------------------------------------------------------
# 3. 纯解析函数（刷新倒计时 / 档位 / 数量 / 进度 / 整点窗口）
# ---------------------------------------------------------------------------

_REMAIN_NUM_RE = re.compile(r"剩余\s*[:：]?\s*(\d+)")
_DAILY_REWARD_RE = re.compile(r"领奖次数\s*[:：]?\s*(\d+)")
_OCCUPY_FLEET_RE = re.compile(r"占领舰队\s*[:：]?\s*(\d+)")
_PERCENT_RE = re.compile(r"(\d{1,3})\s*%")
_CN_HOURS_RE = re.compile(r"(\d+)\s*(?:小时|时)")
_CN_MINS_RE = re.compile(r"(\d+)\s*分")
_CN_SECS_RE = re.compile(r"(\d+)\s*秒")
_HMS_RE = re.compile(r"(\d{1,2})\s*[:：]\s*(\d{2})\s*[:：]\s*(\d{2})")
_MS_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)")


def parse_loot_refresh_countdown_detail(text: str | None) -> tuple[int | None, bool]:
    """解析刷新倒计时并返回 `(秒数, 是否包含秒级精度)`。

    游戏内超过 1 小时的倒计时（如 `9小时15分`）会截断 `0..59` 秒，返回 `has_seconds=False`
    以供排程计算补足截断上界，防止提前约 1 分钟唤醒。
    """
    clean = str(text or "").strip()
    if not clean:
        return None, True
    m_hms = _HMS_RE.search(clean)
    if m_hms is not None:
        return (
            int(m_hms.group(1)) * 3600 + int(m_hms.group(2)) * 60 + int(m_hms.group(3)),
            True,
        )
    m_h = _CN_HOURS_RE.search(clean)
    m_m = _CN_MINS_RE.search(clean)
    m_s = _CN_SECS_RE.search(clean)
    if m_h is not None or m_m is not None or m_s is not None:
        h = int(m_h.group(1)) if m_h is not None else 0
        mi = int(m_m.group(1)) if m_m is not None else 0
        s = int(m_s.group(1)) if m_s is not None else 0
        return h * 3600 + mi * 60 + s, (m_s is not None)
    m_ms = _MS_RE.search(clean)
    if m_ms is not None:
        return int(m_ms.group(1)) * 60 + int(m_ms.group(2)), True
    return None, True


def parse_loot_refresh_countdown_s(text: str | None) -> int | None:
    """解析「下次刷新时间 1分20秒」「1小时12分」「00:05:30」等刷新倒计时。"""
    return parse_loot_refresh_countdown_detail(text)[0]


def normalize_loot_level_code(raw: Any) -> str | None:
    """将 schema 标量枚举或实机货轮名称归并为标准档位码。

    严格对齐 `schema.json` / `merged-offline-seed-catalog.json` `lootLevels`：
    - `3` = 小型货轮 (`small`)
    - `4` = 中型货轮 (`medium`)
    - `5` = 万吨货轮1 (`mega1`)
    - `6` = 万吨货轮2(黑潮) (`mega2`)
    - `56` = 万吨货轮1和2(黑潮) (`mega1_2`)
    """
    if isinstance(raw, bool) or raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    low = text.lower()
    if low in (LOOT_LEVEL_SMALL, "3", "mini"):
        return LOOT_LEVEL_SMALL
    if low in (LOOT_LEVEL_MEDIUM, "4", "mid"):
        return LOOT_LEVEL_MEDIUM
    if low in (LOOT_LEVEL_MEGA1, "5", "mega", "large"):
        return LOOT_LEVEL_MEGA1
    if low in (LOOT_LEVEL_MEGA2, "6", "blacktide"):
        return LOOT_LEVEL_MEGA2
    if low in (LOOT_LEVEL_MEGA_BOTH, "56"):
        return LOOT_LEVEL_MEGA_BOTH
    if "小型" in text:
        return LOOT_LEVEL_SMALL
    if "中型" in text:
        return LOOT_LEVEL_MEDIUM
    if "万吨" in text:
        if "1和2" in text or "1与2" in text:
            return LOOT_LEVEL_MEGA_BOTH
        if "黑潮" in text or "2(" in text or "2（" in text:
            return LOOT_LEVEL_MEGA2
        return LOOT_LEVEL_MEGA1
    return None


def expand_configured_loot_levels(raw_levels: Any) -> frozenset[str]:
    """展开舰队配置的 `levels`（兼容 schema 单选数字标量 `3/4/5/6/56` 及列表形态）。"""
    if raw_levels is None or isinstance(raw_levels, bool):
        return frozenset()
    items = (
        raw_levels
        if isinstance(raw_levels, (list, tuple, set, frozenset))
        else (raw_levels,)
    )
    out: set[str] = set()
    for item in items:
        code = normalize_loot_level_code(item)
        if code == LOOT_LEVEL_MEGA_BOTH:
            out.add(LOOT_LEVEL_MEGA1)
            out.add(LOOT_LEVEL_MEGA2)
        elif code is not None:
            out.add(code)
    return frozenset(out)


def parse_loot_hours(raw_hours: Sequence[Any] | None) -> frozenset[int]:
    """解析整点时段列表（支持 `17`、`"17"`、`"17 点"` 等，空集表示全天 0..23）。"""
    out: set[int] = set()
    for item in raw_hours or ():
        if isinstance(item, bool):
            continue
        m = re.search(r"\d+", str(item))
        if m is not None:
            hr = int(m.group(0))
            if 0 <= hr <= 23:
                out.add(hr)
    return frozenset(out)


def parse_fleet_loot_plans(
    desired_config: Mapping[str, Any],
) -> tuple[TreasureLootFleetPlan, ...]:
    """从期望配置解析三支舰队的搁浅货轮一期有效计划。"""
    world = desired_config.get("world")
    if not isinstance(world, Mapping):
        return ()
    tl = world.get("treasureLoot")
    if not isinstance(tl, Mapping) or not bool(tl.get("enabled", False)):
        return ()
    raw_fleets = tl.get("fleets")
    if not isinstance(raw_fleets, list):
        return ()

    catalog = default_cargo_reward_catalog()

    def _norm_reward(raw: Any) -> str | None:
        if raw is None or isinstance(raw, bool):
            return None
        text = str(raw).strip()
        if not text:
            return None
        return catalog.normalize(text) or text

    def _norm_reward_set(raw_list: Any) -> frozenset[str]:
        if not isinstance(raw_list, (list, tuple, set, frozenset)):
            return frozenset()
        out: set[str] = set()
        for item in raw_list:
            norm = _norm_reward(item)
            if norm is not None:
                out.add(norm)
        return frozenset(out)

    plans: list[TreasureLootFleetPlan] = []
    for idx in range(min(3, len(raw_fleets))):
        fcfg = raw_fleets[idx]
        if not isinstance(fcfg, Mapping):
            continue
        enabled = bool(fcfg.get("enabled", False))
        levels = expand_configured_loot_levels(fcfg.get("levels", 5))
        hours = parse_loot_hours(
            fcfg.get("hours") if isinstance(fcfg.get("hours"), list) else ()
        )
        raw_mode = str(fcfg.get("participationMode") or "").strip().lower()
        mode = (
            "always"
            if raw_mode in ("always", "every", "每次参与")
            else "stop_when_full"
        )
        dep_max_raw = fcfg.get("departureProgressMax", 99)
        pers_max_raw = fcfg.get("maxPersonalProgress", 20)
        try:
            dep_max = max(0, min(100, int(dep_max_raw)))
        except (TypeError, ValueError):
            dep_max = 99
        try:
            pers_max = max(0, min(100, int(pers_max_raw)))
        except (TypeError, ValueError):
            pers_max = 20
        raw_rmode = str(fcfg.get("rewardMatchMode") or "all").strip().lower()
        reward_match_mode = raw_rmode if raw_rmode in ("all", "any", "count") else "all"
        try:
            reward_match_count = max(2, min(20, int(fcfg.get("rewardMatchCount", 2))))
        except (TypeError, ValueError):
            reward_match_count = 2
        plans.append(
            TreasureLootFleetPlan(
                fleet_index=idx,
                enabled=enabled,
                levels=levels,
                hours=hours,
                participation_mode=mode,
                departure_progress_max=dep_max,
                max_personal_progress=pers_max,
                repeat_attack=bool(fcfg.get("repeatAttack", False)),
                filter_reward=bool(fcfg.get("filterReward", False)),
                reward_match_mode=reward_match_mode,
                reward_match_count=reward_match_count,
                reward_filter=_norm_reward_set(fcfg.get("rewardFilter")),
                required_reward=_norm_reward(fcfg.get("requiredReward")),
                excluded_rewards=_norm_reward_set(fcfg.get("excludedRewards")),
            )
        )
    return tuple(plans)


def next_shanghai_midnight_ms(now_ms: int) -> int:
    """计算下一个北京时间 00:00 + 刷新缓冲的毫秒时间戳。"""
    return _shared_next_shanghai_midnight_ms(now_ms, buffer_ms=LOOT_REFRESH_BUFFER_MS)


def is_hour_allowed_for_plan(plan: TreasureLootFleetPlan, now_ms: int) -> bool:
    if not plan.hours:
        return True
    hr = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ).hour
    return hr in plan.hours


def compute_next_allowed_hour_ms(
    plans: Sequence[TreasureLootFleetPlan],
    now_ms: int,
) -> int | None:
    """计算启用舰队集合中下一个允许的北京时间整点时间戳（用于时段外精准休眠）。"""
    active = [
        p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
    ]
    if not active:
        return None
    if any(not p.hours for p in active):
        dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
        next_hr = (dt + timedelta(hours=1)).replace(minute=0, second=0, microsecond=0)
        return int(next_hr.timestamp() * 1000) + LOOT_REFRESH_BUFFER_MS

    union_hours = sorted({h for p in active for h in p.hours})
    if not union_hours:
        return None
    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    for offset_h in range(1, 25):
        cand = (dt + timedelta(hours=offset_h)).replace(
            minute=0, second=0, microsecond=0
        )
        if cand.hour in union_hours:
            return int(cand.timestamp() * 1000) + LOOT_REFRESH_BUFFER_MS
    return None


def align_loot_wake_to_allowed_hours(
    target_ms: int,
    plans: Sequence[TreasureLootFleetPlan],
) -> int:
    """若目标唤醒时刻落在所有启用舰队的禁用整点，则向后对齐至下一个允许整点 + 缓冲。"""
    ts = int(target_ms)
    active = [
        p for p in plans if p.enabled and p.levels and p.max_personal_progress > 0
    ]
    if not active or any(is_hour_allowed_for_plan(p, ts) for p in active):
        return ts
    next_hr = compute_next_allowed_hour_ms(active, ts)
    return next_hr if next_hr is not None else ts


def compute_refresh_wake_at_ms(
    now_ms: int,
    refresh_in_s: int,
    *,
    has_seconds: bool = True,
    plans: Sequence[TreasureLootFleetPlan] = (),
) -> int:
    """结合倒计时秒级精度与舰队允许整点计算下次刷新唤醒时间戳。"""
    pad_ms = 0 if has_seconds else LOOT_TRUNCATED_COUNTDOWN_PAD_MS
    raw_wake_ms = int(now_ms) + max(0, int(refresh_in_s)) * 1000 + pad_ms + LOOT_REFRESH_BUFFER_MS
    if plans:
        return align_loot_wake_to_allowed_hours(raw_wake_ms, plans)
    return raw_wake_ms


def filter_eligible_plans_for_target(
    plans: Sequence[TreasureLootFleetPlan],
    *,
    level_code: str,
    now_ms: int,
    daily_rewards_remaining: int | None,
    total_progress_pct: int | None = None,
    personal_progress_pct: int | None = None,
    require_personal_progress: bool = True,
    observed_rewards: Sequence[str] | None = None,
    has_unknown_reward: bool = False,
) -> tuple[TreasureLootFleetPlan, ...]:
    """筛选对指定货轮目标满足全部门禁条件（含奖励筛选）的可派遣舰队列表。

    `require_personal_progress=False` 用于「货轮列表」预筛（尚未进入详情页读取排行）；
    `require_personal_progress=True`（默认）用于详情页最终出征门禁，当设置了个人进度上限
    (`<100`) 且实际个人进度查询失效 (`None`) 时保守拒发。
    """
    matched: list[TreasureLootFleetPlan] = []
    for p in plans:
        if not p.enabled or not p.levels:
            continue
        if p.max_personal_progress <= 0:
            continue
        if level_code not in p.levels:
            continue
        if not is_hour_allowed_for_plan(p, now_ms):
            continue
        if (
            p.participation_mode == "stop_when_full"
            and daily_rewards_remaining is not None
            and daily_rewards_remaining <= 0
        ):
            continue
        if (
            total_progress_pct is not None
            and total_progress_pct > p.departure_progress_max
        ):
            continue
        # 严格对齐 schema：最终出征前当设置了个人进度上限 (<100) 且实际个人进度查询失效 (None) 时保守拒发
        if (
            require_personal_progress
            and p.max_personal_progress < 100
            and personal_progress_pct is None
        ):
            continue
        if (
            personal_progress_pct is not None
            and personal_progress_pct >= p.max_personal_progress
        ):
            continue
        if p.filter_reward:
            rewards_seq = () if observed_rewards is None else observed_rewards
            unknown_flag = True if observed_rewards is None else has_unknown_reward
            if not evaluate_reward_filter(
                filter_reward=True,
                reward_match_mode=p.reward_match_mode,
                reward_match_count=p.reward_match_count,
                reward_filter=p.reward_filter,
                required_reward=p.required_reward,
                excluded_rewards=p.excluded_rewards,
                observed_rewards=rewards_seq,
                has_unknown_slot=unknown_flag,
            ):
                continue
        matched.append(p)
    return tuple(matched)


# ---------------------------------------------------------------------------
# 4. 界面结构化观测
# ---------------------------------------------------------------------------


def _extract_int_by_regex(
    lines: Sequence[OcrLine], pattern: re.Pattern[str]
) -> int | None:
    joined = " ".join(str(ln.text or "") for ln in lines)
    m = pattern.search(joined)
    return int(m.group(1)) if m is not None else None


def _has_loot_list_go_button_column(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> bool:
    """快速检测「货轮列表」右侧按钮列是否出现「前往」按钮。"""
    go_lines = ocr_roi(ctx, frame, LOOT_LIST_GO_COL_ROI, roi_name="loot_list_go_col")
    return any(
        "前往" in re.sub(r"\s+", "", str(ln.text or "")) for ln in go_lines
    )


def _has_loot_list_structural_rows(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> bool:
    """在「货轮列表」标题被全服横幅遮挡时，校验列表行是否同时存在具体货轮档位名与「占领舰队」。"""
    for spec in LOOT_LIST_ROWS:
        ridx = int(spec["row_index"])
        row_roi = tuple(spec["roi"])
        rlines = ocr_roi(ctx, frame, row_roi, roi_name=f"loot_list_row_{ridx}")
        if not rlines:
            continue
        has_level = False
        for ln in rlines:
            txt = str(ln.text or "").strip()
            if "货轮" in txt and normalize_loot_level_code(txt) is not None:
                has_level = True
                break
        if has_level and _extract_int_by_regex(rlines, _OCCUPY_FLEET_RE) is not None:
            return True
    return False


def _observe_open_list_button(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> tuple[bool, tuple[float, float] | None, tuple[OcrLine, ...]]:
    """检测总览弹窗底部「货轮列表」按钮，返回 `(是否命中, 安全盒内中心点或None, 原始OCR行)`。"""
    btn_lines = ocr_roi(
        ctx,
        frame,
        LOOT_OPEN_LIST_BTN_ROI,
        roi_name="loot_overview_open_list_btn",
    )
    rx1, ry1, _rx2, _ry2 = LOOT_OPEN_LIST_BTN_ROI
    sx1, sy1, sx2, sy2 = LOOT_OPEN_LIST_BTN_SAFE_BOUNDS
    matched = False
    btn_pt: tuple[float, float] | None = None
    for ln in btn_lines:
        compact = re.sub(r"\s+", "", str(ln.text or ""))
        if "货轮列表" not in compact:
            continue
        matched = True
        bx1, by1, bx2, by2 = ln.bbox
        if bx2 > bx1 and by2 > by1:
            cx = float(rx1) + (float(bx1) + float(bx2)) / 2.0
            cy = float(ry1) + (float(by1) + float(by2)) / 2.0
            if sx1 <= cx <= sx2 and sy1 <= cy <= sy2:
                btn_pt = (cx, cy)
                break
    return matched, btn_pt, tuple(btn_lines)


def locate_open_list_button_pt(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> tuple[float, float] | None:
    """动态 OCR 定位总览弹窗底部「货轮列表」按钮文字中心（仅在安全盒内返回，否则返回 None）。"""
    return _observe_open_list_button(ctx, frame)[1]


def _parse_loot_list_rows(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    reward_matcher: TreasureLootRewardMatcher | None = None,
) -> tuple[TreasureLootListRow, ...]:
    matcher = reward_matcher or get_default_reward_matcher()
    img_bgr = getattr(frame, "frame_bgr", None)
    rows: list[TreasureLootListRow] = []
    for spec in LOOT_LIST_ROWS:
        ridx = int(spec["row_index"])
        row_roi = tuple(spec["roi"])
        rlines = ocr_roi(ctx, frame, row_roi, roi_name=f"loot_list_row_{ridx}")
        if not rlines:
            continue
        name = ""
        level_code = "unknown"
        for ln in rlines:
            txt = str(ln.text or "").strip()
            if "货轮" in txt:
                name = txt
                level_code = normalize_loot_level_code(txt) or "unknown"
                break
        if not name:
            continue
        occ = _extract_int_by_regex(rlines, _OCCUPY_FLEET_RE)
        rewards: tuple[str, ...] = ()
        reward_labels: tuple[str, ...] = ()
        has_unknown = False
        if img_bgr is not None and getattr(img_bgr, "ndim", 0) >= 3:
            rew_obs, _ = matcher.observe_list_row(img_bgr, row_roi=row_roi)
            rewards = rew_obs.recognized_values
            reward_labels = rew_obs.recognized_labels
            has_unknown = rew_obs.has_unknown_slot
        rows.append(
            TreasureLootListRow(
                row_index=ridx,
                name=name,
                level_code=level_code,
                occupying_fleets=occ,
                go_pt=tuple(spec["go_pt"]),
                safe_direct_click=bool(spec["safe_direct_click"]),
                row_roi=row_roi,
                rewards=rewards,
                reward_labels=reward_labels,
                has_unknown_reward=has_unknown,
            )
        )
    return tuple(rows)


def observe_treasure_loot_overview(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
) -> TreasureLootOverview:
    """解析「搁浅的货轮」总览弹窗：刷新倒计时、三档剩余数与今日可领奖次数。

    底部「货轮列表」按钮位于横幅遮挡区之外，作为主验真锚点并同时返回安全盒内点击坐标；
    顶部标题「搁浅的货轮」作为兜底锚点。命中任一锚点且通过「货轮列表」弹窗排他守卫即验真进入总览页。
    """
    list_title_lines = ocr_roi(
        ctx, frame, LOOT_LIST_TITLE_ROI, roi_name="loot_list_title_guard"
    )
    list_title_text = " ".join(ln.text for ln in list_title_lines)
    compact_list_title = re.sub(r"\s+", "", list_title_text)

    if "货轮列表" in compact_list_title:
        return TreasureLootOverview(
            is_overview_panel=False, raw_texts=(list_title_text,)
        )

    open_btn_matched, open_btn_pt, open_btn_lines = _observe_open_list_button(
        ctx, frame
    )
    title_lines: Sequence[OcrLine] = ()
    title_matched = False
    if not open_btn_matched:
        title_lines = ocr_roi(
            ctx, frame, LOOT_OVERVIEW_TITLE_ROI, roi_name="loot_overview_title"
        )
        title_text = " ".join(ln.text for ln in title_lines)
        title_matched = "搁浅的货轮" in title_text or (
            "搁浅" in title_text and "货轮" in title_text
        )

    if not open_btn_matched and not title_matched:
        return TreasureLootOverview(
            is_overview_panel=False,
            raw_texts=tuple(ln.text for ln in (*open_btn_lines, *title_lines)),
        )
    # 抗全服横幅排他守卫：列表弹窗盖在总览上且标题被横幅压住时，不得因背后露出总览元素误判为仍在总览页
    if _has_loot_list_go_button_column(ctx, frame) and _has_loot_list_structural_rows(
        ctx, frame
    ):
        return TreasureLootOverview(
            is_overview_panel=False,
            raw_texts=("loot_list_structural_guard",),
        )

    timer_lines = ocr_roi(
        ctx, frame, LOOT_REFRESH_TIMER_ROI, roi_name="loot_refresh_timer"
    )
    refresh_in_s, refresh_has_seconds = parse_loot_refresh_countdown_detail(
        " ".join(ln.text for ln in timer_lines)
    )

    mega_lines = ocr_roi(ctx, frame, LOOT_MEGA_REMAIN_ROI, roi_name="loot_mega_remain")
    med_lines = ocr_roi(
        ctx, frame, LOOT_MEDIUM_REMAIN_ROI, roi_name="loot_medium_remain"
    )
    small_lines = ocr_roi(
        ctx, frame, LOOT_SMALL_REMAIN_ROI, roi_name="loot_small_remain"
    )
    daily_lines = ocr_roi(
        ctx, frame, LOOT_DAILY_REWARDS_ROI, roi_name="loot_daily_rewards"
    )

    return TreasureLootOverview(
        is_overview_panel=True,
        refresh_in_s=refresh_in_s,
        refresh_has_seconds=refresh_has_seconds,
        mega_remaining=_extract_int_by_regex(mega_lines, _REMAIN_NUM_RE),
        medium_remaining=_extract_int_by_regex(med_lines, _REMAIN_NUM_RE),
        small_remaining=_extract_int_by_regex(small_lines, _REMAIN_NUM_RE),
        daily_rewards_remaining=_extract_int_by_regex(daily_lines, _DAILY_REWARD_RE),
        open_list_btn_pt=open_btn_pt,
        raw_texts=tuple(
            ln.text
            for ln in (
                *title_lines,
                *open_btn_lines,
                *timer_lines,
                *mega_lines,
                *med_lines,
                *small_lines,
                *daily_lines,
            )
        ),
    )


def observe_treasure_loot_list(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    reward_matcher: TreasureLootRewardMatcher | None = None,
) -> TreasureLootListObservation:
    """解析「货轮列表」弹窗内当前可见的最多 4 条货轮记录及其奖励图标。

    主通道匹配标题「货轮列表」；若顶部全服广播横幅（y=290..415）短暂遮挡标题，
    则以右侧按钮列「前往」+ 至少一条有效货轮行（「小型/中型/万吨货轮」+「占领舰队」）正交兜底验真。
    """
    title_lines = ocr_roi(ctx, frame, LOOT_LIST_TITLE_ROI, roi_name="loot_list_title")
    title_text = " ".join(ln.text for ln in title_lines)
    compact_title = re.sub(r"\s+", "", title_text)
    title_matched = "货轮列表" in compact_title

    if not title_matched:
        if not _has_loot_list_go_button_column(ctx, frame):
            return TreasureLootListObservation(is_list_panel=False)
        rows = _parse_loot_list_rows(ctx, frame, reward_matcher=reward_matcher)
        if not any(
            row.level_code != "unknown" and row.occupying_fleets is not None
            for row in rows
        ):
            return TreasureLootListObservation(is_list_panel=False)
        return TreasureLootListObservation(is_list_panel=True, rows=rows)

    rows = _parse_loot_list_rows(ctx, frame, reward_matcher=reward_matcher)
    return TreasureLootListObservation(is_list_panel=True, rows=rows)


def observe_treasure_loot_target(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    reward_matcher: TreasureLootRewardMatcher | None = None,
) -> TreasureLootTargetObservation:
    """解析世界大地图货轮目标详情弹窗：名称、档位、占领舰队数、占领总进度与奖励图标。"""
    title_lines = ocr_roi(
        ctx, frame, LOOT_TARGET_TITLE_ROI, roi_name="loot_target_title"
    )
    title_text = " ".join(ln.text.strip() for ln in title_lines if ln.text.strip())
    if "货轮" not in title_text:
        return TreasureLootTargetObservation(
            is_target_popup=False,
            raw_texts=tuple(ln.text for ln in title_lines),
        )

    fleet_lines = ocr_roi(
        ctx, frame, LOOT_TARGET_FLEETS_ROI, roi_name="loot_target_fleets"
    )
    prog_lines = ocr_roi(
        ctx, frame, LOOT_TARGET_PROGRESS_ROI, roi_name="loot_target_progress"
    )
    occ = _extract_int_by_regex(fleet_lines, _OCCUPY_FLEET_RE)
    prog_pct = _extract_int_by_regex(prog_lines, _PERCENT_RE)
    if prog_pct is not None:
        prog_pct = max(0, min(100, prog_pct))

    rewards: tuple[str, ...] = ()
    reward_labels: tuple[str, ...] = ()
    has_unknown = False
    img_bgr = getattr(frame, "frame_bgr", None)
    if img_bgr is not None and getattr(img_bgr, "ndim", 0) >= 3:
        matcher = reward_matcher or get_default_reward_matcher()
        rew_obs, _ = matcher.observe_target_popup(img_bgr)
        rewards = rew_obs.recognized_values
        reward_labels = rew_obs.recognized_labels
        has_unknown = rew_obs.has_unknown_slot

    return TreasureLootTargetObservation(
        is_target_popup=True,
        name=title_text,
        level_code=normalize_loot_level_code(title_text) or "unknown",
        occupying_fleets=occ,
        total_progress_pct=prog_pct,
        raw_texts=tuple(ln.text for ln in (*title_lines, *fleet_lines, *prog_lines)),
        rewards=rewards,
        reward_labels=reward_labels,
        has_unknown_reward=has_unknown,
    )


def parse_personal_progress_from_rank(
    lines: Sequence[OcrLine],
    *,
    player_nickname: str = "",
) -> int | None:
    """从「占领进度排行」弹窗 OCR 中提取本人实际个人进度百分比。

    - 若榜单明确无人上榜（空榜/虚位以待），返回 `0`；
    - 若提供 `player_nickname` 且命中，解析其对应百分比；
    - 若榜单有人但未提供昵称或未能解析对应百分比，返回 `None`（由上层保守拒发，绝不假放行）。
    """
    joined = " ".join(str(ln.text or "") for ln in lines)
    if not joined.strip() or ("虚位以待" in joined and "%" not in joined):
        return 0
    if not player_nickname:
        return None
    if player_nickname not in joined:
        return 0
    for idx, ln in enumerate(lines):
        if player_nickname in str(ln.text or ""):
            window = " ".join(str(x.text or "") for x in lines[idx : idx + 3])
            m = _PERCENT_RE.search(window)
            if m is not None:
                return max(0, min(100, int(m.group(1))))
    return None
