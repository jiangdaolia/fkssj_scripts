"""会话级激励广告池连败冷却、波次配额公平轮转账本与福利卡片聚合助手（ADR-0023）。

跨 Slice 解耦约定：
- 本模块归属引擎运行会话（epoch）领域层，绝不强导入 `backend.vision.rewarded_ad`；
- 所有激励广告播放器状态码统一通过 `normalize_ad_status()` 兼容 `Enum`（`.value`）与 `str`；
- `AD_EXTERNAL_JUMP` 异常判定统一通过 `is_ad_external_jump_exception()` 检查 `exc.fault_code` 兼容值。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from backend.engine.core.contracts import CardContribution, TaskEligibility
from backend.engine.core.time_window import align_to_second_half_hour_ms, format_shanghai_day
from backend.vision.hud_gate import FaultCode

# ---------------------------------------------------------------------------
# 规范常量与 5 大独立自治激励广告任务台账（ADR-0023）
# ---------------------------------------------------------------------------

REWARDED_AD_TASK_IDS: tuple[str, ...] = (
    "welfare.adShop:claim",
    "hero.adRecruit:claim",
    "antique.adRecruit:claim",
    "battle.trial.adSweep:claim",
    "battle.stage.adAfk:claim",
)

REWARDED_AD_MODULE_IDS: tuple[str, ...] = (
    "welfare.adShop",
    "hero.adRecruit",
    "antique.adRecruit",
    "battle.trial.adSweep",
    "battle.stage.adAfk",
)

REWARDED_AD_TASK_TO_MODULE: dict[str, str] = dict(
    zip(REWARDED_AD_TASK_IDS, REWARDED_AD_MODULE_IDS, strict=True)
)
REWARDED_AD_MODULE_TO_TASK: dict[str, str] = dict(
    zip(REWARDED_AD_MODULE_IDS, REWARDED_AD_TASK_IDS, strict=True)
)

REWARDED_AD_TASK_DISPLAY_NAMES: dict[str, str] = {
    "welfare.adShop:claim": "广告商店",
    "hero.adRecruit:claim": "英雄视频招募",
    "antique.adRecruit:claim": "藏品视频搜集",
    "battle.trial.adSweep:claim": "试炼广告扫荡",
    "battle.stage.adAfk:claim": "闯关挂机 2 小时收益",
}

REWARDED_AD_DEFAULT_DAILY_LIMITS: dict[str, int] = {
    "welfare.adShop:claim": 6,
    "hero.adRecruit:claim": 3,
    "antique.adRecruit:claim": 3,
    "battle.trial.adSweep:claim": 3,
    "battle.stage.adAfk:claim": 1,
}

AD_SHOP_ITEM_KEYS: tuple[str, ...] = (
    "legendHeroShard",
    "legendSkillBook",
    "heroExp",
    "petExp",
    "speedup",
    "blueprint",
)

AD_SHOP_ITEM_LABELS: dict[str, str] = {
    "legendHeroShard": "传说英雄万能碎片",
    "legendSkillBook": "传说技能书",
    "heroExp": "英雄经验",
    "petExp": "海兽经验",
    "speedup": "加速器",
    "blueprint": "蓝图",
}

# 三层异常治理与周期复检数值契约（ADR-0023 局部演进）
AD_UNAVAILABLE_TASK_COOLDOWN_MS: int = 15 * 60 * 1000  # 15 分钟
AD_POOL_COOLDOWN_MS: int = 30 * 60 * 1000  # 30 分钟
AD_EXHAUSTED_RECHECK_COOLDOWN_MS: int = 12 * 60 * 60 * 1000  # 12 小时循环复检
AD_EXHAUSTED_RECHECK_COOLDOWN_KEY: str = "ad_recheck_next_due_at"
AD_POOL_FAILURE_THRESHOLD: int = 3
AD_TASK_DEGRADE_THRESHOLD: int = 3

# 调度器/任务统一状态原因常量
WAVE_AD_BUDGET_EXHAUSTED_REASON: str = "wave_ad_budget_exhausted"
AD_POOL_COOLDOWN_REASON: str = "ad_pool_cooldown"
AD_UNAVAILABLE_COOLDOWN_REASON: str = "ad_unavailable_cooldown"
AD_EXHAUSTED_RECHECK_REASON: str = "ad_exhausted_recheck_cooldown"
AD_EXTERNAL_JUMP_FAULT_CODE: str = "AD_EXTERNAL_JUMP"

# 激励广告播放器 6 态规范字符串常量（兼容 Enum 与 str，零反向依赖）
STATUS_REWARDED_COMPLETED: str = "REWARDED_COMPLETED"
STATUS_AD_FREE_SHORTCUT: str = "AD_FREE_SHORTCUT"
STATUS_AD_UNAVAILABLE: str = "AD_UNAVAILABLE"
STATUS_ABORTED_EARLY: str = "ABORTED_EARLY"
STATUS_FAILED_TIMEOUT: str = "FAILED_TIMEOUT"
STATUS_EXTERNAL_JUMP_DETECTED: str = "EXTERNAL_JUMP_DETECTED"

_SUCCESS_STATUSES: frozenset[str] = frozenset(
    {STATUS_REWARDED_COMPLETED, STATUS_AD_FREE_SHORTCUT}
)
_FAILURE_STATUSES: frozenset[str] = frozenset(
    {STATUS_AD_UNAVAILABLE, STATUS_ABORTED_EARLY, STATUS_FAILED_TIMEOUT}
)


def normalize_ad_status(status: Any) -> str:
    """将激励广告播放器状态（Enum 或 str）归一化为大写规范字符串。"""
    raw = getattr(status, "value", status)
    return str(raw or "").strip().upper()


def resolve_ad_external_jump_fault_code() -> FaultCode | str:
    """跨 Slice 安全获取 `FaultCode.AD_EXTERNAL_JUMP`（未定义时回退字符串常量）。"""
    return getattr(FaultCode, "AD_EXTERNAL_JUMP", AD_EXTERNAL_JUMP_FAULT_CODE)


def is_ad_external_jump_exception(exc: BaseException) -> bool:
    """判断异常是否携带 `AD_EXTERNAL_JUMP` 熔断错误码（兼容 Enum 与 str）。"""
    raw_fc = getattr(exc, "fault_code", None)
    if raw_fc is None:
        return False
    return normalize_ad_status(raw_fc) == AD_EXTERNAL_JUMP_FAULT_CODE


AD_EXTERNAL_JUMP_BREAKER_TITLE: str = "检测到激励广告异常外跳，已触发安全熔断"


@dataclass(frozen=True)
class ExternalJumpFaultInfo:
    """跨执行器 / 调度器 / 安全运行态复用的激励广告外跳熔断载荷。"""

    fault_code: FaultCode | str
    reason: str
    frame: Any = None
    frame_bgr: Any = None
    title: str = AD_EXTERNAL_JUMP_BREAKER_TITLE


def extract_external_jump_fault(
    exc: BaseException,
    *,
    default_reason: str = "检测到非人工激励广告外跳，已触发安全熔断",
) -> ExternalJumpFaultInfo | None:
    """统一提取 `AD_EXTERNAL_JUMP` 异常的标准熔断信息（非外跳异常返回 `None`）。"""
    if not is_ad_external_jump_exception(exc):
        return None
    exc_frame = getattr(exc, "frame", None)
    exc_bgr = getattr(exc, "frame_bgr", None)
    if exc_bgr is None and exc_frame is not None:
        exc_bgr = getattr(exc_frame, "frame_bgr", None)
    return ExternalJumpFaultInfo(
        fault_code=resolve_ad_external_jump_fault_code(),
        reason=str(exc) or default_reason,
        frame=exc_frame,
        frame_bgr=exc_bgr,
    )


def extract_rewarded_ad_config(desired_config: Mapping[str, Any] | None) -> dict[str, Any]:
    """只读提取 `welfare.rewardedAd` 配置块（缺失时安全回退默认关闭）。"""
    if not isinstance(desired_config, Mapping):
        return {}
    welfare = desired_config.get("welfare")
    if not isinstance(welfare, Mapping):
        return {}
    raw = welfare.get("rewardedAd")
    return dict(raw) if isinstance(raw, Mapping) else {}


def _format_shanghai_hhmm(ts_ms: int) -> str:
    import datetime

    tz = datetime.timezone(datetime.timedelta(hours=8))
    dt = datetime.datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=tz)
    return dt.strftime("%H:%M")


@dataclass(frozen=True)
class AdOutcomeDecision:
    """记录单次激励广告播放结果后账本给出的结构化裁决信号。"""

    task_id: str
    status: str
    consumed_budget: bool = False
    budget_exhausted: bool = False
    budget_reason: str = ""
    should_degrade: bool = False
    degrade_reason: str = ""
    task_cooldown_until_ms: int | None = None
    pool_cooldown_until_ms: int | None = None
    effective_wake_at_ms: int | None = None
    pool_unavailable_streak: int = 0
    task_failure_streak: int = 0
    wave_watched_count: int = 0
    wave_budget_limit: int = 0
    is_external_jump: bool = False


@dataclass
class RewardedAdTaskProgress:
    """单个激励广告任务在当前自然日/会话内的可观测进度摘要（供福利卡片聚合）。"""

    task_id: str
    claimed_today: int = 0
    daily_limit: int = 0
    exhausted_today: bool = False
    shortcut_claims_today: int = 0
    status_text: str = ""
    last_status: str = ""
    updated_at_ms: int = 0


class RewardedAdSessionLedger:
    """运行会话（epoch）级激励广告池连败冷却、波次配额与跨波次公平轮转账本（ADR-0023）。"""

    def __init__(
        self,
        epoch: str = "",
        *,
        task_order: Sequence[str] = REWARDED_AD_TASK_IDS,
        override_max_ads: int | None = None,
        exempt_wave_budget: bool = False,
    ) -> None:
        self._epoch: str = str(epoch or "")
        self._day_key: str = ""
        cleaned_order = tuple(str(t).strip() for t in task_order if str(t).strip())
        self._task_order: tuple[str, ...] = cleaned_order or REWARDED_AD_TASK_IDS
        if override_max_ads is not None and (
            isinstance(override_max_ads, bool) or int(override_max_ads) < 0
        ):
            raise ValueError(f"override_max_ads 必须为非负整数: {override_max_ads!r}")
        self._override_max_ads: int | None = (
            int(override_max_ads) if override_max_ads is not None else None
        )
        self._exempt_wave_budget: bool = bool(exempt_wave_budget)

        # 三层异常计数与冷却窗
        self._pool_unavailable_streak: int = 0
        self._pool_cooldown_until_ms: int | None = None
        self._task_cooldown_until_ms: dict[str, int] = {}
        self._task_failure_streaks: dict[str, int] = {}

        # 波次预算与跨波次公平轮转游标
        self._wave_watched_count: int = 0
        self._wave_watched_by_task: dict[str, int] = {}
        self._rotation_offset: int = 0
        self._has_rotation_yield: bool = False
        self._wave_yield_anchor_locked: bool = False
        self._wave_yielded_tasks: list[str] = []

        # 当日/会话观测进度（供「福利」卡片聚合投影）
        self._task_progress: dict[str, RewardedAdTaskProgress] = {}

    # ------------------------------------------------------------------
    # Properties & Lifecycle Reset
    # ------------------------------------------------------------------

    @property
    def epoch(self) -> str:
        return self._epoch

    @property
    def task_order(self) -> tuple[str, ...]:
        return self._task_order

    @property
    def override_max_ads(self) -> int | None:
        return self._override_max_ads

    @property
    def exempt_wave_budget(self) -> bool:
        return self._exempt_wave_budget

    def set_override_max_ads(self, max_ads: int | None) -> None:
        if max_ads is not None and (isinstance(max_ads, bool) or int(max_ads) < 0):
            raise ValueError(f"override_max_ads 必须为非负整数: {max_ads!r}")
        self._override_max_ads = int(max_ads) if max_ads is not None else None

    @property
    def pool_unavailable_streak(self) -> int:
        return self._pool_unavailable_streak

    @property
    def pool_cooldown_until_ms(self) -> int | None:
        return self._pool_cooldown_until_ms

    @property
    def wave_watched_count(self) -> int:
        return self._wave_watched_count

    @property
    def rotation_offset(self) -> int:
        return self._rotation_offset

    @property
    def has_rotation_yield(self) -> bool:
        return self._has_rotation_yield

    def task_failure_streak(self, task_id: str) -> int:
        return self._task_failure_streaks.get(str(task_id or "").strip(), 0)

    def task_cooldown_until_ms(self, task_id: str) -> int | None:
        return self._task_cooldown_until_ms.get(str(task_id or "").strip())

    def reset_for_epoch(self, new_epoch: str) -> None:
        clean = str(new_epoch or "")
        if clean == self._epoch:
            return
        self._epoch = clean
        self._day_key = ""
        self._pool_unavailable_streak = 0
        self._pool_cooldown_until_ms = None
        self._task_cooldown_until_ms.clear()
        self._task_failure_streaks.clear()
        self._wave_watched_count = 0
        self._wave_watched_by_task.clear()
        self._rotation_offset = 0
        self._has_rotation_yield = False
        self._wave_yield_anchor_locked = False
        self._wave_yielded_tasks.clear()
        self._task_progress.clear()

    def ensure_epoch(self, epoch: str) -> None:
        self.reset_for_epoch(epoch)

    def reset_for_day(self, new_day_key: str) -> None:
        clean_day = str(new_day_key or "").strip()
        if not clean_day or clean_day == self._day_key:
            return
        self._day_key = clean_day
        self._pool_unavailable_streak = 0
        self._pool_cooldown_until_ms = None
        self._task_cooldown_until_ms.clear()
        self._task_failure_streaks.clear()
        self._wave_watched_count = 0
        self._wave_watched_by_task.clear()
        self._rotation_offset = 0
        self._has_rotation_yield = False
        self._wave_yield_anchor_locked = False
        self._wave_yielded_tasks.clear()
        self._task_progress.clear()

    def reset_wave_budget(self) -> None:
        """常规唤醒或 P0 升级常规唤醒时清零本波已看计数（保留公平轮转游标与广告池冷却）。"""
        self._wave_watched_count = 0
        self._wave_watched_by_task.clear()
        self._wave_yield_anchor_locked = False
        self._wave_yielded_tasks.clear()

    # ------------------------------------------------------------------
    # Wave Budget & Fair Rotation
    # ------------------------------------------------------------------

    def effective_max_per_wake(
        self, desired_config: Mapping[str, Any] | None = None
    ) -> int:
        """解析当前生效波次广告上限（`0` 表示不限条数）。"""
        if self._override_max_ads is not None:
            return max(0, int(self._override_max_ads))
        if self._exempt_wave_budget:
            return 0
        ad_cfg = extract_rewarded_ad_config(desired_config)
        raw_val = ad_cfg.get("maxPerWake", 0)
        try:
            parsed = int(raw_val)
        except (TypeError, ValueError):
            parsed = 0
        return max(0, parsed)

    def remaining_wave_budget(
        self, desired_config: Mapping[str, Any] | None = None
    ) -> int | None:
        """返回本波剩余可看广告条数；无限（`maxPerWake == 0` 或豁免）返回 `None`。"""
        limit = self.effective_max_per_wake(desired_config)
        if limit <= 0:
            return None
        return max(0, limit - self._wave_watched_count)

    def is_wave_budget_exhausted(
        self, desired_config: Mapping[str, Any] | None = None
    ) -> bool:
        limit = self.effective_max_per_wake(desired_config)
        return limit > 0 and self._wave_watched_count >= limit

    def ordered_tasks_for_wave(
        self, candidate_task_ids: Sequence[str] | None = None
    ) -> tuple[str, ...]:
        """按当前跨波次公平轮转游标返回本波优先顺位。"""
        base = self._task_order
        n = len(base)
        if n == 0:
            return tuple(candidate_task_ids or ())
        offset = self._rotation_offset % n
        rotated = base[offset:] + base[:offset]
        if candidate_task_ids is None:
            return rotated
        cand_set = {str(t).strip() for t in candidate_task_ids if str(t).strip()}
        ordered = [t for t in rotated if t in cand_set]
        for t in candidate_task_ids:
            clean = str(t).strip()
            if clean and clean not in ordered:
                ordered.append(clean)
        return tuple(ordered)

    def rotation_rank(self, task_id: str) -> int:
        clean = str(task_id or "").strip()
        ordered = self.ordered_tasks_for_wave()
        try:
            return ordered.index(clean)
        except ValueError:
            return len(ordered)

    def should_defer_for_rotation(
        self,
        task_id: str,
        *,
        ready_task_ids: Iterable[str] | None = None,
    ) -> bool:
        """若 `ready_task_ids` 中存在轮转顺位严格靠前的其他广告任务，则返回 True。"""
        clean = str(task_id or "").strip()
        if clean not in self._task_order or ready_task_ids is None:
            return False
        my_rank = self.rotation_rank(clean)
        for other in ready_task_ids:
            o_clean = str(other or "").strip()
            if o_clean and o_clean != clean and o_clean in self._task_order:
                if self.rotation_rank(o_clean) < my_rank:
                    return True
        return False

    def mark_yielded_for_budget(self, task_id: str) -> None:
        """记录本波因预算耗尽而让出的任务位，更新下波公平轮转起点防饥饿。

        规则：
        - 若首个因预算让出的任务在本波已消费过预算（>= 1 条），则将游标推进至其下一任务，
          确保后续未跑到的广告任务下波优先；
        - 若任务在本波尚未消费预算（0 条）即因预算耗尽让出，则直接锁定该任务为下波起点，
          同波后续再让出的任务不再覆盖该锁定锚点。
        """
        clean = str(task_id or "").strip()
        if clean not in self._task_order:
            return
        if clean not in self._wave_yielded_tasks:
            self._wave_yielded_tasks.append(clean)
        self._has_rotation_yield = True
        if self._wave_yield_anchor_locked:
            return
        idx = self._task_order.index(clean)
        consumed_here = self._wave_watched_by_task.get(clean, 0) > 0
        if consumed_here:
            self._rotation_offset = (idx + 1) % len(self._task_order)
        else:
            self._rotation_offset = idx
            self._wave_yield_anchor_locked = True

    # ------------------------------------------------------------------
    # Cooldown, Eligibility & Outcome Recording
    # ------------------------------------------------------------------

    def active_pool_cooldown_until_ms(self, *, now_ms: int) -> int | None:
        if self._pool_cooldown_until_ms is not None and self._pool_cooldown_until_ms > int(now_ms):
            return self._pool_cooldown_until_ms
        return None

    def active_task_cooldown_until_ms(self, task_id: str, *, now_ms: int) -> int | None:
        clean = str(task_id or "").strip()
        ts = self._task_cooldown_until_ms.get(clean)
        if ts is not None and ts > int(now_ms):
            return ts
        return None

    def check_task_eligibility(
        self,
        task_id: str,
        *,
        now_ms: int,
        desired_config: Mapping[str, Any] | None = None,
    ) -> TaskEligibility | None:
        """查询账本对指定广告任务的纯内存门控：无阻挡返回 `None`，否则返回 `WAITING_SCHEDULE` 或 `FINISHED_CYCLE`。"""
        clean = str(task_id or "").strip()
        ts = int(now_ms)
        pool_until = self.active_pool_cooldown_until_ms(now_ms=ts)
        task_until = self.active_task_cooldown_until_ms(clean, now_ms=ts)
        if pool_until is not None or task_until is not None:
            if pool_until is not None and (task_until is None or pool_until >= task_until):
                return TaskEligibility.waiting_schedule(
                    pool_until,
                    reason=AD_POOL_COOLDOWN_REASON,
                    persistent=False,
                )
            assert task_until is not None
            return TaskEligibility.waiting_schedule(
                task_until,
                reason=AD_UNAVAILABLE_COOLDOWN_REASON,
                persistent=False,
            )

        if self.is_wave_budget_exhausted(desired_config):
            self.mark_yielded_for_budget(clean)
            return TaskEligibility.finished_cycle(WAVE_AD_BUDGET_EXHAUSTED_REASON)

        return None

    def record_outcome(
        self,
        task_id: str,
        status: Any,
        *,
        now_ms: int,
        desired_config: Mapping[str, Any] | None = None,
    ) -> AdOutcomeDecision:
        """记录单次激励广告播放结果，更新三层异常计数、共享广告池冷却与波次预算。"""
        clean = str(task_id or "").strip()
        ts = int(now_ms)
        norm_status = normalize_ad_status(status)
        limit = self.effective_max_per_wake(desired_config)

        if not self._day_key and ts > 0:
            self._day_key = format_shanghai_day(ts)

        prog = self._task_progress.setdefault(
            clean,
            RewardedAdTaskProgress(
                task_id=clean,
                daily_limit=REWARDED_AD_DEFAULT_DAILY_LIMITS.get(clean, 0),
            ),
        )
        prog.last_status = norm_status
        prog.updated_at_ms = ts

        if norm_status == STATUS_EXTERNAL_JUMP_DETECTED:
            return AdOutcomeDecision(
                task_id=clean,
                status=norm_status,
                consumed_budget=False,
                budget_exhausted=self.is_wave_budget_exhausted(desired_config),
                budget_reason=(
                    WAVE_AD_BUDGET_EXHAUSTED_REASON
                    if self.is_wave_budget_exhausted(desired_config)
                    else ""
                ),
                pool_unavailable_streak=self._pool_unavailable_streak,
                task_failure_streak=self._task_failure_streaks.get(clean, 0),
                wave_watched_count=self._wave_watched_count,
                wave_budget_limit=limit,
                is_external_jump=True,
            )

        if norm_status in _SUCCESS_STATUSES:
            self._pool_unavailable_streak = 0
            self._pool_cooldown_until_ms = None
            self._task_failure_streaks[clean] = 0
            self._task_cooldown_until_ms.pop(clean, None)

            consumed_budget = False
            if norm_status == STATUS_REWARDED_COMPLETED:
                self._wave_watched_count += 1
                self._wave_watched_by_task[clean] = (
                    self._wave_watched_by_task.get(clean, 0) + 1
                )
                consumed_budget = True
            elif norm_status == STATUS_AD_FREE_SHORTCUT:
                prog.shortcut_claims_today += 1

            exhausted = self.is_wave_budget_exhausted(desired_config)
            if exhausted:
                self.mark_yielded_for_budget(clean)
            return AdOutcomeDecision(
                task_id=clean,
                status=norm_status,
                consumed_budget=consumed_budget,
                budget_exhausted=exhausted,
                budget_reason=WAVE_AD_BUDGET_EXHAUSTED_REASON if exhausted else "",
                should_degrade=False,
                degrade_reason="",
                task_cooldown_until_ms=None,
                pool_cooldown_until_ms=None,
                effective_wake_at_ms=None,
                pool_unavailable_streak=0,
                task_failure_streak=0,
                wave_watched_count=self._wave_watched_count,
                wave_budget_limit=limit,
            )

        # 失败 / 不可用分支（均不扣波次预算）
        task_cd: int | None = None
        pool_cd: int | None = self.active_pool_cooldown_until_ms(now_ms=ts)
        if norm_status in _FAILURE_STATUSES:
            task_streak = self._task_failure_streaks.get(clean, 0) + 1
            self._task_failure_streaks[clean] = task_streak
        else:
            task_streak = self._task_failure_streaks.get(clean, 0)

        if norm_status == STATUS_AD_UNAVAILABLE:
            task_cd = ts + AD_UNAVAILABLE_TASK_COOLDOWN_MS
            self._task_cooldown_until_ms[clean] = task_cd
            self._pool_unavailable_streak += 1
            if self._pool_unavailable_streak >= AD_POOL_FAILURE_THRESHOLD:
                pool_cd = ts + AD_POOL_COOLDOWN_MS
                self._pool_cooldown_until_ms = pool_cd

        should_degrade = task_streak >= AD_TASK_DEGRADE_THRESHOLD
        degrade_reason = (
            f"激励广告任务连续失败 {task_streak} 次（最近状态：{norm_status}），转当前会话任务降级"
            if should_degrade
            else ""
        )

        effective_wake: int | None = None
        if task_cd is not None and pool_cd is not None:
            effective_wake = max(task_cd, pool_cd)
        elif pool_cd is not None:
            effective_wake = pool_cd
        elif task_cd is not None:
            effective_wake = task_cd

        exhausted_now = self.is_wave_budget_exhausted(desired_config)
        return AdOutcomeDecision(
            task_id=clean,
            status=norm_status,
            consumed_budget=False,
            budget_exhausted=exhausted_now,
            budget_reason=WAVE_AD_BUDGET_EXHAUSTED_REASON if exhausted_now else "",
            should_degrade=should_degrade,
            degrade_reason=degrade_reason,
            task_cooldown_until_ms=task_cd,
            pool_cooldown_until_ms=pool_cd,
            effective_wake_at_ms=effective_wake,
            pool_unavailable_streak=self._pool_unavailable_streak,
            task_failure_streak=task_streak,
            wave_watched_count=self._wave_watched_count,
            wave_budget_limit=limit,
        )

    # ------------------------------------------------------------------
    # Per-Task Progress Tracking (For Welfare Card Projection)
    # ------------------------------------------------------------------

    def record_task_progress(
        self,
        task_id: str,
        *,
        claimed_today: int | None = None,
        daily_limit: int | None = None,
        exhausted_today: bool | None = None,
        status_text: str | None = None,
        now_ms: int = 0,
    ) -> RewardedAdTaskProgress:
        clean = str(task_id or "").strip()
        prog = self._task_progress.setdefault(
            clean,
            RewardedAdTaskProgress(
                task_id=clean,
                daily_limit=REWARDED_AD_DEFAULT_DAILY_LIMITS.get(clean, 0),
            ),
        )
        if claimed_today is not None:
            prog.claimed_today = max(0, int(claimed_today))
        if daily_limit is not None:
            prog.daily_limit = max(0, int(daily_limit))
        if exhausted_today is not None:
            prog.exhausted_today = bool(exhausted_today)
        if status_text is not None:
            prog.status_text = str(status_text).strip()
        if now_ms:
            prog.updated_at_ms = int(now_ms)
        return prog

    def get_task_progress(self, task_id: str) -> RewardedAdTaskProgress | None:
        return self._task_progress.get(str(task_id or "").strip())

    def snapshot_summary(
        self,
        *,
        now_ms: int,
        desired_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        limit = self.effective_max_per_wake(desired_config)
        pool_until = self.active_pool_cooldown_until_ms(now_ms=now_ms)
        return {
            "epoch": self._epoch,
            "waveWatchedCount": self._wave_watched_count,
            "waveBudgetLimit": limit,
            "waveBudgetExhausted": self.is_wave_budget_exhausted(desired_config),
            "poolUnavailableStreak": self._pool_unavailable_streak,
            "poolCooldownUntilMs": pool_until,
            "rotationOrder": list(self.ordered_tasks_for_wave()),
            "taskFailureStreaks": dict(self._task_failure_streaks),
        }


# ---------------------------------------------------------------------------
# 「福利」卡片「激励广告」原生聚合投影助手（供 5 个广告模块共用）
# ---------------------------------------------------------------------------


def _is_subtask_enabled_in_config(
    task_id: str, ad_cfg: Mapping[str, Any]
) -> bool:
    if not bool(ad_cfg.get("enabled", False)):
        return False
    if task_id == "welfare.adShop:claim":
        sub = ad_cfg.get("adShop")
        if not isinstance(sub, Mapping):
            return True
        if not bool(sub.get("enabled", True)):
            return False
        items = sub.get("items")
        return len(items) > 0 if isinstance(items, list) else True
    sub_key_map = {
        "hero.adRecruit:claim": "heroRecruit",
        "antique.adRecruit:claim": "antiqueRecruit",
        "battle.trial.adSweep:claim": "trialSweep",
        "battle.stage.adAfk:claim": "stageAfkBonus",
    }
    sub_key = sub_key_map.get(task_id)
    if not sub_key:
        return True
    sub = ad_cfg.get(sub_key)
    return bool(sub.get("enabled", True)) if isinstance(sub, Mapping) else True


def read_ad_recheck_due_at_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    """只读读取激励广告模块的 12 小时周期复检到期时间戳（`cooldowns_json` 持久化，并对齐至后半小时）。"""
    if not isinstance(runtime_state, Mapping):
        return None
    raw: Any = None
    cooldowns = runtime_state.get("cooldowns")
    if isinstance(cooldowns, Mapping):
        raw = cooldowns.get(f"{module_id}:{AD_EXHAUSTED_RECHECK_COOLDOWN_KEY}")
    if raw is None:
        mod_cds = runtime_state.get("moduleCooldowns")
        if isinstance(mod_cds, Mapping):
            mod_map = mod_cds.get(module_id)
            if isinstance(mod_map, Mapping):
                raw = mod_map.get(AD_EXHAUSTED_RECHECK_COOLDOWN_KEY)
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return align_to_second_half_hour_ms(val) if val > 0 else None


# 兼容旧私有函数名
_read_recheck_due_from_runtime_state = read_ad_recheck_due_at_ms


def build_rewarded_ad_card_section(
    ledger: RewardedAdSessionLedger | None,
    *,
    now_ms: int,
    desired_config: Mapping[str, Any] | None = None,
    daily_ledger: Mapping[str, Any] | None = None,
    runtime_state: Mapping[str, Any] | None = None,
    degradation: Any = None,
) -> dict[str, Any]:
    """构建符合「福利」日志卡片聚合契约的「激励广告」section（含总计、池/波次状态与 5 任务明细行）。"""
    ad_cfg = extract_rewarded_ad_config(desired_config)
    master_enabled = bool(ad_cfg.get("enabled", False))
    mod_states = (
        daily_ledger.get("moduleStates")
        if isinstance(daily_ledger, Mapping)
        and isinstance(daily_ledger.get("moduleStates"), Mapping)
        else {}
    )

    pool_until = ledger.active_pool_cooldown_until_ms(now_ms=now_ms) if ledger is not None else None
    pool_display_until = align_to_second_half_hour_ms(pool_until) if pool_until is not None else None
    wave_watched = ledger.wave_watched_count if ledger is not None else 0
    wave_limit = ledger.effective_max_per_wake(desired_config) if ledger is not None else int(ad_cfg.get("maxPerWake", 0) or 0)
    wave_exhausted = ledger.is_wave_budget_exhausted(desired_config) if ledger is not None else False
    second_half_window_start: int | None = None
    if int(now_ms) > 0:
        aligned_now = align_to_second_half_hour_ms(int(now_ms))
        if int(now_ms) < aligned_now:
            second_half_window_start = aligned_now

    rows: list[dict[str, Any]] = []
    today_claimed_total = 0
    degraded_count = 0
    exhausted_count = 0

    for tid in REWARDED_AD_TASK_IDS:
        mod_id = REWARDED_AD_TASK_TO_MODULE[tid]
        label = REWARDED_AD_TASK_DISPLAY_NAMES.get(tid, tid)
        default_limit = REWARDED_AD_DEFAULT_DAILY_LIMITS.get(tid, 0)
        if tid == "welfare.adShop:claim":
            shop_sub = ad_cfg.get("adShop")
            if isinstance(shop_sub, Mapping) and isinstance(shop_sub.get("items"), list):
                default_limit = len(shop_sub["items"])

        prog = ledger.get_task_progress(tid) if ledger is not None else None
        persisted = mod_states.get(mod_id) if isinstance(mod_states.get(mod_id), Mapping) else {}

        claimed_today = max(
            int(prog.claimed_today) if prog is not None else 0,
            int(persisted.get("claimedCount", persisted.get("claimedToday", 0)) or 0),
        )
        daily_limit = (
            int(prog.daily_limit)
            if (prog is not None and prog.daily_limit > 0)
            else int(persisted.get("dailyLimit", default_limit) or default_limit)
        )
        recheck_due_ms = _read_recheck_due_from_runtime_state(runtime_state, mod_id)
        if recheck_due_ms is None:
            raw_persisted_due = persisted.get("recheckDueAtMs")
            if not isinstance(raw_persisted_due, bool) and raw_persisted_due is not None:
                try:
                    parsed_due = int(raw_persisted_due)
                    if parsed_due > 0:
                        recheck_due_ms = align_to_second_half_hour_ms(parsed_due)
                except (TypeError, ValueError):
                    pass

        recheck_cooling = bool(recheck_due_ms is not None and recheck_due_ms > int(now_ms))
        recheck_expired = bool(recheck_due_ms is not None and recheck_due_ms <= int(now_ms))

        if recheck_cooling:
            exhausted_today = True
        elif recheck_expired:
            exhausted_today = False
        else:
            exhausted_today = bool(
                (prog is not None and prog.exhausted_today)
                or persisted.get("exhaustedToday")
                or persisted.get("dailyCompleted")
                or (daily_limit > 0 and claimed_today >= daily_limit)
            )

        is_degraded = bool(
            degradation is not None
            and hasattr(degradation, "is_task_degraded")
            and degradation.is_task_degraded(tid)
        )
        deg_rec = (
            degradation.get_degraded_task(tid)
            if (is_degraded and hasattr(degradation, "get_degraded_task"))
            else None
        )
        task_cd_until = (
            ledger.active_task_cooldown_until_ms(tid, now_ms=now_ms)
            if ledger is not None
            else None
        )
        sub_enabled = _is_subtask_enabled_in_config(tid, ad_cfg)

        if is_degraded:
            degraded_count += 1
            state_label = "任务降级"
            detail_text = deg_rec.reason if deg_rec is not None else "本会话局部降级"
        elif not sub_enabled:
            state_label = "未开启"
            detail_text = "配置开关已关闭"
        elif exhausted_today:
            exhausted_count += 1
            if recheck_cooling and recheck_due_ms is not None:
                state_label = "冷却复检"
                base_claim = (
                    f"今日已领 {claimed_today}/{daily_limit}"
                    if daily_limit > 0
                    else f"今日已领 {claimed_today}"
                )
                detail_text = f"{base_claim} · 下次复检 {_format_shanghai_hhmm(recheck_due_ms)}"
            else:
                state_label = "今日已耗尽"
                detail_text = (
                    f"今日已领 {claimed_today}/{daily_limit}"
                    if daily_limit > 0
                    else f"今日已领 {claimed_today}"
                )
        elif pool_display_until is not None:
            state_label = "广告池冷却"
            detail_text = f"共享广告池冷却至 {_format_shanghai_hhmm(pool_display_until)}"
        elif task_cd_until is not None:
            state_label = "退避等待"
            detail_text = (
                f"无可用激励广告，退避至 {_format_shanghai_hhmm(align_to_second_half_hour_ms(task_cd_until))}"
            )
        elif wave_exhausted:
            state_label = "本波达上限"
            detail_text = f"本波限流已达上限（{wave_watched}/{wave_limit}），下波轮转续跑"
        elif second_half_window_start is not None:
            state_label = "等待后半小时"
            detail_text = (
                f"避开前半小时抢船，将于 {_format_shanghai_hhmm(second_half_window_start)} 执行"
            )
        elif prog is not None and prog.status_text:
            state_label = "可领取"
            detail_text = prog.status_text
        else:
            state_label = "待巡检"
            detail_text = (
                f"进度 {claimed_today}/{daily_limit}" if daily_limit > 0 else f"已领 {claimed_today}"
            )

        today_claimed_total += claimed_today
        rows.append(
            {
                "taskId": tid,
                "moduleId": mod_id,
                "label": label,
                "enabled": sub_enabled,
                "claimedToday": claimed_today,
                "dailyLimit": daily_limit,
                "exhausted": exhausted_today,
                "degraded": is_degraded,
                "state": state_label,
                "detail": detail_text,
            }
        )

    if not master_enabled:
        overall_status = "未开启（默认关闭）"
    elif pool_display_until is not None:
        overall_status = f"共享广告池冷却至 {_format_shanghai_hhmm(pool_display_until)}"
    elif wave_exhausted and wave_limit > 0:
        overall_status = f"本波限流已满（{wave_watched}/{wave_limit}），下波轮转续跑"
    elif degraded_count > 0:
        overall_status = f"今日已领 {today_claimed_total} 项 · {degraded_count} 项任务降级"
    elif exhausted_count == len(REWARDED_AD_TASK_IDS):
        overall_status = f"今日激励广告全部已耗尽（共 {today_claimed_total} 项）"
    else:
        budget_part = f"本波 {wave_watched}/{wave_limit}" if wave_limit > 0 else "本波不限"
        overall_status = f"今日已领 {today_claimed_total} 项 · {budget_part}"

    return {
        "id": "rewarded_ad",
        "title": "激励广告",
        "status": overall_status,
        "enabled": master_enabled,
        "todayClaimedTotal": today_claimed_total,
        "waveWatchedCount": wave_watched,
        "waveBudgetLimit": wave_limit,
        "waveBudgetExhausted": wave_exhausted,
        "poolCooldownUntilMs": pool_until,
        "degradedCount": degraded_count,
        "rows": rows,
    }


REWARDED_AD_LEDGER_SERVICE_KEY: str = "welfare.rewarded_ad.ledger"


def get_rewarded_ad_ledger(source: Any) -> RewardedAdSessionLedger | Any | None:
    """从核心上下文或 EligibilityView 的命名空间 `module_services` 读取会话级激励广告账本。"""
    if source is None:
        return None
    getter = getattr(source, "get_module_service", None)
    if callable(getter):
        svc = getter(REWARDED_AD_LEDGER_SERVICE_KEY)
        if svc is not None:
            return svc
    return getattr(source, "rewarded_ad_ledger", None)


def set_rewarded_ad_ledger(ctx: Any, ledger: Any) -> None:
    """将会话级激励广告账本写入核心上下文命名空间 `module_services`。"""
    if ctx is None:
        return
    setter = getattr(ctx, "set_module_service", None)
    if callable(setter):
        setter(REWARDED_AD_LEDGER_SERVICE_KEY, ledger)
        return
    setattr(ctx, "rewarded_ad_ledger", ledger)


def build_rewarded_ad_card_contribution(
    ctx: Any,
    *,
    module_id: str,
) -> CardContribution:
    """为任意激励广告细粒度模块构建原生合并至「福利」卡片的 `CardContribution`。"""
    now_ms = int(ctx.now_ms()) if callable(getattr(ctx, "now_ms", None)) else 0
    ad_ledger = get_rewarded_ad_ledger(ctx)
    desired_cfg = getattr(ctx, "desired_config", None)
    daily_ledger = getattr(ctx, "daily_ledger", None)
    runtime_state = getattr(ctx, "runtime_state", None)
    degradation = getattr(ctx, "degradation", None)

    section = build_rewarded_ad_card_section(
        ad_ledger if isinstance(ad_ledger, RewardedAdSessionLedger) else None,
        now_ms=now_ms,
        desired_config=desired_cfg,
        daily_ledger=daily_ledger,
        runtime_state=runtime_state,
        degradation=degradation,
    )

    today_total = int(section["todayClaimedTotal"])
    degraded_cnt = int(section["degradedCount"])
    wave_limit = int(section["waveBudgetLimit"])
    wave_watched = int(section["waveWatchedCount"])
    budget_text = f"{wave_watched}/{wave_limit}" if wave_limit > 0 else f"{wave_watched}/不限"

    table_rows = [
        {
            "task": r["label"],
            "progress": (
                f"{r['claimedToday']}/{r['dailyLimit']}"
                if int(r["dailyLimit"]) > 0
                else str(r["claimedToday"])
            ),
            "state": r["state"],
            "detail": r["detail"],
        }
        for r in section["rows"]
    ]

    latest_status = (
        "warning"
        if degraded_cnt > 0 or section["poolCooldownUntilMs"] is not None
        else ("success" if today_total > 0 else "info")
    )

    return CardContribution(
        card_name="福利",
        module_id=str(module_id or "").strip(),
        updated_at=now_ms,
        timeline=True,
        latest={
            "ts": now_ms,
            "status": latest_status,
            "title": f"激励广告状态：{section['status']}",
            "desc": section["status"],
        },
        header_stats=[
            {
                "label": "激励广告",
                "value": f"今日 {today_total} 项",
                "color": "amber" if degraded_cnt > 0 else ("green" if today_total > 0 else "blue"),
            },
            {
                "label": "本波广告",
                "value": budget_text,
                "color": "amber" if section["waveBudgetExhausted"] else "blue",
            },
        ],
        sections=[copy.deepcopy(section)],
        kv_list=[
            {"label": "激励广告状态", "value": section["status"]},
        ],
        tables=[
            {
                "id": "rewarded_ad_breakdown",
                "label": "激励广告分项明细",
                "columns": [
                    {"key": "task", "label": "入口"},
                    {"key": "progress", "label": "今日进度"},
                    {"key": "state", "label": "状态"},
                    {"key": "detail", "label": "说明"},
                ],
                "rows": table_rows,
            }
        ],
    )


__all__ = [
    "AD_EXHAUSTED_RECHECK_COOLDOWN_KEY",
    "AD_EXHAUSTED_RECHECK_COOLDOWN_MS",
    "AD_EXHAUSTED_RECHECK_REASON",
    "AD_EXTERNAL_JUMP_BREAKER_TITLE",
    "AD_EXTERNAL_JUMP_FAULT_CODE",
    "AD_POOL_COOLDOWN_MS",
    "AD_POOL_COOLDOWN_REASON",
    "AD_POOL_FAILURE_THRESHOLD",
    "AD_SHOP_ITEM_KEYS",
    "AD_SHOP_ITEM_LABELS",
    "AD_TASK_DEGRADE_THRESHOLD",
    "AD_UNAVAILABLE_COOLDOWN_REASON",
    "AD_UNAVAILABLE_TASK_COOLDOWN_MS",
    "AdOutcomeDecision",
    "ExternalJumpFaultInfo",
    "REWARDED_AD_DEFAULT_DAILY_LIMITS",
    "REWARDED_AD_LEDGER_SERVICE_KEY",
    "REWARDED_AD_MODULE_IDS",
    "REWARDED_AD_MODULE_TO_TASK",
    "REWARDED_AD_TASK_DISPLAY_NAMES",
    "REWARDED_AD_TASK_IDS",
    "REWARDED_AD_TASK_TO_MODULE",
    "RewardedAdSessionLedger",
    "RewardedAdTaskProgress",
    "STATUS_ABORTED_EARLY",
    "STATUS_AD_FREE_SHORTCUT",
    "STATUS_AD_UNAVAILABLE",
    "STATUS_EXTERNAL_JUMP_DETECTED",
    "STATUS_FAILED_TIMEOUT",
    "STATUS_REWARDED_COMPLETED",
    "WAVE_AD_BUDGET_EXHAUSTED_REASON",
    "build_rewarded_ad_card_contribution",
    "build_rewarded_ad_card_section",
    "extract_external_jump_fault",
    "extract_rewarded_ad_config",
    "get_rewarded_ad_ledger",
    "is_ad_external_jump_exception",
    "normalize_ad_status",
    "read_ad_recheck_due_at_ms",
    "resolve_ad_external_jump_fault_code",
    "set_rewarded_ad_ledger",
]
