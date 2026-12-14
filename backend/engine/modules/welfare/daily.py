"""每日福利、双设施经验气泡、晚间任务与游戏兑换码可插拔玩法模块（`welfare.daily`，ADR-0009）。

职责边界：
- 归属九大玩法域 `welfare`，挂载于 `StageSlot.PERIPHERAL`（阶段 6 独立低频槽位）；
- 统一封装 4 项低频福利收尾子任务：
  1. 主界面/闯关挂机宝箱（`5h ± 20%` 冷却，仅点右下免费领取，关闭按钮强制走 `VerifiedAnchorProof` 验签点击）；
  2. 基地训练营/冶炼厂挂机经验气泡（`5h ± 20%` 冷却，遵循建筑局部降级隔离与黑名单校验）；
  3. 每日 `Asia/Shanghai` 20:00 单次日常/活跃宝箱/成长任务集中领奖（严格过滤「前往」防跳商店）；
  4. 全局游戏兑换码四态核销（`redeemed` / `skipped_claimed` / `skipped_expired` 真实域全局熔断 / `failed` 下轮重试，零污染 mock 域）。
- 自包含全部专属视觉 ROI/点击坐标、「福利」卡片 `CardContribution`（含 `todayTotals` 与核销回执表）与 `stage6` 事件贡献。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from backend.engine.core.context import CycleContext
from backend.engine.core.contracts import (
    BaseGameplayModule,
    CardContribution,
    ModuleDescriptor,
    StageEventContribution,
    StageModuleOutcome,
    StageSlot,
)
from backend.engine.mock_engine import SHANGHAI_TZ, format_shanghai_day
from backend.engine.pipeline_types import (
    EveningTasksResult,
    FacilityBubbleResult,
    IdleChestResult,
    RedeemCodeAttempt,
    RedeemCodesResult,
)
from backend.vision.calibration import check_forbidden_click
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.ports import (
    CapturedFrame,
    ForbiddenClickError,
    OcrLine,
    OperationInterruptedError,
)

# ---------------------------------------------------------------------------
# 每日福利专属冷却常量与安全交互坐标（894×1674 基准，直接点击点零命中付费黑名单）
# ---------------------------------------------------------------------------

FIVE_HOUR_BASE_MS = 5 * 3600 * 1000
FIVE_HOUR_JITTER_RATIO = 0.20
EVENING_TASKS_HOUR_SHANGHAI = 20

RED_BACK_PT: tuple[float, float] = (75.0, 1565.0)
STAGE_BOTTOM_TAB_PT: tuple[float, float] = (85.0, 1610.0)
BASE_BOTTOM_TAB_PT: tuple[float, float] = (220.0, 1610.0)
IDLE_CHEST_TV_PT: tuple[float, float] = (90.0, 1280.0)
IDLE_CHEST_MODAL_ROI: tuple[int, int, int, int] = (140, 380, 740, 1180)
IDLE_CHEST_CLAIM_PT: tuple[float, float] = (630.0, 1353.0)
# 覆盖右侧商城列，必须通过 VerifiedAnchorProof("hangup_close_x") 验签点击，严禁裸点
HANGUP_CLOSE_X_PT: tuple[float, float] = (822.0, 355.0)
CONGRATS_DISMISS_PT: tuple[float, float] = (560.0, 1480.0)

FACILITY_BUBBLE_ROI: tuple[int, int, int, int] = (340, 520, 670, 860)
FACILITY_BUBBLE_FALLBACK_PT: tuple[float, float] = (505.0, 690.0)

TASK_CLIPBOARD_PT: tuple[float, float] = (62.0, 1390.0)
DAILY_TASK_TAB_PT: tuple[float, float] = (645.0, 1609.0)
GROWTH_TASK_TAB_PT: tuple[float, float] = (765.0, 1630.0)
TASK_RED_BACK_PT: tuple[float, float] = (75.0, 1585.0)
ACTIVITY_CHESTS_ROI: tuple[int, int, int, int] = (140, 280, 740, 520)
TASK_LIST_ROI: tuple[int, int, int, int] = (120, 560, 740, 1340)
ACTIVITY_CHEST_CLICK_PTS: tuple[tuple[float, float], ...] = (
    (200.0, 380.0),
    (320.0, 380.0),
    (440.0, 380.0),
    (560.0, 380.0),
    (680.0, 380.0),
)
TASK_CLAIM_ROW_PTS: tuple[tuple[float, float], ...] = (
    (610.0, 740.0),
    (610.0, 860.0),
    (610.0, 980.0),
    (610.0, 1100.0),
)

PROFILE_AVATAR_PT: tuple[float, float] = (65.0, 180.0)
SETTINGS_REDEEM_BTN_PT: tuple[float, float] = (447.0, 1100.0)
REDEEM_INPUT_PT: tuple[float, float] = (447.0, 760.0)
REDEEM_CONFIRM_PT: tuple[float, float] = (447.0, 880.0)
REDEEM_FEEDBACK_ROI: tuple[int, int, int, int] = (160, 520, 735, 900)
REDEEM_FEEDBACK_DISMISS_PT: tuple[float, float] = (447.0, 1160.0)

_REDEEM_STATUS_LABELS: dict[str, str] = {
    "redeemed": "已兑换",
    "skipped_claimed": "已领跳过",
    "skipped_expired": "全局失效",
    "failed": "兑换失败",
}


def _format_shanghai_hhmmss(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return "--"
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
    return dt.strftime("%H:%M:%S")


def classify_redeem_feedback(
    text: str,
) -> tuple[Literal["redeemed", "skipped_claimed", "skipped_expired", "failed"], bool]:
    """将游戏兑换码实机回执文本归类为四态枚举，并判定是否触发真实域全局过期熔断。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return "failed", False
    if any(kw in cleaned for kw in ("已过期", "过期", "无效", "不存在", "已失效", "错误")):
        return "skipped_expired", True
    if any(kw in cleaned for kw in ("已领取", "已使用", "重复", "领过", "已兑换过")):
        return "skipped_claimed", False
    if any(kw in cleaned for kw in ("兑换成功", "领取成功", "发放至邮箱", "获得奖励", "成功")):
        return "redeemed", False
    return "failed", False


@dataclass(frozen=True)
class WelfareDailyOutput:
    """每日福利模块单轮执行结果汇总（含挂机宝箱、双设施气泡、20:00 任务与兑换码核销）。"""

    day_key: str
    idle_chest: IdleChestResult
    facility_bubbles: FacilityBubbleResult
    evening_tasks: EveningTasksResult
    redeem_codes: RedeemCodesResult


class WelfareDailyModule(BaseGameplayModule):
    """每日福利（挂机宝箱 + 双设施经验气泡 + 20:00 晚间任务 + 游戏兑换码）可插拔模块。"""

    descriptor = ModuleDescriptor(
        module_id="welfare.daily",
        domain="welfare",
        target_card="福利",
        stage_slots=(StageSlot.PERIPHERAL,),
        priority=20,
    )

    def __init__(self, *, evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI) -> None:
        self.evening_hour = int(evening_hour)

    # ------------------------------------------------------------------
    # Safe Visual & Timing Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _raise_if_interrupted(ctx: CycleContext) -> None:
        if ctx.safety is None:
            return
        reason = ctx.safety.check_interrupt()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    @classmethod
    def _sleep(cls, ctx: CycleContext, duration_s: float) -> None:
        cls._raise_if_interrupted(ctx)
        if duration_s <= 0.0 or ctx.ports is None:
            return
        interrupt_check = ctx.safety.check_interrupt if ctx.safety is not None else None
        ctx.ports.clock.sleep_interruptible(
            duration_s,
            interrupt_check=interrupt_check,
            slice_s=0.05,
        )

    @classmethod
    def _click(
        cls,
        ctx: CycleContext,
        x: float,
        y: float,
        *,
        label: str,
        safe_radius_px: float | None = None,
        settle_s: float | None = None,
    ) -> None:
        cls._raise_if_interrupted(ctx)
        hit = check_forbidden_click(x, y)
        if hit is not None:
            raise ForbiddenClickError(
                zone_name=hit.name,
                x=x,
                y=y,
                reason=hit.reason or f"禁止点击付费黑名单区域 {hit.name}",
            )
        if ctx.ports is None:
            raise RuntimeError("WelfareDailyModule 缺少可用 PlatformPorts")
        ctx.ports.input_driver.click(x, y, safe_radius_px=safe_radius_px, label=label)
        cls._sleep(ctx, ctx.post_click_settle_s if settle_s is None else settle_s)

    @classmethod
    def _click_verified_modal_control(
        cls,
        ctx: CycleContext,
        frame: CapturedFrame,
        *,
        anchor_name: str,
        expected_pt: tuple[float, float] | None,
        panel_verified: bool,
        label: str,
        safe_radius_px: float | None = None,
        settle_s: float | None = None,
    ) -> bool:
        cls._raise_if_interrupted(ctx)
        if ctx.ports is None:
            raise RuntimeError("WelfareDailyModule 缺少可用 PlatformPorts")
        issuer = getattr(ctx.ports.vision, "issue_modal_control_proof", None)
        if not callable(issuer):
            return False
        proof = issuer(
            frame.frame_bgr,
            frame_id=frame.frame_id,
            anchor_name=anchor_name,
            expected_pt=expected_pt,
            panel_verified=panel_verified,
        )
        if proof is None:
            return False
        driver = ctx.ports.input_driver
        if isinstance(driver, HumanizedInputDriver):
            driver.click_verified_anchor(
                proof,
                safe_radius_px=safe_radius_px,
                label=label,
            )
        else:
            record_verified = getattr(driver, "record_verified_click", None)
            if callable(record_verified):
                record_verified(proof.x, proof.y, proof=proof, label=label)
            else:
                driver.click(
                    proof.x,
                    proof.y,
                    safe_radius_px=safe_radius_px,
                    label=f"verified_anchor:{proof.anchor_name}:{proof.frame_id}|{label}",
                )
        cls._sleep(ctx, ctx.post_click_settle_s if settle_s is None else settle_s)
        return True

    @classmethod
    def _capture(cls, ctx: CycleContext) -> CapturedFrame:
        cls._raise_if_interrupted(ctx)
        if ctx.ports is None:
            raise RuntimeError("WelfareDailyModule 缺少可用 PlatformPorts")
        return ctx.ports.window.capture_frame()

    @classmethod
    def _ocr(
        cls,
        ctx: CycleContext,
        frame: CapturedFrame,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str,
    ) -> list[OcrLine]:
        cls._raise_if_interrupted(ctx)
        if ctx.ports is None:
            raise RuntimeError("WelfareDailyModule 缺少可用 PlatformPorts")
        return ctx.ports.vision.ocr_roi(
            frame.frame_bgr,
            roi,
            frame_id=frame.frame_id,
            roi_name=roi_name,
        )

    @staticmethod
    def _sample_5h_cooldown_ms(ctx: CycleContext) -> int:
        factor = ctx.rng.uniform(1.0 - FIVE_HOUR_JITTER_RATIO, 1.0 + FIVE_HOUR_JITTER_RATIO)
        return int(round(FIVE_HOUR_BASE_MS * factor))

    # ------------------------------------------------------------------
    # Config Slice & Subtask Eligibility Evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _idle_chest_enabled(ctx: CycleContext) -> bool:
        afk_cfg = ctx.get_config_slice("battle", "stage", "afk")
        welfare_cfg = ctx.get_config_slice("welfare")
        afk_on = isinstance(afk_cfg, Mapping) and bool(afk_cfg.get("enabled", False))
        other_on = isinstance(welfare_cfg, Mapping) and bool(welfare_cfg.get("otherRewards", False))
        return afk_on or other_on

    @staticmethod
    def _facility_bubbles_delegated(ctx: CycleContext) -> bool:
        """当 `island.building` 已挂载在同一注册表时，双设施经验气泡由其独占执行，避免重复点击与抢占冷却。"""
        return "island.building" in ctx.registered_module_ids

    @staticmethod
    def _facility_bubbles_enabled(ctx: CycleContext) -> bool:
        bldg_cfg = ctx.get_config_slice("island", "building")
        if not isinstance(bldg_cfg, Mapping):
            return False
        return bool(bldg_cfg.get("enabled", False)) and bool(bldg_cfg.get("collect", True))

    @staticmethod
    def _evening_tasks_enabled(ctx: CycleContext) -> bool:
        welfare_cfg = ctx.get_config_slice("welfare")
        if not isinstance(welfare_cfg, Mapping):
            return False
        return any(
            bool(welfare_cfg.get(k, False))
            for k in ("dailyTask", "dailyActivity", "weeklyActivity", "mainTask")
        )

    @staticmethod
    def _redeem_codes_enabled(ctx: CycleContext) -> bool:
        welfare_cfg = ctx.get_config_slice("welfare")
        if not isinstance(welfare_cfg, Mapping):
            return False
        return bool(welfare_cfg.get("redeemCode", True))

    def _list_pending_redeem_codes_sync(self, ctx: CycleContext) -> list[dict[str, Any]]:
        return ctx.sink.store.list_pending_active_redeem_codes_for_account(
            ctx.account_id,
            include_failed=True,
        )

    def _evaluate_subtasks(
        self, ctx: CycleContext
    ) -> tuple[
        tuple[bool, IdleChestResult | None],
        tuple[bool, FacilityBubbleResult | None],
        tuple[bool, EveningTasksResult | None],
        tuple[bool, RedeemCodesResult | None],
    ]:
        now_ms = ctx.now_ms()
        rt = ctx.runtime_state
        daily = ctx.daily_ledger

        # 1. 主界面挂机宝箱
        if not self._idle_chest_enabled(ctx):
            idle_gate: tuple[bool, IdleChestResult | None] = (
                False,
                IdleChestResult(enabled=False, skipped_reason="switch_disabled"),
            )
        else:
            next_due = rt.get("idleChestNextDueAt")
            if next_due is not None and now_ms < int(next_due):
                idle_gate = (
                    False,
                    IdleChestResult(
                        enabled=True,
                        claimed=False,
                        skipped_reason="cooldown_active",
                        next_due_at_ms=int(next_due),
                    ),
                )
            else:
                idle_gate = (True, None)

        # 2. 训练营 / 冶炼厂挂机经验气泡（若 island.building 已挂载，则由其独占执行）
        if self._facility_bubbles_delegated(ctx):
            bubble_gate: tuple[bool, FacilityBubbleResult | None] = (
                False,
                FacilityBubbleResult(
                    enabled=False, skipped_reason="delegated_to_island_building"
                ),
            )
        elif not self._facility_bubbles_enabled(ctx):
            bubble_gate = (
                False,
                FacilityBubbleResult(enabled=False, skipped_reason="switch_disabled"),
            )
        elif ctx.degradation.is_building_degraded("训练营"):
            bubble_gate = (
                False,
                FacilityBubbleResult(
                    enabled=True,
                    claimed=False,
                    skipped_reason="building_degraded",
                ),
            )
        else:
            next_due = rt.get("trainingBubbleNextDueAt")
            if next_due is not None and now_ms < int(next_due):
                bubble_gate = (
                    False,
                    FacilityBubbleResult(
                        enabled=True,
                        claimed=False,
                        skipped_reason="cooldown_active",
                        next_due_at_ms=int(next_due),
                    ),
                )
            else:
                bubble_gate = (True, None)

        # 3. 每日 20:00 晚间任务
        if not self._evening_tasks_enabled(ctx):
            evening_gate: tuple[bool, EveningTasksResult | None] = (
                False,
                EveningTasksResult(enabled=False, skipped_reason="switch_disabled"),
            )
        elif daily.get("eveningTasksClaimed"):
            evening_gate = (
                False,
                EveningTasksResult(
                    enabled=True,
                    claimed=False,
                    skipped_reason="already_claimed_today",
                ),
            )
        else:
            shanghai_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
            if shanghai_dt.hour < self.evening_hour:
                evening_gate = (
                    False,
                    EveningTasksResult(
                        enabled=True,
                        claimed=False,
                        skipped_reason="before_evening_window",
                    ),
                )
            else:
                evening_gate = (True, None)

        # 4. 全局游戏兑换码
        if not self._redeem_codes_enabled(ctx):
            redeem_gate: tuple[bool, RedeemCodesResult | None] = (
                False,
                RedeemCodesResult(enabled=False, skipped_reason="switch_disabled"),
            )
        else:
            pending = self._list_pending_redeem_codes_sync(ctx)
            if not pending:
                redeem_gate = (
                    False,
                    RedeemCodesResult(
                        enabled=True,
                        attempted_count=0,
                        skipped_reason="no_pending_codes",
                    ),
                )
            else:
                redeem_gate = (True, None)

        return idle_gate, bubble_gate, evening_gate, redeem_gate

    def should_run(self, ctx: CycleContext) -> tuple[bool, str]:
        idle_gate, bubble_gate, evening_gate, redeem_gate = self._evaluate_subtasks(ctx)
        if idle_gate[0] or bubble_gate[0] or evening_gate[0] or redeem_gate[0]:
            return True, ""

        idle_res = idle_gate[1] or IdleChestResult(enabled=False, skipped_reason="switch_disabled")
        bubble_res = bubble_gate[1] or FacilityBubbleResult(
            enabled=False, skipped_reason="switch_disabled"
        )
        evening_res = evening_gate[1] or EveningTasksResult(
            enabled=False, skipped_reason="switch_disabled"
        )
        redeem_res = redeem_gate[1] or RedeemCodesResult(
            enabled=False, skipped_reason="switch_disabled"
        )

        ctx.set_module_output(
            self.descriptor.module_id,
            WelfareDailyOutput(
                day_key=ctx.day_key,
                idle_chest=idle_res,
                facility_bubbles=bubble_res,
                evening_tasks=evening_res,
                redeem_codes=redeem_res,
            ),
        )

        if not (
            idle_res.enabled
            or bubble_res.enabled
            or evening_res.enabled
            or redeem_res.enabled
        ):
            return False, "福利相关配置开关均未开启"

        reasons: list[str] = []
        if idle_res.enabled and idle_res.skipped_reason == "cooldown_active":
            reasons.append("挂机宝箱冷却中")
        if bubble_res.enabled:
            if bubble_res.skipped_reason == "cooldown_active":
                reasons.append("双设施气泡冷却中")
            elif bubble_res.skipped_reason == "building_degraded":
                reasons.append("双设施建筑已局部降级")
        if evening_res.enabled:
            if evening_res.skipped_reason == "already_claimed_today":
                reasons.append("晚间任务今日已领")
            elif evening_res.skipped_reason == "before_evening_window":
                reasons.append(f"晚间任务未到 {self.evening_hour:02d}:00")
        if redeem_res.enabled and redeem_res.skipped_reason == "no_pending_codes":
            reasons.append("无待核销兑换码")

        return False, ("；".join(reasons) if reasons else "福利子项均在冷却或已完成")

    # ------------------------------------------------------------------
    # Subtask Execution Implementations
    # ------------------------------------------------------------------

    async def _run_idle_chest(self, ctx: CycleContext) -> IdleChestResult:
        if not self._idle_chest_enabled(ctx):
            return IdleChestResult(enabled=False, skipped_reason="switch_disabled")

        now_ms = ctx.now_ms()
        next_due = ctx.runtime_state.get("idleChestNextDueAt")
        if next_due is not None and now_ms < int(next_due):
            return IdleChestResult(
                enabled=True,
                claimed=False,
                skipped_reason="cooldown_active",
                next_due_at_ms=int(next_due),
            )

        self._click(
            ctx,
            STAGE_BOTTOM_TAB_PT[0],
            STAGE_BOTTOM_TAB_PT[1],
            label="stage6:idle_chest:open_stage",
        )
        self._click(
            ctx,
            IDLE_CHEST_TV_PT[0],
            IDLE_CHEST_TV_PT[1],
            label="stage6:idle_chest:open_modal",
        )
        modal_frame = self._capture(ctx)
        _ = self._ocr(ctx, modal_frame, IDLE_CHEST_MODAL_ROI, roi_name="idle_chest_modal")

        # 仅点击右下免费「领取奖励」按钮，绝不点击左下「升1级」或底部「开战」
        self._click(
            ctx,
            IDLE_CHEST_CLAIM_PT[0],
            IDLE_CHEST_CLAIM_PT[1],
            label="stage6:idle_chest:claim_reward",
            safe_radius_px=6.0,
        )
        self._click(
            ctx,
            CONGRATS_DISMISS_PT[0],
            CONGRATS_DISMISS_PT[1],
            label="stage6:idle_chest:dismiss_congrats",
            safe_radius_px=6.0,
        )
        self._click_verified_modal_control(
            ctx,
            modal_frame,
            anchor_name="hangup_close_x",
            expected_pt=HANGUP_CLOSE_X_PT,
            panel_verified=True,
            label="stage6:idle_chest:close_modal",
            safe_radius_px=4.0,
        )
        self._click(
            ctx,
            BASE_BOTTOM_TAB_PT[0],
            BASE_BOTTOM_TAB_PT[1],
            label="stage6:idle_chest:return_base",
        )

        claimed_at = ctx.now_ms()
        new_next_due = claimed_at + self._sample_5h_cooldown_ms(ctx)
        ctx.runtime_state = await ctx.sink.update_runtime_state(
            ctx.account_id,
            now_ms=claimed_at,
            idle_chest_last_claimed_at=claimed_at,
            idle_chest_next_due_at=new_next_due,
        )
        return IdleChestResult(enabled=True, claimed=True, next_due_at_ms=new_next_due)

    async def _run_facility_bubbles(self, ctx: CycleContext) -> FacilityBubbleResult:
        if self._facility_bubbles_delegated(ctx):
            return FacilityBubbleResult(
                enabled=False, skipped_reason="delegated_to_island_building"
            )
        if not self._facility_bubbles_enabled(ctx):
            return FacilityBubbleResult(enabled=False, skipped_reason="switch_disabled")

        if ctx.degradation.is_building_degraded("训练营"):
            return FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="building_degraded",
            )

        now_ms = ctx.now_ms()
        next_due = ctx.runtime_state.get("trainingBubbleNextDueAt")
        if next_due is not None and now_ms < int(next_due):
            return FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="cooldown_active",
                next_due_at_ms=int(next_due),
            )

        frame = self._capture(ctx)
        bubble_lines = self._ocr(
            ctx, frame, FACILITY_BUBBLE_ROI, roi_name="training_smelter_bubble"
        )
        bubble_text = "".join(line.text for line in bubble_lines)
        has_bubble = any(kw in bubble_text for kw in ("可领取", "领取", "经验", "强化石"))
        click_pt = FACILITY_BUBBLE_FALLBACK_PT

        if not has_bubble and ctx.ports is not None:
            try:
                match = ctx.ports.vision.match_bubble(
                    frame.frame_bgr, "building_bubble", roi=FACILITY_BUBBLE_ROI
                )
                if match.matched and check_forbidden_click(match.center[0], match.center[1]) is None:
                    has_bubble = True
                    click_pt = (float(match.center[0]), float(match.center[1]))
            except KeyError:
                has_bubble = False

        claimed = False
        if has_bubble and check_forbidden_click(click_pt[0], click_pt[1]) is None:
            self._click(
                ctx,
                click_pt[0],
                click_pt[1],
                label="stage6:facility_bubbles:claim",
                safe_radius_px=6.0,
            )
            claimed = True

        ts_ms = ctx.now_ms()
        new_next_due = ts_ms + self._sample_5h_cooldown_ms(ctx)
        ctx.runtime_state = await ctx.sink.update_runtime_state(
            ctx.account_id,
            now_ms=ts_ms,
            training_bubble_last_claimed_at=ts_ms,
            training_bubble_next_due_at=new_next_due,
        )
        res = FacilityBubbleResult(
            enabled=True,
            claimed=claimed,
            skipped_reason="" if claimed else "no_bubble_detected",
            next_due_at_ms=new_next_due,
        )
        ctx.facility_bubbles = res
        return res

    async def _run_evening_tasks(self, ctx: CycleContext) -> EveningTasksResult:
        if not self._evening_tasks_enabled(ctx):
            return EveningTasksResult(enabled=False, skipped_reason="switch_disabled")

        if ctx.daily_ledger.get("eveningTasksClaimed"):
            return EveningTasksResult(
                enabled=True,
                claimed=False,
                skipped_reason="already_claimed_today",
            )

        now_ms = ctx.now_ms()
        shanghai_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
        if shanghai_dt.hour < self.evening_hour:
            return EveningTasksResult(
                enabled=True,
                claimed=False,
                skipped_reason="before_evening_window",
            )

        self._click(
            ctx,
            TASK_CLIPBOARD_PT[0],
            TASK_CLIPBOARD_PT[1],
            label="stage6:tasks:open_clipboard",
        )
        self._click(
            ctx,
            DAILY_TASK_TAB_PT[0],
            DAILY_TASK_TAB_PT[1],
            label="stage6:tasks:daily_tab",
        )
        daily_frame = self._capture(ctx)

        # 领取日/周活跃宝箱（仅点标记「可领取/领取」项）
        activity_claimed = 0
        chest_lines = self._ocr(ctx, daily_frame, ACTIVITY_CHESTS_ROI, roi_name="activity_chests")
        for idx, line in enumerate(chest_lines[: len(ACTIVITY_CHEST_CLICK_PTS)]):
            txt = line.text.strip()
            if ("领取" in txt) and ("已领" not in txt):
                pt = ACTIVITY_CHEST_CLICK_PTS[idx]
                self._click(
                    ctx,
                    pt[0],
                    pt[1],
                    label=f"stage6:tasks:claim_chest_{idx}",
                    safe_radius_px=6.0,
                )
                self._click(
                    ctx,
                    CONGRATS_DISMISS_PT[0],
                    CONGRATS_DISMISS_PT[1],
                    label=f"stage6:tasks:chest_congrats_{idx}",
                )
                activity_claimed += 1

        # 领取已完成日常任务（严禁点击「前往」，防跳转商店消费）
        daily_claimed = 0
        daily_lines = self._ocr(ctx, daily_frame, TASK_LIST_ROI, roi_name="daily_task_list")
        for idx, line in enumerate(daily_lines[: len(TASK_CLAIM_ROW_PTS)]):
            txt = line.text.strip()
            if ("领取" in txt) and ("前往" not in txt) and ("已领" not in txt):
                pt = TASK_CLAIM_ROW_PTS[idx]
                self._click(
                    ctx,
                    pt[0],
                    pt[1],
                    label=f"stage6:tasks:claim_daily_{idx}",
                    safe_radius_px=6.0,
                )
                daily_claimed += 1

        # 切入成长任务页领取已完成主线/支线任务（勿点最右漫剧）
        self._click(
            ctx,
            GROWTH_TASK_TAB_PT[0],
            GROWTH_TASK_TAB_PT[1],
            label="stage6:tasks:growth_tab",
        )
        growth_frame = self._capture(ctx)
        growth_claimed = 0
        growth_lines = self._ocr(ctx, growth_frame, TASK_LIST_ROI, roi_name="growth_task_list")
        for idx, line in enumerate(growth_lines[: len(TASK_CLAIM_ROW_PTS)]):
            txt = line.text.strip()
            if ("领取" in txt) and ("前往" not in txt) and ("已领" not in txt):
                pt = TASK_CLAIM_ROW_PTS[idx]
                self._click(
                    ctx,
                    pt[0],
                    pt[1],
                    label=f"stage6:tasks:claim_growth_{idx}",
                    safe_radius_px=6.0,
                )
                growth_claimed += 1

        self._click(ctx, TASK_RED_BACK_PT[0], TASK_RED_BACK_PT[1], label="stage6:tasks:exit")

        ctx.daily_ledger = await ctx.sink.mark_evening_tasks_claimed(
            ctx.account_id,
            claimed=True,
            day_key=ctx.day_key,
            now_ms=ctx.now_ms(),
        )
        return EveningTasksResult(
            enabled=True,
            claimed=True,
            daily_tasks_claimed=daily_claimed,
            activity_chests_claimed=activity_claimed,
            growth_tasks_claimed=growth_claimed,
        )

    async def _run_redeem_codes(self, ctx: CycleContext) -> RedeemCodesResult:
        if not self._redeem_codes_enabled(ctx):
            return RedeemCodesResult(enabled=False, skipped_reason="switch_disabled")

        pending_codes = await ctx.sink.list_pending_redeem_codes(
            ctx.account_id,
            include_failed=True,
        )
        if not pending_codes:
            return RedeemCodesResult(
                enabled=True,
                attempted_count=0,
                skipped_reason="no_pending_codes",
            )

        if ctx.ports is None:
            raise RuntimeError("WelfareDailyModule 缺少可用 PlatformPorts")

        self._click(
            ctx,
            PROFILE_AVATAR_PT[0],
            PROFILE_AVATAR_PT[1],
            label="stage6:redeem:open_profile",
        )
        self._click(
            ctx,
            SETTINGS_REDEEM_BTN_PT[0],
            SETTINGS_REDEEM_BTN_PT[1],
            label="stage6:redeem:open_modal",
        )

        attempts: list[RedeemCodeAttempt] = []
        for entry in pending_codes:
            self._raise_if_interrupted(ctx)
            code_id = int(entry["codeId"])
            code_str = str(entry["code"])

            self._click(
                ctx,
                REDEEM_INPUT_PT[0],
                REDEEM_INPUT_PT[1],
                label=f"stage6:redeem:focus_{code_id}",
            )
            ctx.ports.input_driver.type_text(code_str)
            self._sleep(ctx, ctx.post_click_settle_s)
            self._click(
                ctx,
                REDEEM_CONFIRM_PT[0],
                REDEEM_CONFIRM_PT[1],
                label=f"stage6:redeem:confirm_{code_id}",
            )

            fb_frame = self._capture(ctx)
            fb_lines = self._ocr(ctx, fb_frame, REDEEM_FEEDBACK_ROI, roi_name="redeem_feedback")
            fb_text = " ".join(line.text.strip() for line in fb_lines if line.text.strip())
            status, is_global_expired = classify_redeem_feedback(fb_text)

            await ctx.sink.report_redeem_result(
                ctx.account_id,
                code_id,
                status=status,
                message=fb_text or ("兑换结果未知，留待下轮重试" if status == "failed" else status),
                is_global_expired=is_global_expired,
                domain="real",
                epoch=ctx.epoch,
                updated_at=ctx.now_ms(),
            )
            attempts.append(
                RedeemCodeAttempt(
                    code_id=code_id,
                    code=code_str,
                    status=status,
                    message=fb_text,
                    is_global_expired=is_global_expired,
                )
            )
            self._click(
                ctx,
                REDEEM_FEEDBACK_DISMISS_PT[0],
                REDEEM_FEEDBACK_DISMISS_PT[1],
                label=f"stage6:redeem:dismiss_{code_id}",
            )

        self._click(ctx, RED_BACK_PT[0], RED_BACK_PT[1], label="stage6:redeem:exit")

        refreshed_pending = await ctx.sink.list_pending_redeem_codes(ctx.account_id)
        ctx.pending_redeem_codes = tuple(dict(c) for c in refreshed_pending)
        return RedeemCodesResult(
            enabled=True,
            attempted_count=len(attempts),
            attempts=tuple(attempts),
        )

    async def run(self, ctx: CycleContext) -> StageModuleOutcome | None:
        idle_chest = await self._run_idle_chest(ctx)
        facility_bubbles = await self._run_facility_bubbles(ctx)
        evening_tasks = await self._run_evening_tasks(ctx)
        redeem_codes = await self._run_redeem_codes(ctx)

        output = WelfareDailyOutput(
            day_key=ctx.day_key,
            idle_chest=idle_chest,
            facility_bubbles=facility_bubbles,
            evening_tasks=evening_tasks,
            redeem_codes=redeem_codes,
        )
        ctx.set_module_output(self.descriptor.module_id, output)

        parts: list[str] = []
        if idle_chest.claimed:
            parts.append("收取挂机宝箱")
        if facility_bubbles.claimed:
            parts.append("收取训练营/冶炼厂气泡")
        if evening_tasks.claimed:
            parts.append("领取 20:00 日常与成长任务")
        if redeem_codes.attempted_count > 0:
            redeemed = sum(1 for a in redeem_codes.attempts if a.status == "redeemed")
            parts.append(
                f"核销兑换码 {redeem_codes.attempted_count} 条（成功 {redeemed} 条）"
            )

        if not parts:
            return None

        return StageModuleOutcome(
            event=StageEventContribution(
                module="福利",
                title="福利与低频日常收尾完成",
                desc=" · ".join(parts),
                status="success",
                priority=10,
                meta={
                    "idleChestClaimed": idle_chest.claimed,
                    "facilityBubblesClaimed": facility_bubbles.claimed,
                    "eveningTasksClaimed": evening_tasks.claimed,
                    "redeemAttempted": redeem_codes.attempted_count,
                },
            )
        )

    # ------------------------------------------------------------------
    # Self-Contained Card Projection（「福利」）
    # ------------------------------------------------------------------

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        raw_output = ctx.get_module_output(self.descriptor.module_id)
        output: WelfareDailyOutput | None = (
            raw_output if isinstance(raw_output, WelfareDailyOutput) else None
        )
        idle_chest = output.idle_chest if output else None
        facility_bubbles = output.facility_bubbles if output else None
        evening = output.evening_tasks if output else None
        redeem = output.redeem_codes if output else None

        rt = ctx.runtime_state
        daily = ctx.daily_ledger
        pending_redeem_codes = ctx.pending_redeem_codes

        evening_claimed = bool(
            (evening and evening.claimed) or daily.get("eveningTasksClaimed")
        )

        if idle_chest is not None:
            idle_label = (
                "本轮已领取"
                if idle_chest.claimed
                else (
                    f"下次 {_format_shanghai_hhmmss(idle_chest.next_due_at_ms)}"
                    if idle_chest.next_due_at_ms
                    else (idle_chest.skipped_reason or "待巡检")
                )
            )
        elif rt.get("idleChestNextDueAt"):
            idle_label = f"下次 {_format_shanghai_hhmmss(int(rt['idleChestNextDueAt']))}"
        else:
            idle_label = "待巡检"

        if facility_bubbles is not None:
            bubble_label = (
                "本轮已收取"
                if facility_bubbles.claimed
                else (
                    f"下次 {_format_shanghai_hhmmss(facility_bubbles.next_due_at_ms)}"
                    if facility_bubbles.next_due_at_ms
                    else (facility_bubbles.skipped_reason or "待巡检")
                )
            )
        elif rt.get("trainingBubbleNextDueAt"):
            bubble_label = f"下次 {_format_shanghai_hhmmss(int(rt['trainingBubbleNextDueAt']))}"
        else:
            bubble_label = "待巡检"

        delegated_bubbles = self._facility_bubbles_delegated(ctx)
        claimed_items: list[dict[str, Any]] = []
        if idle_chest and idle_chest.claimed:
            claimed_items.append({"name": "挂机宝箱", "count": 1})
        if (not delegated_bubbles) and facility_bubbles and facility_bubbles.claimed:
            claimed_items.append({"name": "训练营/冶炼厂气泡", "count": 1})
        if evening and evening.claimed:
            if evening.daily_tasks_claimed > 0:
                claimed_items.append({"name": "日常任务", "count": evening.daily_tasks_claimed})
            if evening.activity_chests_claimed > 0:
                claimed_items.append(
                    {"name": "活跃宝箱", "count": evening.activity_chests_claimed}
                )
            if evening.growth_tasks_claimed > 0:
                claimed_items.append({"name": "成长任务", "count": evening.growth_tasks_claimed})
        redeemed_now = (
            sum(1 for a in redeem.attempts if a.status == "redeemed") if redeem else 0
        )
        if redeemed_now > 0:
            claimed_items.append({"name": "游戏兑换码", "count": redeemed_now})
        total_claimed_count = sum(int(it["count"]) for it in claimed_items)

        tables: list[dict[str, Any]] = []
        if redeem and redeem.attempts:
            tables.append(
                {
                    "id": "real_redeem_attempts",
                    "label": "本轮游戏兑换码核销回执",
                    "columns": [
                        {"key": "code", "label": "兑换码"},
                        {"key": "status", "label": "核销状态"},
                        {"key": "message", "label": "实机回执"},
                    ],
                    "rows": [
                        {
                            "code": att.code,
                            "status": _REDEEM_STATUS_LABELS.get(att.status, att.status),
                            "message": att.message or "--",
                        }
                        for att in redeem.attempts
                    ],
                }
            )
        elif pending_redeem_codes:
            tables.append(
                {
                    "id": "real_redeem_pending",
                    "label": "待实机核销游戏兑换码",
                    "columns": [
                        {"key": "code", "label": "兑换码"},
                        {"key": "status", "label": "状态"},
                        {"key": "note", "label": "备注"},
                    ],
                    "rows": [
                        {
                            "code": str(item.get("code", "")),
                            "status": "待核销",
                            "note": str(item.get("note", "") or "--"),
                        }
                        for item in pending_redeem_codes
                    ],
                }
            )

        observed = output is not None
        kv_list = [
            {"label": "挂机宝箱状态", "value": idle_label},
        ]
        if not delegated_bubbles:
            kv_list.append({"label": "双设施经验气泡", "value": bubble_label})
        kv_list.extend(
            [
                {
                    "label": "20:00 晚间任务领奖",
                    "value": "今日已领" if evening_claimed else "待 20:00 触发",
                },
                {"label": "待核销兑换码", "value": f"{len(pending_redeem_codes)} 条"},
            ]
        )

        header_stats: list[dict[str, Any]] = [
            {"label": "挂机宝箱", "value": idle_label},
        ]
        if not delegated_bubbles:
            header_stats.append({"label": "经验气泡", "value": bubble_label})
        header_stats.extend(
            [
                {
                    "label": "晚间任务",
                    "value": "今日已领" if evening_claimed else "待 20:00",
                    "color": "green" if evening_claimed else "blue",
                },
                {"label": "待兑口令", "value": len(pending_redeem_codes), "color": "blue"},
            ]
        )

        desc_parts = [f"挂机宝箱：{idle_label}"]
        if not delegated_bubbles:
            desc_parts.append(f"双设施气泡：{bubble_label}")
        desc_parts.append(f"晚间任务：{'已领' if evening_claimed else '待 20:00'}")
        desc_parts.append(f"待兑口令：{len(pending_redeem_codes)} 条")

        return CardContribution(
            card_name="福利",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            timeline=True,
            latest={
                "ts": now_ms,
                "status": "success" if total_claimed_count > 0 else "info",
                "title": (
                    f"福利与兑换码巡检完成（本轮入账 {total_claimed_count} 项）"
                    if observed
                    else "免费奖励与游戏兑换码子模块已接入"
                ),
                "desc": " · ".join(desc_parts),
            },
            header_stats=header_stats,
            overview={
                "schemaVersion": 1,
                "kind": "welfare",
                "todayTotals": {
                    "day": format_shanghai_day(now_ms),
                    "updatedAt": now_ms,
                    "count": total_claimed_count,
                    "observed": observed,
                    "items": claimed_items,
                },
            },
            kv_list=kv_list,
            tables=tables,
        )


__all__ = [
    "ACTIVITY_CHESTS_ROI",
    "ACTIVITY_CHEST_CLICK_PTS",
    "BASE_BOTTOM_TAB_PT",
    "CONGRATS_DISMISS_PT",
    "DAILY_TASK_TAB_PT",
    "EVENING_TASKS_HOUR_SHANGHAI",
    "FACILITY_BUBBLE_FALLBACK_PT",
    "FACILITY_BUBBLE_ROI",
    "FIVE_HOUR_BASE_MS",
    "FIVE_HOUR_JITTER_RATIO",
    "GROWTH_TASK_TAB_PT",
    "HANGUP_CLOSE_X_PT",
    "IDLE_CHEST_CLAIM_PT",
    "IDLE_CHEST_MODAL_ROI",
    "IDLE_CHEST_TV_PT",
    "PROFILE_AVATAR_PT",
    "REDEEM_CONFIRM_PT",
    "REDEEM_FEEDBACK_DISMISS_PT",
    "REDEEM_FEEDBACK_ROI",
    "REDEEM_INPUT_PT",
    "RED_BACK_PT",
    "SETTINGS_REDEEM_BTN_PT",
    "STAGE_BOTTOM_TAB_PT",
    "TASK_CLAIM_ROW_PTS",
    "TASK_CLIPBOARD_PT",
    "TASK_LIST_ROI",
    "TASK_RED_BACK_PT",
    "WelfareDailyModule",
    "WelfareDailyOutput",
    "classify_redeem_feedback",
]
