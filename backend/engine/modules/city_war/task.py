"""城战（`cityWar.core`）薄宿主模块与一等自治任务单元。

核心流程（对齐 2026-12-22 城战实机录屏）：
1. 切至世界大地图（`WorldNavigator.enter_world_map`）；
2. 在线奖励宝箱（`world.cityWar.online`）：点击左上小地图右侧 `城战` 打开 `城市争夺战`，
   共 7 个宝箱，严格跳过最后一个（右侧无 `>` 箭头），其余可领则领并记录前 6 个宝箱的下次倒计时；
3. 三舰队循环盯防（`world.cityWar.fleets.{0,1,2}.enabled`）：
   - 读取左下「我的舰队」状态；
   - 任一启用舰队为空闲或驻防：点击左上第一条攻防快捷入口（`进攻*` / `防守*`）→ 城市弹窗点 `进攻` / `防守` →
     在 `选择舰队` 中对显示 `耐久不足` 的空闲舰队通过 `world_fleet_free_repair` 强上下文证明点击免费 `维修`
     （严禁放宽至驻防舰队，绝不碰 `>>` 钻石加速），对健康且复选框可见的空闲与驻防舰队一次性合并勾选出征；
     若仅驻防舰队且确认当前目标无可操作舰队，按「入口+驻防舰队集合」抑制重复弹窗（视觉兜底按 15 秒退避冷却），
     并维持 5 秒轻轮询以便优先目标切换时立即转场；
   - 无空闲无驻防且存在非倒计时忙碌状态（如 `备战中` / `交战中`）：每 5 秒截帧巡检一次；
   - 全部启用舰队均在倒计时：等待最早倒计时清零后再截帧确认状态；
   - 舰队等待与宝箱倒计时取 `min(...)` 决定下次唤醒（CODING_STANDARDS #5）。
4. 离场委托 `WorldNavigator.withdraw` 幂等规范撤退回干净基地主界面。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    ExclusiveWindowSpec,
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
from backend.engine.shared.card_builder import CardBuilder
from backend.engine.modules.city_war.layout import (
    CITY_POPUP_ACTION_RING_ROI,
    CITY_POPUP_TITLE_ROI,
    CITY_WAR_BUTTON_PT,
    CITY_WAR_CHEST_SWIPE_LEFT_END,
    CITY_WAR_CHEST_SWIPE_LEFT_START,
    CITY_WAR_CHEST_TRACK_ROI,
    CITY_WAR_MODAL_CLOSE_X_PT,
    CITY_WAR_MODAL_ONLINE_HEADER_ROI,
    CITY_WAR_MODAL_STATUS_ROI,
    CITY_WAR_MODAL_TITLE_ROI,
    CITY_WAR_SHORTCUT_ROI,
    CITY_WAR_STATUS_ROI,
)
from backend.engine.modules.city_war.loop_logic import (
    CITY_WAR_CHEST_BUFFER_S,
    CITY_WAR_POLL_INTERVAL_S,
    GarrisonDispatchSuppression,
    build_garrison_suppression,
    compute_fleet_wait_s,
    compute_next_step_wait_s,
    current_city_war_window_end_ms,
    is_city_war_exclusive_active,
    is_city_war_pre_open_grace,
    is_within_city_war_window,
    next_city_war_window_start_ms,
    reconcile_garrison_suppression,
    resolve_enabled_fleet_indices,
)
from backend.engine.modules.city_war.vision import (
    ChestModalScan,
    ChestState,
    CityWarFleetState,
    CityWarShortcut,
    find_city_popup_action,
    find_first_city_war_shortcut,
    inspect_fleet_select_durability,
    parse_city_war_chest_modal,
    parse_city_war_fleet_bar,
    parse_city_war_status_active,
)
from backend.engine.shared.vision_io import (
    WORLD_POST_CLICK_SETTLE_SCALE,
    capture_frame,
    ocr_lines_abs,
    post_click_settle_s,
    raise_if_interrupted,
    require_ports,
    safe_click_pt,
    sleep_interruptible,
)
from backend.engine.shared.world_fleet.fleet_service import WorldFleetService
from backend.engine.shared.world_fleet.fleet_state import CheckboxState
from backend.engine.shared.world_fleet.layout import (
    FLEET_SELECT_SAFE_CLOSE_PT,
    WORLD_FLEET_BAR_ROI,
    fleet_select_checkbox_pt,
)
from backend.engine.shared.world_fleet.navigator import WorldNavigator
from backend.engine.shared.world_fleet.overlays import is_reward_overlay
from backend.vision.hud_gate import CONGRATS_SAFE_BLANK_PT
from backend.vision.ports import CapturedFrame
from backend.vision.world_safety import WORLD_POPUP_SCAN_ROI

CITY_WAR_MODULE_ID = "cityWar.core"
CITY_WAR_TASK_ID = "cityWar.core:battle"
CITY_WAR_TARGET_CARD = "世界"

logger = logging.getLogger(__name__)

CITY_WAR_IMPLEMENTED_CONFIG_PATHS: tuple[str, ...] = (
    "world.cityWar.enabled",
    "world.cityWar.online",
    "world.cityWar.fleets.0.enabled",
    "world.cityWar.fleets.1.enabled",
    "world.cityWar.fleets.2.enabled",
    "world.fleet.repair",
)

MAX_LOOP_ITERATIONS: int = 720
MAX_CHEST_CLAIMS_PER_OPEN: int = 6
MAX_INACTIVE_CONSECUTIVE: int = 3
MAX_REWARD_DISMISS_CLICKS: int = 3


@dataclass(frozen=True)
class _DispatchAttemptResult:
    repaired: int = 0
    dispatched: int = 0
    had_shortcut: bool = False
    shortcut: CityWarShortcut | None = None
    no_actionable_fleet: bool = False


@dataclass
class CityWarRunStats:
    observed_at_ms: int
    repaired_count: int = 0
    dispatched_count: int = 0
    chests_claimed: int = 0
    next_wake_at_ms: int | None = None
    last_summary: str = ""
    war_active: bool = False


def _city_war_cfg(source: Any) -> Mapping[str, Any]:
    if isinstance(source, EligibilityView):
        raw = source.get_config_slice("world", "cityWar", default={})
    elif isinstance(source, TaskExecutionContext):
        raw = source.get_config_slice("world", "cityWar", default={})
    elif isinstance(source, Mapping):
        world = source.get("world")
        raw = world.get("cityWar") if isinstance(world, Mapping) else {}
    else:
        raw = {}
    return raw if isinstance(raw, Mapping) else {}


class CityWarTask(BaseAutonomousTask):
    """城战一等自治任务：切世界盯三舰队倒计时、自动免费维修与攻防出征、领在线宝箱（跳过第 7 个）。"""

    descriptor = TaskDescriptor(
        task_id=CITY_WAR_TASK_ID,
        display_name="城战自动出征与宝箱",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P0,
        default_order=1,
        finish_scope=FinishScope.CYCLE,
        leaves_clean_hud=True,
        implemented_config_paths=CITY_WAR_IMPLEMENTED_CONFIG_PATHS,
    )

    def __init__(
        self,
        *,
        navigator: WorldNavigator | None = None,
        fleet_service: WorldFleetService | None = None,
        max_iterations: int = MAX_LOOP_ITERATIONS,
    ) -> None:
        self._nav = navigator or WorldNavigator()
        self._fleet_service = fleet_service or WorldFleetService()
        self._max_iterations = max(1, int(max_iterations))
        self._entry_frame: CapturedFrame | None = None

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        cfg = _city_war_cfg(view)
        if not bool(cfg.get("enabled", False)):
            return TaskEligibility.disabled("城战总开关未开启")
        online = bool(cfg.get("online", False))
        fleets = resolve_enabled_fleet_indices(cfg)
        if not online and not fleets:
            return TaskEligibility.disabled("未开启自动领在线奖且未启用任何城战舰队")
        if not is_within_city_war_window(view.now_ms):
            wake_ms = next_city_war_window_start_ms(view.now_ms)
            return TaskEligibility.waiting_schedule(
                wake_ms,
                reason="未到城战开放时间（20:00–21:00）",
                persistent=True,
            )
        return TaskEligibility.runnable()

    def enter(
        self, ctx: TaskExecutionContext, *, session: Any = None
    ) -> EntryVerificationResult:
        _ = session
        self._entry_frame = None
        entry = self._nav.enter_world_map(ctx)
        self._entry_frame = entry.frame
        return entry.result

    def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        # 先消解可能滞留的「恭喜获得」遮罩与「城市争夺战」在线奖励弹窗，再安全退回基地主界面
        for _ in range(2):
            cur = capture_frame(ctx)
            cur = self._dismiss_reward_overlay(ctx, cur)
            scan = self._scan_chest_modal(ctx, cur)
            if scan.modal_open:
                self._close_chest_modal(ctx, cur)
                continue
            break
        self._nav.withdraw(ctx)

    # ------------------------------------------------------------------
    # 在线奖励宝箱（共 7 个，严禁领第 7 个）
    # ------------------------------------------------------------------

    @staticmethod
    def _scan_chest_modal(
        ctx: TaskExecutionContext, frame: CapturedFrame
    ) -> ChestModalScan:
        title = ocr_lines_abs(
            ctx, frame, CITY_WAR_MODAL_TITLE_ROI, roi_name="city_war_modal_title"
        )
        status = ocr_lines_abs(
            ctx, frame, CITY_WAR_MODAL_STATUS_ROI, roi_name="city_war_modal_status"
        )
        header = ocr_lines_abs(
            ctx,
            frame,
            CITY_WAR_MODAL_ONLINE_HEADER_ROI,
            roi_name="city_war_modal_header",
        )
        track = ocr_lines_abs(
            ctx, frame, CITY_WAR_CHEST_TRACK_ROI, roi_name="city_war_chest_track"
        )
        return parse_city_war_chest_modal(frame.frame_bgr, title, status, header, track)

    @staticmethod
    def _dismiss_reward_overlay(
        ctx: TaskExecutionContext, frame: CapturedFrame
    ) -> CapturedFrame:
        cur = frame
        for _ in range(MAX_REWARD_DISMISS_CLICKS):
            if not is_reward_overlay(ctx, cur):
                return cur
            safe_click_pt(
                ctx,
                CONGRATS_SAFE_BLANK_PT,
                label="city_war:dismiss_chest_reward",
                settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
            )
            cur = capture_frame(ctx)
        return cur

    def _run_chest_claim(
        self,
        ctx: TaskExecutionContext,
        *,
        evidences: list[ActionEvidence],
    ) -> tuple[int, int | None, bool]:
        """打开 `城战` 弹窗领取前 6 个可领宝箱，返回 `(本次领取数, 下次倒计时秒数, 今日前6个是否已全领)`。"""
        safe_click_pt(
            ctx,
            CITY_WAR_BUTTON_PT,
            label="city_war:open_chest_modal",
            settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
        )
        frame = capture_frame(ctx)
        scan = self._scan_chest_modal(ctx, frame)
        if not scan.modal_open:
            return 0, None, False

        claimed = 0
        swiped_left = False
        for _ in range(MAX_CHEST_CLAIMS_PER_OPEN):
            raise_if_interrupted(ctx)
            targets = scan.claimable_non_last
            if targets:
                slot = targets[0]
                safe_click_pt(
                    ctx,
                    (float(slot.center_x), float(slot.center_y)),
                    label=f"city_war:claim_chest_{slot.center_x}",
                    settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
                )
                claimed += 1
                if post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE) > 0.0:
                    sleep_interruptible(ctx, 0.4)
                after = self._dismiss_reward_overlay(ctx, capture_frame(ctx))
                evidences.append(
                    ActionEvidence(
                        kind="city_war_chest_claim",
                        summary=f"领取城战在线宝箱（x={slot.center_x}，已验非第 7 个）",
                        before="chest_claimable",
                        after="chest_claimed",
                        verified=True,
                        frame_id=after.frame_id,
                    )
                )
                frame = after
                scan = self._scan_chest_modal(ctx, frame)
                if not scan.modal_open:
                    # 宝箱领奖后可能因动画延迟导致恭喜获得遮罩稍晚渲染，补点底部安全空白一次再复扫
                    safe_click_pt(
                        ctx,
                        CONGRATS_SAFE_BLANK_PT,
                        label="city_war:dismiss_chest_reward_fallback",
                        settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
                    )
                    frame = capture_frame(ctx)
                    scan = self._scan_chest_modal(ctx, frame)
                    if not scan.modal_open:
                        break
                continue
            if scan.has_unverified_right_claimable and not swiped_left:
                swiped_left = True
                ports = require_ports(ctx)
                drag_fn = getattr(ports.input_driver, "drag", None)
                if callable(drag_fn):
                    drag_fn(
                        CITY_WAR_CHEST_SWIPE_LEFT_START[0],
                        CITY_WAR_CHEST_SWIPE_LEFT_START[1],
                        CITY_WAR_CHEST_SWIPE_LEFT_END[0],
                        CITY_WAR_CHEST_SWIPE_LEFT_END[1],
                        label="city_war:swipe_chest_track_left",
                    )
                    sleep_interruptible(
                        ctx,
                        post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE),
                    )
                    frame = capture_frame(ctx)
                    scan = self._scan_chest_modal(ctx, frame)
                    if not scan.modal_open:
                        break
                    continue
            break

        next_cd = scan.next_claimable_countdown_s
        non_last_slots = [s for s in scan.slots if not s.is_last_chest]
        all_non_last_done = bool(
            non_last_slots
            and next_cd is None
            and all(s.state is ChestState.CLAIMED for s in non_last_slots)
            and any(s.is_last_chest for s in scan.slots)
        )
        if scan.modal_open:
            self._close_chest_modal(ctx, frame)
            after_close = capture_frame(ctx)
            after_close = self._dismiss_reward_overlay(ctx, after_close)
            if self._scan_chest_modal(ctx, after_close).modal_open:
                self._close_chest_modal(ctx, after_close)
        else:
            # 若因恭喜获得遮罩延迟渲染导致提前跳出，务必先清净遮罩再关掉底层的城市争夺战弹窗
            for _ in range(2):
                cur = self._dismiss_reward_overlay(ctx, capture_frame(ctx))
                if self._scan_chest_modal(ctx, cur).modal_open:
                    self._close_chest_modal(ctx, cur)
                    continue
                if is_reward_overlay(ctx, cur):
                    safe_click_pt(
                        ctx,
                        CONGRATS_SAFE_BLANK_PT,
                        label="city_war:dismiss_chest_reward_tail",
                        settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
                    )
                    continue
                break
        return claimed, next_cd, all_non_last_done

    @staticmethod
    def _close_chest_modal(ctx: TaskExecutionContext, frame: CapturedFrame) -> None:
        """通过 `modal_close_x` 强上下文证明点击右上角红 `X` 关闭 `城市争夺战` 弹窗。"""
        ports = require_ports(ctx)
        issuer = getattr(ports.vision, "issue_modal_control_proof", None)
        driver = ports.input_driver
        click_verified = getattr(driver, "click_verified_anchor", None)
        if callable(issuer) and callable(click_verified):
            proof = issuer(
                frame.frame_bgr,
                frame_id=frame.frame_id,
                anchor_name="modal_close_x",
                expected_pt=CITY_WAR_MODAL_CLOSE_X_PT,
                panel_verified=True,
            )
            if proof is not None:
                raise_if_interrupted(ctx)
                click_verified(proof, label="city_war:close_chest_modal")
                sleep_interruptible(
                    ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
                )
                return
        safe_click_pt(
            ctx,
            CITY_WAR_MODAL_CLOSE_X_PT,
            label="city_war:close_chest_modal",
            settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
        )

    # ------------------------------------------------------------------
    # 空闲舰队处理：首条攻防入口 -> 城市进攻/防守 -> 免费维修 / 勾选出征 -> 关窗
    # ------------------------------------------------------------------

    @staticmethod
    def _try_free_repair_row(
        ctx: TaskExecutionContext,
        frame: CapturedFrame,
        row_index: int,
    ) -> bool:
        """通过视觉管线签发单帧单次 `world_fleet_free_repair` 强上下文证明点击免费 `维修` 按钮。"""
        ports = require_ports(ctx)
        world_safety = getattr(ports.vision, "world_safety", None)
        issuer = getattr(world_safety, "issue_fleet_free_repair_proof", None)
        clicker = getattr(ports.input_driver, "click_with_context_proof", None)
        if not callable(issuer) or not callable(clicker):
            return False
        proof = issuer(frame.frame_bgr, frame_id=frame.frame_id, row_index=row_index)
        if proof is None:
            return False
        raise_if_interrupted(ctx)
        clicker(proof, label=f"city_war:free_repair_fleet_{row_index + 1}")
        sleep_interruptible(
            ctx, post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE)
        )
        return True

    def _republish_layer_a_hazards(
        self, ctx: TaskExecutionContext, frame: CapturedFrame
    ) -> None:
        world_safety = getattr(require_ports(ctx).vision, "world_safety", None)
        detector = getattr(world_safety, "detect_layer_a_hazards", None)
        if callable(detector):
            try:
                detector(frame.frame_bgr, frame_id=frame.frame_id)
            except RuntimeError:
                pass

    def _scan_first_shortcut(
        self, ctx: TaskExecutionContext, world_frame: CapturedFrame
    ) -> CityWarShortcut | None:
        shortcut_lines = ocr_lines_abs(
            ctx, world_frame, CITY_WAR_SHORTCUT_ROI, roi_name="city_war_shortcut"
        )
        return find_first_city_war_shortcut(
            shortcut_lines, frame_bgr=world_frame.frame_bgr
        )

    def _handle_idle_fleets(
        self,
        ctx: TaskExecutionContext,
        world_frame: CapturedFrame,
        enabled_fleets: Sequence[int],
        *,
        evidences: list[ActionEvidence],
        pre_scanned_shortcut: CityWarShortcut | None = None,
        shortcut_already_scanned: bool = False,
    ) -> _DispatchAttemptResult:
        """处理空闲与驻防舰队：点击左上第 1 条快捷入口，空闲残血免费维修，健康空闲与可勾选驻防舰队同屏合并出征。"""
        shortcut = (
            pre_scanned_shortcut
            if shortcut_already_scanned
            else self._scan_first_shortcut(ctx, world_frame)
        )
        if shortcut is None:
            return _DispatchAttemptResult(had_shortcut=False)

        logger.warning(
            "[cityWar] 点击首个快捷入口 %s(%s) click_pt=%s",
            shortcut.label,
            shortcut.action,
            shortcut.click_pt,
        )
        safe_click_pt(
            ctx,
            shortcut.click_pt,
            label=f"city_war:click_first_shortcut:{shortcut.action}",
            settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
        )
        action = None
        title_lines = []
        ring_lines = []
        for attempt in range(5):
            popup_frame = capture_frame(ctx)
            title_lines = ocr_lines_abs(
                ctx, popup_frame, CITY_POPUP_TITLE_ROI, roi_name="city_popup_title"
            )
            ring_lines = ocr_lines_abs(
                ctx, popup_frame, CITY_POPUP_ACTION_RING_ROI, roi_name="city_popup_ring"
            )
            action = find_city_popup_action(
                title_lines, ring_lines, preferred_action=shortcut.action
            )
            if action is not None:
                break
            if (
                attempt < 4
                and post_click_settle_s(ctx, scale=WORLD_POST_CLICK_SETTLE_SCALE) > 0.0
            ):
                sleep_interruptible(ctx, 0.35)
        if action is None:
            logger.warning(
                "[cityWar] 点击快捷入口 %s 后未识别城市圆环动作: title=%s ring=%s",
                shortcut.label,
                [ln.compact for ln in title_lines],
                [(ln.compact, ln.bbox) for ln in ring_lines],
            )
            return _DispatchAttemptResult(
                had_shortcut=True,
                shortcut=shortcut,
                no_actionable_fleet=True,
            )

        logger.warning(
            "[cityWar] 识别城市动作 %s(%s) click_pt=%s",
            action.city_title,
            action.action_word,
            action.click_pt,
        )
        safe_click_pt(
            ctx,
            action.click_pt,
            label=f"city_war:click_city_{action.action}",
            settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
        )
        fs_frame = capture_frame(ctx)
        snapshot = self._fleet_service.read_fleet_select(ctx, fs_frame)
        if snapshot is None:
            logger.warning(
                "[cityWar] 点击 %s 后未识别到选择舰队弹窗", action.action_word
            )
            return _DispatchAttemptResult(
                had_shortcut=True,
                shortcut=shortcut,
                no_actionable_fleet=False,
            )

        repaired = 0
        dispatched = 0
        enabled_set = set(int(i) for i in enabled_fleets)

        # 1. 先检查所有启用且空闲的舰队：显示耐久不足 -> 点击免费维修（强上下文证明严格仅限空闲中）
        popup_lines = ocr_lines_abs(
            ctx, fs_frame, WORLD_POPUP_SCAN_ROI, roi_name="world_popup_scan"
        )
        dur_map = inspect_fleet_select_durability(popup_lines)
        for idx in sorted(enabled_set):
            info = dur_map.get(idx)
            if info is None or not (
                info.is_idle and info.low_durability and info.has_repair_button
            ):
                continue
            if self._try_free_repair_row(ctx, fs_frame, idx):
                repaired += 1
                fs_frame = capture_frame(ctx)
                self._republish_layer_a_hazards(ctx, fs_frame)
                evidences.append(
                    ActionEvidence(
                        kind="city_war_fleet_repair",
                        summary=f"城战空闲舰队{idx + 1}耐久不足，已点击免费维修",
                        before="idle_low_durability",
                        after="repairing",
                        verified=True,
                        frame_id=fs_frame.frame_id,
                    )
                )
                snapshot = self._fleet_service.read_fleet_select(ctx, fs_frame)
                if snapshot is None:
                    return _DispatchAttemptResult(
                        repaired=repaired,
                        dispatched=dispatched,
                        had_shortcut=True,
                        shortcut=shortcut,
                    )
                popup_lines = ocr_lines_abs(
                    ctx, fs_frame, WORLD_POPUP_SCAN_ROI, roi_name="world_popup_scan"
                )
                dur_map = inspect_fleet_select_durability(popup_lines)

        # 2. 对健康（非耐久不足）且复选框可见的启用空闲 / 驻防舰队一次性合并勾选并出征
        rows_by_idx = {r.index: r for r in snapshot.rows}
        healthy_targets = [
            idx
            for idx in sorted(enabled_set)
            if idx in dur_map
            and (dur_map[idx].is_idle or dur_map[idx].is_garrisoned)
            and not dur_map[idx].low_durability
            and idx in rows_by_idx
            and rows_by_idx[idx].checkbox is not CheckboxState.HIDDEN
        ]
        if healthy_targets:
            toggles = [i for i in snapshot.checked_indices if i not in healthy_targets]
            toggles += [
                i
                for i in healthy_targets
                if rows_by_idx[i].checkbox is CheckboxState.UNCHECKED
            ]
            for idx in toggles:
                safe_click_pt(
                    ctx,
                    fleet_select_checkbox_pt(idx),
                    label=f"city_war:toggle_fleet_{idx + 1}",
                    settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
                )
            if toggles:
                fs_frame = capture_frame(ctx)
                snapshot = self._fleet_service.read_fleet_select(ctx, fs_frame)
                if snapshot is None:
                    return _DispatchAttemptResult(
                        repaired=repaired,
                        dispatched=dispatched,
                        had_shortcut=True,
                        shortcut=shortcut,
                    )
            self._republish_layer_a_hazards(ctx, fs_frame)

            can_depart = (
                snapshot.depart_pt is not None
                and set(snapshot.checked_indices) == set(healthy_targets)
                and (
                    snapshot.gasoline_balance is None
                    or snapshot.gasoline_cost is None
                    or snapshot.gasoline_balance >= snapshot.gasoline_cost
                )
            )
            if can_depart and snapshot.depart_pt is not None:
                logger.warning(
                    "[cityWar] 点击出征 depart_pt=%s targets=%s",
                    snapshot.depart_pt,
                    [i + 1 for i in healthy_targets],
                )
                safe_click_pt(
                    ctx,
                    snapshot.depart_pt,
                    label="city_war:depart",
                    settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
                )
                after = capture_frame(ctx)
                still_open = (
                    self._fleet_service.read_fleet_select(
                        ctx, after, refresh_cache=False
                    )
                    is not None
                )
                if not still_open:
                    dispatched = len(healthy_targets)
                    evidences.append(
                        ActionEvidence(
                            kind="city_war_fleet_dispatch",
                            summary=f"城战{action.action_word} {action.city_title}，出征舰队 {[i + 1 for i in healthy_targets]}",
                            before="fleet_select_open",
                            after="fleet_select_closed",
                            verified=True,
                            frame_id=after.frame_id,
                        )
                    )
                    return _DispatchAttemptResult(
                        repaired=repaired,
                        dispatched=dispatched,
                        had_shortcut=True,
                        shortcut=shortcut,
                    )
                fs_frame = after
            else:
                logger.warning(
                    "[cityWar] 未满足出征条件: depart_pt=%s checked=%s healthy=%s gas=%s/%s",
                    snapshot.depart_pt,
                    snapshot.checked_indices,
                    healthy_targets,
                    snapshot.gasoline_balance,
                    snapshot.gasoline_cost,
                )

        # 3. 仅维修、无可选舰队或因缺油/校验未过未能出征时安全关闭 `选择舰队` 弹窗，继续盯左下倒计时
        safe_click_pt(
            ctx,
            FLEET_SELECT_SAFE_CLOSE_PT,
            label="city_war:close_fleet_select",
            settle_scale=WORLD_POST_CLICK_SETTLE_SCALE,
        )
        return _DispatchAttemptResult(
            repaired=repaired,
            dispatched=dispatched,
            had_shortcut=True,
            shortcut=shortcut,
            no_actionable_fleet=(repaired == 0 and not healthy_targets),
        )

    @staticmethod
    def _publish_live_stats(
        ctx: TaskExecutionContext,
        stats: CityWarRunStats,
        *,
        emit_event: bool = False,
    ) -> None:
        """城战进行中实时刷新模块输出与里程碑事件，便于控制台实时查看出征/维修/领箱进度。"""
        now_ms = ctx.now_ms()
        stats.observed_at_ms = now_ms
        stats.last_summary = (
            f"城战进行中：已出征 {stats.dispatched_count} 次、免费维修 {stats.repaired_count} 次、"
            f"领取在线宝箱 {stats.chests_claimed} 个"
        )
        ctx.set_module_output(CITY_WAR_MODULE_ID, stats)
        if not emit_event:
            return
        sink = getattr(ctx, "sink", None)
        store = getattr(sink, "store", None) if sink is not None else None
        insert_event = getattr(store, "insert_event", None)
        if callable(insert_event):
            try:
                insert_event(
                    int(ctx.account_id),
                    epoch=str(ctx.epoch),
                    ts=int(now_ms),
                    module=CITY_WAR_TARGET_CARD,
                    status="info",
                    title="城战实时战报",
                    desc=stats.last_summary,
                    payload={"kv": [], "gains": [], "meta": {"liveProgress": True}},
                )
            except Exception:
                logger.debug("[cityWar] 写入实时进度事件失败，忽略", exc_info=True)

    # ------------------------------------------------------------------
    # 主执行循环
    # ------------------------------------------------------------------

    def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult | None = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        cfg = _city_war_cfg(ctx)
        online_enabled = bool(cfg.get("online", False))
        enabled_fleets = resolve_enabled_fleet_indices(cfg)

        stats = CityWarRunStats(observed_at_ms=ctx.now_ms())
        evidences: list[ActionEvidence] = []
        next_chest_check_ms: int | None = None
        chests_done_today = False
        inactive_streak = 0
        current_frame = self._entry_frame
        garrison_suppression: GarrisonDispatchSuppression | None = None

        for step in range(self._max_iterations):
            raise_if_interrupted(ctx)
            now_ms = ctx.now_ms()
            if not is_within_city_war_window(now_ms):
                break
            if step > 0 and ctx.should_preempt():
                end_ms = ctx.now_ms()
                stats.observed_at_ms = end_ms
                stats.last_summary = (
                    f"城战中途让出控制权：已出征 {stats.dispatched_count} 次、免费维修 {stats.repaired_count} 次、"
                    f"领取在线宝箱 {stats.chests_claimed} 个"
                )
                ctx.set_module_output(CITY_WAR_MODULE_ID, stats)
                made_progress = bool(
                    stats.dispatched_count
                    or stats.repaired_count
                    or stats.chests_claimed
                )
                return TaskExecutionDraft.preempted(
                    claimed_made_progress=made_progress,
                    action_evidences=tuple(evidences),
                )

            # 1. 在线宝箱领取（前 6 个可领则领，严格跳过第 7 个）
            if online_enabled and not chests_done_today:
                if next_chest_check_ms is None or now_ms >= next_chest_check_ms:
                    claimed, next_cd, done = self._run_chest_claim(
                        ctx, evidences=evidences
                    )
                    stats.chests_claimed += claimed
                    if claimed > 0:
                        self._publish_live_stats(ctx, stats, emit_event=True)
                    if done:
                        chests_done_today = True
                        next_chest_check_ms = None
                    elif next_cd is not None:
                        next_chest_check_ms = ctx.now_ms() + int(
                            (next_cd + CITY_WAR_CHEST_BUFFER_S) * 1000
                        )
                    else:
                        next_chest_check_ms = ctx.now_ms() + int(60 * 1000)
                    current_frame = None

            # 2. 舰队盯防与出征 / 免费维修
            fleet_wait_s: float | None = None
            if enabled_fleets:
                frame = (
                    current_frame if current_frame is not None else capture_frame(ctx)
                )
                current_frame = None
                status_lines = ocr_lines_abs(
                    ctx, frame, CITY_WAR_STATUS_ROI, roi_name="city_war_status"
                )
                war_active = parse_city_war_status_active(status_lines)
                stats.war_active = war_active

                bar_lines = ocr_lines_abs(
                    ctx, frame, WORLD_FLEET_BAR_ROI, roi_name="world_fleet_bar"
                )
                slots = parse_city_war_fleet_bar(bar_lines) or ()
                enabled_set = set(int(i) for i in enabled_fleets)
                relevant_slots = [s for s in slots if s.index in enabled_set]
                has_idle = any(
                    s.state is CityWarFleetState.IDLE for s in relevant_slots
                )
                garrisoned_indices = tuple(
                    sorted(
                        s.index
                        for s in relevant_slots
                        if s.state is CityWarFleetState.GARRISONED
                    )
                )

                pre_scanned_shortcut: CityWarShortcut | None = None
                shortcut_scanned = False
                suppress_garrison = False
                fallback_remaining_s: float | None = None
                if not garrisoned_indices:
                    garrison_suppression = None
                elif not has_idle and garrison_suppression is not None:
                    pre_scanned_shortcut = self._scan_first_shortcut(ctx, frame)
                    shortcut_scanned = True
                    (
                        garrison_suppression,
                        suppress_garrison,
                        fallback_remaining_s,
                    ) = reconcile_garrison_suppression(
                        garrison_suppression,
                        garrisoned_indices=garrisoned_indices,
                        shortcut=pre_scanned_shortcut,
                        now_ms=ctx.now_ms(),
                    )

                fleet_wait_s = compute_fleet_wait_s(
                    slots,
                    enabled_fleets,
                    suppress_garrison_dispatch=suppress_garrison,
                )
                if suppress_garrison and fallback_remaining_s is not None:
                    fleet_wait_s = min(fleet_wait_s, max(0.5, fallback_remaining_s))

                if fleet_wait_s == 0.0:
                    attempt = self._handle_idle_fleets(
                        ctx,
                        frame,
                        enabled_fleets,
                        evidences=evidences,
                        pre_scanned_shortcut=pre_scanned_shortcut,
                        shortcut_already_scanned=shortcut_scanned,
                    )
                    prev_dispatched = stats.dispatched_count
                    stats.repaired_count += attempt.repaired
                    stats.dispatched_count += attempt.dispatched
                    if attempt.repaired > 0 or attempt.dispatched > 0:
                        garrison_suppression = None
                        crossed_milestone = (stats.dispatched_count // 5) > (
                            prev_dispatched // 5
                        )
                        self._publish_live_stats(
                            ctx,
                            stats,
                            emit_event=crossed_milestone or attempt.repaired > 0,
                        )
                    if attempt.had_shortcut:
                        inactive_streak = 0
                        if attempt.repaired > 0 or attempt.dispatched > 0:
                            continue
                        if (
                            not has_idle
                            and garrisoned_indices
                            and attempt.shortcut is not None
                            and attempt.no_actionable_fleet
                        ):
                            garrison_suppression = build_garrison_suppression(
                                attempt.shortcut,
                                garrisoned_indices,
                                now_ms=ctx.now_ms(),
                            )
                        # 识别到快捷入口但无可派舰队或因油量不足/校验未过未能出征时强制退避，严禁零休眠热循环
                        fleet_wait_s = CITY_WAR_POLL_INTERVAL_S
                    else:
                        garrison_suppression = None
                        if not war_active and not is_city_war_pre_open_grace(
                            ctx.now_ms()
                        ):
                            inactive_streak += 1
                            if inactive_streak >= MAX_INACTIVE_CONSECUTIVE:
                                break
                        fleet_wait_s = CITY_WAR_POLL_INTERVAL_S
                else:
                    if not war_active and not is_city_war_pre_open_grace(ctx.now_ms()):
                        inactive_streak += 1
                        if inactive_streak >= MAX_INACTIVE_CONSECUTIVE:
                            break
                    else:
                        inactive_streak = 0

            # 若仅开启宝箱且今日前 6 个已全领，则结束本轮
            if not enabled_fleets and (not online_enabled or chests_done_today):
                break

            chest_wait_s: float | None = None
            if (
                online_enabled
                and not chests_done_today
                and next_chest_check_ms is not None
            ):
                chest_wait_s = max(0.0, (next_chest_check_ms - ctx.now_ms()) / 1000.0)

            wait_s = compute_next_step_wait_s(
                fleet_wait_s=fleet_wait_s,
                chest_wait_s=chest_wait_s,
                fallback_s=CITY_WAR_POLL_INTERVAL_S,
            )
            if wait_s > 0.0:
                sleep_interruptible(ctx, wait_s)

        end_ms = ctx.now_ms()
        stats.observed_at_ms = end_ms
        wake_ms = next_city_war_window_start_ms(end_ms)
        stats.next_wake_at_ms = wake_ms
        stats.last_summary = (
            f"城战巡检完成：出征 {stats.dispatched_count} 次、免费维修 {stats.repaired_count} 次、"
            f"领取在线宝箱 {stats.chests_claimed} 个"
        )
        ctx.set_module_output(CITY_WAR_MODULE_ID, stats)
        made_progress = bool(
            stats.dispatched_count or stats.repaired_count or stats.chests_claimed
        )
        return TaskExecutionDraft.waiting_schedule(
            wake_ms,
            persistent=True,
            wait_summary=stats.last_summary,
            claimed_made_progress=made_progress,
            action_evidences=tuple(evidences),
            verified_noop=not made_progress,
            verified_noop_reason=""
            if made_progress
            else "本轮城战无可操作空闲舰队或可领宝箱",
            event=TaskEventContribution(
                module=CITY_WAR_TARGET_CARD,
                title="城战自动出征与宝箱",
                desc=stats.last_summary,
                status="success" if made_progress else "info",
            ),
        )


class CityWarModule(BaseGameplayModule):
    """城战（`cityWar.core`）薄宿主模块。"""

    descriptor = ModuleDescriptor(
        module_id=CITY_WAR_MODULE_ID,
        target_card=CITY_WAR_TARGET_CARD,
        domain="cityWar",
        implemented_config_paths=CITY_WAR_IMPLEMENTED_CONFIG_PATHS,
    )

    def __init__(
        self,
        *,
        navigator: WorldNavigator | None = None,
        fleet_service: WorldFleetService | None = None,
        max_iterations: int = MAX_LOOP_ITERATIONS,
    ) -> None:
        from backend.engine.modules.city_war.prewar_repair import (
            CityWarPrewarRepairTask,
        )

        self._nav = navigator or WorldNavigator()
        self._fleet_service = fleet_service or WorldFleetService()
        self.units: tuple[AutonomousTaskUnit, ...] = (
            CityWarTask(
                navigator=self._nav,
                fleet_service=self._fleet_service,
                max_iterations=max_iterations,
            ),
            CityWarPrewarRepairTask(navigator=self._nav),
        )

    def resolve_exclusive_window(
        self,
        desired_config: Mapping[str, Any] | None,
        now_ms: int,
    ) -> ExclusiveWindowSpec | None:
        """在联盟城战活跃窗口（19:58–21:00）且已开启城战时声明独占执行权。"""
        if not is_city_war_exclusive_active(desired_config, now_ms):
            return None
        return ExclusiveWindowSpec(
            owner_module_id=CITY_WAR_MODULE_ID,
            window_end_ms=current_city_war_window_end_ms(now_ms),
            block_periodic_reload=True,
            reason="联盟城战独占时间窗（19:58–21:00）",
        )

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        stats = ctx.get_module_output(CITY_WAR_MODULE_ID)
        if not isinstance(stats, CityWarRunStats):
            return None
        now_ms = stats.observed_at_ms or ctx.now_ms()
        summary = stats.last_summary or "城战已就绪"
        has_action = bool(
            stats.dispatched_count or stats.repaired_count or stats.chests_claimed
        )
        return (
            CardBuilder(
                CITY_WAR_TARGET_CARD,
                module_id=CITY_WAR_MODULE_ID,
                updated_at=now_ms,
            )
            .latest(
                "success" if has_action else "info",
                summary,
                (
                    f"交战中 · 出征 {stats.dispatched_count} / 免费维修 {stats.repaired_count} / 宝箱 {stats.chests_claimed}"
                    if stats.war_active
                    else summary
                ),
            )
            .add_header_stat(
                "城战状态",
                "交战进行中" if stats.war_active else "筹备待命",
                color="green" if stats.war_active else "slate",
            )
            .set_raw_layout(
                {
                    "schemaVersion": 2,
                    "projection": {
                        "world": {
                            "cityWar": {
                                "known": True,
                                "data": {
                                    "phase": "active" if stats.war_active else "standby",
                                    "nextOpenAt": stats.next_wake_at_ms,
                                    "dispatchedCount": stats.dispatched_count,
                                    "repairedCount": stats.repaired_count,
                                    "chestsClaimed": stats.chests_claimed,
                                    "observedAtMs": stats.observed_at_ms,
                                    "fleets": [],
                                },
                            }
                        }
                    },
                }
            )
            .build()
        )


__all__ = [
    "CITY_WAR_IMPLEMENTED_CONFIG_PATHS",
    "CITY_WAR_MODULE_ID",
    "CITY_WAR_TARGET_CARD",
    "CITY_WAR_TASK_ID",
    "CityWarModule",
    "CityWarRunStats",
    "CityWarTask",
]
