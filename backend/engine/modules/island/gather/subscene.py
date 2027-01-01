"""基地主动补采子场景通用骨架（4 步零冲突导航、250ms MAD 齿轮判别、10s 低频轮询与故障隔离）。

职责边界（Ticket #62 / ADR-0009）：
1. 4 步确定性入口导航：
   ① 干净 HUD 点左侧原料栏 `(95, 340)` 开「资源储量」（校验标题 ROI `(300, 260, 600, 340)`）
   ② 点指定零冲突安全行「获取」开「获取途径」
   ③ 点第 1 行蓝色「前往」左中安全点 `(715, 768)` 居中目标设施（显式声明 `in_go_get_context=True` 豁免白色引导手）
   ④ 点居中设施 `(447, 865)` 弹双圆钮并仅点右圆钮进入子场景 + 正交进场验真（要求干净 HUD 未命中）
2. 第 0 秒即时自检与 250 ms MAD 双帧齿轮旋转判别：
   - 进场先做满仓短路检查，命中直接秒退；
   - 间隔 250 ms 抓两帧计算右下角齿轮区 `(730, 1455, 850, 1545)` 的 MAD：
     - `MAD >= 3.0` 判定记忆态已开启，严禁盲点反关停；
     - `MAD < 3.0` 仅安全点击一次 `(792, 1495)` 并复测双帧确认启动；
3. 可中断 50 ms 分片、每 `gather_poll_interval_s`（默认 10s）低频轮询与 `gather_max_dwell_s`（默认 300s）驻留上限；
4. 统一安全退出：任何终止原因统一点击左下角红返回 `(65, 1515)` + 按需点安全空白 `(560, 1545)` 关闭结算层，
   过干净 HUD 门禁后零点击复用干净帧调用 `refresh_basic_material_statuses_after_return` 按真实差额回写上下文；
5. 单模块局部降级 vs 全局安全熔断标准边界：
   - 导航锚点缺失但退回干净 HUD 或账号未解锁内置自动 -> 抛出 `GatherModuleDegradedError`（单模块本会话局部降级）；
   - 无法退回干净 HUD 或退出后干净 HUD 门禁失败 -> 原样穿透 `CircuitBreakerTrippedError`（全局安全熔断）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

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
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    WithdrawReason,
)
from backend.engine.core.fact_store import FACT_HUD_BASIC_MATERIALS
from backend.engine.modules.island._supply_helpers import (
    capture_frame,
    click_verified_modal_control,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
    sleep_preemptible,
)
from backend.engine.modules.island.gather.materials import (
    RESOURCE_STORAGE_CLOSE_X_PT,
    RESOURCE_STORAGE_OPEN_PT,
    RESOURCE_STORAGE_TITLE_ROI,
    RESOURCE_STORAGE_TITLE_TIGHT_ROI,
    build_basic_material_grid,
    build_resource_card_base_header_stats,
    ensure_basic_material_statuses,
    get_basic_material_statuses,
    read_and_sync_resource_storage_modal,
    refresh_basic_material_statuses_after_return,
    set_basic_material_statuses,
)
from backend.engine.pipeline_types import BasicMaterialStatus, GatherSceneRun
from backend.engine.safety_runtime import CircuitBreakerTrippedError
from backend.vision.calibration import crop_ref
from backend.vision.hud_gate import (
    CONGRATS_SAFE_BLANK_PT,
    MODAL_FOOTER_ROI,
    MODAL_HEADER_ROI,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 基准 894×1674 坐标系下的通用导航、齿轮检测与安全退出坐标/ROI（全量零命中 10 类硬黑名单）
# ---------------------------------------------------------------------------

GO_GET_TITLE_ROI: tuple[int, int, int, int] = (280, 560, 620, 670)
GO_GET_BTN_ROI: tuple[int, int, int, int] = (640, 710, 820, 830)
GO_GET_FIRST_ROW_PT: tuple[float, float] = (715.0, 768.0)
CENTERED_FACILITY_PT: tuple[float, float] = (447.0, 865.0)

GATHER_AUTO_GEAR_ROI: tuple[int, int, int, int] = (730, 1455, 850, 1545)
GATHER_AUTO_TOGGLE_PT: tuple[float, float] = (792.0, 1495.0)
DEFAULT_GATHER_ENTRY_STABILIZE_S: float = 0.4
GATHER_GEAR_SAMPLE_INTERVAL_S: float = 0.25
GATHER_GEAR_SPIN_MAD_THRESHOLD: float = 3.0
GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES: int = 3
GATHER_AUTO_CONSECUTIVE_FAILURES_KEY: str = "island.gather:_auto_consecutive_failures"

GATHER_SUBSCENE_RED_BACK_PT: tuple[float, float] = (65.0, 1515.0)
GATHER_SETTLEMENT_DISMISS_PT: tuple[float, float] = (
    CONGRATS_SAFE_BLANK_PT  # (560.0, 1545.0)
)
DEFAULT_GATHER_EXIT_SETTLE_S: float = 0.5
MAX_GATHER_SETTLEMENT_DISMISS_CLICKS: int = 3
DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD: float = (
    0.80  # 工厂后置低水位补采占比门槛（严格 < 80%）
)

DEFAULT_GATHER_STOP_REASON_LABELS: dict[str, str] = {
    "full": "满仓撤回",
    "target_met": "达标撤回",
    "oxygen_depleted": "耗氧撤回",
    "max_dwell_reached": "达驻留上限撤回",
    "preempted": "让权撤回",
    "auto_transient_retry": "自动偶发未就绪撤回",
}

GATHER_SETTLEMENT_KEYWORDS: tuple[str, ...] = (
    "恭喜",
    "获得",
    "点击空白区域",
    "点击任意区域",
    "点击空白处",
    "点击任意位置",
    "点击屏幕继续",
)


class GatherModuleDegradedError(RuntimeError):
    """可恢复的单子场景采集异常（已确认退回基地干净 HUD，交由编排器记入本会话单模块局部降级）。"""


@dataclass(frozen=True)
class GatherSubsceneNavSpec:
    """单个主动补采子场景的 4 步确定性入口规格。"""

    scene: Literal["拾荒", "钓鱼", "潜水"]
    config_key: str
    module_id: str
    materials: tuple[str, ...]
    storage_get_pt: tuple[float, float]
    facility_action_pt: tuple[float, float]
    storage_row_label: str = ""


# 三大主动补采子场景的实机零冲突标准入口规格（供 #63 拾荒/钓鱼 与 #64 潜水直接复用）
SALVAGE_NAV_SPEC = GatherSubsceneNavSpec(
    scene="拾荒",
    config_key="salvage",
    module_id="island.gather.salvage",
    materials=("木材", "塑料", "碎布"),
    storage_get_pt=(720.0, 724.0),  # 第 3 行木材「获取」左中安全点
    facility_action_pt=(525.0, 1010.0),  # 居中拾荒船右圆钮「拾荒」
    storage_row_label="row3_wood",
)

FISHING_NAV_SPEC = GatherSubsceneNavSpec(
    scene="钓鱼",
    config_key="fishing",
    module_id="island.gather.fishing",
    materials=("鱼",),
    storage_get_pt=(720.0, 444.0),  # 第 1 行鱼「获取」左中安全点
    facility_action_pt=(520.0, 1008.0),  # 居中钓鱼椅右圆钮「钓鱼」
    storage_row_label="row1_fish",
)

DIVING_NAV_SPEC = GatherSubsceneNavSpec(
    scene="潜水",
    config_key="diving",
    module_id="island.gather.diving",
    materials=("废金属", "玻璃", "海藻"),
    storage_get_pt=(
        718.0,
        1144.0,
    ),  # 第 6 行玻璃「获取」左中安全点（避开第 5/7 行付费黑名单）
    facility_action_pt=(523.0, 1005.0),  # 居中潜水船坞右圆钮「打捞」
    storage_row_label="row6_glass",
)


@dataclass(frozen=True)
class AutoToggleOutcome:
    """第 0 秒 250 ms MAD 双帧齿轮旋转判别与单次开启结果。"""

    enabled: bool
    clicked: bool
    initial_mad: float
    recheck_mad: float | None = None
    immediate_stop_reason: str | None = None
    last_frame: CapturedFrame | None = None
    confirm_mad: float | None = None
    recovery_reclicked: bool = False
    click_count: int = 0


@dataclass(frozen=True)
class GatherPollDecision:
    """单次低频轮询帧解析结论。"""

    should_stop: bool
    stop_reason: str = ""
    detail: str = ""


@dataclass(frozen=True)
class GatherSubsceneExecutionResult:
    """通用子场景完整执行结果（含进场、双帧自动判别、低频轮询、安全退出与零点击真实差额回写）。"""

    run: GatherSceneRun
    clean_hud_frame: CapturedFrame
    updated_statuses: dict[str, BasicMaterialStatus]
    real_gained: dict[str, int]
    auto_outcome: AutoToggleOutcome | None = None
    settlement_dismissed: bool = False


EntryVerifier = Callable[[Any, CapturedFrame], bool]
FullCheckCallback = Callable[[Any, CapturedFrame], str | None]
PollEvaluator = Callable[[Any, CapturedFrame, int], GatherPollDecision]


def _post_click_settle_s(ctx: TaskExecutionContext | CycleContext) -> float:
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.post_click_settle_s))
    return max(0.0, float(getattr(ctx, "post_click_settle_s", 0.0)))


def _click_with_tuning(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    resolved_settle = _post_click_settle_s(ctx) if settle_s is None else float(settle_s)
    safe_click(
        ctx,  # type: ignore[arg-type]
        x,
        y,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=resolved_settle,
    )


def _click_verified_with_tuning(
    ctx: TaskExecutionContext | CycleContext,
    frame: CapturedFrame,
    *,
    anchor_name: str,
    expected_pt: tuple[float, float] | None,
    panel_verified: bool,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> bool:
    resolved_settle = _post_click_settle_s(ctx) if settle_s is None else float(settle_s)
    return click_verified_modal_control(
        ctx,  # type: ignore[arg-type]
        frame,
        anchor_name=anchor_name,
        expected_pt=expected_pt,
        panel_verified=panel_verified,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=resolved_settle,
    )


def _sync_statuses_with_ledger(
    ctx: TaskExecutionContext | CycleContext,
    statuses: Mapping[str, BasicMaterialStatus],
) -> dict[str, BasicMaterialStatus]:
    out = dict(statuses)
    ledger = getattr(ctx, "ledger", None)
    if ledger is None or not out:
        return out
    ledger_stock = ledger.stock
    changed = False
    for m, st in list(out.items()):
        if m in ledger_stock:
            cur_qty = int(ledger_stock[m])
            cap_val = st.cap
            if cap_val is not None and cap_val > 0:
                now_full = cur_qty >= cap_val
                now_ratio = min(1.0, max(0.0, cur_qty / float(cap_val)))
            elif st.owned is not None and cur_qty < st.owned:
                now_full = False
                now_ratio = st.ratio
            else:
                now_full = st.is_full and ledger.is_raw_item_full(m)
                now_ratio = st.ratio
            if cur_qty != st.owned or now_full != st.is_full:
                out[m] = replace(st, owned=cur_qty, ratio=now_ratio, is_full=now_full)
                changed = True
    if changed:
        set_basic_material_statuses(
            ctx, out, producer_task_id="island.gather.ledger_sync"
        )
    return out


def _are_spec_materials_full(
    spec: GatherSubsceneNavSpec,
    statuses: Mapping[str, BasicMaterialStatus],
) -> bool:
    mat_statuses = [statuses[m] for m in spec.materials if m in statuses]
    return len(mat_statuses) == len(spec.materials) and all(
        st.is_full for st in mat_statuses
    )


def should_trigger_gather_for_spec(
    spec: GatherSubsceneNavSpec,
    statuses: Mapping[str, BasicMaterialStatus],
    *,
    trigger_ratio_threshold: float | None = None,
) -> tuple[bool, str]:
    """按子场景独立判定是否应进场补采，返回 `(should_run, skip_reason)`（ADR-0024）。

    规则：
    1. 负责的基础原料全部满仓 -> `(False, "warehouse_full")`；
    2. `trigger_ratio_threshold is None`（未开启占比门槛）-> 未全满仓即触发 `(True, "")`；
    3. 开启占比门槛（如 `0.80`）时，仅当负责的任一基础原料满足精确有理数比值 `owned / cap < threshold`
       才触发进场；若某原料上限 `cap` 与 `ratio` 均未知且未见满仓红条，则保守允许进场由子场景满仓短路兜底；
       全部负责原料均 `>= threshold`（或满仓）时返回 `(False, "above_threshold")`。
    """
    if _are_spec_materials_full(spec, statuses):
        return False, "warehouse_full"
    if trigger_ratio_threshold is None or float(trigger_ratio_threshold) <= 0.0:
        return True, ""

    threshold_frac = Fraction(str(float(trigger_ratio_threshold)))
    for mat in spec.materials:
        st = statuses.get(mat)
        if st is None:
            return True, ""
        if st.is_full:
            continue
        if st.owned is not None and st.cap is not None and st.cap > 0:
            if Fraction(int(st.owned), int(st.cap)) < threshold_frac:
                return True, ""
            continue
        if st.ratio is not None:
            if Fraction(str(round(float(st.ratio), 6))) < threshold_frac:
                return True, ""
            continue
        # 未知精确上限且未命中满仓红条：保守允许进场，由子场景第 0 秒满仓短路兜底
        return True, ""
    return False, "above_threshold"


@dataclass(frozen=True)
class GatherSubsceneCallbacks:
    """单个主动补采子场景的进场验真、满仓短路与低频轮询回调集合。"""

    verify_entry: EntryVerifier
    poll_evaluator: PollEvaluator
    initial_full_check: FullCheckCallback | None = None
    post_retry_full_check: FullCheckCallback | None = None


def compute_roi_mad(
    frame_a_bgr: np.ndarray,
    frame_b_bgr: np.ndarray,
    roi: tuple[int, int, int, int] = GATHER_AUTO_GEAR_ROI,
) -> float:
    """计算两帧基准 894×1674 画布指定 ROI 区域的平均绝对像素差（MAD）。"""
    roi_a = crop_ref(frame_a_bgr, *roi)
    roi_b = crop_ref(frame_b_bgr, *roi)
    if roi_a.size == 0 or roi_b.size == 0:
        return 0.0
    if roi_a.shape != roi_b.shape:
        return 255.0
    return float(np.mean(np.abs(roi_a.astype(np.int16) - roi_b.astype(np.int16))))


def measure_auto_gear_mad(
    ctx: CycleContext,
    *,
    first_frame: CapturedFrame | None = None,
    interval_s: float = GATHER_GEAR_SAMPLE_INTERVAL_S,
    roi: tuple[int, int, int, int] = GATHER_AUTO_GEAR_ROI,
) -> tuple[float, CapturedFrame, CapturedFrame]:
    """间隔 `interval_s`（默认 250 ms，可中断 50 ms 分片）双帧采样右下角齿轮区并计算 MAD。"""
    f1 = first_frame if first_frame is not None else capture_frame(ctx)
    sleep_interruptible(ctx, max(0.0, float(interval_s)))
    f2 = capture_frame(ctx)
    mad = compute_roi_mad(f1.frame_bgr, f2.frame_bgr, roi)
    return mad, f1, f2


async def _recover_to_clean_hud_or_trip(
    ctx: CycleContext,
    *,
    spec: GatherSubsceneNavSpec,
    stage: str,
    reason: str,
    in_go_get_context: bool = True,
) -> None:
    """导航异常时尝试收敛回基地干净 HUD：成功则抛单模块局部降级，失败则原样穿透全局安全熔断。"""
    if ctx.safety is not None:
        hud_ok, breaker = await ctx.safety.resolve_connectivity_and_hud(
            desired_config=ctx.desired_config,
            in_go_get_context=in_go_get_context,
            stage=stage,
        )
        if not hud_ok:
            raise CircuitBreakerTrippedError(
                breaker,
                f"主动补采子场景（{spec.scene}）导航异常后无法退回干净 HUD，触发全局安全熔断：{reason}",
            )
    raise GatherModuleDegradedError(
        f"{spec.scene} 导航异常已安全退回基地干净 HUD，本会话局部降级：{reason}"
    )


async def navigate_to_gather_subscene(
    ctx: CycleContext,
    spec: GatherSubsceneNavSpec,
    *,
    verify_entry: EntryVerifier,
) -> CapturedFrame:
    """执行 4 步零冲突确定性入口导航 + 正交进场锚点验真，返回进场首帧。

    若任意步骤锚点缺失或未离开干净 HUD：先收敛回退至基地干净 HUD，
    退回成功则抛出 `GatherModuleDegradedError`（单模块局部降级），无法退回则穿透 `CircuitBreakerTrippedError`。
    """
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)

    # Step 1: 干净 HUD 点左侧原料栏 (95, 340) 打开「资源储量」并校验标题
    safe_click(
        ctx,
        RESOURCE_STORAGE_OPEN_PT[0],
        RESOURCE_STORAGE_OPEN_PT[1],
        label=f"gather:{spec.config_key}:open_resource_storage",
        safe_radius_px=4.0,
    )
    storage_frame = capture_frame(ctx)
    storage_title_lines = ocr_roi(
        ctx,
        storage_frame,
        RESOURCE_STORAGE_TITLE_ROI,
        roi_name="resource_storage_title",
    )
    storage_title_text = "".join(line.text.strip() for line in storage_title_lines)
    if "资源储量" not in storage_title_text:
        await _recover_to_clean_hud_or_trip(
            ctx,
            spec=spec,
            stage=f"stage3_nav_recover_{spec.config_key}_step1",
            reason="点击原料栏后未识别到「资源储量」标题",
            in_go_get_context=False,
        )

    # Step 2: 点击指定零冲突安全行「获取」打开「获取途径」弹窗
    safe_click(
        ctx,
        spec.storage_get_pt[0],
        spec.storage_get_pt[1],
        label=f"gather:{spec.config_key}:click_storage_get:{spec.storage_row_label or spec.config_key}",
        safe_radius_px=4.0,
    )
    go_get_frame = capture_frame(ctx)
    go_get_title = "".join(
        line.text.strip()
        for line in ocr_roi(
            ctx, go_get_frame, GO_GET_TITLE_ROI, roi_name="go_get_modal_title"
        )
    )
    go_get_btn_text = "".join(
        line.text.strip()
        for line in ocr_roi(ctx, go_get_frame, GO_GET_BTN_ROI, roi_name="go_get_btn")
    )
    if (
        ("获取途径" not in go_get_title)
        and ("前往" not in go_get_btn_text)
        and ("前往" not in go_get_title)
    ):
        # 若仍停留在「资源储量」弹窗，先签发锚点证明安全关闭右上角 × 再复核干净 HUD
        still_storage_title = "".join(
            line.text.strip()
            for line in ocr_roi(
                ctx,
                go_get_frame,
                RESOURCE_STORAGE_TITLE_ROI,
                roi_name="resource_storage_title",
            )
        )
        if "资源储量" in still_storage_title:
            click_verified_modal_control(
                ctx,
                go_get_frame,
                anchor_name="resource_storage_close_x",
                expected_pt=RESOURCE_STORAGE_CLOSE_X_PT,
                panel_verified=True,
                label=f"gather:{spec.config_key}:recover_close_resource_storage",
                safe_radius_px=4.0,
            )
        await _recover_to_clean_hud_or_trip(
            ctx,
            spec=spec,
            stage=f"stage3_nav_recover_{spec.config_key}_step2",
            reason="点击安全行「获取」后未识别到「获取途径」或「前往」锚点",
            in_go_get_context=False,
        )

    # Step 3: 点击第 1 行蓝色「前往」左中安全点 (715, 768) 居中目标设施（显式声明 in_go_get_context=True 豁免白手）
    safe_click(
        ctx,
        GO_GET_FIRST_ROW_PT[0],
        GO_GET_FIRST_ROW_PT[1],
        label=f"gather:{spec.config_key}:click_go_get",
        safe_radius_px=4.0,
    )
    centered_frame = capture_frame(ctx)
    if ctx.safety is not None:
        # 显式经由 HudGate 强制引导检测并传入 in_go_get_context=True 豁免合法白色引导手；
        # 若检测到未豁免的强制引导告警，按标准路径退回干净 HUD 局部降级或触发全局熔断。
        tutorial_reason = ctx.safety.hud_gate.detect_forced_tutorial(
            centered_frame, in_go_get_context=True
        )
        if tutorial_reason is not None:
            await _recover_to_clean_hud_or_trip(
                ctx,
                spec=spec,
                stage=f"stage3_nav_recover_{spec.config_key}_step3",
                reason=f"前往居中后检测到未豁免强制引导：{tutorial_reason}",
                in_go_get_context=True,
            )

    # Step 4: 点居中设施 (447, 865) 弹双圆钮，再仅点右圆钮进入子场景（严禁触碰左圆钮「升级」）
    safe_click(
        ctx,
        CENTERED_FACILITY_PT[0],
        CENTERED_FACILITY_PT[1],
        label=f"gather:{spec.config_key}:click_centered_facility",
        safe_radius_px=4.0,
    )
    safe_click(
        ctx,
        spec.facility_action_pt[0],
        spec.facility_action_pt[1],
        label=f"gather:{spec.config_key}:enter_subscene_right_btn",
        safe_radius_px=4.0,
    )

    entry_frame = capture_frame(ctx)
    hud_check = ports.vision.check_clean_hud(entry_frame.frame_bgr)
    if hud_check.is_clean_hud or not verify_entry(ctx, entry_frame):
        await _recover_to_clean_hud_or_trip(
            ctx,
            spec=spec,
            stage=f"stage3_nav_recover_{spec.config_key}_step4",
            reason="点击居中设施右圆钮后未命中子场景正交进场锚点",
            in_go_get_context=True,
        )

    return entry_frame


def _get_verified_auto_gather_scenes(
    ctx: TaskExecutionContext | CycleContext,
) -> set[str]:
    """读取当前角色已验证具备内置自动的子场景集合（优先读内存态，缺失键且有 store 时懒补水）。"""
    rt = getattr(ctx, "runtime_state", None)
    raw_scenes: Any = None
    has_key = isinstance(rt, Mapping) and "verifiedAutoGatherScenes" in rt
    if has_key:
        raw_scenes = rt.get("verifiedAutoGatherScenes")
    else:
        sink = getattr(ctx, "sink", None)
        store = getattr(sink, "store", None) if sink is not None else None
        if store is not None and hasattr(store, "get_real_engine_runtime_state"):
            loaded = store.get_real_engine_runtime_state(ctx.account_id)
            raw_scenes = loaded.get("verifiedAutoGatherScenes", ())
            rt_copy = dict(rt) if isinstance(rt, Mapping) else {}
            rt_copy["verifiedAutoGatherScenes"] = list(raw_scenes or ())
            ctx.runtime_state = rt_copy
            legacy = (
                ctx.as_legacy_cycle_context()
                if hasattr(ctx, "as_legacy_cycle_context")
                else None
            )
            if legacy is not None:
                legacy.runtime_state = dict(rt_copy)
    if raw_scenes is None or isinstance(raw_scenes, (str, bytes)):
        return set()
    return {str(item or "").strip() for item in raw_scenes if str(item or "").strip()}


async def _mark_scene_auto_verified(
    ctx: TaskExecutionContext | CycleContext,
    config_key: str,
) -> list[str]:
    """幂等将已确认齿轮运转的子场景写入 SQLite 与会话运行态 `verifiedAutoGatherScenes`。"""
    clean_key = str(config_key or "").strip()
    if not clean_key:
        return []
    existing = _get_verified_auto_gather_scenes(ctx)
    if clean_key in existing:
        return sorted(existing)
    sink = getattr(ctx, "sink", None)
    if sink is not None and hasattr(sink, "update_runtime_state"):
        saved_rt = await sink.update_runtime_state(
            ctx.account_id,
            now_ms=ctx.now_ms(),
            add_verified_auto_gather_scenes=(clean_key,),
        )
        ctx.runtime_state = dict(saved_rt)
    else:
        rt_copy = dict(ctx.runtime_state or {})
        rt_copy["verifiedAutoGatherScenes"] = sorted({*existing, clean_key})
        ctx.runtime_state = rt_copy
    legacy = (
        ctx.as_legacy_cycle_context()
        if hasattr(ctx, "as_legacy_cycle_context")
        else None
    )
    if legacy is not None:
        legacy.runtime_state = dict(ctx.runtime_state)
    return list(ctx.runtime_state.get("verifiedAutoGatherScenes") or ())


def _get_scene_auto_failures_map(
    ctx: TaskExecutionContext | CycleContext,
) -> dict[str, int]:
    raw = ctx.get_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY)
    if isinstance(raw, dict):
        return raw
    fresh: dict[str, int] = {}
    ctx.set_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY, fresh)
    return fresh


def _increment_scene_auto_failures(
    ctx: TaskExecutionContext | CycleContext,
    config_key: str,
) -> int:
    clean_key = str(config_key or "").strip()
    failures_map = _get_scene_auto_failures_map(ctx)
    next_val = int(failures_map.get(clean_key, 0)) + 1
    failures_map[clean_key] = next_val
    return next_val


def _reset_scene_auto_failures(
    ctx: TaskExecutionContext | CycleContext,
    config_key: str,
) -> None:
    clean_key = str(config_key or "").strip()
    raw = ctx.get_output(GATHER_AUTO_CONSECUTIVE_FAILURES_KEY)
    if isinstance(raw, dict):
        raw[clean_key] = 0


def ensure_subscene_auto_enabled(
    ctx: TaskExecutionContext | CycleContext,
    spec: GatherSubsceneNavSpec,
    *,
    entry_frame: CapturedFrame,
    post_retry_full_check: FullCheckCallback | None = None,
    mad_threshold: float = GATHER_GEAR_SPIN_MAD_THRESHOLD,
    sample_interval_s: float = GATHER_GEAR_SAMPLE_INTERVAL_S,
    confirm_double_window: bool | None = None,
    allow_recovery_reclick: bool = False,
) -> AutoToggleOutcome:
    """第 0 秒 250 ms MAD 双帧齿轮判别：MAD >= 3.0 禁止盲点；双窗确认静止后点一次复测，已验证自动场景允许补点 1 次防留在关闭态。"""
    ports = require_ports(ctx)  # type: ignore[arg-type]
    is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))
    use_double_window = (
        is_live_clock if confirm_double_window is None else bool(confirm_double_window)
    )

    mad1, _f1, f2 = measure_auto_gear_mad(
        ctx,  # type: ignore[arg-type]
        first_frame=entry_frame,
        interval_s=sample_interval_s,
    )
    if mad1 >= mad_threshold:
        return AutoToggleOutcome(
            enabled=True,
            clicked=False,
            initial_mad=mad1,
            recheck_mad=None,
            last_frame=f2,
            click_count=0,
        )

    confirm_mad: float | None = None
    if use_double_window:
        confirm_mad, _fc1, fc2 = measure_auto_gear_mad(
            ctx,  # type: ignore[arg-type]
            first_frame=f2,
            interval_s=sample_interval_s,
        )
        if confirm_mad >= mad_threshold:
            return AutoToggleOutcome(
                enabled=True,
                clicked=False,
                initial_mad=mad1,
                recheck_mad=None,
                last_frame=fc2,
                confirm_mad=confirm_mad,
                click_count=0,
            )

    _click_with_tuning(
        ctx,
        GATHER_AUTO_TOGGLE_PT[0],
        GATHER_AUTO_TOGGLE_PT[1],
        label=f"gather:{spec.config_key}:enable_auto",
        safe_radius_px=4.0,
    )
    mad2, _f3, f4 = measure_auto_gear_mad(
        ctx,  # type: ignore[arg-type]
        first_frame=None,
        interval_s=sample_interval_s,
    )
    if mad2 >= mad_threshold:
        return AutoToggleOutcome(
            enabled=True,
            clicked=True,
            initial_mad=mad1,
            recheck_mad=mad2,
            last_frame=f4,
            confirm_mad=confirm_mad,
            click_count=1,
        )

    if post_retry_full_check is not None:
        stop_reason = post_retry_full_check(ctx, f4)
        if stop_reason:
            return AutoToggleOutcome(
                enabled=False,
                clicked=True,
                initial_mad=mad1,
                recheck_mad=mad2,
                immediate_stop_reason=stop_reason,
                last_frame=f4,
                confirm_mad=confirm_mad,
                click_count=1,
            )

    if allow_recovery_reclick:
        _click_with_tuning(
            ctx,
            GATHER_AUTO_TOGGLE_PT[0],
            GATHER_AUTO_TOGGLE_PT[1],
            label=f"gather:{spec.config_key}:enable_auto_recovery",
            safe_radius_px=4.0,
        )
        mad3, _f5, f6 = measure_auto_gear_mad(
            ctx,  # type: ignore[arg-type]
            first_frame=None,
            interval_s=sample_interval_s,
        )
        if mad3 >= mad_threshold:
            return AutoToggleOutcome(
                enabled=True,
                clicked=True,
                initial_mad=mad1,
                recheck_mad=mad3,
                last_frame=f6,
                confirm_mad=confirm_mad,
                recovery_reclicked=True,
                click_count=2,
            )
        if post_retry_full_check is not None:
            stop_reason_after_recovery = post_retry_full_check(ctx, f6)
            if stop_reason_after_recovery:
                return AutoToggleOutcome(
                    enabled=False,
                    clicked=True,
                    initial_mad=mad1,
                    recheck_mad=mad3,
                    immediate_stop_reason=stop_reason_after_recovery,
                    last_frame=f6,
                    confirm_mad=confirm_mad,
                    recovery_reclicked=True,
                    click_count=2,
                )
        return AutoToggleOutcome(
            enabled=False,
            clicked=True,
            initial_mad=mad1,
            recheck_mad=mad3,
            immediate_stop_reason=None,
            last_frame=f6,
            confirm_mad=confirm_mad,
            recovery_reclicked=True,
            click_count=2,
        )

    return AutoToggleOutcome(
        enabled=False,
        clicked=True,
        initial_mad=mad1,
        recheck_mad=mad2,
        immediate_stop_reason=None,
        last_frame=f4,
        confirm_mad=confirm_mad,
        click_count=1,
    )


def _matches_gather_settlement_overlay(ctx: Any, frame: CapturedFrame) -> bool:
    """判定当前帧是否停留在主动补采退出后的「恭喜获得 / 点击空白区域」结算遮罩。"""
    header_txt = "".join(
        line.text.strip()
        for line in ocr_roi(ctx, frame, MODAL_HEADER_ROI, roi_name="modal_header")
    )
    footer_txt = "".join(
        line.text.strip()
        for line in ocr_roi(ctx, frame, MODAL_FOOTER_ROI, roi_name="modal_footer")
    )
    combined = f"{header_txt} {footer_txt}"
    return any(kw in combined for kw in GATHER_SETTLEMENT_KEYWORDS)


def _poll_and_dismiss_gather_settlement(
    ctx: Any,
    *,
    config_key: str,
    click_fn: Callable[..., Any],
    exit_settle_s: float,
    max_dismiss_clicks: int = MAX_GATHER_SETTLEMENT_DISMISS_CLICKS,
) -> tuple[CapturedFrame, bool]:
    """红返回后轮询等待回到干净主界面；若命中结算遮罩则最多补点 `max_dismiss_clicks` 次安全空白。

    实机上「恭喜获得 / 点击空白区域」动画尚未播完时，首击安全空白可能仅快进动画而未关闭遮罩，
    因此点击后需复验是否回到干净 HUD；若仍命中结算层关键词则继续补点，避免退出后遗留遮罩触发内核降级。
    """
    ports = require_ports(ctx)
    is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))
    max_exit_polls = 10 if is_live_clock else 1
    settle_checks = 5 if is_live_clock else 1
    settlement_dismissed = False
    dismiss_clicks = 0
    last_frame: CapturedFrame | None = None

    for poll_idx in range(max_exit_polls):
        if poll_idx > 0:
            sleep_interruptible(ctx, 0.40)
        frame = capture_frame(ctx)
        last_frame = frame
        if ports.vision.check_clean_hud(frame.frame_bgr).is_clean_hud:
            return frame, settlement_dismissed

        if not _matches_gather_settlement_overlay(ctx, frame):
            continue

        while dismiss_clicks < max_dismiss_clicks:
            click_fn(
                ctx,
                GATHER_SETTLEMENT_DISMISS_PT[0],
                GATHER_SETTLEMENT_DISMISS_PT[1],
                label=f"gather:{config_key}:dismiss_settlement",
                safe_radius_px=4.0,
                settle_s=exit_settle_s,
            )
            settlement_dismissed = True
            dismiss_clicks += 1

            chk_f: CapturedFrame | None = None
            for w_idx in range(settle_checks):
                if w_idx > 0:
                    sleep_interruptible(ctx, 0.25)
                chk_f = capture_frame(ctx)
                last_frame = chk_f
                if ports.vision.check_clean_hud(chk_f.frame_bgr).is_clean_hud:
                    return chk_f, settlement_dismissed

            if chk_f is None or not _matches_gather_settlement_overlay(ctx, chk_f):
                break

        if dismiss_clicks >= max_dismiss_clicks or not is_live_clock:
            break

    assert last_frame is not None
    return last_frame, settlement_dismissed


async def exit_gather_subscene_to_clean_hud(
    ctx: CycleContext,
    spec: GatherSubsceneNavSpec,
    *,
    exit_settle_s: float = 0.5,
    in_go_get_context: bool = False,
) -> tuple[CapturedFrame, bool]:
    """统一点击左下红返回 `(65, 1515)` + 按需点 `(560, 1545)` 关闭结算层 + 干净 HUD 门禁核验。

    返回 `(clean_hud_frame, settlement_dismissed)`；若干净 HUD 门禁失败，原样穿透 `CircuitBreakerTrippedError`。
    """
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)

    safe_click(
        ctx,
        GATHER_SUBSCENE_RED_BACK_PT[0],
        GATHER_SUBSCENE_RED_BACK_PT[1],
        label=f"gather:{spec.config_key}:exit_red_back",
        safe_radius_px=4.0,
        settle_s=exit_settle_s,
    )

    post_back_frame, settlement_dismissed = _poll_and_dismiss_gather_settlement(
        ctx,
        config_key=spec.config_key,
        click_fn=safe_click,
        exit_settle_s=exit_settle_s,
    )

    clean_hud_frame: CapturedFrame
    if ctx.verify_hud_on_gather_return and ctx.safety is not None:
        hud_ok, breaker = await ctx.safety.resolve_connectivity_and_hud(
            desired_config=ctx.desired_config,
            in_go_get_context=in_go_get_context,
            stage=f"stage3_return_{spec.config_key}",
        )
        if not hud_ok:
            raise CircuitBreakerTrippedError(
                breaker,
                f"主动补采子场景（{spec.scene}）退出后返基地干净 HUD 门禁失败，触发全局安全熔断",
            )
        clean_hud_frame = (
            ctx.safety.last_clean_hud_frame
            if ctx.safety.last_clean_hud_frame is not None
            else post_back_frame
        )
    else:
        if (
            settlement_dismissed
            and not ports.vision.check_clean_hud(post_back_frame.frame_bgr).is_clean_hud
        ):
            clean_hud_frame = capture_frame(ctx)
        else:
            clean_hud_frame = post_back_frame

    return clean_hud_frame, settlement_dismissed


async def run_gather_subscene(
    ctx: CycleContext,
    spec: GatherSubsceneNavSpec,
    *,
    verify_entry: EntryVerifier,
    poll_evaluator: PollEvaluator,
    initial_full_check: FullCheckCallback | None = None,
    post_retry_full_check: FullCheckCallback | None = None,
    exit_settle_s: float = 0.5,
    enable_soft_preempt: bool = False,
) -> GatherSubsceneExecutionResult:
    """一站式执行主动补采子场景：4 步导航 -> 第 0 秒满仓/齿轮判别 -> 10s 低频轮询(300s 上限) -> 安全退出 + 零点击差额复采。"""
    raise_if_interrupted(ctx)
    ports = require_ports(ctx)

    cur_statuses = get_basic_material_statuses(ctx)
    before_owned: dict[str, int | None] = {
        mat_name: st.owned for mat_name, st in cur_statuses.items()
    }
    ledger_stock = (
        getattr(ctx.ledger, "stock", {})
        if getattr(ctx, "ledger", None) is not None
        else {}
    )
    for mat_name in spec.materials:
        if mat_name not in before_owned and mat_name in ledger_stock:
            before_owned[mat_name] = int(ledger_stock[mat_name])

    # 1. 4 步确定性入口导航 + 正交进场验真
    entry_frame = await navigate_to_gather_subscene(
        ctx, spec, verify_entry=verify_entry
    )

    # 2. 第 0 秒即时满仓短路检查
    auto_outcome: AutoToggleOutcome | None = None
    auto_enabled = False
    polls_executed = 0
    stop_reason = ""

    if initial_full_check is not None:
        immediate_reason = initial_full_check(ctx, entry_frame)
        if immediate_reason:
            stop_reason = immediate_reason

    # 3. 第 0 秒 250 ms MAD 双帧齿轮旋转判别（实机活跃时钟先稳定 0.4s 并重截首帧，ADR-0026）
    if not stop_reason:
        is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))
        auto_entry_frame = entry_frame
        if is_live_clock and DEFAULT_GATHER_ENTRY_STABILIZE_S > 0.0:
            sleep_interruptible(ctx, DEFAULT_GATHER_ENTRY_STABILIZE_S)
            auto_entry_frame = capture_frame(ctx)
        auto_outcome = ensure_subscene_auto_enabled(
            ctx,
            spec,
            entry_frame=auto_entry_frame,
            post_retry_full_check=post_retry_full_check,
        )
        if auto_outcome.immediate_stop_reason:
            stop_reason = auto_outcome.immediate_stop_reason
        elif not auto_outcome.enabled:
            # 账号未解锁内置自动或开关未响应：按标准安全退出回到干净 HUD 后抛出单模块局部降级
            clean_frame, _dismissed = await exit_gather_subscene_to_clean_hud(
                ctx, spec, exit_settle_s=exit_settle_s
            )
            refresh_basic_material_statuses_after_return(
                ctx,
                clean_frame,
                target_materials=spec.materials,
                before_owned=before_owned,
            )
            recheck_val = (
                auto_outcome.recheck_mad
                if auto_outcome.recheck_mad is not None
                else auto_outcome.initial_mad
            )
            raise GatherModuleDegradedError(
                f"{spec.scene} 未检测到内置自动齿轮运转（复测 MAD={recheck_val:.2f} < "
                f"{GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），已安全退回干净 HUD 并本会话局部降级"
            )
        else:
            auto_enabled = True
            # 完成 4 步进场并开启「自动」后打点 15s 最小驻留防抖窗起点（P0 强时效事件永远豁免）
            if enable_soft_preempt:
                ctx.mark_dwell_started()

    # 4. 每 gather_poll_interval_s (默认 10s) 截 1 帧低频轮询（50 ms 可中断/可软抢占分片，上限 gather_max_dwell_s=300s）
    if not stop_reason:
        poll_interval_s = max(0.0, float(ctx.gather_poll_interval_s))
        max_dwell_s = max(0.0, float(ctx.gather_max_dwell_s))
        dwell_start_s = ports.clock.monotonic()

        while True:
            if enable_soft_preempt and ctx.should_preempt():
                stop_reason = "preempted"
                break

            elapsed_s = ports.clock.monotonic() - dwell_start_s
            remaining_s = max_dwell_s - elapsed_s
            if remaining_s <= 1e-6:
                stop_reason = "max_dwell_reached"
                break

            wait_s = min(poll_interval_s, remaining_s) if poll_interval_s > 0.0 else 0.0
            if enable_soft_preempt:
                if sleep_preemptible(ctx, wait_s, slice_s=0.05):
                    stop_reason = "preempted"
                    break
            else:
                sleep_interruptible(ctx, wait_s)
            poll_frame = capture_frame(ctx)
            polls_executed += 1

            decision = poll_evaluator(ctx, poll_frame, polls_executed)
            if decision.should_stop:
                stop_reason = decision.stop_reason or "full"
                break

            if (ports.clock.monotonic() - dwell_start_s) >= (max_dwell_s - 1e-6):
                stop_reason = "max_dwell_reached"
                break

    # 5. 统一左下红返回 + 按需关闭结算层 + 干净 HUD 门禁核验（失败穿透全局安全熔断）
    clean_hud_frame, settlement_dismissed = await exit_gather_subscene_to_clean_hud(
        ctx, spec, exit_settle_s=exit_settle_s
    )

    # 6. 零点击复用干净 HUD 帧重采主界面 7 行真实库存并按 入库后 - 进场前 回写
    updated_statuses, real_gained = refresh_basic_material_statuses_after_return(
        ctx,
        clean_hud_frame,
        target_materials=spec.materials,
        before_owned=before_owned,
    )

    run_record = GatherSceneRun(
        scene=spec.scene,
        config_key=spec.config_key,
        materials=spec.materials,
        triggered=True,
        entered=True,
        auto_enabled=auto_enabled,
        stop_reason=stop_reason,
        polls_executed=polls_executed,
        gained=dict(real_gained),
        hud_gate_passed_on_return=True,
    )
    prev_runs = (
        ctx.get_output("island.gather:_scene_runs")
        if hasattr(ctx, "get_output")
        else None
    )
    runs_tuple = tuple(prev_runs) if isinstance(prev_runs, (list, tuple)) else ()
    ctx.set_output("island.gather:_scene_runs", (*runs_tuple, run_record))
    prev_scenes = (
        ctx.get_output("island.gather:_scenes_entered")
        if hasattr(ctx, "get_output")
        else None
    )
    scenes_list = list(prev_scenes) if isinstance(prev_scenes, (list, tuple)) else []
    if spec.scene not in scenes_list:
        scenes_list.append(spec.scene)
    ctx.set_output("island.gather:_scenes_entered", tuple(scenes_list))

    return GatherSubsceneExecutionResult(
        run=run_record,
        clean_hud_frame=clean_hud_frame,
        updated_statuses=updated_statuses,
        real_gained=real_gained,
        auto_outcome=auto_outcome,
        settlement_dismissed=settlement_dismissed,
    )


async def _navigate_for_unit_entry(
    ctx: TaskExecutionContext,
    spec: GatherSubsceneNavSpec,
    *,
    verify_entry: EntryVerifier,
    trigger_ratio_threshold: float | None = None,
    verified_statuses_out: dict[str, BasicMaterialStatus] | None = None,
) -> tuple[CapturedFrame | None, str, str]:
    """ADR-0011 4 步零冲突导航 + 正交进场验真（不内部消化异常，失败直接返回原因供执行器直转 withdraw + 降级）。

    Step 1 验真「资源储量」标题后零额外点击顺手读取弹窗内 7 行清晰 `owned/cap` 同步全局水位并复核触发门槛；
    若高清真值确认全部 `>= threshold` 或满仓，直接关闭弹窗返回 `(None, "", skip_reason)`，避免误进子场景。
    """
    raise_if_interrupted(ctx)  # type: ignore[arg-type]
    ports = require_ports(ctx)  # type: ignore[arg-type]

    is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))

    # Step 1: 干净 HUD 点左侧原料栏 (95, 340) 打开「资源储量」并校验标题
    _click_with_tuning(
        ctx,
        RESOURCE_STORAGE_OPEN_PT[0],
        RESOURCE_STORAGE_OPEN_PT[1],
        label=f"gather:{spec.config_key}:open_resource_storage",
        safe_radius_px=4.0,
    )

    def _read_storage_title(f: CapturedFrame) -> str:
        txt = "".join(
            line.text.strip()
            for line in ocr_roi(
                ctx,  # type: ignore[arg-type]
                f,
                RESOURCE_STORAGE_TITLE_ROI,
                roi_name="resource_storage_title",
            )
        )
        if "资源储量" in txt or not is_live_clock:
            return txt
        # 全服广播横幅（如「恭喜...成功占领万吨货轮」）偶发压在标题 ROI 下沿，用收紧 ROI 避开横幅复检
        tight_txt = "".join(
            line.text.strip()
            for line in ocr_roi(
                ctx,  # type: ignore[arg-type]
                f,
                RESOURCE_STORAGE_TITLE_TIGHT_ROI,
                roi_name="resource_storage_title",
            )
        )
        return tight_txt if "资源储量" in tight_txt else txt

    storage_frame = capture_frame(ctx)  # type: ignore[arg-type]
    storage_title_text = _read_storage_title(storage_frame)
    if "资源储量" not in storage_title_text and is_live_clock:
        # 真机弹窗展开耗时 ~0.3~0.6s（或临时全服广播横幅遮挡），轮询等待；若仍停在干净 HUD（首击被前序关闭动画吞掉），补点 1 次原料栏
        for _wait_s1 in range(6):
            sleep_interruptible(ctx, 0.35)  # type: ignore[arg-type]
            storage_frame = capture_frame(ctx)  # type: ignore[arg-type]
            storage_title_text = _read_storage_title(storage_frame)
            if "资源储量" in storage_title_text:
                break
        if (
            "资源储量" not in storage_title_text
            and ports.vision.check_clean_hud(storage_frame.frame_bgr).is_clean_hud
        ):
            _click_with_tuning(
                ctx,
                RESOURCE_STORAGE_OPEN_PT[0],
                RESOURCE_STORAGE_OPEN_PT[1],
                label=f"gather:{spec.config_key}:open_resource_storage_retry",
                safe_radius_px=4.0,
            )
            for _wait_s1_r in range(6):
                storage_frame = capture_frame(ctx)  # type: ignore[arg-type]
                storage_title_text = _read_storage_title(storage_frame)
                if "资源储量" in storage_title_text:
                    break
                sleep_interruptible(ctx, 0.35)  # type: ignore[arg-type]
    if "资源储量" not in storage_title_text:
        return None, "点击原料栏后未识别到「资源储量」标题", ""

    # Step 1.5（零额外点击）：复用已打开的「资源储量」弹窗帧读取 7 行清晰 `owned/cap`，
    # 同步全局水位真值并复核 80% 门槛；若外侧半透明左栏误读丢首字而实际达标，直接关闭弹窗跳过进场。
    modal_statuses, modal_rows = read_and_sync_resource_storage_modal(
        ctx,
        storage_frame,
        producer_task_id=f"gather:{spec.config_key}:storage_verify",
    )
    if modal_rows and any(m in modal_rows for m in spec.materials):
        if verified_statuses_out is not None:
            verified_statuses_out.update(modal_statuses)
        should_enter_now, modal_skip_reason = should_trigger_gather_for_spec(
            spec,
            modal_statuses,
            trigger_ratio_threshold=trigger_ratio_threshold,
        )
        if not should_enter_now:
            closed_ok = _click_verified_with_tuning(
                ctx,
                storage_frame,
                anchor_name="resource_storage_close_x",
                expected_pt=RESOURCE_STORAGE_CLOSE_X_PT,
                panel_verified=True,
                label=f"gather:{spec.config_key}:close_storage_verified_skip",
                safe_radius_px=4.0,
            )
            if not closed_ok:
                return None, "资源储量弹窗复核达标但关闭右上角 × 验签失败", ""
            return None, "", modal_skip_reason

    # Step 2: 点击指定零冲突安全行「获取」打开「获取途径」弹窗
    _click_with_tuning(
        ctx,
        spec.storage_get_pt[0],
        spec.storage_get_pt[1],
        label=f"gather:{spec.config_key}:click_storage_get:{spec.storage_row_label or spec.config_key}",
        safe_radius_px=4.0,
    )
    go_get_frame = capture_frame(ctx)  # type: ignore[arg-type]
    go_get_title = "".join(
        line.text.strip()
        for line in ocr_roi(
            ctx,
            go_get_frame,
            GO_GET_TITLE_ROI,
            roi_name="go_get_modal_title",  # type: ignore[arg-type]
        )
    )
    go_get_btn_text = "".join(
        line.text.strip()
        for line in ocr_roi(
            ctx,
            go_get_frame,
            GO_GET_BTN_ROI,
            roi_name="go_get_btn",  # type: ignore[arg-type]
        )
    )
    if (
        ("获取途径" not in go_get_title)
        and ("前往" not in go_get_btn_text)
        and ("前往" not in go_get_title)
        and is_live_clock
    ):
        for _wait_s2 in range(4):
            sleep_interruptible(ctx, 0.25)  # type: ignore[arg-type]
            go_get_frame = capture_frame(ctx)  # type: ignore[arg-type]
            go_get_title = "".join(
                line.text.strip()
                for line in ocr_roi(
                    ctx,
                    go_get_frame,
                    GO_GET_TITLE_ROI,
                    roi_name="go_get_modal_title",  # type: ignore[arg-type]
                )
            )
            go_get_btn_text = "".join(
                line.text.strip()
                for line in ocr_roi(
                    ctx,
                    go_get_frame,
                    GO_GET_BTN_ROI,
                    roi_name="go_get_btn",  # type: ignore[arg-type]
                )
            )
            if (
                ("获取途径" in go_get_title)
                or ("前往" in go_get_btn_text)
                or ("前往" in go_get_title)
            ):
                break
    if (
        ("获取途径" not in go_get_title)
        and ("前往" not in go_get_btn_text)
        and ("前往" not in go_get_title)
    ):
        return None, "点击安全行「获取」后未识别到「获取途径」或「前往」锚点", ""

    # Step 3: 点击第 1 行蓝色「前往」左中安全点 (715, 768) 居中目标设施（显式豁免白色引导手）
    _click_with_tuning(
        ctx,
        GO_GET_FIRST_ROW_PT[0],
        GO_GET_FIRST_ROW_PT[1],
        label=f"gather:{spec.config_key}:click_go_get",
        safe_radius_px=4.0,
    )
    if is_live_clock:
        # 真机镜头从农田/工厂平滑飞往海湾设施需 0.6~1.0s，等待居中到位避免点击空气
        sleep_interruptible(ctx, 0.85)  # type: ignore[arg-type]
    centered_frame = capture_frame(ctx)  # type: ignore[arg-type]
    if ctx.safety is not None:
        tutorial_reason = ctx.safety.hud_gate.detect_forced_tutorial(
            centered_frame, in_go_get_context=True
        )
        if tutorial_reason is not None:
            return None, f"前往居中后检测到未豁免强制引导：{tutorial_reason}", ""

    # Step 4: 点居中设施 (447, 865) 弹双圆钮，再仅点右圆钮进入子场景（严禁触碰左圆钮「升级」）
    _click_with_tuning(
        ctx,
        CENTERED_FACILITY_PT[0],
        CENTERED_FACILITY_PT[1],
        label=f"gather:{spec.config_key}:click_centered_facility",
        safe_radius_px=4.0,
    )
    if is_live_clock:
        sleep_interruptible(ctx, 0.45)  # type: ignore[arg-type]
    _click_with_tuning(
        ctx,
        spec.facility_action_pt[0],
        spec.facility_action_pt[1],
        label=f"gather:{spec.config_key}:enter_subscene_right_btn",
        safe_radius_px=4.0,
    )

    entry_frame = capture_frame(ctx)  # type: ignore[arg-type]
    hud_check = ports.vision.check_clean_hud(entry_frame.frame_bgr)
    if hud_check.is_clean_hud or not verify_entry(ctx, entry_frame):
        if is_live_clock:
            # 潜水等子场景点击右圆钮后会先播放 2~4s 的 "LOADING..." 过场幕布，轮询等待至多 ~5.5s
            for _retry_wait in range(10):
                sleep_interruptible(ctx, 0.55)  # type: ignore[arg-type]
                entry_frame = capture_frame(ctx)  # type: ignore[arg-type]
                hud_check = ports.vision.check_clean_hud(entry_frame.frame_bgr)
                if not hud_check.is_clean_hud and verify_entry(ctx, entry_frame):
                    return entry_frame, "", ""
        return None, "点击居中设施右圆钮后未命中子场景正交进场锚点", ""

    return entry_frame, "", ""


class ActiveGatherTaskUnit(BaseAutonomousTask):
    """三大主动补采子场景统一自治任务单元（ADR-0011 导航与 250ms MAD + ADR-0014 六阶段门禁）。"""

    def __init__(
        self,
        *,
        descriptor: TaskDescriptor,
        nav_spec: GatherSubsceneNavSpec,
        callbacks_factory: Callable[[TaskExecutionContext], GatherSubsceneCallbacks],
        exit_settle_s: float = DEFAULT_GATHER_EXIT_SETTLE_S,
        stop_reason_labels: Mapping[str, str] = DEFAULT_GATHER_STOP_REASON_LABELS,
        trigger_ratio_threshold: float | None = None,
    ) -> None:
        self.descriptor = descriptor
        self.nav_spec = nav_spec
        self._callbacks_factory = callbacks_factory
        self._exit_settle_s = max(0.0, float(exit_settle_s))
        self._stop_reason_labels = dict(stop_reason_labels)
        self._trigger_ratio_threshold = trigger_ratio_threshold
        self._run_state: dict[str, Any] = {}

    def _resolve_trigger_ratio_threshold(self, source: Any) -> float | None:
        ctx_val = getattr(source, "gather_trigger_ratio_threshold", None)
        if ctx_val is not None:
            return float(ctx_val)
        return self._trigger_ratio_threshold

    @staticmethod
    def _is_enabled_in_config(
        config_key: str, desired_config: Mapping[str, Any] | None
    ) -> bool:
        if not isinstance(desired_config, Mapping):
            return False
        gather_cfg = desired_config.get("gather")
        if not isinstance(gather_cfg, Mapping):
            return False
        return bool(gather_cfg.get(config_key, False))

    def _record_skipped_run(
        self, ctx: TaskExecutionContext, reason: str
    ) -> GatherSceneRun:
        run = GatherSceneRun(
            scene=self.nav_spec.scene,
            config_key=self.nav_spec.config_key,
            materials=self.nav_spec.materials,
            triggered=False,
            entered=False,
            skipped_reason=reason,
        )
        ctx.set_output(self.nav_spec.module_id, run)
        ctx.set_output(self.descriptor.task_id, run)
        prev_runs = ctx.get_output("island.gather:_scene_runs")
        runs_tuple = tuple(prev_runs) if isinstance(prev_runs, (list, tuple)) else ()
        ctx.set_output(
            "island.gather:_scene_runs",
            (
                *(r for r in runs_tuple if r.config_key != self.nav_spec.config_key),
                run,
            ),
        )
        return run

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not self._is_enabled_in_config(
            self.nav_spec.config_key, view.desired_config
        ):
            return TaskEligibility.disabled("switch_disabled")
        fact = view.get_fact(FACT_HUD_BASIC_MATERIALS)
        if fact is not None and isinstance(fact.value, Mapping):
            threshold = self._resolve_trigger_ratio_threshold(view)
            should_run, skip_reason = should_trigger_gather_for_spec(
                self.nav_spec,
                fact.value,
                trigger_ratio_threshold=threshold,
            )
            if not should_run:
                return TaskEligibility.finished_cycle(skip_reason)
        return TaskEligibility.runnable()

    def has_idle_work(self, ctx: TaskExecutionContext) -> bool:
        """标准只读静止前空闲补满兜底钩子（替代调度器私有反射 `_are_managed_materials_full`）。"""
        if not self._is_enabled_in_config(self.nav_spec.config_key, ctx.desired_config):
            return False
        raw_out = ctx.get_output(self.descriptor.task_id)
        if not isinstance(raw_out, GatherSceneRun):
            raw_out = ctx.get_output(self.nav_spec.module_id)
        if isinstance(raw_out, GatherSceneRun):
            if raw_out.skipped_reason in ("warehouse_full", "above_threshold"):
                return False
            if raw_out.stop_reason in (
                "oxygen_depleted",
                "max_dwell_reached",
                "no_progress",
            ):
                return False
            if raw_out.entered and not any(int(v) > 0 for v in raw_out.gained.values()):
                return False

        statuses = _sync_statuses_with_ledger(ctx, get_basic_material_statuses(ctx))
        if not statuses:
            return True
        threshold = self._resolve_trigger_ratio_threshold(ctx)
        should_run, _reason = should_trigger_gather_for_spec(
            self.nav_spec,
            statuses,
            trigger_ratio_threshold=threshold,
        )
        return should_run

    def _build_skip_entry_result(
        self,
        ctx: TaskExecutionContext,
        skip_reason: str,
        *,
        anchor_prefix: str,
    ) -> EntryVerificationResult:
        self._record_skipped_run(ctx, skip_reason)
        if skip_reason == "warehouse_full" and ctx.ledger is not None:
            for m in self.nav_spec.materials:
                ctx.ledger.mark_stock_capped(m, is_raw_full=True)
        return EntryVerificationResult.ok(
            target_name=f"{self.nav_spec.scene}:{skip_reason}",
            matched_anchors=(f"{anchor_prefix}_{skip_reason}",),
            meta={"alreadyFull": True, "skipReason": skip_reason},
        )

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        self._run_state = {}

        fact_store = getattr(ctx, "fact_store", None)
        force_refresh = bool(
            fact_store is not None
            and not fact_store.is_fresh(
                FACT_HUD_BASIC_MATERIALS,
                now_ms=ctx.now_ms(),
                day_key=ctx.day_key,
            )
        )
        hud_for_sample = ctx.last_clean_hud_frame
        if force_refresh and hud_for_sample is not None:
            last_fid = ctx.get_output("island.gather:_last_sampled_hud_frame_id")
            cur_fid = getattr(hud_for_sample, "frame_id", None)
            if last_fid is not None and cur_fid == last_fid:
                hud_for_sample = None

        # 主动补采先零点击读取左栏水位：若判定即将进场，则直接交由 _navigate_for_unit_entry Step 1 + Step 1.5
        # 一次性打开「资源储量」完成 7 行上限缓存与门槛复核，彻底杜绝「点库存 -> 关闭 -> 再点库存」(#145)；
        # 仅当本任务因左栏已满仓跳过进场、且当前会话尚未缓存任何材料上限时，才执行会话唯一一次独立探测。
        statuses = ensure_basic_material_statuses(
            ctx,
            hud_frame=hud_for_sample,
            force=force_refresh,
            label_prefix=f"gather:{self.nav_spec.config_key}",
            allow_modal_cap_probe=False,
        )
        if not force_refresh:
            statuses = _sync_statuses_with_ledger(ctx, statuses)

        threshold = (
            None
            if ctx.is_manual_trigger
            else self._resolve_trigger_ratio_threshold(ctx)
        )
        should_run, skip_reason = should_trigger_gather_for_spec(
            self.nav_spec,
            statuses,
            trigger_ratio_threshold=threshold,
        )
        if not should_run:
            cap_cache = ctx.material_cap_cache
            if (
                not cap_cache.get_caps(epoch=ctx.epoch)
                and not cap_cache.is_probed(epoch=ctx.epoch)
                and any(st.cap is None for st in statuses.values())
            ):
                statuses = ensure_basic_material_statuses(
                    ctx,
                    hud_frame=hud_for_sample,
                    force=True,
                    label_prefix=f"gather:{self.nav_spec.config_key}",
                    allow_modal_cap_probe=True,
                )
                should_run, skip_reason = should_trigger_gather_for_spec(
                    self.nav_spec,
                    statuses,
                    trigger_ratio_threshold=threshold,
                )
        if not should_run:
            return self._build_skip_entry_result(
                ctx, skip_reason, anchor_prefix="hud_basic_materials"
            )

        before_owned: dict[str, int | None] = {
            mat_name: st.owned for mat_name, st in statuses.items()
        }
        ledger = getattr(ctx, "ledger", None)
        for mat_name in self.nav_spec.materials:
            if (
                before_owned.get(mat_name) is None
                and ledger is not None
                and mat_name in ledger.stock
            ):
                before_owned[mat_name] = int(ledger.stock[mat_name])

        callbacks = self._callbacks_factory(ctx)
        verified_modal_statuses: dict[str, BasicMaterialStatus] = {}
        entry_frame, fail_reason, modal_skip_reason = await _navigate_for_unit_entry(
            ctx,
            self.nav_spec,
            verify_entry=callbacks.verify_entry,
            trigger_ratio_threshold=threshold,
            verified_statuses_out=verified_modal_statuses,
        )
        if modal_skip_reason:
            return self._build_skip_entry_result(
                ctx, modal_skip_reason, anchor_prefix="resource_storage"
            )
        if entry_frame is None:
            return EntryVerificationResult.failed(
                fail_reason or f"{self.nav_spec.scene} 进场正交验真失败",
                target_name=self.nav_spec.scene,
            )

        if verified_modal_statuses:
            for mat_name, st in verified_modal_statuses.items():
                if st.owned is not None:
                    before_owned[mat_name] = st.owned

        self._run_state = {
            "entered": True,
            "entry_frame": entry_frame,
            "before_owned": before_owned,
            "callbacks": callbacks,
            "auto_enabled": False,
            "stop_reason": "",
            "polls_executed": 0,
        }
        return EntryVerificationResult.ok(
            target_name=self.nav_spec.scene,
            matched_anchors=(f"{self.nav_spec.config_key}_entry",),
            frame_id=entry_frame.frame_id,
            meta={"alreadyFull": False},
        )

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = session
        raise_if_interrupted(ctx)  # type: ignore[arg-type]

        if entry.meta.get("alreadyFull"):
            skip_reason = str(entry.meta.get("skipReason") or "warehouse_full")
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=skip_reason,
            )

        ports = require_ports(ctx)  # type: ignore[arg-type]
        entry_frame: CapturedFrame = self._run_state["entry_frame"]
        callbacks: GatherSubsceneCallbacks = self._run_state["callbacks"]

        auto_enabled = False
        polls_executed = 0
        stop_reason = ""
        immediate_noop = False

        # 1. 第 0 秒即时满仓/耗氧短路检查
        if callbacks.initial_full_check is not None:
            immediate_reason = callbacks.initial_full_check(ctx, entry_frame)
            if immediate_reason:
                stop_reason = immediate_reason
                immediate_noop = True

        # 2. 第 0 秒 250 ms MAD 双帧齿轮旋转判别（实机活跃时钟先稳定 0.4s 并重截首帧 + 已验证自动补点与连败门控，ADR-0026）
        if not stop_reason:
            is_live_clock = not bool(getattr(ports.clock, "is_virtual", False))
            auto_entry_frame = entry_frame
            if is_live_clock and DEFAULT_GATHER_ENTRY_STABILIZE_S > 0.0:
                sleep_interruptible(ctx, DEFAULT_GATHER_ENTRY_STABILIZE_S)  # type: ignore[arg-type]
                auto_entry_frame = capture_frame(ctx)  # type: ignore[arg-type]
                self._run_state["entry_frame"] = auto_entry_frame
            is_verified_auto = (
                self.nav_spec.config_key in _get_verified_auto_gather_scenes(ctx)
            )
            auto_outcome = ensure_subscene_auto_enabled(
                ctx,
                self.nav_spec,
                entry_frame=auto_entry_frame,
                post_retry_full_check=callbacks.post_retry_full_check,
                allow_recovery_reclick=is_verified_auto,
            )
            if auto_outcome.immediate_stop_reason:
                stop_reason = auto_outcome.immediate_stop_reason
                immediate_noop = True
            elif not auto_outcome.enabled:
                recheck_val = (
                    auto_outcome.recheck_mad
                    if auto_outcome.recheck_mad is not None
                    else auto_outcome.initial_mad
                )
                if is_verified_auto:
                    failures = _increment_scene_auto_failures(
                        ctx, self.nav_spec.config_key
                    )
                    max_failures = GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES
                    if failures < max_failures:
                        self._run_state["stop_reason"] = "auto_transient_retry"
                        self._run_state["immediate_noop"] = True
                        warn_ev = TaskEventContribution(
                            module="资源",
                            status="warning",
                            title=f"{self.nav_spec.scene}自动偶发未就绪（连续失败 {failures}/{max_failures} 次）",
                            desc=(
                                f"已验证自动场景（{self.nav_spec.scene}）偶发未检测到齿轮运转"
                                f"（连续失败 {failures}/{max_failures} 次，"
                                f"复测 MAD={recheck_val:.2f} < {GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），"
                                "本轮安全撤回待下轮重试"
                            ),
                            meta={
                                "scene": self.nav_spec.scene,
                                "configKey": self.nav_spec.config_key,
                                "moduleId": self.nav_spec.module_id,
                                "consecutiveFailures": failures,
                                "maxConsecutiveFailures": max_failures,
                                "recheckMad": round(float(recheck_val), 3),
                                "recoveryReclicked": bool(
                                    auto_outcome.recovery_reclicked
                                ),
                            },
                        )
                        return TaskExecutionDraft.completed(
                            finish_scope=FinishScope.CYCLE,
                            claimed_made_progress=False,
                            verified_noop=True,
                            verified_noop_reason="auto_transient_retry",
                            event=warn_ev,
                        )
                    self._run_state["stop_reason"] = "auto_unavailable"
                    return TaskExecutionDraft.degraded(
                        f"{self.nav_spec.scene} 已验证自动场景连续 {failures}/{max_failures} "
                        f"次未检测到内置自动齿轮运转（复测 MAD={recheck_val:.2f} < "
                        f"{GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），退回干净 HUD 并本会话局部降级"
                    )
                self._run_state["stop_reason"] = "auto_unavailable"
                return TaskExecutionDraft.degraded(
                    f"{self.nav_spec.scene} 未检测到内置自动齿轮运转（复测 MAD={recheck_val:.2f} < "
                    f"{GATHER_GEAR_SPIN_MAD_THRESHOLD:.1f}），退回干净 HUD 并本会话局部降级"
                )
            else:
                await _mark_scene_auto_verified(ctx, self.nav_spec.config_key)
                _reset_scene_auto_failures(ctx, self.nav_spec.config_key)
                auto_enabled = True
                ctx.mark_dwell_started()

        # 3. 低频轮询循环（50ms 可软抢占分片 + max_dwell_s 上限）
        last_poll_frame: CapturedFrame = entry_frame
        last_poll_detail = ""
        if not stop_reason:
            poll_interval_s = max(0.0, float(ctx.tuning.gather_poll_interval_s))
            max_dwell_s = max(0.0, float(ctx.tuning.gather_max_dwell_s))
            dwell_start_s = ports.clock.monotonic()

            while True:
                if ctx.should_preempt():
                    stop_reason = "preempted"
                    break

                elapsed_s = ports.clock.monotonic() - dwell_start_s
                remaining_s = max_dwell_s - elapsed_s
                if remaining_s <= 1e-6:
                    stop_reason = "max_dwell_reached"
                    break

                wait_s = (
                    min(poll_interval_s, remaining_s) if poll_interval_s > 0.0 else 0.0
                )
                if sleep_preemptible(ctx, wait_s, slice_s=0.05):  # type: ignore[arg-type]
                    stop_reason = "preempted"
                    break

                poll_frame = capture_frame(ctx)  # type: ignore[arg-type]
                last_poll_frame = poll_frame
                polls_executed += 1

                decision = callbacks.poll_evaluator(ctx, poll_frame, polls_executed)
                if decision.detail:
                    last_poll_detail = decision.detail
                if decision.should_stop:
                    stop_reason = decision.stop_reason or "full"
                    break

                if (ports.clock.monotonic() - dwell_start_s) >= (max_dwell_s - 1e-6):
                    stop_reason = "max_dwell_reached"
                    break

        self._run_state["auto_enabled"] = auto_enabled
        self._run_state["stop_reason"] = stop_reason
        self._run_state["polls_executed"] = polls_executed
        self._run_state["immediate_noop"] = immediate_noop
        self._run_state["last_poll_detail"] = last_poll_detail
        self._run_state["last_poll_frame"] = last_poll_frame

        if immediate_noop:
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=False,
                verified_noop=True,
                verified_noop_reason=f"immediate_{stop_reason}",
            )

        # 离场前严禁仅凭 polls_executed > 0 虚报 made_progress=True 或提前发射成功事件；
        # 真实增产裁决延迟至退回干净 HUD 后的 post_withdraw_sync 零点击差额复采完成。
        if stop_reason == "preempted":
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={
                    "stopReason": "preempted",
                    "pollsExecuted": polls_executed,
                },
            )

        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
        )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        raise_if_interrupted(ctx)  # type: ignore[arg-type]
        ports = require_ports(ctx)  # type: ignore[arg-type]

        cur_frame = capture_frame(ctx)  # type: ignore[arg-type]
        if ports.vision.check_clean_hud(cur_frame.frame_bgr).is_clean_hud:
            return

        # 若停在「资源储量」弹窗，签发锚点证明安全关闭右上角 ×
        storage_title = "".join(
            line.text.strip()
            for line in ocr_roi(
                ctx,
                cur_frame,
                RESOURCE_STORAGE_TITLE_ROI,
                roi_name="resource_storage_title",  # type: ignore[arg-type]
            )
        )
        if "资源储量" in storage_title:
            closed_storage = _click_verified_with_tuning(
                ctx,
                cur_frame,
                anchor_name="resource_storage_close_x",
                expected_pt=RESOURCE_STORAGE_CLOSE_X_PT,
                panel_verified=True,
                label=f"gather:{self.nav_spec.config_key}:recover_close_resource_storage",
                safe_radius_px=4.0,
            )
            if closed_storage:
                return

        # 统一点击左下红返回 (65, 1515)，若弹出「恭喜获得」结算层（含潜水过场 LOADING 后延迟弹出或动画吞首击）则点安全空白 (560, 1545) 关闭直至回到干净 HUD；
        # 若首击被动画吞掉仍停留在子场景（左下红返回仍在），自动补点 1 次避免外层 HudGate 记降级。
        for attempt in range(2):
            _click_with_tuning(
                ctx,
                GATHER_SUBSCENE_RED_BACK_PT[0],
                GATHER_SUBSCENE_RED_BACK_PT[1],
                label=(
                    f"gather:{self.nav_spec.config_key}:exit_red_back"
                    if attempt == 0
                    else f"gather:{self.nav_spec.config_key}:exit_red_back_retry"
                ),
                safe_radius_px=4.0,
                settle_s=self._exit_settle_s,
            )
            post_frame, _ = _poll_and_dismiss_gather_settlement(
                ctx,
                config_key=self.nav_spec.config_key,
                click_fn=_click_with_tuning,
                exit_settle_s=self._exit_settle_s,
            )
            post_hud = ports.vision.check_clean_hud(post_frame.frame_bgr)
            if post_hud.is_clean_hud or not post_hud.has_red_back_button:
                break

    async def post_withdraw_sync(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> TaskExecutionDraft | None:
        """退回干净 HUD 后的零点击基础原料真实差额回写与最终进展证据裁决。"""
        _ = (reason, session)
        if not self._run_state.get("entered"):
            return None
        clean_hud_frame = ctx.last_clean_hud_frame
        if clean_hud_frame is None and ctx.safety is not None:
            clean_hud_frame = ctx.safety.last_clean_hud_frame
        if clean_hud_frame is None:
            return None

        before_owned = self._run_state.get("before_owned")
        updated_statuses, real_gained = refresh_basic_material_statuses_after_return(
            ctx,
            clean_hud_frame,
            target_materials=self.nav_spec.materials,
            before_owned=before_owned,
        )

        stop_reason = str(self._run_state.get("stop_reason") or "")
        polls_executed = int(self._run_state.get("polls_executed", 0))
        auto_enabled = bool(self._run_state.get("auto_enabled", False))
        immediate_noop = bool(self._run_state.get("immediate_noop", False))
        last_poll_detail = str(self._run_state.get("last_poll_detail") or "")

        run_record = GatherSceneRun(
            scene=self.nav_spec.scene,
            config_key=self.nav_spec.config_key,
            materials=self.nav_spec.materials,
            triggered=True,
            entered=True,
            auto_enabled=auto_enabled,
            stop_reason=stop_reason,
            polls_executed=polls_executed,
            gained=dict(real_gained),
            hud_gate_passed_on_return=True,
        )
        ctx.set_output(self.nav_spec.module_id, run_record)
        ctx.set_output(self.descriptor.task_id, run_record)

        prev_runs = ctx.get_output("island.gather:_scene_runs")
        runs_tuple = tuple(prev_runs) if isinstance(prev_runs, (list, tuple)) else ()
        ctx.set_output(
            "island.gather:_scene_runs",
            (
                *(r for r in runs_tuple if r.config_key != self.nav_spec.config_key),
                run_record,
            ),
        )
        prev_scenes = ctx.get_output("island.gather:_scenes_entered")
        scenes_list = (
            list(prev_scenes) if isinstance(prev_scenes, (list, tuple)) else []
        )
        if self.nav_spec.scene not in scenes_list:
            scenes_list.append(self.nav_spec.scene)
        ctx.set_output("island.gather:_scenes_entered", tuple(scenes_list))

        if stop_reason in ("auto_unavailable", "auto_transient_retry"):
            return None

        total_gained = sum(max(0, int(v)) for v in real_gained.values())
        if immediate_noop and total_gained == 0:
            return None

        scene = self.nav_spec.scene
        cfg_key = self.nav_spec.config_key
        stop_label = self._stop_reason_labels.get(stop_reason, stop_reason or "已完成")
        gained_acc = ctx.get_output("island.gather:_gained_materials")

        if total_gained > 0:
            before_snapshot = {
                m: (before_owned.get(m) if isinstance(before_owned, Mapping) else None)
                for m in self.nav_spec.materials
            }
            after_snapshot = {
                m: (updated_statuses[m].owned if m in updated_statuses else None)
                for m in self.nav_spec.materials
            }
            evidences = (
                ActionEvidence(
                    kind="gather_subscene_stock_delta",
                    summary=(
                        f"{scene} 零点击复采真实增产 +{total_gained}"
                        f"（{stop_reason}, polls={polls_executed}"
                        + (f", {last_poll_detail}" if last_poll_detail else "")
                        + "）"
                    ),
                    before=before_snapshot,
                    after=after_snapshot,
                    delta=total_gained,
                    verified=True,
                    frame_id=clean_hud_frame.frame_id,
                ),
            )
            ev_meta: dict[str, Any] = {
                "scene": scene,
                "moduleId": self.nav_spec.module_id,
                "stopReason": stop_reason,
                "pollsExecuted": polls_executed,
                f"{cfg_key}StopReason": stop_reason,
                f"{cfg_key}Polls": polls_executed,
                f"{cfg_key}Gained": dict(real_gained),
                "gained": (
                    dict(gained_acc)
                    if isinstance(gained_acc, Mapping)
                    else dict(real_gained)
                ),
                "scenesEntered": list(scenes_list),
            }
            ev = TaskEventContribution(
                module="资源",
                status="success",
                title=f"{scene}主动补采完成（{stop_label}）",
                desc=f"{scene}补采结束（{stop_label}）",
                meta=ev_meta,
            )
            if stop_reason == "preempted":
                return TaskExecutionDraft.preempted(
                    claimed_made_progress=True,
                    action_evidences=evidences,
                    resume_context={
                        "stopReason": "preempted",
                        "pollsExecuted": polls_executed,
                    },
                    event=ev,
                )
            return TaskExecutionDraft.completed(
                finish_scope=FinishScope.CYCLE,
                claimed_made_progress=True,
                action_evidences=evidences,
                event=ev,
            )

        # 退场零点击复采得 0 增产：严禁虚报 made_progress=True，不发成功事件并收敛为 no_progress
        if stop_reason == "preempted":
            return TaskExecutionDraft.preempted(
                claimed_made_progress=False,
                resume_context={
                    "stopReason": "preempted",
                    "pollsExecuted": polls_executed,
                },
                event=None,
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=False,
            unmet_goal_without_progress=True,
            event=None,
        )


class BaseActiveGatherModule(BaseGameplayModule):
    """三主动补采子场景（拾荒 / 钓鱼 / 潜水）共享一等玩法模块薄宿主基类（ADR-0014）。"""

    nav_spec: GatherSubsceneNavSpec
    stop_reason_labels: Mapping[str, str] = DEFAULT_GATHER_STOP_REASON_LABELS

    def __init__(
        self,
        *,
        exit_settle_s: float = DEFAULT_GATHER_EXIT_SETTLE_S,
    ) -> None:
        self.exit_settle_s = max(0.0, float(exit_settle_s))
        primary_desc = self.tasks[0]
        self._gather_unit = ActiveGatherTaskUnit(
            descriptor=primary_desc,
            nav_spec=self.nav_spec,
            callbacks_factory=self._build_subscene_callbacks,
            exit_settle_s=self.exit_settle_s,
            stop_reason_labels=self.stop_reason_labels,
        )
        self.units = (self._gather_unit,)

    def task_units(self) -> tuple[AutonomousTaskUnit, ...]:
        return self.units

    def task_descriptors(self) -> tuple[TaskDescriptor, ...]:
        return (self._gather_unit.descriptor,)

    def fact_providers(self) -> tuple[Any, ...]:
        from backend.engine.modules.island.hud_facts import HudBaselineFactProvider

        return (HudBaselineFactProvider(),)

    @classmethod
    def _is_enabled(cls, ctx: TaskExecutionContext | CycleContext) -> bool:
        gather_cfg = ctx.get_config_slice("gather")
        if not isinstance(gather_cfg, Mapping):
            return False
        return bool(gather_cfg.get(cls.nav_spec.config_key, False))

    def _skip_reason_label(self, reason: str) -> str:
        mat_names = "/".join(self.nav_spec.materials)
        labels = {
            "switch_disabled": "开关未开启",
            "warehouse_full": f"{mat_names}已满仓",
            "above_threshold": f"{mat_names}库存均≥80%",
        }
        return labels.get(reason, reason)

    def _record_skipped_run(self, ctx: CycleContext, reason: str) -> GatherSceneRun:
        return self._gather_unit._record_skipped_run(
            ctx.to_task_context(module_id=self.descriptor.module_id), reason
        )

    def _build_subscene_callbacks(
        self,
        ctx: TaskExecutionContext | CycleContext,
    ) -> GatherSubsceneCallbacks:
        raise NotImplementedError

    def _primary_task_id(self) -> str:
        return self._gather_unit.descriptor.task_id

    def has_idle_work(self, ctx: TaskExecutionContext | CycleContext) -> bool:
        task_ctx = (
            ctx
            if isinstance(ctx, TaskExecutionContext)
            else ctx.to_task_context(module_id=self.descriptor.module_id)
        )
        return self._gather_unit.has_idle_work(task_ctx)

    def build_card(self, ctx: CycleContext) -> CardContribution:
        now_ms = ctx.now_ms()
        scene = self.nav_spec.scene
        mat_names = "/".join(self.nav_spec.materials)
        raw_out = ctx.get_module_output(self._primary_task_id())
        if not isinstance(raw_out, GatherSceneRun):
            raw_out = ctx.get_module_output(self.descriptor.module_id)
        run = raw_out if isinstance(raw_out, GatherSceneRun) else None
        primary_tid = self._primary_task_id()
        is_task_deg = ctx.degradation.is_task_degraded(primary_tid)
        is_degraded = (
            ctx.degradation.is_module_degraded(self.descriptor.module_id) or is_task_deg
        )
        skip_reason = (
            run.skipped_reason
            if (run is not None and run.skipped_reason)
            else ctx.skipped_modules.get(self.descriptor.module_id, "")
        )
        if not skip_reason and not self._is_enabled(ctx):
            skip_reason = "switch_disabled"

        if is_degraded:
            task_deg_rec = ctx.degradation.get_degraded_task(primary_tid)
            deg_rec = ctx.degradation.get_degraded_module(self.descriptor.module_id)
            deg_reason = (
                task_deg_rec.reason
                if task_deg_rec is not None
                else (deg_rec.reason if deg_rec is not None else f"{scene}模块局部降级")
            )
            status_badge = "局部降级"
            detail_text = f"局部降级：{deg_reason}"
            latest_status = "warning"
            latest_title = f"{scene}子模块已局部降级"
            latest_desc = deg_reason
        elif run is not None and run.entered:
            stop_label = self.stop_reason_labels.get(
                run.stop_reason, run.stop_reason or "已完成"
            )
            gained_text = (
                "、".join(f"{k}+{v}" for k, v in run.gained.items() if v > 0)
                or "无净增量"
            )
            status_badge = stop_label
            detail_text = f"{gained_text}（{run.stop_reason}）"
            latest_status = "success"
            latest_title = f"{scene}主动补采完成（{stop_label}）"
            latest_desc = f"{scene}入库：{gained_text}"
        elif skip_reason:
            skip_label = self._skip_reason_label(skip_reason)
            status_badge = f"已跳过({skip_reason})"
            detail_text = f"{skip_label}（{skip_reason}）"
            latest_status = "info"
            latest_title = f"{scene}本轮已跳过（{skip_reason}）"
            latest_desc = f"{scene}：{skip_label}（{skip_reason}）"
        else:
            status_badge = "待巡检"
            detail_text = f"待采样{mat_names}水位"
            latest_status = "info"
            latest_title = f"{scene}补采子模块待命"
            latest_desc = f"负责{mat_names}主动补采"

        header_stats: list[dict[str, Any]] = [
            *build_resource_card_base_header_stats(ctx, include_floater_fallback=False),
            {
                "label": scene,
                "value": status_badge,
                **({"color": "amber"} if is_degraded else {}),
            },
        ]
        scenes_entered = ctx.get_output("island.gather:_scenes_entered") or ()
        kv_list: list[dict[str, Any]] = [
            {"label": "库存上限基准", "value": str(ctx.projection.native_stock_cap)},
            {
                "label": "淡水优先补仓水位",
                "value": str(ctx.projection.factory.fresh_water.effective_stock),
            },
            {
                "label": "本轮主动补采场景",
                "value": ("、".join(scenes_entered) if scenes_entered else "未触发"),
            },
            {"label": f"{scene}补采", "value": detail_text},
        ]

        statuses = get_basic_material_statuses(ctx)
        return CardContribution(
            card_name="资源",
            module_id=self.descriptor.module_id,
            updated_at=now_ms,
            header_stats=header_stats,
            kv_list=kv_list,
            grid=build_basic_material_grid(statuses),
            latest={
                "ts": now_ms,
                "status": latest_status,
                "title": latest_title,
                "desc": latest_desc,
            },
        )


__all__ = [
    "ActiveGatherTaskUnit",
    "AutoToggleOutcome",
    "BaseActiveGatherModule",
    "CENTERED_FACILITY_PT",
    "DEFAULT_GATHER_ENTRY_STABILIZE_S",
    "DEFAULT_GATHER_EXIT_SETTLE_S",
    "DEFAULT_GATHER_STOP_REASON_LABELS",
    "DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD",
    "DIVING_NAV_SPEC",
    "EntryVerifier",
    "FISHING_NAV_SPEC",
    "FullCheckCallback",
    "GATHER_AUTO_CONSECUTIVE_FAILURES_KEY",
    "GATHER_AUTO_GEAR_ROI",
    "GATHER_AUTO_TOGGLE_PT",
    "GATHER_GEAR_SAMPLE_INTERVAL_S",
    "GATHER_GEAR_SPIN_MAD_THRESHOLD",
    "GATHER_SETTLEMENT_DISMISS_PT",
    "GATHER_SETTLEMENT_KEYWORDS",
    "GATHER_SUBSCENE_RED_BACK_PT",
    "GATHER_VERIFIED_AUTO_MAX_CONSECUTIVE_FAILURES",
    "GO_GET_BTN_ROI",
    "GO_GET_FIRST_ROW_PT",
    "GO_GET_TITLE_ROI",
    "GatherModuleDegradedError",
    "GatherPollDecision",
    "GatherSubsceneCallbacks",
    "GatherSubsceneExecutionResult",
    "GatherSubsceneNavSpec",
    "PollEvaluator",
    "SALVAGE_NAV_SPEC",
    "compute_roi_mad",
    "ensure_subscene_auto_enabled",
    "exit_gather_subscene_to_clean_hud",
    "measure_auto_gear_mad",
    "navigate_to_gather_subscene",
    "run_gather_subscene",
    "should_trigger_gather_for_spec",
]
