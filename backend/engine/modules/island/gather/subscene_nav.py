"""主动采集子场景进出场导航、低水位补采门槛与结算退出原语（`island.gather.subscene_nav`）。

职责边界：
- 声明拾荒、钓鱼、潜水三类主动补采子场景的 4 步零冲突导航规格（`GatherSubsceneNavSpec`）与共享回调/决策数据契约；
- 提供精确有理数 80% **低水位补采**滞回判定（`should_trigger_gather_for_spec`）与账本状态同步；
- 提供 4 步确定性进场导航（`navigate_to_gather_subscene` / `navigate_for_unit_entry`）及统一红返回 + 结算层关闭 + 干净 HUD 核验退出闭环（`exit_gather_subscene_to_clean_hud`）。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Literal

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.modules.island.gather.materials import (
    RESOURCE_STORAGE_CLOSE_X_PT,
    RESOURCE_STORAGE_OPEN_PT,
    RESOURCE_STORAGE_TITLE_ROI,
    RESOURCE_STORAGE_TITLE_TIGHT_ROI,
    read_and_sync_resource_storage_modal,
    set_basic_material_statuses,
)
from backend.engine.pipeline_types import BasicMaterialStatus
from backend.engine.safety_runtime import CircuitBreakerTrippedError
from backend.engine.shared.vision_io import (
    capture_frame,
    click_verified_modal_control,
    ocr_roi,
    raise_if_interrupted,
    require_ports,
    safe_click,
    sleep_interruptible,
)
from backend.vision.hud_gate import (
    CONGRATS_SAFE_BLANK_PT,
    MODAL_FOOTER_ROI,
    MODAL_HEADER_ROI,
)
from backend.vision.ports import CapturedFrame

# ---------------------------------------------------------------------------
# 基准 894×1674 坐标系下的通用导航与安全退出坐标/ROI（全量零命中 10 类硬黑名单）
# ---------------------------------------------------------------------------

GO_GET_TITLE_ROI: tuple[int, int, int, int] = (280, 560, 620, 670)
GO_GET_BTN_ROI: tuple[int, int, int, int] = (640, 710, 820, 830)
GO_GET_FIRST_ROW_PT: tuple[float, float] = (715.0, 768.0)
CENTERED_FACILITY_PT: tuple[float, float] = (447.0, 865.0)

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
class GatherPollDecision:
    """单次低频轮询帧解析结论。"""

    should_stop: bool
    stop_reason: str = ""
    detail: str = ""


EntryVerifier = Callable[[Any, CapturedFrame], bool]
FullCheckCallback = Callable[[Any, CapturedFrame], str | None]
PollEvaluator = Callable[[Any, CapturedFrame, int], GatherPollDecision]


@dataclass(frozen=True)
class GatherSubsceneCallbacks:
    """单个主动补采子场景的进场验真、满仓短路与低频轮询回调集合。"""

    verify_entry: EntryVerifier
    poll_evaluator: PollEvaluator
    initial_full_check: FullCheckCallback | None = None
    post_retry_full_check: FullCheckCallback | None = None


def post_click_settle_s_for_gather(ctx: TaskExecutionContext | CycleContext) -> float:
    tuning = getattr(ctx, "tuning", None)
    if tuning is not None:
        return max(0.0, float(tuning.post_click_settle_s))
    return max(0.0, float(getattr(ctx, "post_click_settle_s", 0.0)))


def click_with_tuning(
    ctx: TaskExecutionContext | CycleContext,
    x: float,
    y: float,
    *,
    label: str,
    safe_radius_px: float | None = None,
    settle_s: float | None = None,
) -> None:
    resolved_settle = (
        post_click_settle_s_for_gather(ctx) if settle_s is None else float(settle_s)
    )
    safe_click(
        ctx,  # type: ignore[arg-type]
        x,
        y,
        label=label,
        safe_radius_px=safe_radius_px,
        settle_s=resolved_settle,
    )


def click_verified_with_tuning(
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
    resolved_settle = (
        post_click_settle_s_for_gather(ctx) if settle_s is None else float(settle_s)
    )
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


def sync_statuses_with_ledger(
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


def are_spec_materials_full(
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
    if are_spec_materials_full(spec, statuses):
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


async def recover_to_clean_hud_or_trip(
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


def _read_go_get_signals(ctx: Any, frame: CapturedFrame) -> tuple[str, str]:
    go_get_title = "".join(
        line.text.strip()
        for line in ocr_roi(ctx, frame, GO_GET_TITLE_ROI, roi_name="go_get_modal_title")
    )
    go_get_btn_text = "".join(
        line.text.strip()
        for line in ocr_roi(ctx, frame, GO_GET_BTN_ROI, roi_name="go_get_btn")
    )
    return go_get_title, go_get_btn_text


def _has_go_get_anchor(go_get_title: str, go_get_btn_text: str) -> bool:
    return (
        ("获取途径" in go_get_title)
        or ("前往" in go_get_btn_text)
        or ("前往" in go_get_title)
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
        await recover_to_clean_hud_or_trip(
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
    go_get_title, go_get_btn_text = _read_go_get_signals(ctx, go_get_frame)
    if not _has_go_get_anchor(go_get_title, go_get_btn_text):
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
        await recover_to_clean_hud_or_trip(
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
        tutorial_reason = ctx.safety.hud_gate.detect_forced_tutorial(
            centered_frame, in_go_get_context=True
        )
        if tutorial_reason is not None:
            await recover_to_clean_hud_or_trip(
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
        await recover_to_clean_hud_or_trip(
            ctx,
            spec=spec,
            stage=f"stage3_nav_recover_{spec.config_key}_step4",
            reason="点击居中设施右圆钮后未命中子场景正交进场锚点",
            in_go_get_context=True,
        )

    return entry_frame


def _read_storage_title_resilient(
    ctx: TaskExecutionContext,
    frame: CapturedFrame,
    *,
    is_live_clock: bool,
) -> str:
    txt = "".join(
        line.text.strip()
        for line in ocr_roi(
            ctx,  # type: ignore[arg-type]
            frame,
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
            frame,
            RESOURCE_STORAGE_TITLE_TIGHT_ROI,
            roi_name="resource_storage_title",
        )
    )
    return tight_txt if "资源储量" in tight_txt else txt


def _open_and_verify_resource_storage_for_unit(
    ctx: TaskExecutionContext,
    spec: GatherSubsceneNavSpec,
    *,
    ports: Any,
    is_live_clock: bool,
) -> CapturedFrame | None:
    click_with_tuning(
        ctx,
        RESOURCE_STORAGE_OPEN_PT[0],
        RESOURCE_STORAGE_OPEN_PT[1],
        label=f"gather:{spec.config_key}:open_resource_storage",
        safe_radius_px=4.0,
    )
    storage_frame = capture_frame(ctx)  # type: ignore[arg-type]
    storage_title_text = _read_storage_title_resilient(
        ctx, storage_frame, is_live_clock=is_live_clock
    )
    if "资源储量" not in storage_title_text and is_live_clock:
        for _wait_s1 in range(6):
            sleep_interruptible(ctx, 0.35)  # type: ignore[arg-type]
            storage_frame = capture_frame(ctx)  # type: ignore[arg-type]
            storage_title_text = _read_storage_title_resilient(
                ctx, storage_frame, is_live_clock=is_live_clock
            )
            if "资源储量" in storage_title_text:
                break
        if (
            "资源储量" not in storage_title_text
            and ports.vision.check_clean_hud(storage_frame.frame_bgr).is_clean_hud
        ):
            click_with_tuning(
                ctx,
                RESOURCE_STORAGE_OPEN_PT[0],
                RESOURCE_STORAGE_OPEN_PT[1],
                label=f"gather:{spec.config_key}:open_resource_storage_retry",
                safe_radius_px=4.0,
            )
            for _wait_s1_r in range(6):
                storage_frame = capture_frame(ctx)  # type: ignore[arg-type]
                storage_title_text = _read_storage_title_resilient(
                    ctx, storage_frame, is_live_clock=is_live_clock
                )
                if "资源储量" in storage_title_text:
                    break
                sleep_interruptible(ctx, 0.35)  # type: ignore[arg-type]
    if "资源储量" not in storage_title_text:
        return None
    return storage_frame


def _open_and_verify_go_get_modal_for_unit(
    ctx: TaskExecutionContext,
    spec: GatherSubsceneNavSpec,
    *,
    is_live_clock: bool,
) -> bool:
    click_with_tuning(
        ctx,
        spec.storage_get_pt[0],
        spec.storage_get_pt[1],
        label=f"gather:{spec.config_key}:click_storage_get:{spec.storage_row_label or spec.config_key}",
        safe_radius_px=4.0,
    )
    go_get_frame = capture_frame(ctx)  # type: ignore[arg-type]
    go_get_title, go_get_btn_text = _read_go_get_signals(ctx, go_get_frame)
    if not _has_go_get_anchor(go_get_title, go_get_btn_text) and is_live_clock:
        for _wait_s2 in range(4):
            sleep_interruptible(ctx, 0.25)  # type: ignore[arg-type]
            go_get_frame = capture_frame(ctx)  # type: ignore[arg-type]
            go_get_title, go_get_btn_text = _read_go_get_signals(ctx, go_get_frame)
            if _has_go_get_anchor(go_get_title, go_get_btn_text):
                break
    return _has_go_get_anchor(go_get_title, go_get_btn_text)


async def navigate_for_unit_entry(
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
    storage_frame = _open_and_verify_resource_storage_for_unit(
        ctx, spec, ports=ports, is_live_clock=is_live_clock
    )
    if storage_frame is None:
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
            closed_ok = click_verified_with_tuning(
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
    if not _open_and_verify_go_get_modal_for_unit(
        ctx, spec, is_live_clock=is_live_clock
    ):
        return None, "点击安全行「获取」后未识别到「获取途径」或「前往」锚点", ""

    # Step 3: 点击第 1 行蓝色「前往」左中安全点 (715, 768) 居中目标设施（显式豁免白色引导手）
    click_with_tuning(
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
    click_with_tuning(
        ctx,
        CENTERED_FACILITY_PT[0],
        CENTERED_FACILITY_PT[1],
        label=f"gather:{spec.config_key}:click_centered_facility",
        safe_radius_px=4.0,
    )
    if is_live_clock:
        sleep_interruptible(ctx, 0.45)  # type: ignore[arg-type]
    click_with_tuning(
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


def matches_gather_settlement_overlay(ctx: Any, frame: CapturedFrame) -> bool:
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


def poll_and_dismiss_gather_settlement(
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

        if not matches_gather_settlement_overlay(ctx, frame):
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

            if chk_f is None or not matches_gather_settlement_overlay(ctx, chk_f):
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

    post_back_frame, settlement_dismissed = poll_and_dismiss_gather_settlement(
        ctx,
        config_key=spec.config_key,
        click_fn=safe_click,
        exit_settle_s=exit_settle_s,
    )

    verify_on_return = True
    getter = getattr(ctx, "get_module_param", None)
    if callable(getter):
        raw_verify = getter("island.gather.verify_hud_on_return")
        if raw_verify is not None:
            verify_on_return = bool(raw_verify)
    elif hasattr(ctx, "verify_hud_on_gather_return"):
        verify_on_return = bool(getattr(ctx, "verify_hud_on_gather_return"))
    clean_hud_frame: CapturedFrame
    if verify_on_return and ctx.safety is not None:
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


__all__ = [
    "CENTERED_FACILITY_PT",
    "DEFAULT_GATHER_EXIT_SETTLE_S",
    "DEFAULT_GATHER_STOP_REASON_LABELS",
    "DEFAULT_GATHER_TRIGGER_RATIO_THRESHOLD",
    "DIVING_NAV_SPEC",
    "EntryVerifier",
    "FISHING_NAV_SPEC",
    "FullCheckCallback",
    "GATHER_SETTLEMENT_DISMISS_PT",
    "GATHER_SETTLEMENT_KEYWORDS",
    "GATHER_SUBSCENE_RED_BACK_PT",
    "GO_GET_BTN_ROI",
    "GO_GET_FIRST_ROW_PT",
    "GO_GET_TITLE_ROI",
    "GatherModuleDegradedError",
    "GatherPollDecision",
    "GatherSubsceneCallbacks",
    "GatherSubsceneNavSpec",
    "MAX_GATHER_SETTLEMENT_DISMISS_CLICKS",
    "PollEvaluator",
    "SALVAGE_NAV_SPEC",
    "are_spec_materials_full",
    "click_verified_with_tuning",
    "click_with_tuning",
    "exit_gather_subscene_to_clean_hud",
    "matches_gather_settlement_overlay",
    "navigate_for_unit_entry",
    "navigate_to_gather_subscene",
    "poll_and_dismiss_gather_settlement",
    "post_click_settle_s_for_gather",
    "recover_to_clean_hud_or_trip",
    "should_trigger_gather_for_spec",
    "sync_statuses_with_ledger",
]
