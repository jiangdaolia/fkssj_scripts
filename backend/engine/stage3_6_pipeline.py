"""真实视觉执行引擎阶段 3–6 后半程编排流水线（ADR-0001 / ADR-0002 / ADR-0005 / ADR-0006 / ADR-0007）。

严格零 PyObjC 依赖：全部窗口、视觉、OCR、拟人化输入、时钟与通知通过 PlatformPorts 注入，
全流程受 SafetyRuntime 中断/降级/熔断约束，跨轮次台账经 EngineSink 落盘 SQLite，
且全部点击坐标经 9 类付费硬黑名单零命中核验。
"""

from __future__ import annotations

import inspect
import math
import random
import re
from datetime import datetime
from typing import Any, Callable, Literal, Mapping
from zoneinfo import ZoneInfo

from backend.engine.pipeline_types import (
    BasicMaterialStatus,
    EveningTasksResult,
    FacilityBubbleResult,
    FactoryPass2BuildingResult,
    FarmPlantingRecord,
    FarmReplantResult,
    FloaterScanResult,
    FullCycleResult,
    GatherSceneRun,
    IdleChestResult,
    RedeemCodeAttempt,
    RedeemCodesResult,
    Stage0Result,
    Stage0To2Result,
    Stage1Result,
    Stage2Result,
    Stage3Result,
    Stage3To6Result,
    Stage4Result,
    Stage5BacktrackResult,
    Stage6Result,
    TrialDungeonEntryResult,
    TrialDungeonsResult,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import (
    CircuitBreakerTrippedError,
    GuardedCycleOutcome,
    SafetyRuntime,
)
from backend.engine.scheduling_projector import (
    CANONICAL_CROP_ORDER,
    DEFAULT_CROP_YIELD_PER_PLOT,
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    RecipeNode,
    SchedulingProjection,
    normalize_factory_to_short,
    plan_arsenal_factory_restock,
    plan_seed_factory_restock,
)
from backend.engine.stage0_2_pipeline import (
    ALLIANCE_BOTTOM_TAB_PT,
    ALLIANCE_CITIES_CLOSE_X_PT,
    ALLIANCE_CITIES_ENTRY_PT,
    ALLIANCE_REC_BADGE_ROI,
    ALLIANCE_REC_CITY_CARD_PT,
    DEFAULT_FACTORY_QUEUE_CAPACITY,
    FACTORY_CLAIMABLE_PT,
    FACTORY_CLAIMABLE_ROI,
    FACTORY_DETAIL_ROI,
    FACTORY_NEXT_ARROW_PT,
    FACTORY_PREV_ARROW_PT,
    FACTORY_SLOT1_COUNTDOWN_ROI,
    FACTORY_TITLE_ROI,
    FARM_ENTRY_PT,
    GUILD_SUBMIT_BTN_PT,
    MAX_FACTORY_LOOP_STEPS,
    RED_BACK_PT,
    START_FACTORY_PT,
    TRADE_BERTH_SPECS,
    TRADE_CLOSE_X_PT,
    TRADE_CRATE_CARD_DISMISS_PT,
    TRADE_CRATE_DETAIL_ROI,
    TRADE_CRATE_LOAD_BTN_PT,
    TRADE_CRATE_XS,
    TRADE_PORT_SHORTCUT_PT,
    Stage0To2Pipeline,
    parse_duration_seconds,
    parse_factory_title,
)
from backend.vision.calibration import check_forbidden_click, crop_ref
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.pipeline import blue_pixel_ratio, green_pixel_ratio, parse_fraction
from backend.vision.ports import (
    CapturedFrame,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

# ---------------------------------------------------------------------------
# 阶段 3：基础原料 7 行水位条与三大主动采集子场景（全部避开 9 类付费硬黑名单）
# ---------------------------------------------------------------------------

RAW_MATERIAL_BAR_ROI: tuple[int, int, int, int] = (40, 235, 340, 520)
GATHER_AUTO_BTN_ROI: tuple[int, int, int, int] = (740, 1475, 855, 1550)
GATHER_STATUS_ROI: tuple[int, int, int, int] = (120, 160, 740, 360)

# 内置 ⚙️ 自动按钮点击点取上沿 (795, 1500)，严格位于 right_shop_and_packs_col (y2=1465) 下方
# 且位于 resident_active_refresh (y1=1515) 上方，零重叠 9 类硬黑名单
GATHER_AUTO_BTN_PT: tuple[float, float] = (795.0, 1500.0)
GATHER_SUBSCENE_BACK_PT: tuple[float, float] = (75.0, 1525.0)
GATHER_ENTER_MODAL_BTN_PT: tuple[float, float] = (447.0, 1020.0)

GATHER_SCENE_SPECS: tuple[
    tuple[Literal["拾荒", "钓鱼", "潜水"], str, tuple[str, ...], tuple[float, float]], ...
] = (
    ("拾荒", "salvage", ("木材", "塑料", "碎布"), (560.0, 1080.0)),
    ("钓鱼", "fishing", ("鱼",), (520.0, 1140.0)),
    ("潜水", "diving", ("废金属", "玻璃", "海藻"), (620.0, 1120.0)),
)

GATHER_WATERMARK_THRESHOLD = 0.80

# ---------------------------------------------------------------------------
# 阶段 4：农田补种（13 种种子袋 + 耕地落点）与工厂二趟排产坐标/常量（全部零重叠 9 类硬黑名单）
# ---------------------------------------------------------------------------

FARM_SEED_BAG_PTS: dict[str, tuple[float, float]] = {
    "小麦": (96.0, 1365.0),
    "玉米": (200.0, 1365.0),
    "土豆": (304.0, 1365.0),
    "番茄": (408.0, 1365.0),
    "胡萝卜": (512.0, 1365.0),
    "卷心菜": (616.0, 1365.0),
    "大豆": (96.0, 1455.0),
    "南瓜": (200.0, 1455.0),
    "辣椒": (304.0, 1455.0),
    "茄子": (408.0, 1455.0),
    "花菜": (512.0, 1455.0),
    "可可豆": (616.0, 1455.0),
    "橡胶": (96.0, 1545.0),
}

FARM_PLOT_TARGET_PTS: tuple[tuple[float, float], ...] = (
    (150.0, 1080.0),
    (230.0, 1080.0),
    (310.0, 1080.0),
    (390.0, 1080.0),
    (150.0, 1140.0),
    (230.0, 1140.0),
    (310.0, 1140.0),
    (390.0, 1140.0),
    (190.0, 1040.0),
    (270.0, 1040.0),
    (350.0, 1040.0),
    (430.0, 1040.0),
)

FACTORY_RECIPE_SLOT_XS: tuple[float, ...] = (140.0, 260.0, 380.0, 500.0, 620.0)
FACTORY_RECIPE_SLOT_YS: tuple[float, ...] = (1040.0, 1145.0)
FACTORY_PRODUCE_BTN_PT: tuple[float, float] = (670.0, 1568.0)
FACTORY_TOAST_ROI: tuple[int, int, int, int] = (200, 600, 700, 700)
MAX_IDLE_INSTANT_PER_BUILDING = 10

# ---------------------------------------------------------------------------
# 阶段 6：分层低频冷却常量与安全交互坐标（全部零重叠 9 类付费硬黑名单）
# ---------------------------------------------------------------------------

FLOATER_COOLDOWN_MS = 15 * 60 * 1000
FIVE_HOUR_BASE_MS = 5 * 3600 * 1000
FIVE_HOUR_JITTER_RATIO = 0.20
EVENING_TASKS_HOUR_SHANGHAI = 20

STAGE_BOTTOM_TAB_PT: tuple[float, float] = (85.0, 1610.0)
BASE_BOTTOM_TAB_PT: tuple[float, float] = (220.0, 1610.0)
IDLE_CHEST_TV_PT: tuple[float, float] = (90.0, 1280.0)
IDLE_CHEST_MODAL_ROI: tuple[int, int, int, int] = (140, 380, 740, 1180)
IDLE_CHEST_CLAIM_PT: tuple[float, float] = (630.0, 1353.0)
HANGUP_CLOSE_X_PT: tuple[float, float] = (822.0, 355.0)
CONGRATS_DISMISS_PT: tuple[float, float] = (560.0, 1480.0)

FACILITY_BUBBLE_ROI: tuple[int, int, int, int] = (340, 520, 670, 860)
FACILITY_BUBBLE_FALLBACK_PT: tuple[float, float] = (505.0, 690.0)

CHALLENGE_BOTTOM_TAB_PT: tuple[float, float] = (505.0, 1610.0)
TRIAL_DRAWER_ENTRY_PT: tuple[float, float] = (404.0, 1430.0)
TRIAL_SWEEP_BTN_ROI: tuple[int, int, int, int] = (580, 595, 865, 705)
# 纯免费扫荡安全落点 x=630 (< 675)，严格远离 trial_sweep_diamond_btn (675..855, 595..705)
TRIAL_FREE_SWEEP_BTN_PT: tuple[float, float] = (630.0, 650.0)
MAX_FREE_SWEEPS_PER_TRIAL = 5

TRIAL_TAB_SPECS: tuple[tuple[Literal["heroExp", "forge", "petExp"], str, tuple[float, float]], ...] = (
    ("heroExp", "英雄经验", (180.0, 1560.0)),
    ("forge", "强化石", (540.0, 1560.0)),
    ("petExp", "海兽经验", (680.0, 1560.0)),
)

TRIAL_PAID_OR_AD_KEYWORDS: tuple[str, ...] = (
    "💎",
    "钻",
    "钻石",
    "购买",
    "元宝",
    "📺",
    "广告",
    "观看",
    "视频",
    "50",
    "100",
)
TRIAL_EXHAUSTED_KEYWORDS: tuple[str, ...] = (
    "已用完",
    "已耗尽",
    "今日已达上限",
    "剩余次数:0",
    "剩余次数: 0",
    "剩余免费:0",
    "剩余免费: 0",
    "0/2",
    "暂无免费",
)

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


def _shanghai_day_key(now_ms: int) -> str:
    return datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")


def parse_basic_material_bar(
    lines: list[OcrLine],
    *,
    fallback_stock: Mapping[str, int] | None = None,
    gatherable_gaps: Mapping[str, int] | None = None,
) -> dict[str, BasicMaterialStatus]:
    """解析主界面 7 行基础原料水位 OCR（支持 `木材: 300/500`、`鱼 75%`、`木材 已满仓` 等格式）。"""
    stock_fb = fallback_stock or {}
    gaps = gatherable_gaps or {}
    parsed: dict[str, BasicMaterialStatus] = {}

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        for mat_name, scene in GATHERABLE_RAW_MATERIALS.items():
            if mat_name not in txt:
                continue
            is_full = ("已满仓" in txt) or ("满仓" in txt)
            owned: int | None = None
            cap: int | None = None
            ratio: float | None = None

            frac_m = re.search(r"(\d+)\s*/\s*(\d+)", txt)
            if frac_m:
                owned = int(frac_m.group(1))
                cap = int(frac_m.group(2))
                if cap > 0:
                    ratio = min(1.0, owned / cap)
                    if owned >= cap:
                        is_full = True
            else:
                pct_m = re.search(r"(\d+(?:\.\d+)?)\s*%", txt)
                if pct_m:
                    ratio = max(0.0, min(1.0, float(pct_m.group(1)) / 100.0))
                    if ratio >= 1.0:
                        is_full = True

            if is_full and ratio is None:
                ratio = 1.0
            if owned is None and mat_name in stock_fb:
                owned = max(0, int(stock_fb[mat_name]))

            parsed[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned,
                cap=cap,
                ratio=ratio,
                is_full=is_full,
                gap_demand=max(0, int(gaps.get(mat_name, 0))),
            )

    for mat_name, scene in GATHERABLE_RAW_MATERIALS.items():
        if mat_name not in parsed:
            owned_fb = max(0, int(stock_fb[mat_name])) if mat_name in stock_fb else None
            parsed[mat_name] = BasicMaterialStatus(
                material=mat_name,
                scene=scene,
                owned=owned_fb,
                cap=None,
                ratio=None,
                is_full=False,
                gap_demand=max(0, int(gaps.get(mat_name, 0))),
            )

    return parsed


def parse_gather_subscene_status(
    lines: list[OcrLine],
    materials: tuple[str, ...],
) -> tuple[dict[str, int], set[str], int | None]:
    """解析拾荒/钓鱼/潜水子场景顶部采集增量、单项满仓标记及潜水氧气剩余秒数。"""
    gained: dict[str, int] = {}
    full_materials: set[str] = set()
    oxygen_secs: int | None = None

    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if "氧气" in txt:
            if "耗尽" in txt or "已空" in txt or "00:00:00" in txt:
                oxygen_secs = 0
            else:
                oxygen_secs = parse_duration_seconds(txt)

        for mat in materials:
            if mat not in txt:
                continue
            if "已满仓" in txt or "满仓" in txt:
                full_materials.add(mat)
            m = re.search(rf"{re.escape(mat)}\s*(?:[:：+xX×]|\s)\s*\+?(\d+)", txt)
            if m:
                gained[mat] = max(gained.get(mat, 0), int(m.group(1)))

    return gained, full_materials, oxygen_secs


class Stage3To6Pipeline:
    """单轮 7 阶段巡检流水线后半程（阶段 3、阶段 4、阶段 5、阶段 6）纯核心编排器。"""

    def __init__(
        self,
        *,
        ports: PlatformPorts,
        safety: SafetyRuntime,
        sink: EngineSink,
        account_id: int,
        projection: SchedulingProjection,
        recipes: Mapping[str, RecipeNode] | None = None,
        rng: random.Random | None = None,
        post_click_settle_s: float = 0.20,
    ) -> None:
        self.ports = ports
        self.safety = safety
        self.sink = sink
        self.account_id = int(account_id)
        self.projection = projection
        self.recipes: Mapping[str, RecipeNode] = (
            DEFAULT_RECIPE_CATALOG if recipes is None else recipes
        )
        self.rng = random.Random(42) if rng is None else rng
        self.post_click_settle_s = max(0.0, float(post_click_settle_s))

    # ------------------------------------------------------------------
    # Common Safe Helpers
    # ------------------------------------------------------------------

    def _raise_if_interrupted(self) -> None:
        reason = self.safety.check_interrupt()
        if reason is not None:
            raise OperationInterruptedError(reason, signal_kind=reason)

    def _sleep(self, duration_s: float) -> None:
        if duration_s <= 0.0:
            self._raise_if_interrupted()
            return
        self.ports.clock.sleep_interruptible(
            duration_s,
            interrupt_check=self.safety.check_interrupt,
            slice_s=0.05,
        )

    def _click(
        self,
        x: float,
        y: float,
        *,
        label: str,
        safe_radius_px: float | None = None,
        settle_s: float | None = None,
    ) -> None:
        self._raise_if_interrupted()
        self.ports.input_driver.click(x, y, safe_radius_px=safe_radius_px, label=label)
        self._sleep(self.post_click_settle_s if settle_s is None else settle_s)

    def _click_verified_modal_control(
        self,
        frame: CapturedFrame,
        *,
        anchor_name: str,
        expected_pt: tuple[float, float] | None,
        panel_verified: bool,
        label: str,
        safe_radius_px: float | None = None,
        settle_s: float | None = None,
    ) -> bool:
        """基于当前实时帧签发不可伪造的 VerifiedAnchorProof 后再点击覆盖右侧商城列的合法模态/面板控件。"""
        self._raise_if_interrupted()
        issuer = getattr(self.ports.vision, "issue_modal_control_proof", None)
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
        driver = self.ports.input_driver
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
        self._sleep(self.post_click_settle_s if settle_s is None else settle_s)
        return True

    def _pause_instant_craft(self) -> None:
        driver = self.ports.input_driver
        if isinstance(driver, HumanizedInputDriver):
            driver.pause_instant_craft()
        else:
            self._raise_if_interrupted()

    def _capture(self) -> CapturedFrame:
        self._raise_if_interrupted()
        return self.ports.window.capture_frame()

    def _ocr(
        self,
        frame: CapturedFrame,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str,
    ) -> list[OcrLine]:
        try:
            return self.ports.vision.ocr_roi(
                frame.frame_bgr,
                roi,
                frame_id=frame.frame_id,
                roi_name=roi_name,
            )
        except RuntimeError:
            return []

    def _dismiss_shortage_modal_if_present(self, frame: CapturedFrame) -> bool:
        try:
            triggered, _ = self.ports.vision.detect_shortage_modal(
                frame.frame_bgr, frame_id=frame.frame_id
            )
        except RuntimeError:
            triggered = False
        if not triggered:
            return False
        return self._click_verified_modal_control(
            frame,
            anchor_name="shortage_modal_close_x",
            expected_pt=(782.0, 425.0),
            panel_verified=True,
            label="stage3_6_shortage_modal_close",
            safe_radius_px=4.0,
        )

    # ------------------------------------------------------------------
    # Stage 3: Basic Raw Material Auto-Gather (拾荒 / 钓鱼 / 潜水)
    # ------------------------------------------------------------------

    async def run_stage3(
        self,
        stage1: Stage1Result,
        stage2: Stage2Result,
        *,
        desired_config: Mapping[str, Any] | None = None,
        watermark_threshold: float = GATHER_WATERMARK_THRESHOLD,
        max_polls_per_scene: int = 8,
        poll_interval_s: float = 1.0,
        exit_settle_s: float = 1.3,
        verify_hud_on_return: bool = True,
    ) -> Stage3Result:
        """执行阶段 3：读取 7 类基础原料水位 + 结合阶段 2 gatherable 缺口按需切入拾荒/钓鱼/潜水自动补采。"""
        self._raise_if_interrupted()

        gather_cfg = (
            desired_config.get("gather", {})
            if isinstance(desired_config, Mapping)
            and isinstance(desired_config.get("gather"), Mapping)
            else None
        )

        updated_stock: dict[str, int] = {
            str(k): max(0, int(v)) for k, v in stage2.remaining_free_inventory.items()
        }
        for k, v in stage1.stock.items():
            updated_stock.setdefault(str(k), max(0, int(v)))

        hud_frame = self._capture()
        bar_lines = self._ocr(hud_frame, RAW_MATERIAL_BAR_ROI, roi_name="basic_materials_bar")
        statuses = parse_basic_material_bar(
            bar_lines,
            fallback_stock=updated_stock,
            gatherable_gaps=stage2.gatherable_net_gaps,
        )
        for mat_name, st in statuses.items():
            if st.owned is not None:
                updated_stock[mat_name] = st.owned

        all_full = all(st.is_full for st in statuses.values())
        if all_full:
            skipped_runs = tuple(
                GatherSceneRun(
                    scene=scene,
                    config_key=cfg_key,
                    materials=mats,
                    triggered=False,
                    entered=False,
                    skipped_reason="warehouse_full",
                )
                for scene, cfg_key, mats, _entry_pt in GATHER_SCENE_SPECS
            )
            return Stage3Result(
                material_statuses=statuses,
                scene_runs=skipped_runs,
                scenes_entered=(),
                gained_materials={},
                updated_stock=updated_stock,
                all_full_skipped=True,
            )

        scene_runs: list[GatherSceneRun] = []
        scenes_entered: list[str] = []
        total_gained: dict[str, int] = {}

        for scene, cfg_key, mats, entry_pt in GATHER_SCENE_SPECS:
            self._raise_if_interrupted()
            scene_enabled = True if gather_cfg is None else bool(gather_cfg.get(cfg_key, False))
            mat_statuses = [statuses[m] for m in mats]

            if all(st.is_full for st in mat_statuses):
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=False,
                        entered=False,
                        skipped_reason="warehouse_full",
                    )
                )
                continue

            needs_gather = any(
                (not st.is_full)
                and (
                    (st.ratio is not None and st.ratio < watermark_threshold)
                    or st.gap_demand > 0
                )
                for st in mat_statuses
            )
            if not needs_gather:
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=False,
                        entered=False,
                        skipped_reason="above_threshold_and_no_gap",
                    )
                )
                continue

            if not scene_enabled:
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=True,
                        entered=False,
                        skipped_reason="switch_disabled",
                    )
                )
                continue

            # 进入采集子场景
            self._click(
                entry_pt[0],
                entry_pt[1],
                label=f"stage3:open_facility:{cfg_key}",
                safe_radius_px=6.0,
            )
            self._click(
                GATHER_ENTER_MODAL_BTN_PT[0],
                GATHER_ENTER_MODAL_BTN_PT[1],
                label=f"stage3:enter_scene:{cfg_key}",
                safe_radius_px=6.0,
            )
            init_frame = self._capture()
            auto_lines = self._ocr(init_frame, GATHER_AUTO_BTN_ROI, roi_name="gather_auto_btn")
            auto_text = "".join(line.text for line in auto_lines)
            auto_already_on = ("已开启" in auto_text) or (
                blue_pixel_ratio(
                    init_frame.frame_bgr[
                        GATHER_AUTO_BTN_ROI[1] : GATHER_AUTO_BTN_ROI[3],
                        GATHER_AUTO_BTN_ROI[0] : GATHER_AUTO_BTN_ROI[2],
                    ]
                )
                > 0.25
            )
            auto_enabled = auto_already_on
            if not auto_already_on:
                self._click(
                    GATHER_AUTO_BTN_PT[0],
                    GATHER_AUTO_BTN_PT[1],
                    label=f"stage3:enable_auto:{cfg_key}",
                    safe_radius_px=6.0,
                )
                auto_enabled = True

            scene_gained: dict[str, int] = {}
            scene_full_mats: set[str] = {st.material for st in mat_statuses if st.is_full}
            stop_reason = "max_polls_reached"
            polls_executed = 0

            for _poll in range(max(1, int(max_polls_per_scene))):
                self._sleep(poll_interval_s)
                poll_frame = self._capture()
                polls_executed += 1
                status_lines = self._ocr(
                    poll_frame,
                    GATHER_STATUS_ROI,
                    roi_name=f"gather_{cfg_key}_status",
                )
                poll_gained, poll_full, oxygen_secs = parse_gather_subscene_status(
                    status_lines, mats
                )
                for m_name, qty in poll_gained.items():
                    scene_gained[m_name] = max(scene_gained.get(m_name, 0), qty)
                scene_full_mats.update(poll_full)

                # 1. 潜水氧气耗尽立即安全退出
                if scene == "潜水" and oxygen_secs is not None and oxygen_secs <= 0:
                    stop_reason = "oxygen_depleted"
                    break

                # 2. 满仓检查（所有目标原料满仓或达上限）
                all_scene_full = True
                all_targets_met = True
                for st in mat_statuses:
                    gained_m = scene_gained.get(st.material, 0)
                    base_owned = st.owned if st.owned is not None else updated_stock.get(st.material, 0)
                    projected = base_owned + gained_m
                    is_mat_full = (st.material in scene_full_mats) or (
                        st.cap is not None and st.cap > 0 and projected >= st.cap
                    )
                    if is_mat_full:
                        scene_full_mats.add(st.material)
                    else:
                        all_scene_full = False

                    # 检查该原料是否已达 80% 水位且覆盖 gatherable 缺口
                    watermark_ok = True
                    if st.cap is not None and st.cap > 0:
                        watermark_ok = (projected / st.cap) >= watermark_threshold
                    gap_ok = gained_m >= st.gap_demand if st.gap_demand > 0 else True
                    if not (is_mat_full or (watermark_ok and gap_ok)):
                        all_targets_met = False

                if all_scene_full:
                    stop_reason = "full"
                    break
                if all_targets_met:
                    stop_reason = "target_met"
                    break

            # 安全退出子场景返回基地
            self._click(
                GATHER_SUBSCENE_BACK_PT[0],
                GATHER_SUBSCENE_BACK_PT[1],
                label=f"stage3:exit_scene:{cfg_key}",
                safe_radius_px=6.0,
                settle_s=exit_settle_s,
            )
            hud_ok = True
            breaker = None
            if verify_hud_on_return:
                hud_ok, breaker = await self.safety.resolve_connectivity_and_hud(
                    desired_config=desired_config,
                    stage=f"stage3_return_{cfg_key}",
                )
            if not hud_ok:
                scenes_entered.append(scene)
                scene_runs.append(
                    GatherSceneRun(
                        scene=scene,
                        config_key=cfg_key,
                        materials=mats,
                        triggered=True,
                        entered=True,
                        auto_enabled=auto_enabled,
                        stop_reason=stop_reason,
                        polls_executed=polls_executed,
                        gained=scene_gained,
                        hud_gate_passed_on_return=False,
                    )
                )
                return Stage3Result(
                    material_statuses=statuses,
                    scene_runs=tuple(scene_runs),
                    scenes_entered=tuple(scenes_entered),
                    gained_materials=total_gained,
                    updated_stock=updated_stock,
                    all_full_skipped=False,
                    hud_gate_passed=False,
                    circuit_breaker=breaker,
                )

            # 同步更新内存库存与水位快照
            for st in mat_statuses:
                gained_m = scene_gained.get(st.material, 0)
                if gained_m > 0:
                    total_gained[st.material] = total_gained.get(st.material, 0) + gained_m
                base_owned = st.owned if st.owned is not None else updated_stock.get(st.material, 0)
                new_owned = base_owned + gained_m
                if st.cap is not None and st.cap > 0:
                    new_owned = min(st.cap, new_owned)
                    new_ratio = min(1.0, new_owned / st.cap)
                else:
                    new_ratio = 1.0 if st.material in scene_full_mats else st.ratio
                updated_stock[st.material] = new_owned
                statuses[st.material] = BasicMaterialStatus(
                    material=st.material,
                    scene=st.scene,
                    owned=new_owned,
                    cap=st.cap,
                    ratio=new_ratio,
                    is_full=(st.material in scene_full_mats) or (
                        st.cap is not None and st.cap > 0 and new_owned >= st.cap
                    ),
                    gap_demand=max(0, st.gap_demand - gained_m),
                )

            scenes_entered.append(scene)
            scene_runs.append(
                GatherSceneRun(
                    scene=scene,
                    config_key=cfg_key,
                    materials=mats,
                    triggered=True,
                    entered=True,
                    auto_enabled=auto_enabled,
                    stop_reason=stop_reason,
                    polls_executed=polls_executed,
                    gained=scene_gained,
                    hud_gate_passed_on_return=hud_ok,
                )
            )

        return Stage3Result(
            material_statuses=statuses,
            scene_runs=tuple(scene_runs),
            scenes_entered=tuple(scenes_entered),
            gained_materials=total_gained,
            updated_stock=updated_stock,
            all_full_skipped=False,
        )

    # ------------------------------------------------------------------
    # Stage 4: Farm Replant (demand / custom / automatic) & Factory Pass 2
    # ------------------------------------------------------------------

    def _step_factory_ring(
        self,
        direction: str = "next",
        *,
        frame: CapturedFrame,
        panel_verified: bool = True,
        stage_prefix: str = "stage4",
    ) -> bool:
        if direction == "prev":
            self._click(
                FACTORY_PREV_ARROW_PT[0],
                FACTORY_PREV_ARROW_PT[1],
                label=f"{stage_prefix}:factory_prev_arrow",
                safe_radius_px=6.0,
            )
            return True
        return self._click_verified_modal_control(
            frame,
            anchor_name="factory_next_arrow",
            expected_pt=FACTORY_NEXT_ARROW_PT,
            panel_verified=panel_verified,
            label=f"{stage_prefix}:factory_next_arrow",
            safe_radius_px=6.0,
        )

    @staticmethod
    def _recipe_slot_point(node: RecipeNode | None, fallback_idx: int = 0) -> tuple[float, float]:
        slot_idx = (
            int(node.slot)
            if (node is not None and node.slot is not None and node.slot >= 0)
            else fallback_idx
        )
        col = slot_idx % len(FACTORY_RECIPE_SLOT_XS)
        row = (slot_idx // len(FACTORY_RECIPE_SLOT_XS)) % len(FACTORY_RECIPE_SLOT_YS)
        return (FACTORY_RECIPE_SLOT_XS[col], FACTORY_RECIPE_SLOT_YS[row])

    async def _run_stage4_farm_replant(
        self,
        stage0_to_2: Stage0To2Result,
        *,
        working_stock: dict[str, int],
        working_in_progress: dict[str, int],
    ) -> FarmReplantResult:
        """执行阶段 4A 农田补种：支持 demand / custom / automatic 三模式贝塞尔拖拽并持久化地块台账。"""
        farm_cfg = self.projection.farm
        stage1_farm = stage0_to_2.stage1.farm

        if not farm_cfg.enabled or not farm_cfg.planting_enabled:
            return FarmReplantResult(
                enabled=farm_cfg.enabled,
                plant_mode=farm_cfg.plant_mode,
                skipped_reason="planting_disabled",
            )
        if stage1_farm.degraded or self.safety.degradation.is_building_degraded("农田"):
            return FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                degraded=True,
                skipped_reason="farm_degraded",
            )

        available_empty = max(0, int(stage1_farm.empty_plots) + int(stage1_farm.harvested_plots))
        if available_empty <= 0:
            return FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=0,
                skipped_reason="no_empty_plots",
            )

        runtime_state = await self.sink.get_runtime_state(self.account_id)
        existing_plots_raw = dict(runtime_state.get("farmPlots") or {})

        # 阶段 1 收割了 harvested_plots 块成熟地块：按最旧播种时间移除对应台账条目以释放地块编号
        removed_plot_ids: list[int] = []
        if stage1_farm.harvested_plots > 0 and existing_plots_raw:
            sorted_existing = sorted(
                existing_plots_raw.values(),
                key=lambda item: (int(item.get("plantedAt") or 0), int(item.get("plotIndex", 0))),
            )
            for entry in sorted_existing[: stage1_farm.harvested_plots]:
                pidx = int(entry.get("plotIndex", 0))
                removed_plot_ids.append(pidx)
                existing_plots_raw.pop(str(pidx), None)

        yield_per_plot = max(1, int(farm_cfg.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))

        # 组装种子库存与作物库存（含仍在田地块台账）
        seed_stock: dict[str, int] = dict(stage1_farm.seed_stock)
        for crop_name in CANONICAL_CROP_ORDER:
            s_name = f"{crop_name}种子"
            if s_name in working_stock:
                seed_stock[s_name] = max(seed_stock.get(s_name, 0), working_stock[s_name])

        crop_stock: dict[str, int] = dict(stage1_farm.crop_stock)
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name in working_stock:
                crop_stock[crop_name] = max(0, int(working_stock[crop_name]))

        growing_yield: dict[str, int] = {}
        for entry in existing_plots_raw.values():
            c_name = str(entry.get("crop", "") or "").strip()
            if c_name:
                growing_yield[c_name] = growing_yield.get(c_name, 0) + yield_per_plot

        # 根据三模式规划待播种作物列表（每个元素代表 1 块空地）
        plant_plan: list[tuple[str, str]] = []
        temp_seeds = dict(seed_stock)
        remaining_empty = available_empty

        priority_order = [t.item_id for t in farm_cfg.crop_targets]
        for crop_name in CANONICAL_CROP_ORDER:
            if crop_name not in priority_order:
                priority_order.append(crop_name)

        if farm_cfg.plant_mode == "demand":
            gaps = stage0_to_2.stage2.farm_crop_gaps
            ordered_crops = [c for c in priority_order if c in gaps] + [
                c for c in gaps if c not in priority_order
            ]
            for crop_name in ordered_crops:
                if remaining_empty <= 0:
                    break
                gap = gaps[crop_name]
                seed_item = gap.seed_item or f"{crop_name}种子"
                can_plant = min(remaining_empty, gap.plots_needed, max(0, temp_seeds.get(seed_item, 0)))
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        elif farm_cfg.plant_mode == "custom":
            for target in farm_cfg.active_crop_targets:
                if remaining_empty <= 0:
                    break
                crop_name = target.item_id
                seed_item = target.seed_item or f"{crop_name}种子"
                cur_total = crop_stock.get(crop_name, 0) + growing_yield.get(crop_name, 0)
                gap_qty = max(0, target.stock - cur_total)
                if gap_qty <= 0:
                    continue
                plots_needed = math.ceil(gap_qty / yield_per_plot)
                can_plant = min(remaining_empty, plots_needed, max(0, temp_seeds.get(seed_item, 0)))
                for _ in range(can_plant):
                    plant_plan.append((crop_name, seed_item))
                    temp_seeds[seed_item] = temp_seeds.get(seed_item, 0) - 1
                    remaining_empty -= 1

        else:
            # automatic 模式：绝不点击 farm_auto_plant_vip，按当前总库存（现货+在田）最低优先顺序补种
            projected_totals = {
                c: crop_stock.get(c, 0) + growing_yield.get(c, 0) for c in priority_order
            }
            while remaining_empty > 0:
                candidates = [
                    c
                    for c in priority_order
                    if temp_seeds.get(f"{c}种子", 0) > 0
                ]
                if not candidates:
                    break
                candidates.sort(key=lambda c: (projected_totals.get(c, 0), priority_order.index(c)))
                chosen = candidates[0]
                seed_item = f"{chosen}种子"
                plant_plan.append((chosen, seed_item))
                temp_seeds[seed_item] -= 1
                projected_totals[chosen] = projected_totals.get(chosen, 0) + yield_per_plot
                remaining_empty -= 1

        if not plant_plan:
            if removed_plot_ids:
                await self.sink.upsert_farm_plots(
                    self.account_id,
                    {},
                    remove_plots=removed_plot_ids,
                    now_ms=self.ports.clock.now_ms(),
                )
            return FarmReplantResult(
                enabled=True,
                plant_mode=farm_cfg.plant_mode,
                available_empty_plots=available_empty,
                skipped_reason="no_seed_or_demand_to_plant",
                persisted_farm_plots=existing_plots_raw,
            )

        # 打开农田面板执行贝塞尔变速拖拽补种（严禁触碰 farm_auto_plant_vip）
        self._click(FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="stage4:farm:open")
        farm_frame = self._capture()
        self._dismiss_shortage_modal_if_present(farm_frame)

        occupied_indices = {int(k) for k in existing_plots_raw.keys() if str(k).isdigit()}
        planted_records: list[FarmPlantingRecord] = []
        planted_by_crop: dict[str, int] = {}
        new_plot_entries: dict[int, dict[str, Any]] = {}

        next_plot_candidate = 0
        for crop_name, seed_item in plant_plan:
            while next_plot_candidate in occupied_indices:
                next_plot_candidate += 1
            plot_idx = next_plot_candidate
            occupied_indices.add(plot_idx)

            bag_pt = FARM_SEED_BAG_PTS.get(crop_name, FARM_SEED_BAG_PTS["小麦"])
            plot_pt = FARM_PLOT_TARGET_PTS[plot_idx % len(FARM_PLOT_TARGET_PTS)]
            self._raise_if_interrupted()
            self.ports.input_driver.drag(
                bag_pt[0],
                bag_pt[1],
                plot_pt[0],
                plot_pt[1],
                label=f"stage4:farm_plant:{crop_name}:plot_{plot_idx}",
            )
            self._sleep(self.post_click_settle_s)
            now_ms = self.ports.clock.now_ms()

            working_stock[seed_item] = max(0, working_stock.get(seed_item, 0) - 1)
            working_in_progress[crop_name] = working_in_progress.get(crop_name, 0) + yield_per_plot
            planted_by_crop[crop_name] = planted_by_crop.get(crop_name, 0) + 1
            planted_records.append(
                FarmPlantingRecord(
                    plot_index=plot_idx,
                    crop=crop_name,
                    seed_item=seed_item,
                    planted_at_ms=now_ms,
                )
            )
            new_plot_entries[plot_idx] = {
                "plotIndex": plot_idx,
                "crop": crop_name,
                "plantedAt": now_ms,
            }

        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage4:farm:close")

        saved_state = await self.sink.upsert_farm_plots(
            self.account_id,
            new_plot_entries,
            remove_plots=removed_plot_ids if removed_plot_ids else None,
            now_ms=self.ports.clock.now_ms(),
        )
        return FarmReplantResult(
            enabled=True,
            plant_mode=farm_cfg.plant_mode,
            available_empty_plots=available_empty,
            planted_records=tuple(planted_records),
            planted_by_crop=planted_by_crop,
            persisted_farm_plots=dict(saved_state.get("farmPlots") or {}),
        )

    @staticmethod
    def _has_ingredients(
        node: RecipeNode,
        stock: Mapping[str, int],
        reserved: Mapping[str, int] | None = None,
    ) -> bool:
        res_map = reserved or {}
        for ing_name, req_qty in node.ingredients:
            avail = max(0, int(stock.get(ing_name, 0)) - int(res_map.get(ing_name, 0)))
            if avail < req_qty:
                return False
        return True

    @staticmethod
    def _deduct_ingredients(node: RecipeNode, stock: dict[str, int]) -> None:
        for ing_name, req_qty in node.ingredients:
            stock[ing_name] = max(0, stock.get(ing_name, 0) - req_qty)

    def _compute_pending_ingredient_reservations(
        self,
        pending_gaps: Mapping[str, int],
    ) -> dict[str, int]:
        """汇总所有尚未满足/挂起刚性缺口所需的共享原料预留量，防止空闲排产偷吃紧缺原料。"""
        reserved: dict[str, int] = {}
        for item_name, qty in pending_gaps.items():
            if qty <= 0:
                continue
            node = self.recipes.get(item_name)
            if node is None:
                continue
            for ing_name, per_unit in node.ingredients:
                reserved[ing_name] = reserved.get(ing_name, 0) + qty * per_unit
        return reserved

    def _get_idle_candidates_for_building(
        self,
        official_name: str,
        *,
        working_stock: Mapping[str, int],
        working_in_progress: Mapping[str, int],
        farm_seed_demands: Mapping[str, int],
        building_level: int | None = None,
    ) -> list[tuple[str, int]]:
        """按建筑类型返回 (item_name, target_need_qty) 列表：常规厂 keepStock、淡水优先、选种厂双轨、兵工厂 6 项水位。"""
        fac_proj = self.projection.factory
        policy = fac_proj.get_building(official_name)
        if policy is None or not policy.produce_enabled:
            return []

        if official_name == "选种厂":
            planned_seeds = plan_seed_factory_restock(
                self.projection,
                seed_inventory=working_stock,
                seed_in_production=working_in_progress,
                farm_seed_demands=farm_seed_demands,
            )
            return [(k, v) for k, v in planned_seeds.items() if v > 0]

        if official_name == "兵工厂":
            planned_arsenal = plan_arsenal_factory_restock(
                self.projection,
                inventory=working_stock,
                in_production=working_in_progress,
            )
            return [(k, v) for k, v in planned_arsenal.items() if v > 0]

        if not policy.idle_restock_enabled:
            return []

        bldg_nodes = [
            n
            for n in self.recipes.values()
            if n.category == "crafted"
            and n.building_official == official_name
            and (
                building_level is None
                or n.unlock_level is None
                or n.unlock_level <= building_level
            )
        ]
        bldg_nodes.sort(key=lambda n: (999 if n.slot is None else n.slot, n.item))

        candidates: list[tuple[str, int]] = []
        # 海水提取厂淡水优先补仓
        if official_name == "海水提取厂" and fac_proj.fresh_water.enabled:
            fw_node = self.recipes.get("淡水")
            if fw_node is not None:
                fw_target = min(fac_proj.fresh_water.effective_stock, fw_node.stock_cap or self.projection.native_stock_cap)
                fw_cur = working_stock.get("淡水", 0) + working_in_progress.get("淡水", 0)
                fw_need = max(0, fw_target - fw_cur)
                if fw_need > 0:
                    candidates.append(("淡水", fw_need))

        for node in bldg_nodes:
            if official_name == "海水提取厂" and node.item == "淡水" and fac_proj.fresh_water.enabled:
                continue
            cap = node.stock_cap if node.stock_cap > 0 else self.projection.native_stock_cap
            target = min(policy.effective_keep_stock, cap)
            if target <= 0:
                continue
            cur = working_stock.get(node.item, 0) + working_in_progress.get(node.item, 0)
            need = max(0, target - cur)
            if need > 0:
                candidates.append((node.item, need))

        return candidates

    def _check_recipe_detail_precondition(
        self,
        frame: CapturedFrame,
    ) -> Literal["ok", "stock_cap", "shortage"]:
        """排产前详情卡实时 OCR 双重准入校验（ADR-0001）：
        1. 库存上限准入：`库存: X/Y` 且 X >= Y -> 立即返回 stock_cap，绝不盲点生产；
        2. 原料充足准入：任一材料 `<拥有>/<需求>` 满足 拥有 < 需求 -> 立即返回 shortage，绝不盲点生产触发缺货钻石弹窗。
        """
        detail_lines = self._ocr(frame, FACTORY_DETAIL_ROI, roi_name="factory_recipe_detail")
        if not detail_lines:
            detail_lines = self._ocr(frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")
        if not detail_lines:
            return "ok"

        for line in detail_lines:
            txt = line.text.strip()
            if not txt:
                continue
            stock_m = re.search(r"库存\s*[:：]?\s*(\d+)\s*/\s*(\d+)", txt)
            if stock_m:
                cur_qty = int(stock_m.group(1))
                cap_qty = int(stock_m.group(2))
                if cap_qty > 0 and cur_qty >= cap_qty:
                    return "stock_cap"
                continue
            if "已达上限" in txt:
                return "stock_cap"
            frac = parse_fraction(txt)
            if frac is not None:
                owned, need = frac
                if need > 0 and owned < need:
                    return "shortage"
        return "ok"

    def _try_click_produce_once(
        self,
        *,
        official_name: str,
        node: RecipeNode,
        slot_fallback_idx: int,
        is_instant_mode: bool,
    ) -> tuple[Literal["crafted_instant", "queued_long", "queue_full", "stock_cap", "shortage"], bool]:
        """执行单次安全点击生产：先选配方并校验详情卡库存/原料双重 OCR 准入，再点击生产并检查动态秒产信号。

        返回 (outcome, observed_instant_signal)。
        """
        slot_pt = self._recipe_slot_point(node, fallback_idx=slot_fallback_idx)
        self._click(
            slot_pt[0],
            slot_pt[1],
            label=f"stage4:select_recipe:{official_name}:{node.item}",
            safe_radius_px=4.0,
            settle_s=0.05 if is_instant_mode else None,
        )
        detail_frame = self._capture()
        if self._dismiss_shortage_modal_if_present(detail_frame):
            return "shortage", False
        detail_gate = self._check_recipe_detail_precondition(detail_frame)
        if detail_gate == "stock_cap":
            return "stock_cap", False
        if detail_gate == "shortage":
            return "shortage", False

        self._click(
            FACTORY_PRODUCE_BTN_PT[0],
            FACTORY_PRODUCE_BTN_PT[1],
            label=f"stage4:produce:{official_name}:{node.item}",
            safe_radius_px=6.0,
            settle_s=0.0,
        )
        if is_instant_mode:
            self._pause_instant_craft()
        else:
            self._sleep(self.post_click_settle_s)

        post_frame = self._capture()
        if self._dismiss_shortage_modal_if_present(post_frame):
            return "shortage", False

        toast_lines = self._ocr(post_frame, FACTORY_TOAST_ROI, roi_name="factory_toast")
        toast_text = "".join(line.text for line in toast_lines)
        if "队列已满" in toast_text:
            return "queue_full", False
        if "库存已达上限" in toast_text or "已达上限" in toast_text:
            return "stock_cap", False

        # 检测首槽倒计时 <= 5s 或瞬时出现 可领取 -> 动态自校准秒产并原地直领
        claim_lines = self._ocr(post_frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable")
        claim_text = "".join(line.text for line in claim_lines)
        slot1_lines = self._ocr(
            post_frame, FACTORY_SLOT1_COUNTDOWN_ROI, roi_name="factory_slot1_countdown"
        )
        slot1_text = " ".join(line.text.strip() for line in slot1_lines)
        rem_secs = parse_duration_seconds(slot1_text) if slot1_text else 0

        is_now_claimable = ("可领取" in claim_text) or ("领取" in claim_text) or ("可领取" in slot1_text)
        is_short_countdown = 0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS

        if is_instant_mode or is_now_claimable or is_short_countdown:
            if is_short_countdown and not is_now_claimable:
                self._sleep(float(rem_secs))
            self._click_verified_modal_control(
                post_frame,
                anchor_name="factory_claimable",
                expected_pt=FACTORY_CLAIMABLE_PT,
                panel_verified=True,
                label=f"stage4:instant_claim:{official_name}:{node.item}",
                safe_radius_px=4.0,
                settle_s=0.0,
            )
            return "crafted_instant", (is_now_claimable or is_short_countdown)

        return "queued_long", False

    async def run_stage4(
        self,
        stage0_to_2: Stage0To2Result,
        stage3: Stage3Result,
        *,
        factory_loop_direction: str = "next",
    ) -> Stage4Result:
        """执行阶段 4：农田三模式补种落盘 + 工厂二趟短路优化、顺手收货、秒产连搓/10件封顶、<=5s自校准与长耗时 6 槽排产。"""
        self._raise_if_interrupted()

        working_stock: dict[str, int] = dict(stage3.updated_stock)
        working_in_progress: dict[str, int] = dict(stage0_to_2.stage1.in_progress)

        # 1. 阶段 4A：农田补种与地块台账持久化
        farm_res = await self._run_stage4_farm_replant(
            stage0_to_2,
            working_stock=working_stock,
            working_in_progress=working_in_progress,
        )

        # 2. 阶段 4B：生产建筑二趟短路判定
        fac_proj = self.projection.factory
        if not fac_proj.enabled or not fac_proj.produce_enabled:
            return Stage4Result(
                farm=farm_res,
                pass2_short_circuited=True,
                pass2_skip_reason="factory_produce_disabled",
                updated_stock=working_stock,
                updated_in_progress=working_in_progress,
                pending_unmet_gaps=dict(stage0_to_2.stage2.long_craft_gaps),
            )

        stage1_factories = stage0_to_2.stage1.factories
        schedulable_snaps = [
            snap
            for name, snap in stage1_factories.items()
            if (not self.safety.degradation.is_building_degraded(name))
            and (
                (fac_proj.get_building(name) is None)
                or fac_proj.get_building(name).produce_enabled  # type: ignore[union-attr]
            )
        ]

        has_mandatory_instant_gaps = bool(stage0_to_2.stage2.instant_craft_gaps)
        if (
            schedulable_snaps
            and all(snap.free_slots == 0 for snap in schedulable_snaps)
            and not any(snap.claimed_finished for snap in schedulable_snaps)
            and not has_mandatory_instant_gaps
        ):
            return Stage4Result(
                farm=farm_res,
                pass2_short_circuited=True,
                pass2_skip_reason="all_factories_full_no_instant_gaps",
                updated_stock=working_stock,
                updated_in_progress=working_in_progress,
                pending_unmet_gaps=dict(stage0_to_2.stage2.long_craft_gaps),
            )

        # 3. 阶段 4B：动态 < / > 闭环二趟遍历每座生产建筑
        effective_instant_items: set[str] = (
            set(stage0_to_2.predicted_instant_items) | set(stage0_to_2.observed_instant_items)
        )
        newly_observed_instant: set[str] = set()

        remaining_instant_gaps: dict[str, dict[str, int]] = {
            b: dict(m) for b, m in stage0_to_2.stage2.instant_craft_gaps_by_building.items()
        }
        remaining_long_gaps: dict[str, dict[str, int]] = {
            b: dict(m) for b, m in stage0_to_2.stage2.long_craft_gaps_by_building.items()
        }
        farm_seed_demands: dict[str, int] = {
            gap.seed_item: gap.plots_needed
            for gap in stage0_to_2.stage2.farm_crop_gaps.values()
            if gap.plots_needed > 0 and gap.seed_item
        }

        buildings_out: dict[str, FactoryPass2BuildingResult] = {}
        visited_order: list[str] = []
        visited_set: set[str] = set()
        loop_closed = False
        instant_crafted_totals: dict[str, int] = {}
        long_queued_totals: dict[str, int] = {}

        self._click(START_FACTORY_PT[0], START_FACTORY_PT[1], label="stage4:open_start_factory")
        start_official: str | None = None

        for step_idx in range(MAX_FACTORY_LOOP_STEPS):
            self._raise_if_interrupted()
            frame = self._capture()
            shortage_dismissed = 1 if self._dismiss_shortage_modal_if_present(frame) else 0

            title_lines = self._ocr(frame, FACTORY_TITLE_ROI, roi_name="factory_title")
            official_name, parsed_level, _raw_title = parse_factory_title(title_lines)
            if official_name is None:
                if start_official is None and step_idx == 0:
                    break
                if not self._step_factory_ring(
                    factory_loop_direction, frame=frame, panel_verified=True, stage_prefix="stage4"
                ):
                    break
                continue

            if start_official is None:
                start_official = official_name
            elif official_name == start_official and len(visited_order) >= 1:
                loop_closed = True
                break

            if official_name in visited_set:
                break

            visited_order.append(official_name)
            visited_set.add(official_name)

            if self.safety.degradation.is_building_degraded(official_name):
                buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    skipped_reason="building_degraded",
                )
                if not self._step_factory_ring(
                    factory_loop_direction, frame=frame, panel_verified=True, stage_prefix="stage4"
                ):
                    break
                continue

            policy = fac_proj.get_building(official_name)
            collect_allowed = policy.collect_enabled if policy is not None else fac_proj.gain_enabled
            produce_allowed = policy.produce_enabled if policy is not None else fac_proj.produce_enabled

            snap1 = stage1_factories.get(official_name)
            free_slots = snap1.free_slots if snap1 is not None else DEFAULT_FACTORY_QUEUE_CAPACITY
            queue_cap = snap1.queue_capacity if snap1 is not None else DEFAULT_FACTORY_QUEUE_CAPACITY

            # (1) 顺手再点一次 可领取 收出阶段 2 交单腾出库容的待领成品
            claimed_freed = False
            claim_lines = self._ocr(frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable")
            claim_text = "".join(line.text for line in claim_lines)
            if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
                claimed_freed = self._click_verified_modal_control(
                    frame,
                    anchor_name="factory_claimable",
                    expected_pt=FACTORY_CLAIMABLE_PT,
                    panel_verified=True,
                    label=f"stage4:claim_freed:{official_name}",
                    safe_radius_px=4.0,
                )
                if claimed_freed:
                    free_slots = min(queue_cap, free_slots + 1)

            if not produce_allowed:
                buildings_out[official_name] = FactoryPass2BuildingResult(
                    official_name=official_name,
                    short_name=normalize_factory_to_short(official_name),
                    claimed_freed_storage=claimed_freed,
                    free_slots_after=free_slots,
                    skipped_reason="produce_disabled",
                    shortage_modal_dismissed=shortage_dismissed,
                )
                if not self._step_factory_ring(
                    factory_loop_direction, frame=frame, panel_verified=True, stage_prefix="stage4"
                ):
                    break
                continue

            inst_mandatory_done: dict[str, int] = {}
            inst_idle_done: dict[str, int] = {}
            long_mandatory_done: dict[str, int] = {}
            long_idle_done: dict[str, int] = {}
            bldg_new_instant: list[str] = []
            queue_full_hit = False

            # (2) 优先原地搓齐秒产刚性需求缺口（生产 -> 立即领取）
            bldg_inst_gaps = remaining_instant_gaps.get(official_name, {})
            for idx_item, (item_name, need_qty) in enumerate(list(bldg_inst_gaps.items())):
                node = self.recipes.get(item_name)
                if node is None or need_qty <= 0 or queue_full_hit:
                    continue
                cap = node.stock_cap if node.stock_cap > 0 else self.projection.native_stock_cap
                while bldg_inst_gaps.get(item_name, 0) > 0:
                    if working_stock.get(item_name, 0) >= cap:
                        break
                    if not self._has_ingredients(node, working_stock):
                        break
                    outcome, obs_flag = self._try_click_produce_once(
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=True,
                    )
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        break
                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    working_stock[item_name] = working_stock.get(item_name, 0) + produced
                    bldg_inst_gaps[item_name] = max(0, bldg_inst_gaps[item_name] - produced)
                    inst_mandatory_done[item_name] = inst_mandatory_done.get(item_name, 0) + produced
                    instant_crafted_totals[item_name] = (
                        instant_crafted_totals.get(item_name, 0) + produced
                    )
                    if obs_flag and item_name not in stage0_to_2.observed_instant_items:
                        effective_instant_items.add(item_name)
                        newly_observed_instant.add(item_name)
                        if item_name not in bldg_new_instant:
                            bldg_new_instant.append(item_name)

            # (3) 尝试排产本厂长耗时刚性缺口（含首槽 <= 5s 动态自校准转原地连搓）
            bldg_long_gaps = remaining_long_gaps.get(official_name, {})
            has_blocked_mandatory_gap = False
            for idx_item, (item_name, need_qty) in enumerate(list(bldg_long_gaps.items())):
                node = self.recipes.get(item_name)
                if node is None or need_qty <= 0:
                    continue
                cap = node.stock_cap if node.stock_cap > 0 else self.projection.native_stock_cap
                while bldg_long_gaps.get(item_name, 0) > 0:
                    is_now_instant = item_name in effective_instant_items
                    if (not is_now_instant) and free_slots <= 0:
                        break
                    if working_stock.get(item_name, 0) + working_in_progress.get(item_name, 0) >= cap:
                        break
                    if not self._has_ingredients(node, working_stock):
                        has_blocked_mandatory_gap = True
                        break
                    outcome, obs_flag = self._try_click_produce_once(
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=is_now_instant,
                    )
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        has_blocked_mandatory_gap = True
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        break

                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    bldg_long_gaps[item_name] = max(0, bldg_long_gaps[item_name] - produced)
                    if outcome == "crafted_instant":
                        working_stock[item_name] = working_stock.get(item_name, 0) + produced
                        inst_mandatory_done[item_name] = (
                            inst_mandatory_done.get(item_name, 0) + produced
                        )
                        instant_crafted_totals[item_name] = (
                            instant_crafted_totals.get(item_name, 0) + produced
                        )
                        if obs_flag or (item_name not in effective_instant_items):
                            effective_instant_items.add(item_name)
                            if item_name not in stage0_to_2.observed_instant_items:
                                newly_observed_instant.add(item_name)
                                if item_name not in bldg_new_instant:
                                    bldg_new_instant.append(item_name)
                    else:
                        working_in_progress[item_name] = (
                            working_in_progress.get(item_name, 0) + produced
                        )
                        free_slots = max(0, free_slots - 1)
                        long_mandatory_done[item_name] = (
                            long_mandatory_done.get(item_name, 0) + produced
                        )
                        long_queued_totals[item_name] = (
                            long_queued_totals.get(item_name, 0) + produced
                        )

                if bldg_long_gaps.get(item_name, 0) > 0 and not self._has_ingredients(
                    node, working_stock
                ):
                    has_blocked_mandatory_gap = True

            # 计算全部尚未满足的挂起刚性缺口及其共享原料预留（严禁空闲排产偷吃紧缺原料）
            all_pending_gaps: dict[str, int] = {}
            for gmap in (remaining_instant_gaps, remaining_long_gaps):
                for _b, items_map in gmap.items():
                    for k, v in items_map.items():
                        if v > 0:
                            all_pending_gaps[k] = all_pending_gaps.get(k, 0) + v
            shared_reserved = self._compute_pending_ingredient_reservations(all_pending_gaps)

            # (4) 空闲兜底秒产（单厂单轮严格封顶 10 件） + 长耗时空闲补库（若有前置挂起缺口至少预留 1 空槽）
            eff_bldg_level = parsed_level if parsed_level is not None else (snap1.level if snap1 is not None else None)
            idle_candidates = self._get_idle_candidates_for_building(
                official_name,
                working_stock=working_stock,
                working_in_progress=working_in_progress,
                farm_seed_demands=farm_seed_demands,
                building_level=eff_bldg_level,
            )

            # 4.1 空闲秒产（<= 10 件封顶，需有 >= 1 空槽可原地起停）
            idle_instant_count = 0
            if free_slots > 0 and not queue_full_hit:
                for idx_item, (item_name, need_qty) in enumerate(idle_candidates):
                    if idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING or queue_full_hit:
                        break
                    if item_name not in effective_instant_items:
                        continue
                    node = self.recipes.get(item_name)
                    if node is None:
                        continue
                    cap = node.stock_cap if node.stock_cap > 0 else self.projection.native_stock_cap
                    to_make = min(need_qty, MAX_IDLE_INSTANT_PER_BUILDING - idle_instant_count)
                    for _ in range(to_make):
                        if idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING:
                            break
                        if working_stock.get(item_name, 0) >= cap:
                            break
                        if not self._has_ingredients(node, working_stock, shared_reserved):
                            break
                        outcome, obs_flag = self._try_click_produce_once(
                            official_name=official_name,
                            node=node,
                            slot_fallback_idx=idx_item,
                            is_instant_mode=True,
                        )
                        if outcome == "shortage":
                            shortage_dismissed += 1
                            break
                        if outcome == "queue_full":
                            free_slots = 0
                            queue_full_hit = True
                            break
                        if outcome == "stock_cap":
                            break
                        self._deduct_ingredients(node, working_stock)
                        produced = max(1, node.yield_per_batch)
                        working_stock[item_name] = working_stock.get(item_name, 0) + produced
                        idle_instant_count += 1
                        inst_idle_done[item_name] = inst_idle_done.get(item_name, 0) + produced
                        instant_crafted_totals[item_name] = (
                            instant_crafted_totals.get(item_name, 0) + produced
                        )
                        if obs_flag and item_name not in stage0_to_2.observed_instant_items:
                            newly_observed_instant.add(item_name)
                            if item_name not in bldg_new_instant:
                                bldg_new_instant.append(item_name)

            # 4.2 长耗时空闲排产（若存在前置挂起缺口，强制保留至少 1 个空槽且禁抢共享原料）
            min_reserved_slots = 1 if has_blocked_mandatory_gap else 0
            for idx_item, (item_name, need_qty) in enumerate(idle_candidates):
                if free_slots <= min_reserved_slots or queue_full_hit:
                    break
                if item_name in effective_instant_items:
                    continue
                node = self.recipes.get(item_name)
                if node is None:
                    continue
                cap = node.stock_cap if node.stock_cap > 0 else self.projection.native_stock_cap
                for _ in range(need_qty):
                    if free_slots <= min_reserved_slots or queue_full_hit:
                        break
                    if working_stock.get(item_name, 0) + working_in_progress.get(item_name, 0) >= cap:
                        break
                    if not self._has_ingredients(node, working_stock, shared_reserved):
                        break
                    outcome, obs_flag = self._try_click_produce_once(
                        official_name=official_name,
                        node=node,
                        slot_fallback_idx=idx_item,
                        is_instant_mode=False,
                    )
                    if outcome == "shortage":
                        shortage_dismissed += 1
                        break
                    if outcome == "queue_full":
                        free_slots = 0
                        queue_full_hit = True
                        break
                    if outcome == "stock_cap":
                        break
                    self._deduct_ingredients(node, working_stock)
                    produced = max(1, node.yield_per_batch)
                    if outcome == "crafted_instant":
                        working_stock[item_name] = working_stock.get(item_name, 0) + produced
                        effective_instant_items.add(item_name)
                        if item_name not in stage0_to_2.observed_instant_items:
                            newly_observed_instant.add(item_name)
                            if item_name not in bldg_new_instant:
                                bldg_new_instant.append(item_name)
                        idle_instant_count += 1
                        inst_idle_done[item_name] = inst_idle_done.get(item_name, 0) + produced
                        instant_crafted_totals[item_name] = (
                            instant_crafted_totals.get(item_name, 0) + produced
                        )
                        if idle_instant_count >= MAX_IDLE_INSTANT_PER_BUILDING:
                            break
                    else:
                        working_in_progress[item_name] = (
                            working_in_progress.get(item_name, 0) + produced
                        )
                        free_slots = max(0, free_slots - 1)
                        long_idle_done[item_name] = long_idle_done.get(item_name, 0) + produced
                        long_queued_totals[item_name] = (
                            long_queued_totals.get(item_name, 0) + produced
                        )

            buildings_out[official_name] = FactoryPass2BuildingResult(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                claimed_freed_storage=claimed_freed,
                instant_mandatory_crafted=inst_mandatory_done,
                instant_idle_crafted=inst_idle_done,
                long_mandatory_queued=long_mandatory_done,
                long_idle_queued=long_idle_done,
                newly_observed_instant_items=tuple(bldg_new_instant),
                reserved_slot_for_blocked_gap=has_blocked_mandatory_gap,
                free_slots_after=free_slots,
                shortage_modal_dismissed=shortage_dismissed,
            )

            if not self._step_factory_ring(
                factory_loop_direction, frame=frame, panel_verified=True, stage_prefix="stage4"
            ):
                break

        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage4:close_factory_panel")

        if newly_observed_instant:
            await self.sink.append_observed_instant_items(
                self.account_id,
                sorted(newly_observed_instant),
                day_key=stage0_to_2.day_key,
                now_ms=self.ports.clock.now_ms(),
            )

        final_pending_gaps: dict[str, int] = {}
        for gmap in (remaining_instant_gaps, remaining_long_gaps):
            for items_map in gmap.values():
                for k, v in items_map.items():
                    if v > 0:
                        final_pending_gaps[k] = final_pending_gaps.get(k, 0) + v

        return Stage4Result(
            farm=farm_res,
            pass2_short_circuited=False,
            visited_buildings=tuple(visited_order),
            loop_closed=loop_closed,
            buildings=buildings_out,
            instant_crafted_totals=instant_crafted_totals,
            long_queued_totals=long_queued_totals,
            newly_observed_instant_items=frozenset(newly_observed_instant),
            updated_stock=working_stock,
            updated_in_progress=working_in_progress,
            pending_unmet_gaps=final_pending_gaps,
        )

    # ------------------------------------------------------------------
    # Stage 5: Single Lightweight Backtrack Submission (Trade Ship / Guild Order)
    # ------------------------------------------------------------------

    async def run_stage5(
        self,
        stage2: Stage2Result,
        stage4: Stage4Result,
        *,
        ship_depart_settle_s: float = 2.0,
    ) -> Stage5BacktrackResult:
        """执行阶段 5：仅当阶段 4 秒产凑齐整船可发船贸易订单或可整单提交联盟募兵时，触发最多一次轻量回头交单。"""
        self._raise_if_interrupted()

        free_stock: dict[str, int] = dict(stage4.updated_stock)
        instant_produced = {k: v for k, v in stage4.instant_crafted_totals.items() if v > 0}
        if not instant_produced:
            return Stage5BacktrackResult(
                triggered=False,
                backtrack_count=0,
                skip_reason="no_instant_craft_produced",
                updated_stock=free_stock,
            )

        trade_reserved = dict(stage2.reservations_by_source.get("trade", {}))
        guild_reserved = dict(stage2.reservations_by_source.get("guild", {}))

        # 1. 判定是否有先前挂起的贸易货轮泊位被本轮秒产恰好凑齐整船
        eligible_trade_berths: list[tuple[int, list[tuple[int, str, int]]]] = []
        sim_free = dict(free_stock)
        sim_trade_res = dict(trade_reserved)
        daily_loads_used = stage2.trade.daily_loads_used
        daily_load_limit = stage2.trade.daily_load_limit

        if stage2.trade.enabled:
            docked_berths = [
                b for b in stage2.trade.berths if b.state == "docked" and b.missing_crates > 0
            ]
            docked_berths.sort(key=lambda b: (b.missing_crates, b.berth_index))
            for berth in docked_berths:
                unloaded = [c for c in berth.crates if c.state != "loaded"]
                if not unloaded:
                    continue
                if any(not c.item_name or c.need is None or c.need <= 0 for c in unloaded):
                    continue
                if daily_load_limit > 0 and (daily_loads_used + len(unloaded)) > daily_load_limit:
                    continue
                berth_needs: dict[str, int] = {}
                for c in unloaded:
                    assert c.need is not None
                    berth_needs[c.item_name] = berth_needs.get(c.item_name, 0) + c.need
                # 必须至少有 1 项是阶段 4 秒产新补齐的，且整船全部剩余箱均已齐备
                if not any(item in instant_produced for item in berth_needs):
                    continue
                if all(
                    (sim_trade_res.get(item, 0) + sim_free.get(item, 0)) >= qty
                    for item, qty in berth_needs.items()
                ):
                    for item, qty in berth_needs.items():
                        use_res = min(sim_trade_res.get(item, 0), qty)
                        sim_trade_res[item] = sim_trade_res.get(item, 0) - use_res
                        rem = qty - use_res
                        if rem > 0:
                            sim_free[item] = max(0, sim_free.get(item, 0) - rem)
                    daily_loads_used += len(unloaded)
                    eligible_trade_berths.append(
                        (
                            berth.berth_index,
                            [(c.crate_index, c.item_name, int(c.need or 0)) for c in unloaded],
                        )
                    )

        # 2. 判定是否有先前挂起的联盟募兵被本轮秒产恰好凑齐整单
        eligible_guild = False
        guild_needs: dict[str, int] = {}
        g2 = stage2.guild
        gr_cfg = self.projection.guild_recruitment
        if (
            g2.enabled
            and not g2.submitted_now
            and not g2.skipped_reason
            and g2.has_recommended_city
            and g2.orders_completed_today < g2.effective_daily_limit
            and g2.slots
        ):
            all_valid = True
            for s in g2.slots:
                if not s.item_name or s.need is None or s.need <= 0:
                    all_valid = False
                    break
                if s.need > gr_cfg.slot_quantity_limit:
                    all_valid = False
                    break
                guild_needs[s.item_name] = guild_needs.get(s.item_name, 0) + s.need
            if (
                all_valid
                and guild_needs
                and any(item in instant_produced for item in guild_needs)
                and all(
                    (guild_reserved.get(item, 0) + sim_free.get(item, 0)) >= qty
                    for item, qty in guild_needs.items()
                )
            ):
                eligible_guild = True

        if not eligible_trade_berths and not eligible_guild:
            return Stage5BacktrackResult(
                triggered=False,
                backtrack_count=0,
                skip_reason="no_whole_order_completed_by_instant_craft",
                updated_stock=free_stock,
            )

        shortage_dismissed = 0
        trade_berths_completed: list[int] = []
        trade_crates_loaded = 0
        guild_submitted = False

        # 3. 执行单次贸易港口回头装船发船
        if eligible_trade_berths:
            spec_by_berth = {spec[0]: spec for spec in TRADE_BERTH_SPECS}
            self._click(
                TRADE_PORT_SHORTCUT_PT[0],
                TRADE_PORT_SHORTCUT_PT[1],
                label="stage5:trade:open_port",
            )
            port_frame = self._capture()
            if self._dismiss_shortage_modal_if_present(port_frame):
                shortage_dismissed += 1

            for berth_idx, crates_to_load in eligible_trade_berths:
                spec = spec_by_berth.get(berth_idx)
                if spec is None:
                    continue
                click_y = spec[2]
                loaded_in_berth = 0
                for c_idx, item_name, need in crates_to_load:
                    cx = TRADE_CRATE_XS[c_idx]
                    self._click(
                        float(cx),
                        click_y,
                        label=f"stage5:trade:open_crate_b{berth_idx}_c{c_idx}",
                        safe_radius_px=4.0,
                    )
                    card_frame = self._capture()
                    if self._dismiss_shortage_modal_if_present(card_frame):
                        shortage_dismissed += 1
                        continue
                    lines = self._ocr(card_frame, TRADE_CRATE_DETAIL_ROI, roi_name="trade_crate_detail")
                    frac = parse_fraction("".join(line.text for line in lines))
                    card_ready = (frac is None) or (frac[0] >= frac[1])
                    if not card_ready:
                        self._click(
                            TRADE_CRATE_CARD_DISMISS_PT[0],
                            TRADE_CRATE_CARD_DISMISS_PT[1],
                            label=f"stage5:trade:dismiss_crate_b{berth_idx}_c{c_idx}",
                            safe_radius_px=6.0,
                        )
                        continue
                    self._click(
                        TRADE_CRATE_LOAD_BTN_PT[0],
                        TRADE_CRATE_LOAD_BTN_PT[1],
                        label=f"stage5:trade:load_crate_b{berth_idx}_c{c_idx}",
                        safe_radius_px=6.0,
                    )
                    post_frame = self._capture()
                    if self._dismiss_shortage_modal_if_present(post_frame):
                        shortage_dismissed += 1
                        continue
                    use_res = min(trade_reserved.get(item_name, 0), need)
                    trade_reserved[item_name] = trade_reserved.get(item_name, 0) - use_res
                    rem = need - use_res
                    if rem > 0:
                        free_stock[item_name] = max(0, free_stock.get(item_name, 0) - rem)
                    loaded_in_berth += 1
                    trade_crates_loaded += 1
                    await self.sink.update_daily_ledger(
                        self.account_id,
                        cargo_loads_delta=1,
                        now_ms=self.ports.clock.now_ms(),
                    )
                if loaded_in_berth == len(crates_to_load):
                    trade_berths_completed.append(berth_idx)
                    if ship_depart_settle_s > 0.0:
                        self._sleep(ship_depart_settle_s)

            self._click_verified_modal_control(
                port_frame,
                anchor_name="trade_close_x",
                expected_pt=TRADE_CLOSE_X_PT,
                panel_verified=True,
                label="stage5:trade:close_port",
                safe_radius_px=4.0,
            )

        # 4. 执行单次联盟募兵回头提交
        if eligible_guild:
            self._click(
                ALLIANCE_BOTTOM_TAB_PT[0],
                ALLIANCE_BOTTOM_TAB_PT[1],
                label="stage5:guild:open_alliance",
            )
            self._click(
                ALLIANCE_CITIES_ENTRY_PT[0],
                ALLIANCE_CITIES_ENTRY_PT[1],
                label="stage5:guild:open_cities",
            )
            cities_frame = self._capture()
            badge_roi = crop_ref(cities_frame.frame_bgr, *ALLIANCE_REC_BADGE_ROI)
            badge_ocr = "".join(
                line.text
                for line in self._ocr(
                    cities_frame, ALLIANCE_REC_BADGE_ROI, roi_name="guild_recommended_badge"
                )
            )
            has_rec = (green_pixel_ratio(badge_roi) > 0.10) or ("推荐" in badge_ocr)
            close_guild_frame = cities_frame
            if has_rec or not gr_cfg.require_recommended_city:
                self._click(
                    ALLIANCE_REC_CITY_CARD_PT[0],
                    ALLIANCE_REC_CITY_CARD_PT[1],
                    label="stage5:guild:open_recommended_city",
                )
                recruit_frame = self._capture()
                close_guild_frame = recruit_frame
                if not self._dismiss_shortage_modal_if_present(recruit_frame):
                    self._click(
                        GUILD_SUBMIT_BTN_PT[0],
                        GUILD_SUBMIT_BTN_PT[1],
                        label="stage5:guild:submit_recruit",
                        safe_radius_px=6.0,
                    )
                    post_frame = self._capture()
                    if self._dismiss_shortage_modal_if_present(post_frame):
                        shortage_dismissed += 1
                    else:
                        for item_name, qty in guild_needs.items():
                            use_res = min(guild_reserved.get(item_name, 0), qty)
                            guild_reserved[item_name] = guild_reserved.get(item_name, 0) - use_res
                            rem = qty - use_res
                            if rem > 0:
                                free_stock[item_name] = max(0, free_stock.get(item_name, 0) - rem)
                        guild_submitted = True
                        await self.sink.increment_guild_orders_completed(
                            self.account_id,
                            1,
                            now_ms=self.ports.clock.now_ms(),
                        )
                else:
                    shortage_dismissed += 1

            self._click_verified_modal_control(
                close_guild_frame,
                anchor_name="modal_close_x",
                expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                panel_verified=True,
                label="stage5:guild:close_recruit",
                safe_radius_px=4.0,
            )
            self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage5:guild:exit_alliance")

        return Stage5BacktrackResult(
            triggered=True,
            backtrack_count=1,
            trade_berths_completed=tuple(trade_berths_completed),
            trade_crates_loaded=trade_crates_loaded,
            guild_submitted=guild_submitted,
            updated_stock=free_stock,
            shortage_modal_dismissed=shortage_dismissed,
        )

    # ------------------------------------------------------------------
    # Stage 6: Layered Low-Frequency Cooldowns, Free XP & Redeem Codes
    # ------------------------------------------------------------------

    def _sample_5h_cooldown_ms(self) -> int:
        factor = self.rng.uniform(1.0 - FIVE_HOUR_JITTER_RATIO, 1.0 + FIVE_HOUR_JITTER_RATIO)
        return int(round(FIVE_HOUR_BASE_MS * factor))

    @staticmethod
    def _classify_redeem_feedback(
        text: str,
    ) -> tuple[Literal["redeemed", "skipped_claimed", "skipped_expired", "failed"], bool]:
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

    async def _run_stage6_floaters(
        self,
        *,
        desired_config: Mapping[str, Any] | None,
        runtime_state: Mapping[str, Any],
        all_raw_full: bool,
        floater_scan_frames: int,
    ) -> FloaterScanResult:
        gather_cfg = (
            desired_config.get("gather", {})
            if isinstance(desired_config, Mapping)
            and isinstance(desired_config.get("gather"), Mapping)
            else None
        )
        enabled = True if gather_cfg is None else bool(gather_cfg.get("floater", False))
        if not enabled:
            return FloaterScanResult(enabled=False, skipped_reason="switch_disabled")

        collect_when_full = False if gather_cfg is None else bool(
            gather_cfg.get("floaterCollectWhenFull", False)
        )
        if all_raw_full and not collect_when_full:
            return FloaterScanResult(
                enabled=True,
                scanned=False,
                skipped_reason="warehouse_full",
                next_due_at_ms=runtime_state.get("floaterNextDueAt"),
            )

        now_ms = self.ports.clock.now_ms()
        next_due = runtime_state.get("floaterNextDueAt")
        if next_due is None and runtime_state.get("floaterLastScannedAt") is not None:
            next_due = int(runtime_state["floaterLastScannedAt"]) + FLOATER_COOLDOWN_MS
        if next_due is not None and now_ms < int(next_due):
            return FloaterScanResult(
                enabled=True,
                scanned=False,
                skipped_reason="cooldown_active",
                next_due_at_ms=int(next_due),
            )

        frames_processed = 0
        floaters_detected = 0
        floaters_clicked = 0
        self.ports.window.start_stream(fps=6.0)
        try:
            for _ in range(max(1, int(floater_scan_frames))):
                self._raise_if_interrupted()
                frame = self.ports.window.next_stream_frame(timeout_s=0.5)
                if frame is None:
                    break
                frames_processed += 1
                detections = self.ports.vision.detect_floaters(
                    frame.frame_bgr,
                    anchor="open_sea",
                    apply_cooldown=True,
                )
                floaters_detected += len(detections)
                for det in detections:
                    if check_forbidden_click(det.cx, det.cy) is not None:
                        continue
                    self._click(
                        float(det.cx),
                        float(det.cy),
                        label="stage6:floater_collect",
                        safe_radius_px=4.0,
                        settle_s=0.05,
                    )
                    self.ports.vision.record_floater_clicked(float(det.cx), float(det.cy))
                    floaters_clicked += 1
        finally:
            self.ports.window.stop_stream()

        scanned_at = self.ports.clock.now_ms()
        new_next_due = scanned_at + FLOATER_COOLDOWN_MS
        await self.sink.update_runtime_state(
            self.account_id,
            now_ms=scanned_at,
            floater_last_scanned_at=scanned_at,
            floater_next_due_at=new_next_due,
        )
        return FloaterScanResult(
            enabled=True,
            scanned=True,
            frames_processed=frames_processed,
            floaters_detected=floaters_detected,
            floaters_clicked=floaters_clicked,
            next_due_at_ms=new_next_due,
        )

    async def _run_stage6_idle_chest(
        self,
        *,
        desired_config: Mapping[str, Any] | None,
        runtime_state: Mapping[str, Any],
    ) -> IdleChestResult:
        if desired_config is None:
            enabled = True
        else:
            battle_cfg = desired_config.get("battle", {}) if isinstance(desired_config.get("battle"), Mapping) else {}
            stage_cfg = battle_cfg.get("stage", {}) if isinstance(battle_cfg.get("stage"), Mapping) else {}
            afk_cfg = stage_cfg.get("afk", {}) if isinstance(stage_cfg.get("afk"), Mapping) else {}
            welfare_cfg = desired_config.get("welfare", {}) if isinstance(desired_config.get("welfare"), Mapping) else {}
            enabled = bool(afk_cfg.get("enabled", False)) or bool(welfare_cfg.get("otherRewards", False))

        if not enabled:
            return IdleChestResult(enabled=False, skipped_reason="switch_disabled")

        now_ms = self.ports.clock.now_ms()
        next_due = runtime_state.get("idleChestNextDueAt")
        if next_due is not None and now_ms < int(next_due):
            return IdleChestResult(
                enabled=True,
                claimed=False,
                skipped_reason="cooldown_active",
                next_due_at_ms=int(next_due),
            )

        self._click(STAGE_BOTTOM_TAB_PT[0], STAGE_BOTTOM_TAB_PT[1], label="stage6:idle_chest:open_stage")
        self._click(IDLE_CHEST_TV_PT[0], IDLE_CHEST_TV_PT[1], label="stage6:idle_chest:open_modal")
        modal_frame = self._capture()
        _modal_lines = self._ocr(modal_frame, IDLE_CHEST_MODAL_ROI, roi_name="idle_chest_modal")

        # 仅点击右下免费「领取奖励」按钮，绝不点击左下「升1级」或底部「开战」
        self._click(
            IDLE_CHEST_CLAIM_PT[0],
            IDLE_CHEST_CLAIM_PT[1],
            label="stage6:idle_chest:claim_reward",
            safe_radius_px=6.0,
        )
        self._click(
            CONGRATS_DISMISS_PT[0],
            CONGRATS_DISMISS_PT[1],
            label="stage6:idle_chest:dismiss_congrats",
            safe_radius_px=6.0,
        )
        self._click_verified_modal_control(
            modal_frame,
            anchor_name="hangup_close_x",
            expected_pt=HANGUP_CLOSE_X_PT,
            panel_verified=True,
            label="stage6:idle_chest:close_modal",
            safe_radius_px=4.0,
        )
        self._click(BASE_BOTTOM_TAB_PT[0], BASE_BOTTOM_TAB_PT[1], label="stage6:idle_chest:return_base")

        claimed_at = self.ports.clock.now_ms()
        new_next_due = claimed_at + self._sample_5h_cooldown_ms()
        await self.sink.update_runtime_state(
            self.account_id,
            now_ms=claimed_at,
            idle_chest_last_claimed_at=claimed_at,
            idle_chest_next_due_at=new_next_due,
        )
        return IdleChestResult(enabled=True, claimed=True, next_due_at_ms=new_next_due)

    async def _run_stage6_facility_bubbles(
        self,
        *,
        desired_config: Mapping[str, Any] | None,
        runtime_state: Mapping[str, Any],
    ) -> FacilityBubbleResult:
        if desired_config is None:
            enabled = True
        else:
            island_cfg = desired_config.get("island", {}) if isinstance(desired_config.get("island"), Mapping) else {}
            bldg_cfg = island_cfg.get("building", {}) if isinstance(island_cfg.get("building"), Mapping) else {}
            enabled = bool(bldg_cfg.get("enabled", False)) and bool(bldg_cfg.get("collect", True))

        if not enabled:
            return FacilityBubbleResult(enabled=False, skipped_reason="switch_disabled")

        if self.safety.degradation.is_building_degraded("训练营"):
            return FacilityBubbleResult(enabled=True, claimed=False, skipped_reason="building_degraded")

        now_ms = self.ports.clock.now_ms()
        next_due = runtime_state.get("trainingBubbleNextDueAt")
        if next_due is not None and now_ms < int(next_due):
            return FacilityBubbleResult(
                enabled=True,
                claimed=False,
                skipped_reason="cooldown_active",
                next_due_at_ms=int(next_due),
            )

        frame = self._capture()
        bubble_lines = self._ocr(frame, FACILITY_BUBBLE_ROI, roi_name="training_smelter_bubble")
        bubble_text = "".join(line.text for line in bubble_lines)
        has_bubble = any(kw in bubble_text for kw in ("可领取", "领取", "经验", "强化石"))
        click_pt = FACILITY_BUBBLE_FALLBACK_PT

        if not has_bubble:
            try:
                match = self.ports.vision.match_bubble(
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
                click_pt[0],
                click_pt[1],
                label="stage6:facility_bubbles:claim",
                safe_radius_px=6.0,
            )
            claimed = True

        ts_ms = self.ports.clock.now_ms()
        new_next_due = ts_ms + self._sample_5h_cooldown_ms()
        await self.sink.update_runtime_state(
            self.account_id,
            now_ms=ts_ms,
            training_bubble_last_claimed_at=ts_ms,
            training_bubble_next_due_at=new_next_due,
        )
        return FacilityBubbleResult(
            enabled=True,
            claimed=claimed,
            skipped_reason="" if claimed else "no_bubble_detected",
            next_due_at_ms=new_next_due,
        )

    async def _run_stage6_trials(
        self,
        *,
        desired_config: Mapping[str, Any] | None,
        daily_ledger: Mapping[str, Any],
        day_key: str,
    ) -> TrialDungeonsResult:
        if desired_config is None:
            enabled = True
        else:
            battle_cfg = desired_config.get("battle", {}) if isinstance(desired_config.get("battle"), Mapping) else {}
            trial_cfg = battle_cfg.get("trial", {}) if isinstance(battle_cfg.get("trial"), Mapping) else {}
            enabled = bool(trial_cfg.get("enabled", False))

        if not enabled:
            return TrialDungeonsResult(enabled=False, skipped_reason="switch_disabled")

        trials_exhausted = dict(daily_ledger.get("trialsExhausted") or {})
        if all(bool(trials_exhausted.get(tk, False)) for tk, _, _ in TRIAL_TAB_SPECS):
            entries = tuple(
                TrialDungeonEntryResult(
                    trial_key=tk,
                    label=label,
                    sweeps_done=0,
                    exhausted=True,
                    skipped_reason="exhausted_today",
                )
                for tk, label, _ in TRIAL_TAB_SPECS
            )
            return TrialDungeonsResult(
                enabled=True,
                entries=entries,
                total_sweeps_done=0,
                all_exhausted=True,
                skipped_reason="all_trials_exhausted_today",
            )

        self._click(
            CHALLENGE_BOTTOM_TAB_PT[0],
            CHALLENGE_BOTTOM_TAB_PT[1],
            label="stage6:trials:open_challenge",
        )
        self._click(
            TRIAL_DRAWER_ENTRY_PT[0],
            TRIAL_DRAWER_ENTRY_PT[1],
            label="stage6:trials:open_trial_drawer",
        )

        entries_out: list[TrialDungeonEntryResult] = []
        total_sweeps = 0

        for trial_key, label, tab_pt in TRIAL_TAB_SPECS:
            self._raise_if_interrupted()
            if trials_exhausted.get(trial_key):
                entries_out.append(
                    TrialDungeonEntryResult(
                        trial_key=trial_key,
                        label=label,
                        sweeps_done=0,
                        exhausted=True,
                        skipped_reason="exhausted_today",
                    )
                )
                continue

            self._click(
                tab_pt[0],
                tab_pt[1],
                label=f"stage6:trials:select_{trial_key}",
                safe_radius_px=6.0,
            )

            sweeps_done = 0
            exhausted = False
            diamond_trap = False

            for _attempt in range(MAX_FREE_SWEEPS_PER_TRIAL):
                frame = self._capture()
                btn_lines = self._ocr(
                    frame,
                    TRIAL_SWEEP_BTN_ROI,
                    roi_name=f"trial_{trial_key}_sweep_btn",
                )
                btn_text = " ".join(line.text.strip() for line in btn_lines)

                # 严守零钻石/零激励广告红线：只要检出任何钻石/价格/广告字样，绝不点击扫荡！
                has_paid_or_ad = any(kw in btn_text for kw in TRIAL_PAID_OR_AD_KEYWORDS)
                has_exhausted_text = any(kw in btn_text for kw in TRIAL_EXHAUSTED_KEYWORDS)
                is_pure_free = (
                    (not has_paid_or_ad)
                    and (not has_exhausted_text)
                    and ("免费" in btn_text)
                    and ("扫荡" in btn_text)
                )

                if not is_pure_free:
                    diamond_trap = has_paid_or_ad
                    exhausted = True
                    await self.sink.mark_trial_exhausted(
                        self.account_id,
                        trial_key,
                        exhausted=True,
                        day_key=day_key,
                        now_ms=self.ports.clock.now_ms(),
                    )
                    break

                # 纯免费确认后点击左侧安全免费区（远离 trial_sweep_diamond_btn）
                self._click(
                    TRIAL_FREE_SWEEP_BTN_PT[0],
                    TRIAL_FREE_SWEEP_BTN_PT[1],
                    label=f"stage6:trials:free_sweep_{trial_key}",
                    safe_radius_px=6.0,
                )
                self._click(
                    CONGRATS_DISMISS_PT[0],
                    CONGRATS_DISMISS_PT[1],
                    label=f"stage6:trials:dismiss_congrats_{trial_key}",
                    safe_radius_px=6.0,
                )
                sweeps_done += 1
                total_sweeps += 1

            entries_out.append(
                TrialDungeonEntryResult(
                    trial_key=trial_key,
                    label=label,
                    sweeps_done=sweeps_done,
                    exhausted=exhausted,
                    diamond_trap_detected=diamond_trap,
                )
            )

        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage6:trials:exit")

        all_ex = all(e.exhausted for e in entries_out)
        return TrialDungeonsResult(
            enabled=True,
            entries=tuple(entries_out),
            total_sweeps_done=total_sweeps,
            all_exhausted=all_ex,
        )

    async def _run_stage6_evening_tasks(
        self,
        *,
        desired_config: Mapping[str, Any] | None,
        daily_ledger: Mapping[str, Any],
        day_key: str,
        now_ms: int,
        evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI,
    ) -> EveningTasksResult:
        if desired_config is None:
            enabled = True
        else:
            welfare_cfg = desired_config.get("welfare", {}) if isinstance(desired_config.get("welfare"), Mapping) else {}
            enabled = any(
                bool(welfare_cfg.get(k, False))
                for k in ("dailyTask", "dailyActivity", "weeklyActivity", "mainTask")
            )

        if not enabled:
            return EveningTasksResult(enabled=False, skipped_reason="switch_disabled")

        if daily_ledger.get("eveningTasksClaimed"):
            return EveningTasksResult(
                enabled=True,
                claimed=False,
                skipped_reason="already_claimed_today",
            )

        shanghai_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
        if shanghai_dt.hour < evening_hour:
            return EveningTasksResult(
                enabled=True,
                claimed=False,
                skipped_reason="before_evening_window",
            )

        self._click(TASK_CLIPBOARD_PT[0], TASK_CLIPBOARD_PT[1], label="stage6:tasks:open_clipboard")
        self._click(DAILY_TASK_TAB_PT[0], DAILY_TASK_TAB_PT[1], label="stage6:tasks:daily_tab")
        daily_frame = self._capture()

        # 领取日/周活跃宝箱（仅点标记「可领取/领取」项）
        activity_claimed = 0
        chest_lines = self._ocr(daily_frame, ACTIVITY_CHESTS_ROI, roi_name="activity_chests")
        for idx, line in enumerate(chest_lines[: len(ACTIVITY_CHEST_CLICK_PTS)]):
            txt = line.text.strip()
            if ("领取" in txt) and ("已领" not in txt):
                pt = ACTIVITY_CHEST_CLICK_PTS[idx]
                self._click(pt[0], pt[1], label=f"stage6:tasks:claim_chest_{idx}", safe_radius_px=6.0)
                self._click(CONGRATS_DISMISS_PT[0], CONGRATS_DISMISS_PT[1], label=f"stage6:tasks:chest_congrats_{idx}")
                activity_claimed += 1

        # 领取已完成日常任务（严禁点击「前往」，防跳转商店消费）
        daily_claimed = 0
        daily_lines = self._ocr(daily_frame, TASK_LIST_ROI, roi_name="daily_task_list")
        for idx, line in enumerate(daily_lines[: len(TASK_CLAIM_ROW_PTS)]):
            txt = line.text.strip()
            if ("领取" in txt) and ("前往" not in txt) and ("已领" not in txt):
                pt = TASK_CLAIM_ROW_PTS[idx]
                self._click(pt[0], pt[1], label=f"stage6:tasks:claim_daily_{idx}", safe_radius_px=6.0)
                daily_claimed += 1

        # 切入成长任务页领取已完成主线/支线任务（勿点最右漫剧）
        self._click(GROWTH_TASK_TAB_PT[0], GROWTH_TASK_TAB_PT[1], label="stage6:tasks:growth_tab")
        growth_frame = self._capture()
        growth_claimed = 0
        growth_lines = self._ocr(growth_frame, TASK_LIST_ROI, roi_name="growth_task_list")
        for idx, line in enumerate(growth_lines[: len(TASK_CLAIM_ROW_PTS)]):
            txt = line.text.strip()
            if ("领取" in txt) and ("前往" not in txt) and ("已领" not in txt):
                pt = TASK_CLAIM_ROW_PTS[idx]
                self._click(pt[0], pt[1], label=f"stage6:tasks:claim_growth_{idx}", safe_radius_px=6.0)
                growth_claimed += 1

        self._click(TASK_RED_BACK_PT[0], TASK_RED_BACK_PT[1], label="stage6:tasks:exit")

        await self.sink.mark_evening_tasks_claimed(
            self.account_id,
            claimed=True,
            day_key=day_key,
            now_ms=self.ports.clock.now_ms(),
        )
        return EveningTasksResult(
            enabled=True,
            claimed=True,
            daily_tasks_claimed=daily_claimed,
            activity_chests_claimed=activity_claimed,
            growth_tasks_claimed=growth_claimed,
        )

    async def _run_stage6_redeem_codes(
        self,
        *,
        desired_config: Mapping[str, Any] | None,
    ) -> RedeemCodesResult:
        if desired_config is None:
            enabled = True
        else:
            welfare_cfg = desired_config.get("welfare", {}) if isinstance(desired_config.get("welfare"), Mapping) else {}
            enabled = bool(welfare_cfg.get("redeemCode", True))

        if not enabled:
            return RedeemCodesResult(enabled=False, skipped_reason="switch_disabled")

        pending_codes = await self.sink.list_pending_redeem_codes(
            self.account_id, include_failed=True
        )
        if not pending_codes:
            return RedeemCodesResult(enabled=True, attempted_count=0, skipped_reason="no_pending_codes")

        self._click(PROFILE_AVATAR_PT[0], PROFILE_AVATAR_PT[1], label="stage6:redeem:open_profile")
        self._click(SETTINGS_REDEEM_BTN_PT[0], SETTINGS_REDEEM_BTN_PT[1], label="stage6:redeem:open_modal")

        attempts: list[RedeemCodeAttempt] = []
        for entry in pending_codes:
            self._raise_if_interrupted()
            code_id = int(entry["codeId"])
            code_str = str(entry["code"])

            self._click(REDEEM_INPUT_PT[0], REDEEM_INPUT_PT[1], label=f"stage6:redeem:focus_{code_id}")
            self.ports.input_driver.type_text(code_str)
            self._sleep(self.post_click_settle_s)
            self._click(REDEEM_CONFIRM_PT[0], REDEEM_CONFIRM_PT[1], label=f"stage6:redeem:confirm_{code_id}")

            fb_frame = self._capture()
            fb_lines = self._ocr(fb_frame, REDEEM_FEEDBACK_ROI, roi_name="redeem_feedback")
            fb_text = " ".join(line.text.strip() for line in fb_lines if line.text.strip())
            status, is_global_expired = self._classify_redeem_feedback(fb_text)

            await self.sink.report_redeem_result(
                self.account_id,
                code_id,
                status=status,
                message=fb_text or ("兑换结果未知，留待下轮重试" if status == "failed" else status),
                is_global_expired=is_global_expired,
                domain="real",
                epoch=self.safety.epoch,
                updated_at=self.ports.clock.now_ms(),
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
                REDEEM_FEEDBACK_DISMISS_PT[0],
                REDEEM_FEEDBACK_DISMISS_PT[1],
                label=f"stage6:redeem:dismiss_{code_id}",
            )

        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage6:redeem:exit")
        return RedeemCodesResult(
            enabled=True,
            attempted_count=len(attempts),
            attempts=tuple(attempts),
        )

    async def run_stage6(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        all_raw_full: bool = False,
        floater_scan_frames: int = 12,
        evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI,
    ) -> Stage6Result:
        """执行阶段 6：分层低频冷却收尾（外海漂浮物 15m + 挂机/双设施 5h±20% + 三本免费试炼 + 20:00 任务 + 游戏兑换码）。"""
        self._raise_if_interrupted()
        now_ms = self.ports.clock.now_ms()
        day_key = _shanghai_day_key(now_ms)

        runtime_state = await self.sink.get_runtime_state(self.account_id)
        daily_ledger = await self.sink.get_daily_ledger(
            self.account_id, day_key=day_key, now_ms=now_ms
        )

        floaters = await self._run_stage6_floaters(
            desired_config=desired_config,
            runtime_state=runtime_state,
            all_raw_full=all_raw_full,
            floater_scan_frames=floater_scan_frames,
        )
        idle_chest = await self._run_stage6_idle_chest(
            desired_config=desired_config,
            runtime_state=runtime_state,
        )
        facility_bubbles = await self._run_stage6_facility_bubbles(
            desired_config=desired_config,
            runtime_state=runtime_state,
        )
        trials = await self._run_stage6_trials(
            desired_config=desired_config,
            daily_ledger=daily_ledger,
            day_key=day_key,
        )
        evening_tasks = await self._run_stage6_evening_tasks(
            desired_config=desired_config,
            daily_ledger=daily_ledger,
            day_key=day_key,
            now_ms=self.ports.clock.now_ms(),
            evening_hour=evening_hour,
        )
        redeem_codes = await self._run_stage6_redeem_codes(
            desired_config=desired_config,
        )

        return Stage6Result(
            day_key=day_key,
            floaters=floaters,
            idle_chest=idle_chest,
            facility_bubbles=facility_bubbles,
            trials=trials,
            evening_tasks=evening_tasks,
            redeem_codes=redeem_codes,
        )

    # ------------------------------------------------------------------
    # Combined Stages 3 -> 6 & Busy-Cooldown Signal Calculation
    # ------------------------------------------------------------------

    @staticmethod
    def _has_active_work_for_busy_cooldown(
        stage0_to_2: Stage0To2Result,
        stage3: Stage3Result,
        stage4: Stage4Result,
        stage5: Stage5BacktrackResult,
    ) -> bool:
        """判定是否处于「忙碌追赶（4~8m）」档位：存在挂起缺口、新排长耗时/秒产、农田新种、基础原料补采或高优未完结订单。"""
        if stage4.pending_unmet_gaps:
            return True
        if stage4.long_queued_totals or stage4.instant_crafted_totals:
            return True
        if stage4.farm.planted_records:
            return True
        if stage3.scenes_entered:
            return True
        if stage5.triggered:
            return True
        if any(
            b.state == "docked" and b.missing_crates > 0
            for b in stage0_to_2.stage2.trade.berths
        ):
            return True
        if stage0_to_2.stage2.guild.unmet_demands and not stage5.guild_submitted:
            return True
        if any(qty > 0 for qty in stage4.updated_in_progress.values()):
            return True
        return False

    async def run_stages_3_to_6(
        self,
        stage0_to_2: Stage0To2Result,
        *,
        desired_config: Mapping[str, Any] | None = None,
        factory_loop_direction: str = "next",
        ship_depart_settle_s: float = 2.0,
        floater_scan_frames: int = 12,
        evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI,
        verify_hud_on_gather_return: bool = True,
        on_stage5_completed: Callable[
            [Stage0To2Result, Stage3Result, Stage4Result, Stage5BacktrackResult], Any
        ]
        | None = None,
    ) -> Stage3To6Result:
        """顺序执行阶段 3 -> 阶段 4 -> 阶段 5 -> 阶段 6，并汇总供下游 #39 快照投影与双档冷却判定的结果对象。"""
        stage3 = await self.run_stage3(
            stage0_to_2.stage1,
            stage0_to_2.stage2,
            desired_config=desired_config,
            verify_hud_on_return=verify_hud_on_gather_return,
        )
        if not stage3.hud_gate_passed:
            raise CircuitBreakerTrippedError(
                stage3.circuit_breaker,
                "阶段 3 返基地干净 HUD 门禁触发安全熔断，立即中止阶段 4–6",
            )
        stage4 = await self.run_stage4(
            stage0_to_2,
            stage3,
            factory_loop_direction=factory_loop_direction,
        )
        stage5 = await self.run_stage5(
            stage0_to_2.stage2,
            stage4,
            ship_depart_settle_s=ship_depart_settle_s,
        )
        if on_stage5_completed is not None:
            maybe_coro = on_stage5_completed(stage0_to_2, stage3, stage4, stage5)
            if inspect.isawaitable(maybe_coro):
                await maybe_coro

        all_raw_full = bool(stage3.material_statuses) and all(
            st.is_full for st in stage3.material_statuses.values()
        )
        stage6 = await self.run_stage6(
            desired_config=desired_config,
            all_raw_full=all_raw_full,
            floater_scan_frames=floater_scan_frames,
            evening_hour=evening_hour,
        )

        observed_all = stage0_to_2.observed_instant_items | stage4.newly_observed_instant_items
        busy_tier = self._has_active_work_for_busy_cooldown(
            stage0_to_2, stage3, stage4, stage5
        )
        return Stage3To6Result(
            day_key=stage6.day_key,
            stage3=stage3,
            stage4=stage4,
            stage5=stage5,
            stage6=stage6,
            final_stock=dict(stage5.updated_stock),
            final_in_progress=dict(stage4.updated_in_progress),
            observed_instant_items=observed_all,
            has_active_work_for_busy_cooldown=busy_tier,
        )


class Full7StagePipeline:
    """单轮完整 7 阶段（阶段 0 -> 阶段 6）统一编排入口，全流程受 SafetyRuntime 门禁/退让/暂停/熔断保护。"""

    def __init__(
        self,
        *,
        ports: PlatformPorts,
        safety: SafetyRuntime,
        sink: EngineSink,
        account_id: int,
        projection: SchedulingProjection,
        recipes: Mapping[str, RecipeNode] | None = None,
        rng: random.Random | None = None,
        post_click_settle_s: float = 0.20,
    ) -> None:
        self.ports = ports
        self.safety = safety
        self.sink = sink
        self.account_id = int(account_id)
        self.projection = projection
        self.stage0_2 = Stage0To2Pipeline(
            ports=ports,
            safety=safety,
            sink=sink,
            account_id=account_id,
            projection=projection,
            recipes=recipes,
            post_click_settle_s=post_click_settle_s,
        )
        self.stage3_6 = Stage3To6Pipeline(
            ports=ports,
            safety=safety,
            sink=sink,
            account_id=account_id,
            projection=projection,
            recipes=recipes,
            rng=rng,
            post_click_settle_s=post_click_settle_s,
        )

    async def run_full_cycle(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        factory_loop_direction: str = "next",
        ship_depart_settle_s: float = 2.0,
        floater_scan_frames: int = 12,
        evening_hour: int = EVENING_TASKS_HOUR_SHANGHAI,
        verify_hud_on_gather_return: bool = True,
        max_restarts: int = 8,
        on_stage1_completed: Callable[[Stage0Result, Stage1Result], Any] | None = None,
        on_stage5_completed: Callable[
            [Stage0To2Result, Stage3Result, Stage4Result, Stage5BacktrackResult], Any
        ]
        | None = None,
    ) -> GuardedCycleOutcome:
        """在 SafetyRuntime 护栏内执行单轮完整 7 阶段（0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6）巡检。"""

        async def _round_callback(_round_idx: int) -> FullCycleResult:
            stage0 = await self.stage0_2.run_stage0(
                desired_config=desired_config,
                skip_hud_gate=True,
            )
            if not stage0.hud_gate_passed:
                raise RuntimeError(stage0.circuit_breaker_reason or "Stage 0 HUD gate failed")
            stage1 = await self.stage0_2.run_stage1(factory_loop_direction=factory_loop_direction)
            if on_stage1_completed is not None:
                maybe_s1 = on_stage1_completed(stage0, stage1)
                if inspect.isawaitable(maybe_s1):
                    await maybe_s1

            stage2 = await self.stage0_2.run_stage2(
                stage1,
                calibration=stage0.calibration,
                ship_depart_settle_s=ship_depart_settle_s,
            )
            observed_02 = stage0.calibration.observed_instant_items | stage1.observed_instant_items
            predicted_02 = stage0.calibration.predicted_instant_items | observed_02
            s02 = Stage0To2Result(
                day_key=stage0.calibration.day_key,
                stage0=stage0,
                stage1=stage1,
                stage2=stage2,
                predicted_instant_items=predicted_02,
                observed_instant_items=observed_02,
            )

            s36 = await self.stage3_6.run_stages_3_to_6(
                s02,
                desired_config=desired_config,
                factory_loop_direction=factory_loop_direction,
                ship_depart_settle_s=ship_depart_settle_s,
                floater_scan_frames=floater_scan_frames,
                evening_hour=evening_hour,
                verify_hud_on_gather_return=verify_hud_on_gather_return,
                on_stage5_completed=on_stage5_completed,
            )
            return FullCycleResult(
                day_key=s36.day_key,
                stages_0_to_2=s02,
                stages_3_to_6=s36,
                has_active_work_for_busy_cooldown=s36.has_active_work_for_busy_cooldown,
            )

        return await self.safety.run_guarded_cycle(
            _round_callback,
            desired_config=desired_config,
            max_restarts=max_restarts,
        )
