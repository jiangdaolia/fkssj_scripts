"""真实视觉执行引擎阶段 0–2 编排流水线（ADR-0001 / ADR-0002 / ADR-0005 / ADR-0006 / ADR-0007）。

严格零 PyObjC 依赖：全部窗口、视觉、OCR、拟人化输入、时钟与通知通过 PlatformPorts 注入，
全流程受 SafetyRuntime 中断/降级/熔断约束，跨轮次台账经 EngineSink 落盘 SQLite。
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from backend.engine.pipeline_types import (
    CollectorSnapshot,
    FactoryBuildingSnapshot,
    FarmHarvestSnapshot,
    FixedReductionCalibration,
    GuildFulfillmentResult,
    GuildSlotSnapshot,
    ResidentFulfillmentResult,
    ResidentOrderRecord,
    Stage0Result,
    Stage0To2Result,
    Stage1Result,
    Stage2Result,
    TopBarObservation,
    TradeBerthSnapshot,
    TradeCrateSnapshot,
    TradeFulfillmentResult,
)
from backend.engine.protocol import EngineSink
from backend.engine.safety_runtime import GuardedCycleOutcome, SafetyRuntime
from backend.engine.scheduling_projector import (
    DEFAULT_CROP_YIELD_PER_PLOT,
    DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS,
    DEFAULT_RECIPE_CATALOG,
    FACTORY_OFFICIAL_TO_SHORT,
    RecipeNode,
    SchedulingProjection,
    compute_topological_net_gaps,
    normalize_factory_to_official,
    normalize_factory_to_short,
    predict_instant_craft_items,
)
from backend.vision.calibration import crop_ref
from backend.vision.humanized_input import HumanizedInputDriver
from backend.vision.pipeline import (
    green_pixel_ratio,
    has_red_numerator,
    parse_fraction,
)
from backend.vision.ports import (
    CapturedFrame,
    OcrLine,
    OperationInterruptedError,
    PlatformPorts,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

# ---------------------------------------------------------------------------
# 基准 894×1674 坐标系 ROI 与安全点击点（全部避开 9 类付费硬黑名单）
# ---------------------------------------------------------------------------

TOP_BAR_ROI: tuple[int, int, int, int] = (0, 88, 894, 235)
COMMAND_CENTER_APPOINT_ROI: tuple[int, int, int, int] = (80, 360, 815, 1380)
COLLECTION_BONUS_INFO_ROI: tuple[int, int, int, int] = (80, 320, 815, 1380)

COMMAND_CENTER_ENTRY_PT: tuple[float, float] = (447.0, 560.0)
COMMAND_CENTER_APPOINT_TAB_PT: tuple[float, float] = (320.0, 1480.0)
COLLECTION_BOTTOM_TAB_PT: tuple[float, float] = (355.0, 1635.0)
COLLECTION_INFO_BTN_PT: tuple[float, float] = (78.0, 255.0)
RED_BACK_PT: tuple[float, float] = (75.0, 1565.0)
SAFE_MODAL_DISMISS_PT: tuple[float, float] = (447.0, 1480.0)

# 阶段 1：装备厂锚点复位、农田、生产建筑 < / > 闭环与资源收集器坐标 / ROI
EQUIP_SHORTCUT_PT: tuple[float, float] = (65.0, 895.0)
FARM_ENTRY_PT: tuple[float, float] = (250.0, 1180.0)
FARM_SICKLE_DRAG_START_PT: tuple[float, float] = (120.0, 1340.0)
FARM_SICKLE_DRAG_END_PT: tuple[float, float] = (380.0, 1120.0)
START_FACTORY_PT: tuple[float, float] = (680.0, 1220.0)
FACTORY_PREV_ARROW_PT: tuple[float, float] = (42.0, 395.0)
FACTORY_NEXT_ARROW_PT: tuple[float, float] = (852.0, 395.0)
FACTORY_CLAIMABLE_PT: tuple[float, float] = (805.0, 580.0)
RESOURCE_COLLECTOR_PT: tuple[float, float] = (495.0, 905.0)

FARM_HEADER_ROI: tuple[int, int, int, int] = (120, 720, 760, 810)
FARM_STOCK_ROI: tuple[int, int, int, int] = (80, 1160, 720, 1290)
FARM_SEED_STOCK_ROI: tuple[int, int, int, int] = (80, 1290, 720, 1430)
FACTORY_TITLE_ROI: tuple[int, int, int, int] = (200, 718, 700, 788)
FACTORY_CLAIMABLE_ROI: tuple[int, int, int, int] = (740, 560, 880, 665)
FACTORY_DETAIL_ROI: tuple[int, int, int, int] = (185, 1260, 480, 1435)
FACTORY_QUEUE_ROI: tuple[int, int, int, int] = (110, 795, 845, 920)
FACTORY_SLOT1_COUNTDOWN_ROI: tuple[int, int, int, int] = (115, 910, 240, 965)
RESOURCE_COLLECTOR_ROI: tuple[int, int, int, int] = (420, 810, 570, 960)
MAX_FACTORY_LOOP_STEPS = 24
DEFAULT_FACTORY_QUEUE_CAPACITY = 6

# 阶段 2：贸易港口 / 联盟募兵 / 居民订单实证坐标与 ROI（100% 规避 9 类付费硬黑名单）
TRADE_PORT_SHORTCUT_PT: tuple[float, float] = (65.0, 1010.0)
TRADE_CLOSE_X_PT: tuple[float, float] = (830.0, 255.0)
# 装货按钮中心 [454, 1201]，取上半区 y=1185 与 shortage_modal_buy_diamond (y1=1215) 保持 30px 物理净空
TRADE_CRATE_LOAD_BTN_PT: tuple[float, float] = (454.0, 1185.0)
TRADE_CRATE_CARD_DISMISS_PT: tuple[float, float] = (447.0, 350.0)
TRADE_CRATE_DETAIL_ROI: tuple[int, int, int, int] = (290, 510, 740, 690)
TRADE_CRATE_XS: tuple[int, int, int, int] = (240, 378, 515, 653)
# (berth_idx, icon_cy, click_y, num_y1, num_y2, claim_pt, btn_roi)
# 泊位 3 货箱点击 y=1200（箱体上半部），严格避开 shortage_modal_buy_diamond (y1=1215)
TRADE_BERTH_SPECS: tuple[
    tuple[int, int, float, int, int, tuple[float, float], tuple[int, int, int, int]], ...
] = (
    (1, 412, 412.0, 455, 492, (645.0, 634.0), (590, 598, 810, 670)),
    (2, 823, 823.0, 866, 903, (700.0, 1045.0), (590, 1009, 810, 1081)),
    (3, 1234, 1200.0, 1277, 1314, (700.0, 1456.0), (590, 1420, 810, 1492)),
)

ALLIANCE_BOTTOM_TAB_PT: tuple[float, float] = (643.0, 1610.0)
ALLIANCE_CITIES_ENTRY_PT: tuple[float, float] = (290.0, 480.0)
ALLIANCE_CITIES_CLOSE_X_PT: tuple[float, float] = (826.0, 334.0)
ALLIANCE_REC_CITY_CARD_PT: tuple[float, float] = (185.0, 550.0)
ALLIANCE_REC_BADGE_ROI: tuple[int, int, int, int] = (55, 570, 115, 630)
GUILD_SLOT_XS: tuple[int, int, int] = (256, 447, 634)
GUILD_ICON_CY = 1020
GUILD_SUBMIT_BTN_PT: tuple[float, float] = (447.0, 1380.0)

RESIDENT_SHORTCUT_PT: tuple[float, float] = (65.0, 1125.0)
RESIDENT_TAB_PTS: tuple[tuple[float, float], ...] = (
    (150.0, 855.0),
    (350.0, 855.0),
    (545.0, 855.0),
    (740.0, 855.0),
)
RESIDENT_SLOT_COUNT_ROI: tuple[int, int, int, int] = (62, 1188, 818, 1250)
RESIDENT_ITEM_XS_BY_COUNT: dict[int, tuple[int, ...]] = {
    1: (431,),
    2: (330, 531),
    3: (231, 431, 631),
}
RESIDENT_ICON_CY = 1320
RESIDENT_SUBMIT_BTN_ROI: tuple[int, int, int, int] = (342, 1515, 542, 1600)
# 满足TA 按钮 [342..542, 1515..1600]，点击右半区 (505, 1557) 完全避开 factory_auto_produce_vip (x2=480)
RESIDENT_SUBMIT_BTN_PT: tuple[float, float] = (505.0, 1557.0)
DEFAULT_RESIDENT_DAILY_CAP = 40
MAX_RESIDENT_RESCAN_PER_TAB = 40
ORDER_SOURCE_NAMES: frozenset[str] = frozenset({"trade", "guild", "resident"})


def _shanghai_day_key(now_ms: int) -> str:
    return datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")


def parse_duration_seconds(text: str) -> int:
    """解析中文或冒号格式时长文本为秒数（如 `12分钟` -> 720, `1小时30分` -> 5400, `00:00:04` -> 4）。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return 0

    colon_match = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", cleaned)
    if colon_match:
        g1 = int(colon_match.group(1))
        g2 = int(colon_match.group(2))
        g3 = colon_match.group(3)
        if g3 is not None:
            return g1 * 3600 + g2 * 60 + int(g3)
        return g1 * 60 + g2

    total = 0
    matched_any = False
    for hr_m in re.finditer(r"(\d+)\s*(?:小时|时|h)", cleaned, flags=re.IGNORECASE):
        total += int(hr_m.group(1)) * 3600
        matched_any = True
    for min_m in re.finditer(r"(\d+)\s*(?:分钟|分|m(?!s))", cleaned, flags=re.IGNORECASE):
        total += int(min_m.group(1)) * 60
        matched_any = True
    for sec_m in re.finditer(r"(\d+)\s*(?:秒钟|秒|s)", cleaned, flags=re.IGNORECASE):
        total += int(sec_m.group(1))
        matched_any = True
    return total if matched_any else 0


def parse_reduction_bonus_lines(lines: list[OcrLine]) -> tuple[int, float]:
    """从委任 / 藏品 [i] OCR 行中提取固定减时秒数累计与百分比加速比例。"""
    fixed_secs = 0
    speed_bonus_pct = 0.0
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if any(kw in txt for kw in ("减少", "缩减", "减时", "缩短")):
            secs = parse_duration_seconds(txt)
            if secs > 0:
                fixed_secs += secs
        if any(kw in txt for kw in ("速度", "加速", "效率")):
            pct_m = re.search(r"[+]?\s*(\d+(?:\.\d+)?)\s*%", txt)
            if pct_m:
                speed_bonus_pct += float(pct_m.group(1)) / 100.0
    return fixed_secs, round(speed_bonus_pct, 4)


def parse_top_bar_lines(lines: list[OcrLine]) -> TopBarObservation:
    """从顶栏 OCR 文本行提取可观测等级、战力、钻石与金币。"""
    level: int | None = None
    power_text = ""
    diamond_text = ""
    gold_text = ""
    raw_texts = tuple(line.text.strip() for line in lines if line.text.strip())

    for txt in raw_texts:
        if level is None:
            lv_m = re.search(r"(?:LV\.?\s*(\d+)|(\d+)\s*级)", txt, flags=re.IGNORECASE)
            if lv_m:
                level = int(lv_m.group(1) or lv_m.group(2))
        if not power_text and "战力" in txt:
            val_m = re.search(r"战力\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                power_text = val_m.group(1)
        if not diamond_text and "钻石" in txt:
            val_m = re.search(r"钻石\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                diamond_text = val_m.group(1)
        if not gold_text and "金币" in txt:
            val_m = re.search(r"金币\s*[:：]?\s*([0-9.,]+[万亿kKmMbB]?)", txt)
            if val_m:
                gold_text = val_m.group(1)

    return TopBarObservation(
        level=level,
        power_text=power_text,
        diamond_text=diamond_text,
        gold_text=gold_text,
        raw_lines=raw_texts,
    )


def parse_factory_title(lines: list[OcrLine]) -> tuple[str | None, int | None, str]:
    """解析生产建筑面板标题（如 `玩具厂 1级` / `军工厂 1级`），返回 (official_name | None, level, raw_text)。"""
    raw = " ".join(line.text.strip() for line in lines if line.text.strip()).strip()
    if not raw:
        return None, None, ""
    level: int | None = None
    lv_m = re.search(r"(?:LV\.?\s*(\d+)|(\d+)\s*级)", raw, flags=re.IGNORECASE)
    if lv_m:
        level = int(lv_m.group(1) or lv_m.group(2))
    name_part = re.sub(r"(?:LV\.?\s*\d+|\d+\s*级)", "", raw, flags=re.IGNORECASE).strip()
    official = normalize_factory_to_official(name_part)
    if official in FACTORY_OFFICIAL_TO_SHORT:
        return official, level, raw
    return None, level, raw


def parse_named_counts(lines: list[OcrLine]) -> dict[str, int]:
    """从 `物品名: 数量`、`物品名 x3` 或 `物品名 14/50` 风格 OCR 行中解析物品数量映射。"""
    result: dict[str, int] = {}
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        # 优先匹配 `物品名 x3` 或 `物品名 ×3`
        mul_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s*[xX×]\s*(\d+)$", txt)
        if mul_m:
            name = mul_m.group(1).strip()
            result[name] = result.get(name, 0) + int(mul_m.group(2))
            continue
        # 匹配 `物品名: 12` / `物品名：12/50`
        kv_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s*[:：]\s*(\d+)(?:\s*/\s*\d+)?$", txt)
        if kv_m:
            name = kv_m.group(1).strip()
            if name not in ("库存", "空地", "成熟", "需要"):
                result[name] = int(kv_m.group(2))
                continue
        # 匹配 `物品名 12/50`
        sp_m = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]+)\s+(\d+)\s*/\s*\d+$", txt)
        if sp_m:
            name = sp_m.group(1).strip()
            if name not in ("库存", "需要"):
                result[name] = int(sp_m.group(2))
                continue
    return result


def parse_factory_detail_stock(lines: list[OcrLine]) -> dict[str, int]:
    """解析工厂详情卡 OCR（支持单品 `粗铁` + `库存: 14/50` 以及多品 `名称: 数量` 行）。"""
    stock = parse_named_counts(lines)
    current_item = ""
    for line in lines:
        txt = line.text.strip()
        if not txt:
            continue
        if "库存" in txt or "/" in txt:
            frac = parse_fraction(txt)
            if frac is not None and current_item:
                stock[current_item] = frac[0]
            continue
        if ":" not in txt and "：" not in txt and not re.search(r"[xX×]\s*\d+$", txt):
            current_item = txt
    return stock


class Stage0To2Pipeline:
    """单轮 7 阶段巡检流水线前半程（阶段 0、阶段 1、阶段 2）纯核心编排器。"""

    def __init__(
        self,
        *,
        ports: PlatformPorts,
        safety: SafetyRuntime,
        sink: EngineSink,
        account_id: int,
        projection: SchedulingProjection,
        recipes: Mapping[str, RecipeNode] | None = None,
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
        """第三层防误触实时熔断：若检测到 所需产品不足 标题，立即点击右上角安全 ✕ 关闭。"""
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
            label="stage_shortage_modal_close",
            safe_radius_px=4.0,
        )

    # ------------------------------------------------------------------
    # Stage 0: Entry Gate, Top-Bar Observation & Daily Fixed-Reduction Calibration
    # ------------------------------------------------------------------

    async def run_stage0(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        skip_hud_gate: bool = False,
    ) -> Stage0Result:
        """执行阶段 0：窗口置顶 + 干净 HUD 门禁 + 顶栏读取 + 每日一次固定减时校准与台账复用。"""
        self._raise_if_interrupted()
        if skip_hud_gate:
            # run_guarded_cycle 已在干净 HUD 门禁之前完成窗口置顶或已前台短路
            if (
                bool(getattr(self.safety, "last_window_raised", False))
                or self.ports.activity_monitor.is_foreground_active()
            ):
                window_raised = True
            else:
                geom = self.ports.window.locate_window()
                window_raised = self.ports.window.raise_window(geom)
            passed, breaker = True, None
        else:
            if self.ports.activity_monitor.is_foreground_active():
                window_raised = True
            else:
                geom = self.ports.window.locate_window()
                window_raised = self.ports.window.raise_window(geom)
            passed, breaker = await self.safety.resolve_connectivity_and_hud(
                desired_config=desired_config,
                stage="stage0_hud_gate",
            )
        now_ms = self.ports.clock.now_ms()
        day_key = _shanghai_day_key(now_ms)
        if not passed:
            empty_cal = FixedReductionCalibration(
                day_key=day_key,
                calibrated=False,
                from_cache=False,
                command_center_secs=0,
                collection_secs=0,
                total_fixed_reduction_secs=0,
            )
            return Stage0Result(
                hud_gate_passed=False,
                window_raised=window_raised,
                top_bar=TopBarObservation(),
                calibration=empty_cal,
                circuit_breaker_reason=breaker.reason if breaker is not None else "HUD门禁失败",
            )

        # 复用门禁刚刚验证通过的干净 HUD 帧读取顶栏可观测基础属性（零额外截帧、零点击顶栏）
        hud_frame = (
            self.safety.last_clean_hud_frame
            if self.safety.last_clean_hud_frame is not None
            else self._capture()
        )
        top_lines = self._ocr(hud_frame, TOP_BAR_ROI, roi_name="top_bar")
        top_bar = parse_top_bar_lines(top_lines)

        # 查询当日（Asia/Shanghai）跨轮次台账：若已校准直接复用，零重测
        ledger = await self.sink.get_daily_ledger(
            self.account_id, day_key=day_key, now_ms=now_ms
        )
        observed_items = frozenset(ledger.get("observedInstantItems") or ())

        if ledger.get("fixedReductionCalibrated"):
            cached_secs = int(ledger.get("fixedReductionSecs") or 0)
            profile = dict(ledger.get("reductionProfile") or {})
            cmd_secs = int(profile.get("commandCenterSecs", 0) or 0)
            coll_secs = int(profile.get("collectionSecs", 0) or 0)
            speed_ratio = float(profile.get("speedBonusRatio", 0.0) or 0.0)
            predicted = predict_instant_craft_items(
                fixed_reduction_seconds=cached_secs,
                speed_bonus_ratio=0.0,  # 下界规则：原始耗时 <= 全局固定减时
                threshold_seconds=0.0,
                observed_instant_items=observed_items,
                recipes=self.recipes,
            )
            calibration = FixedReductionCalibration(
                day_key=day_key,
                calibrated=True,
                from_cache=True,
                command_center_secs=cmd_secs,
                collection_secs=coll_secs,
                total_fixed_reduction_secs=cached_secs,
                speed_bonus_ratio=speed_ratio,
                predicted_instant_items=predicted,
                observed_instant_items=observed_items,
                profile=profile,
            )
            return Stage0Result(
                hud_gate_passed=True,
                window_raised=window_raised,
                top_bar=top_bar,
                calibration=calibration,
            )

        # 当日首次：只读访问 指挥中心 -> 委任 与 藏品 -> [i] 采样全局固定减时下界并落盘
        self._click(
            COMMAND_CENTER_ENTRY_PT[0],
            COMMAND_CENTER_ENTRY_PT[1],
            label="stage0:open_command_center",
        )
        self._click(
            COMMAND_CENTER_APPOINT_TAB_PT[0],
            COMMAND_CENTER_APPOINT_TAB_PT[1],
            label="stage0:open_command_center_appoint",
        )
        cmd_frame = self._capture()
        cmd_lines = self._ocr(
            cmd_frame,
            COMMAND_CENTER_APPOINT_ROI,
            roi_name="command_center_appoint",
        )
        cmd_secs, cmd_speed = parse_reduction_bonus_lines(cmd_lines)
        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage0:close_command_center")

        # 访问 藏品 -> [i] 只读汇总全局固定减时
        self._click(
            COLLECTION_BOTTOM_TAB_PT[0],
            COLLECTION_BOTTOM_TAB_PT[1],
            label="stage0:open_collection_tab",
        )
        self._click(
            COLLECTION_INFO_BTN_PT[0],
            COLLECTION_INFO_BTN_PT[1],
            label="stage0:open_collection_info",
        )
        coll_frame = self._capture()
        coll_lines = self._ocr(
            coll_frame,
            COLLECTION_BONUS_INFO_ROI,
            roi_name="collection_bonus_info",
        )
        coll_secs, coll_speed = parse_reduction_bonus_lines(coll_lines)
        self._click(
            SAFE_MODAL_DISMISS_PT[0],
            SAFE_MODAL_DISMISS_PT[1],
            label="stage0:dismiss_collection_info",
        )
        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage0:close_collection_tab")

        total_fixed_secs = cmd_secs + coll_secs
        total_speed = round(cmd_speed + coll_speed, 4)
        profile = {
            "commandCenterSecs": cmd_secs,
            "collectionSecs": coll_secs,
            "totalFixedReductionSecs": total_fixed_secs,
            "speedBonusRatio": total_speed,
        }
        await self.sink.save_fixed_reduction_calibration(
            self.account_id,
            fixed_reduction_secs=total_fixed_secs,
            reduction_profile=profile,
            day_key=day_key,
            now_ms=self.ports.clock.now_ms(),
        )

        # 按下界规则「原始耗时 <= 全局固定减时」生成当日预判秒产集合
        predicted = predict_instant_craft_items(
            fixed_reduction_seconds=total_fixed_secs,
            speed_bonus_ratio=0.0,
            threshold_seconds=0.0,
            observed_instant_items=observed_items,
            recipes=self.recipes,
        )
        calibration = FixedReductionCalibration(
            day_key=day_key,
            calibrated=True,
            from_cache=False,
            command_center_secs=cmd_secs,
            collection_secs=coll_secs,
            total_fixed_reduction_secs=total_fixed_secs,
            speed_bonus_ratio=total_speed,
            predicted_instant_items=predicted,
            observed_instant_items=observed_items,
            profile=profile,
        )
        return Stage0Result(
            hud_gate_passed=True,
            window_raised=window_raised,
            top_bar=top_bar,
            calibration=calibration,
        )

    # ------------------------------------------------------------------
    # Stage 1: Camera Reset, Farm Harvest, Dynamic < / > Factory Loop & Collector
    # ------------------------------------------------------------------

    def _step_factory_ring(
        self,
        direction: str = "next",
        *,
        frame: CapturedFrame,
        panel_verified: bool = True,
    ) -> bool:
        if direction == "prev":
            self._click(
                FACTORY_PREV_ARROW_PT[0],
                FACTORY_PREV_ARROW_PT[1],
                label="stage1:factory_prev_arrow",
                safe_radius_px=6.0,
            )
            return True
        return self._click_verified_modal_control(
            frame,
            anchor_name="factory_next_arrow",
            expected_pt=FACTORY_NEXT_ARROW_PT,
            panel_verified=panel_verified,
            label="stage1:factory_next_arrow",
            safe_radius_px=6.0,
        )

    async def _run_stage1_farm_pass(self) -> FarmHarvestSnapshot:
        """执行农田成熟收割并读取作物/作物种子库存与 SQLite 播种地块在田产额台账。"""
        runtime_state = await self.sink.get_runtime_state(self.account_id)
        farm_plots = runtime_state.get("farmPlots") or {}
        yield_per_plot = max(1, int(self.projection.farm.yield_per_plot or DEFAULT_CROP_YIELD_PER_PLOT))
        growing_yield: dict[str, int] = {}
        if isinstance(farm_plots, Mapping):
            for entry in farm_plots.values():
                if not isinstance(entry, Mapping):
                    continue
                crop_name = str(entry.get("crop", "") or "").strip()
                if crop_name:
                    growing_yield[crop_name] = growing_yield.get(crop_name, 0) + yield_per_plot

        if not self.projection.farm.enabled:
            return FarmHarvestSnapshot(
                enabled=False,
                growing_crop_yield_from_ledger=growing_yield,
            )

        if self.safety.degradation.is_building_degraded("农田"):
            return FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )

        self._click(FARM_ENTRY_PT[0], FARM_ENTRY_PT[1], label="stage1:open_farm")
        farm_frame = self._capture()
        self._dismiss_shortage_modal_if_present(farm_frame)

        header_lines = self._ocr(farm_frame, FARM_HEADER_ROI, roi_name="farm_header")
        crop_lines = self._ocr(farm_frame, FARM_STOCK_ROI, roi_name="farm_stock")
        seed_lines = self._ocr(farm_frame, FARM_SEED_STOCK_ROI, roi_name="farm_seed_stock")

        if not header_lines and not crop_lines and not seed_lines:
            await self.safety.report_building_degraded(
                "农田",
                module_card="农田",
                reason="点击农田锚点后未识别到农田面板或作物库存，已当前 epoch 局部降级跳过",
                stage="stage1_farm",
                frame_bgr=farm_frame.frame_bgr,
            )
            return FarmHarvestSnapshot(
                enabled=True,
                growing_crop_yield_from_ledger=growing_yield,
                degraded=True,
            )

        header_text = " ".join(line.text.strip() for line in header_lines)
        empty_m = re.search(r"空地\s*[:：]?\s*(\d+)", header_text)
        mature_m = re.search(r"成熟\s*[:：]?\s*(\d+)", header_text)
        empty_plots = int(empty_m.group(1)) if empty_m else 0
        mature_plots = int(mature_m.group(1)) if mature_m else 0

        harvested = 0
        if self.projection.farm.harvest_enabled and mature_plots > 0:
            self._raise_if_interrupted()
            self.ports.input_driver.drag(
                FARM_SICKLE_DRAG_START_PT[0],
                FARM_SICKLE_DRAG_START_PT[1],
                FARM_SICKLE_DRAG_END_PT[0],
                FARM_SICKLE_DRAG_END_PT[1],
                label="stage1:farm_harvest_sickle",
            )
            self._sleep(self.post_click_settle_s)
            harvested = mature_plots

        crop_stock = parse_named_counts(crop_lines)
        seed_stock = parse_named_counts(seed_lines)
        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage1:close_farm")

        return FarmHarvestSnapshot(
            enabled=True,
            harvested_plots=harvested,
            empty_plots=empty_plots,
            crop_stock=crop_stock,
            seed_stock=seed_stock,
            growing_crop_yield_from_ledger=growing_yield,
            degraded=False,
        )

    async def _run_stage1_factory_pass(
        self,
        *,
        loop_direction: str = "next",
    ) -> tuple[
        dict[str, FactoryBuildingSnapshot],
        tuple[str, ...],
        bool,
        list[str],
        set[str],
    ]:
        """以起点建筑名动态闭合 < / > 遍历全部常驻生产建筑，收货建账并做首槽 <= 5s 动态秒产自校准。"""
        factories: dict[str, FactoryBuildingSnapshot] = {}
        visited_order: list[str] = []
        visited_set: set[str] = set()
        degraded_names: list[str] = []
        observed_instant: set[str] = set()
        loop_closed = False

        if not self.projection.factory.enabled:
            return factories, (), False, degraded_names, observed_instant

        self._click(START_FACTORY_PT[0], START_FACTORY_PT[1], label="stage1:open_start_factory")
        start_official: str | None = None

        for step_idx in range(MAX_FACTORY_LOOP_STEPS):
            self._raise_if_interrupted()
            frame = self._capture()
            self._dismiss_shortage_modal_if_present(frame)

            title_lines = self._ocr(frame, FACTORY_TITLE_ROI, roi_name="factory_title")
            official_name, level, raw_title = parse_factory_title(title_lines)

            if official_name is None:
                bad_label = raw_title or f"未知生产建筑#{step_idx + 1}"
                await self.safety.report_building_degraded(
                    bad_label,
                    module_card="工厂",
                    reason=f"生产建筑 < / > 遍历第 {step_idx + 1} 步未能识别合法常驻工厂标题（OCR={raw_title!r}），已局部降级跳过",
                    stage="stage1_factory_loop",
                    frame_bgr=frame.frame_bgr,
                )
                degraded_names.append(bad_label)
                if start_official is None and step_idx == 0:
                    break
                if not self._step_factory_ring(
                    loop_direction,
                    frame=frame,
                    panel_verified=True,
                ):
                    break
                continue

            if start_official is None:
                start_official = official_name
            elif official_name == start_official and len(visited_order) >= 1:
                loop_closed = True
                break

            if official_name in visited_set:
                # 防御：未闭合到起点却重复命中同一厂，避免死循环
                break

            visited_order.append(official_name)
            visited_set.add(official_name)

            if self.safety.degradation.is_building_degraded(official_name):
                degraded_names.append(official_name)
                if not self._step_factory_ring(loop_direction, frame=frame, panel_verified=True):
                    break
                continue

            policy = self.projection.factory.get_building(official_name)
            collect_allowed = (
                policy.collect_enabled if policy is not None else self.projection.factory.gain_enabled
            )

            # 1. 检测并收取面板内 可领取 成品
            claimed_finished = False
            claim_lines = self._ocr(frame, FACTORY_CLAIMABLE_ROI, roi_name="factory_claimable")
            claim_text = "".join(line.text for line in claim_lines)
            if collect_allowed and ("可领取" in claim_text or "领取" in claim_text):
                claimed_finished = self._click_verified_modal_control(
                    frame,
                    anchor_name="factory_claimable",
                    expected_pt=FACTORY_CLAIMABLE_PT,
                    panel_verified=True,
                    label=f"stage1:claim_factory:{official_name}",
                    safe_radius_px=4.0,
                )

            # 2. 直读无付费弹窗详情卡库存 OCR 与 6 槽在产队列
            detail_lines = self._ocr(frame, FACTORY_DETAIL_ROI, roi_name="factory_detail")
            bldg_stock = parse_factory_detail_stock(detail_lines)

            queue_lines = self._ocr(frame, FACTORY_QUEUE_ROI, roi_name="factory_queue")
            bldg_in_progress = parse_named_counts(queue_lines)
            queue_occupied = min(DEFAULT_FACTORY_QUEUE_CAPACITY, sum(bldg_in_progress.values()))
            free_slots = max(0, DEFAULT_FACTORY_QUEUE_CAPACITY - queue_occupied)

            # 3. 首槽 <= 5s 动态秒产自校准
            bldg_observed_instant: list[str] = []
            slot1_lines = self._ocr(
                frame, FACTORY_SLOT1_COUNTDOWN_ROI, roi_name="factory_slot1_countdown"
            )
            slot1_text = " ".join(line.text.strip() for line in slot1_lines)
            if slot1_text:
                rem_secs = parse_duration_seconds(slot1_text)
                if (0 < rem_secs <= DEFAULT_INSTANT_CRAFT_THRESHOLD_SECONDS) or (
                    "可领取" in slot1_text
                ):
                    slot1_item = (
                        next(iter(bldg_in_progress.keys()), "")
                        or next(iter(bldg_stock.keys()), "")
                    )
                    if slot1_item:
                        bldg_observed_instant.append(slot1_item)
                        observed_instant.add(slot1_item)

            factories[official_name] = FactoryBuildingSnapshot(
                official_name=official_name,
                short_name=normalize_factory_to_short(official_name),
                level=level,
                claimed_finished=claimed_finished,
                stock=bldg_stock,
                in_progress=bldg_in_progress,
                queue_occupied=queue_occupied,
                queue_capacity=DEFAULT_FACTORY_QUEUE_CAPACITY,
                free_slots=free_slots,
                observed_instant_items=tuple(bldg_observed_instant),
            )

            if not self._step_factory_ring(loop_direction, frame=frame, panel_verified=True):
                break

        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage1:close_factory_panel")

        if observed_instant:
            await self.sink.append_observed_instant_items(
                self.account_id,
                sorted(observed_instant),
                now_ms=self.ports.clock.now_ms(),
            )

        return factories, tuple(visited_order), loop_closed, degraded_names, observed_instant

    async def _run_stage1_resource_collector(self) -> CollectorSnapshot:
        """退回基地后顺手收取海湾固定资源收集器气泡，优先吸收被动基础原料。"""
        if self.safety.degradation.is_building_degraded("资源收集器"):
            return CollectorSnapshot(attempted=False, claimed=False, degraded=True)

        frame = self._capture()
        bubble_lines = self._ocr(
            frame, RESOURCE_COLLECTOR_ROI, roi_name="resource_collector_bubble"
        )
        bubble_text = "".join(line.text for line in bubble_lines)
        has_bubble = ("可领取" in bubble_text) or ("领取" in bubble_text) or ("收取" in bubble_text)
        if not has_bubble:
            try:
                match = self.ports.vision.match_bubble(
                    frame.frame_bgr,
                    "building_bubble",
                    roi=RESOURCE_COLLECTOR_ROI,
                )
                has_bubble = match.matched
            except KeyError:
                has_bubble = False

        if not has_bubble:
            return CollectorSnapshot(attempted=True, claimed=False, degraded=False)

        self._click(
            RESOURCE_COLLECTOR_PT[0],
            RESOURCE_COLLECTOR_PT[1],
            label="stage1:claim_resource_collector",
            safe_radius_px=6.0,
        )
        return CollectorSnapshot(attempted=True, claimed=True, degraded=False)

    async def run_stage1(
        self,
        *,
        factory_loop_direction: str = "next",
    ) -> Stage1Result:
        """执行阶段 1：快捷栏复位相机 -> 农田收割建账 -> 动态 < / > 工厂一趟收货建账 -> 资源收集器收取。"""
        self._raise_if_interrupted()

        # 1. 左侧快捷栏第 1 格（装备厂）复位基地视口
        self._click(EQUIP_SHORTCUT_PT[0], EQUIP_SHORTCUT_PT[1], label="stage1:equip_camera_reset")
        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage1:equip_reset_back")

        # 2. 农田收割与作物/种子建账
        farm_snap = await self._run_stage1_farm_pass()

        # 3. 生产建筑起点名动态 < / > 闭环一趟收货建账
        (
            factories,
            visited_buildings,
            loop_closed,
            degraded_factories,
            observed_instant,
        ) = await self._run_stage1_factory_pass(loop_direction=factory_loop_direction)

        # 4. 顺手收取海湾固定资源收集器气泡
        collector_snap = await self._run_stage1_resource_collector()

        # 5. 汇总实时 Stock / InProgress / 空闲槽位账本
        merged_stock: dict[str, int] = {}
        merged_stock.update(farm_snap.crop_stock)
        merged_stock.update(farm_snap.seed_stock)
        for fac in factories.values():
            merged_stock.update(fac.stock)

        merged_in_progress: dict[str, int] = dict(farm_snap.growing_crop_yield_from_ledger)
        for fac in factories.values():
            for item_name, qty in fac.in_progress.items():
                merged_in_progress[item_name] = merged_in_progress.get(item_name, 0) + qty

        free_slots_by_building = {
            name: fac.free_slots for name, fac in factories.items()
        }
        all_degraded: list[str] = []
        if farm_snap.degraded:
            all_degraded.append("农田")
        all_degraded.extend(degraded_factories)
        if collector_snap.degraded:
            all_degraded.append("资源收集器")

        return Stage1Result(
            camera_reset=True,
            farm=farm_snap,
            factories=factories,
            visited_buildings=visited_buildings,
            loop_closed=loop_closed,
            degraded_buildings=tuple(all_degraded),
            collector=collector_snap,
            stock=merged_stock,
            in_progress=merged_in_progress,
            free_slots_by_building=free_slots_by_building,
            observed_instant_items=frozenset(observed_instant),
        )

    # ------------------------------------------------------------------
    # Stage 2: Priority Order Fulfillment, Reservations & Topological Net Gaps
    # ------------------------------------------------------------------

    @staticmethod
    def _reserve_from_free_inventory(
        free_inventory: dict[str, int],
        source_reservations: dict[str, int],
        total_reserved: dict[str, int],
        item_name: str,
        need: int,
    ) -> int:
        if not item_name or need <= 0:
            return 0
        avail = max(0, free_inventory.get(item_name, 0))
        alloc = min(avail, need)
        if alloc > 0:
            free_inventory[item_name] = avail - alloc
            source_reservations[item_name] = source_reservations.get(item_name, 0) + alloc
            total_reserved[item_name] = total_reserved.get(item_name, 0) + alloc
        return alloc

    def _parse_trade_crate_card(
        self, frame: CapturedFrame
    ) -> tuple[str, int | None, int | None]:
        lines = self._ocr(frame, TRADE_CRATE_DETAIL_ROI, roi_name="trade_crate_detail")
        item_name = ""
        owned: int | None = None
        need: int | None = None
        for line in lines:
            txt = line.text.strip()
            if not txt:
                continue
            frac = parse_fraction(txt)
            if frac is not None:
                owned, need = frac
            elif not item_name and "需要" not in txt:
                item_name = txt
        return item_name, owned, need

    async def _run_stage2_trade(
        self,
        *,
        free_inventory: dict[str, int],
        total_reserved: dict[str, int],
        ship_depart_settle_s: float = 2.0,
    ) -> tuple[TradeFulfillmentResult, dict[str, int]]:
        """执行贸易订单：少缺箱泊位优先逐箱直读 OCR、齐备即时分批装船、缺货建立高优库存预留。"""
        trade_cfg = self.projection.trade
        if not trade_cfg.enabled:
            return TradeFulfillmentResult(enabled=False), {}

        now_ms = self.ports.clock.now_ms()
        ledger = await self.sink.get_daily_ledger(self.account_id, now_ms=now_ms)
        daily_loads_used = int(ledger.get("cargoLoadsCompleted", 0) or 0)
        daily_limit = trade_cfg.daily_load_limit

        self._click(
            TRADE_PORT_SHORTCUT_PT[0],
            TRADE_PORT_SHORTCUT_PT[1],
            label="stage2:trade:open_port",
        )
        port_frame = self._capture()
        shortage_dismissed = 1 if self._dismiss_shortage_modal_if_present(port_frame) else 0

        # 1. 扫描 3 个固定泊位，识别 returning / claim / docked 及各货箱状态
        docked_candidates: list[tuple[int, int, float, list[tuple[int, int, str]]]] = []
        berth_results: dict[int, TradeBerthSnapshot] = {}

        for berth_idx, icon_cy, click_y, ny1, ny2, claim_pt, btn_roi in TRADE_BERTH_SPECS:
            btn_lines = self._ocr(
                port_frame, btn_roi, roi_name=f"trade_berth_{berth_idx}_btn"
            )
            btn_text = "".join(line.text for line in btn_lines)
            if ("返回" in btn_text) or (":" in btn_text):
                berth_results[berth_idx] = TradeBerthSnapshot(
                    berth_index=berth_idx, state="returning"
                )
                continue
            if "收货" in btn_text:
                self._click(
                    claim_pt[0],
                    claim_pt[1],
                    label=f"stage2:trade:claim_berth_{berth_idx}",
                    safe_radius_px=6.0,
                )
                berth_results[berth_idx] = TradeBerthSnapshot(
                    berth_index=berth_idx, state="claim", claimed_reward=True
                )
                continue

            crate_states: list[tuple[int, int, str]] = []
            missing = 0
            for c_idx, cx in enumerate(TRADE_CRATE_XS):
                icon_roi = crop_ref(
                    port_frame.frame_bgr, cx - 42, icon_cy - 42, cx + 42, icon_cy + 42
                )
                num_roi = crop_ref(port_frame.frame_bgr, cx - 40, ny1, cx + 40, ny2)
                if green_pixel_ratio(icon_roi) > 0.14:
                    st = "loaded"
                elif green_pixel_ratio(num_roi) > 0.015:
                    st = "ready"
                    missing += 1
                else:
                    st = "shortage"
                    missing += 1
                crate_states.append((c_idx, cx, st))
            docked_candidates.append((missing, berth_idx, click_y, crate_states))

        # 2. 按少缺箱泊位优先排序（missing 升序，同缺箱按泊位号）
        docked_candidates.sort(key=lambda item: (item[0], item[1]))

        crates_loaded_now = 0
        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}
        remaining_shortages: dict[str, int] = {}

        for missing_initial, berth_idx, click_y, crate_states in docked_candidates:
            crate_snaps: list[TradeCrateSnapshot] = []
            loaded_in_berth = 0
            remaining_missing = missing_initial

            # 同泊位内优先装填绿字 ready 箱，再扫白字 shortage 箱建账与预留
            unloaded = [c for c in crate_states if c[2] != "loaded"]
            unloaded.sort(key=lambda c: (0 if c[2] == "ready" else 1, c[0]))

            for c_idx, _cx, st in crate_states:
                if st == "loaded":
                    crate_snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="loaded"))

            for c_idx, cx, st in unloaded:
                self._click(
                    float(cx),
                    click_y,
                    label=f"stage2:trade:open_crate_b{berth_idx}_c{c_idx}",
                    safe_radius_px=4.0,
                )
                card_frame = self._capture()
                if self._dismiss_shortage_modal_if_present(card_frame):
                    shortage_dismissed += 1
                    crate_snaps.append(TradeCrateSnapshot(crate_index=c_idx, state="shortage"))
                    continue

                item_name, owned, need = self._parse_trade_crate_card(card_frame)
                can_load = (
                    bool(item_name)
                    and owned is not None
                    and need is not None
                    and need > 0
                    and owned >= need
                    and free_inventory.get(item_name, 0) >= need
                    and (daily_limit == 0 or daily_loads_used < daily_limit)
                )

                if can_load:
                    assert need is not None
                    self._click(
                        TRADE_CRATE_LOAD_BTN_PT[0],
                        TRADE_CRATE_LOAD_BTN_PT[1],
                        label=f"stage2:trade:load_crate_b{berth_idx}_c{c_idx}",
                        safe_radius_px=6.0,
                    )
                    post_frame = self._capture()
                    if self._dismiss_shortage_modal_if_present(post_frame):
                        shortage_dismissed += 1
                        unmet_demands[item_name] = unmet_demands.get(item_name, 0) + need
                        alloc = self._reserve_from_free_inventory(
                            free_inventory, reserved_inventory, total_reserved, item_name, need
                        )
                        net_short = need - alloc
                        if net_short > 0:
                            remaining_shortages[item_name] = (
                                remaining_shortages.get(item_name, 0) + net_short
                            )
                        crate_snaps.append(
                            TradeCrateSnapshot(
                                crate_index=c_idx,
                                state="shortage",
                                item_name=item_name,
                                owned=owned,
                                need=need,
                                loaded_now=False,
                            )
                        )
                        continue

                    free_inventory[item_name] = max(0, free_inventory.get(item_name, 0) - need)
                    crates_loaded_now += 1
                    daily_loads_used += 1
                    loaded_in_berth += 1
                    remaining_missing = max(0, remaining_missing - 1)
                    await self.sink.update_daily_ledger(
                        self.account_id,
                        cargo_loads_delta=1,
                        now_ms=self.ports.clock.now_ms(),
                    )
                    crate_snaps.append(
                        TradeCrateSnapshot(
                            crate_index=c_idx,
                            state="loaded",
                            item_name=item_name,
                            owned=owned,
                            need=need,
                            loaded_now=True,
                        )
                    )
                    if remaining_missing == 0 and ship_depart_settle_s > 0.0:
                        # 整船发船动画锁死期等待，避免提前点 ✕ 失效
                        self._sleep(ship_depart_settle_s)
                else:
                    # 缺货或受限：安全关闭单箱卡，并建立严格高优库存预留
                    self._click(
                        TRADE_CRATE_CARD_DISMISS_PT[0],
                        TRADE_CRATE_CARD_DISMISS_PT[1],
                        label=f"stage2:trade:dismiss_crate_b{berth_idx}_c{c_idx}",
                        safe_radius_px=6.0,
                    )
                    if item_name and need is not None and need > 0:
                        unmet_demands[item_name] = unmet_demands.get(item_name, 0) + need
                        alloc = self._reserve_from_free_inventory(
                            free_inventory, reserved_inventory, total_reserved, item_name, need
                        )
                        net_short = need - alloc
                        if net_short > 0:
                            remaining_shortages[item_name] = (
                                remaining_shortages.get(item_name, 0) + net_short
                            )
                    crate_snaps.append(
                        TradeCrateSnapshot(
                            crate_index=c_idx,
                            state="shortage",
                            item_name=item_name,
                            owned=owned,
                            need=need,
                            loaded_now=False,
                        )
                    )

            crate_snaps.sort(key=lambda c: c.crate_index)
            berth_results[berth_idx] = TradeBerthSnapshot(
                berth_index=berth_idx,
                state="docked",
                missing_crates=remaining_missing,
                crates=tuple(crate_snaps),
                loaded_count=loaded_in_berth,
                ship_departed=(missing_initial > 0 and remaining_missing == 0),
            )

        self._click_verified_modal_control(
            port_frame,
            anchor_name="trade_close_x",
            expected_pt=TRADE_CLOSE_X_PT,
            panel_verified=True,
            label="stage2:trade:close_port",
            safe_radius_px=4.0,
        )

        ordered_berths = tuple(
            berth_results[idx] for idx in sorted(berth_results.keys())
        )
        return (
            TradeFulfillmentResult(
                enabled=True,
                berths=ordered_berths,
                crates_loaded_now=crates_loaded_now,
                daily_loads_used=daily_loads_used,
                daily_load_limit=daily_limit,
                unmet_demands=unmet_demands,
                reserved_inventory=reserved_inventory,
                shortage_modal_dismissed=shortage_dismissed,
            ),
            remaining_shortages,
        )

    async def _run_stage2_guild(
        self,
        *,
        free_inventory: dict[str, int],
        total_reserved: dict[str, int],
    ) -> tuple[GuildFulfillmentResult, dict[str, int]]:
        """执行联盟募兵：免大地图直达推荐城市、零点击中心核匹配 3 槽、双阈值熔断与 aid 阻断拆解。"""
        gr = self.projection.guild_recruitment
        if not gr.enabled:
            return (
                GuildFulfillmentResult(
                    enabled=False,
                    skipped_reason="switch_disabled",
                    effective_daily_limit=gr.effective_daily_limit,
                ),
                {},
            )

        now_ms = self.ports.clock.now_ms()
        ledger = await self.sink.get_daily_ledger(self.account_id, now_ms=now_ms)
        completed_today = int(ledger.get("guildOrdersCompleted", 0) or 0)
        if completed_today >= gr.effective_daily_limit:
            return (
                GuildFulfillmentResult(
                    enabled=True,
                    skipped_reason="guild_daily_limit_reached",
                    orders_completed_today=completed_today,
                    effective_daily_limit=gr.effective_daily_limit,
                ),
                {},
            )

        # 1. 免大地图直达：联盟 -> 联盟城市列表
        self._click(
            ALLIANCE_BOTTOM_TAB_PT[0],
            ALLIANCE_BOTTOM_TAB_PT[1],
            label="stage2:guild:open_alliance",
        )
        self._click(
            ALLIANCE_CITIES_ENTRY_PT[0],
            ALLIANCE_CITIES_ENTRY_PT[1],
            label="stage2:guild:open_cities",
        )
        cities_frame = self._capture()
        badge_roi = crop_ref(cities_frame.frame_bgr, *ALLIANCE_REC_BADGE_ROI)
        badge_ocr = "".join(
            line.text
            for line in self._ocr(
                cities_frame, ALLIANCE_REC_BADGE_ROI, roi_name="guild_recommended_badge"
            )
        )
        has_recommended = (green_pixel_ratio(badge_roi) > 0.10) or ("推荐" in badge_ocr)

        if not has_recommended and gr.require_recommended_city:
            self._click_verified_modal_control(
                cities_frame,
                anchor_name="modal_close_x",
                expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                panel_verified=True,
                label="stage2:guild:close_cities_no_rec",
                safe_radius_px=4.0,
            )
            self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage2:guild:exit_alliance_no_rec")
            return (
                GuildFulfillmentResult(
                    enabled=True,
                    has_recommended_city=False,
                    skipped_reason="guild_no_recommended_city",
                    orders_completed_today=completed_today,
                    effective_daily_limit=gr.effective_daily_limit,
                ),
                {},
            )

        # 2. 点击首行置顶推荐城市进入募兵面板
        self._click(
            ALLIANCE_REC_CITY_CARD_PT[0],
            ALLIANCE_REC_CITY_CARD_PT[1],
            label="stage2:guild:open_recommended_city",
        )
        recruit_frame = self._capture()
        shortage_dismissed = 1 if self._dismiss_shortage_modal_if_present(recruit_frame) else 0

        # 3. 零点击中心核模板匹配 + 分数 OCR 识别 3 槽需求（严禁点击任何物品图标！）
        slots: list[GuildSlotSnapshot] = []
        for idx, sx in enumerate(GUILD_SLOT_XS):
            icon_roi = (sx - 64, GUILD_ICON_CY - 64, sx + 64, GUILD_ICON_CY + 64)
            match = self.ports.vision.identify_item_in_roi(
                recruit_frame.frame_bgr,
                icon_roi,
                panel="guild",
            )
            frac_roi_box = (sx - 65, 1075, sx + 65, 1135)
            frac_lines = self._ocr(recruit_frame, frac_roi_box, roi_name=f"guild_slot_{idx}")
            frac = parse_fraction("".join(line.text for line in frac_lines))
            red = has_red_numerator(crop_ref(recruit_frame.frame_bgr, *frac_roi_box))
            owned = frac[0] if frac is not None else None
            need = frac[1] if frac is not None else None
            sufficient = bool(
                match is not None
                and owned is not None
                and need is not None
                and need > 0
                and owned >= need
                and not red
            )
            slots.append(
                GuildSlotSnapshot(
                    slot_index=idx,
                    item_name=match.item_name if match is not None else None,
                    owned=owned,
                    need=need,
                    sufficient=sufficient,
                    red_numerator=red,
                )
            )

        # 4. 单槽需求量安全熔断检查（默认 > 10 立即停手不拆解）
        if any(
            s.need is not None and s.need > gr.slot_quantity_limit for s in slots
        ):
            self._click_verified_modal_control(
                recruit_frame,
                anchor_name="modal_close_x",
                expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
                panel_verified=True,
                label="stage2:guild:close_slot_breaker",
                safe_radius_px=4.0,
            )
            self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage2:guild:exit_slot_breaker")
            return (
                GuildFulfillmentResult(
                    enabled=True,
                    has_recommended_city=has_recommended,
                    skipped_reason="guild_slot_quantity_circuit_breaker",
                    orders_completed_today=completed_today,
                    effective_daily_limit=gr.effective_daily_limit,
                    slots=tuple(slots),
                    shortage_modal_dismissed=shortage_dismissed,
                ),
                {},
            )

        # 5. 检查扣除更高优预留后的自由库存是否同时满足全部 3 槽
        needed_totals: dict[str, int] = {}
        all_identified = True
        for s in slots:
            if not s.item_name or s.need is None or s.need <= 0:
                all_identified = False
                break
            needed_totals[s.item_name] = needed_totals.get(s.item_name, 0) + s.need

        all_physically_ok = all(s.sufficient for s in slots)
        free_inv_ok = all_identified and all(
            free_inventory.get(item_name, 0) >= qty for item_name, qty in needed_totals.items()
        )

        submitted_now = False
        unmet_demands: dict[str, int] = {}
        reserved_inventory: dict[str, int] = {}
        remaining_shortages: dict[str, int] = {}
        shortage_blocked_by_aid = False

        if all_physically_ok and free_inv_ok:
            self._click(
                GUILD_SUBMIT_BTN_PT[0],
                GUILD_SUBMIT_BTN_PT[1],
                label="stage2:guild:submit_recruit",
                safe_radius_px=6.0,
            )
            post_frame = self._capture()
            if self._dismiss_shortage_modal_if_present(post_frame):
                shortage_dismissed += 1
            else:
                for item_name, qty in needed_totals.items():
                    free_inventory[item_name] = max(0, free_inventory.get(item_name, 0) - qty)
                completed_today += 1
                submitted_now = True
                await self.sink.increment_guild_orders_completed(
                    self.account_id,
                    1,
                    now_ms=self.ports.clock.now_ms(),
                )

        if not submitted_now:
            for item_name, qty in needed_totals.items():
                unmet_demands[item_name] = unmet_demands.get(item_name, 0) + qty
                alloc = self._reserve_from_free_inventory(
                    free_inventory, reserved_inventory, total_reserved, item_name, qty
                )
                net_short = qty - alloc
                if net_short > 0:
                    if gr.decompose_shortage_to_factory:
                        remaining_shortages[item_name] = (
                            remaining_shortages.get(item_name, 0) + net_short
                        )
                    else:
                        shortage_blocked_by_aid = True

        self._click_verified_modal_control(
            recruit_frame,
            anchor_name="modal_close_x",
            expected_pt=ALLIANCE_CITIES_CLOSE_X_PT,
            panel_verified=True,
            label="stage2:guild:close_recruit",
            safe_radius_px=4.0,
        )
        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage2:guild:exit_alliance")

        return (
            GuildFulfillmentResult(
                enabled=True,
                has_recommended_city=has_recommended,
                skipped_reason="",
                submitted_now=submitted_now,
                orders_completed_today=completed_today,
                effective_daily_limit=gr.effective_daily_limit,
                slots=tuple(slots),
                unmet_demands=unmet_demands,
                reserved_inventory=reserved_inventory,
                shortage_blocked_by_aid=shortage_blocked_by_aid,
                shortage_modal_dismissed=shortage_dismissed,
            ),
            remaining_shortages,
        )

    def _read_resident_order_items(
        self, frame: CapturedFrame
    ) -> tuple[list[tuple[str | None, int | None, int | None, bool]], bool]:
        """零点击识别居民订单需求物品（0.85x 中心核模板匹配 + 分数 OCR + 红字/绿按钮判定）。"""
        cnt_lines = self._ocr(frame, RESIDENT_SLOT_COUNT_ROI, roi_name="resident_slot_count")
        cnt_text = "".join(line.text.strip() for line in cnt_lines)
        slot_count: int | None = None
        if cnt_text.isdigit() and int(cnt_text) in RESIDENT_ITEM_XS_BY_COUNT:
            slot_count = int(cnt_text)

        if slot_count is None:
            # 未显式标注槽位数时按 3 -> 2 -> 1 探测非空分数
            for candidate in (3, 2, 1):
                xs = RESIDENT_ITEM_XS_BY_COUNT[candidate]
                probe = self._ocr(
                    frame,
                    (xs[0] - 65, 1378, xs[0] + 65, 1428),
                    roi_name="resident_slot_0",
                )
                if probe:
                    slot_count = candidate
                    break
            if slot_count is None:
                slot_count = 1

        xs = RESIDENT_ITEM_XS_BY_COUNT[slot_count]
        parsed: list[tuple[str | None, int | None, int | None, bool]] = []
        for idx, sx in enumerate(xs):
            icon_roi = (sx - 64, RESIDENT_ICON_CY - 64, sx + 64, RESIDENT_ICON_CY + 64)
            match = self.ports.vision.identify_item_in_roi(
                frame.frame_bgr,
                icon_roi,
                panel="resident",
            )
            frac_box = (sx - 65, 1378, sx + 65, 1428)
            frac_lines = self._ocr(frame, frac_box, roi_name=f"resident_slot_{idx}")
            frac = parse_fraction("".join(line.text for line in frac_lines))
            red = has_red_numerator(crop_ref(frame.frame_bgr, *frac_box))
            owned = frac[0] if frac is not None else None
            need = frac[1] if frac is not None else None
            parsed.append((match.item_name if match is not None else None, owned, need, red))

        btn_roi = crop_ref(frame.frame_bgr, *RESIDENT_SUBMIT_BTN_ROI)
        green_btn = green_pixel_ratio(btn_roi) > 0.15
        return parsed, green_btn

    async def _run_stage2_resident(
        self,
        *,
        free_inventory: dict[str, int],
        total_reserved: Mapping[str, int],
    ) -> tuple[ResidentFulfillmentResult, dict[str, int]]:
        """执行居民订单：零点击中心核识别、仅耗自由库存、遵守全部过滤配置与零冷却连交重扫。"""
        res_cfg = self.projection.resident
        if not res_cfg.enabled:
            return ResidentFulfillmentResult(enabled=False), {}

        now_ms = self.ports.clock.now_ms()
        ledger = await self.sink.get_daily_ledger(self.account_id, now_ms=now_ms)
        completed_today = int(ledger.get("residentOrdersCompleted", 0) or 0)
        daily_cap = res_cfg.daily_cap if res_cfg.daily_cap > 0 else DEFAULT_RESIDENT_DAILY_CAP

        if completed_today >= daily_cap:
            return (
                ResidentFulfillmentResult(
                    enabled=True,
                    orders_completed_today=completed_today,
                    daily_cap=daily_cap,
                ),
                {},
            )

        self._click(
            RESIDENT_SHORTCUT_PT[0],
            RESIDENT_SHORTCUT_PT[1],
            label="stage2:resident:open_plaza",
        )

        submitted_count = 0
        consumed_inventory: dict[str, int] = {}
        unmet_demands: dict[str, int] = {}
        remaining_shortages: dict[str, int] = {}
        records: list[ResidentOrderRecord] = []
        shortage_dismissed = 0

        for tab_idx, (tx, ty) in enumerate(RESIDENT_TAB_PTS):
            if completed_today >= daily_cap:
                break
            if tab_idx > 0:
                self._click(
                    tx,
                    ty,
                    label=f"stage2:resident:select_tab_{tab_idx}",
                    safe_radius_px=6.0,
                )

            current_frame: CapturedFrame | None = self._capture()

            for _rescan in range(MAX_RESIDENT_RESCAN_PER_TAB):
                if completed_today >= daily_cap or current_frame is None:
                    break
                if self._dismiss_shortage_modal_if_present(current_frame):
                    shortage_dismissed += 1
                    break

                items, green_btn = self._read_resident_order_items(current_frame)
                compact_items = tuple(
                    (name, owned or 0, need or 0) for name, owned, need, _ in items
                )

                # 1. 过滤策略（屏蔽材料 / 跳过农作物 / 跳过金属厂）
                filter_skip = ""
                for item_name, _owned, _need, _red in items:
                    if not item_name:
                        continue
                    node = self.recipes.get(item_name)
                    if item_name in res_cfg.blocked_materials:
                        filter_skip = "blocked_material"
                        break
                    if res_cfg.skip_crop_orders and node is not None and node.category == "crop":
                        filter_skip = "skip_crop_order"
                        break
                    if (
                        res_cfg.skip_metal_orders
                        and node is not None
                        and node.building_official == "金属厂"
                    ):
                        filter_skip = "skip_metal_order"
                        break
                if filter_skip:
                    records.append(
                        ResidentOrderRecord(
                            slot_index=tab_idx,
                            items=compact_items,
                            submitted=False,
                            skipped_reason=filter_skip,
                        )
                    )
                    break

                # 2. 物理齐备性与未知物品检查
                order_needs: dict[str, int] = {}
                all_identified = True
                physically_ready = green_btn
                for item_name, owned, need, red in items:
                    if not item_name or owned is None or need is None or need <= 0:
                        all_identified = False
                        physically_ready = False
                        continue
                    order_needs[item_name] = order_needs.get(item_name, 0) + need
                    if red or owned < need:
                        physically_ready = False

                if not all_identified:
                    records.append(
                        ResidentOrderRecord(
                            slot_index=tab_idx,
                            items=compact_items,
                            submitted=False,
                            skipped_reason="unidentified_item",
                        )
                    )
                    break

                # 3. 严格高优预留与库存保留线检查：仅可动用扣除高优预留后的自由库存
                free_shortage_reason = ""
                for item_name, qty in order_needs.items():
                    avail_after_threshold = max(
                        0, free_inventory.get(item_name, 0) - res_cfg.stock_threshold
                    )
                    if avail_after_threshold < qty:
                        if total_reserved.get(item_name, 0) > 0:
                            free_shortage_reason = "reserved_for_higher_priority"
                        elif res_cfg.stock_threshold > 0 and free_inventory.get(item_name, 0) >= qty:
                            free_shortage_reason = "below_stock_threshold"
                        else:
                            free_shortage_reason = "shortage"
                        break

                if physically_ready and not free_shortage_reason:
                    self._click(
                        RESIDENT_SUBMIT_BTN_PT[0],
                        RESIDENT_SUBMIT_BTN_PT[1],
                        label=f"stage2:resident:submit_tab_{tab_idx}",
                        safe_radius_px=6.0,
                    )
                    next_frame = self._capture()
                    if self._dismiss_shortage_modal_if_present(next_frame):
                        shortage_dismissed += 1
                        records.append(
                            ResidentOrderRecord(
                                slot_index=tab_idx,
                                items=compact_items,
                                submitted=False,
                                skipped_reason="shortage_modal_triggered",
                            )
                        )
                        break

                    for item_name, qty in order_needs.items():
                        free_inventory[item_name] = max(0, free_inventory.get(item_name, 0) - qty)
                        consumed_inventory[item_name] = (
                            consumed_inventory.get(item_name, 0) + qty
                        )
                    submitted_count += 1
                    completed_today += 1
                    await self.sink.update_daily_ledger(
                        self.account_id,
                        resident_orders_delta=1,
                        now_ms=self.ports.clock.now_ms(),
                    )
                    records.append(
                        ResidentOrderRecord(
                            slot_index=tab_idx,
                            items=compact_items,
                            submitted=True,
                            skipped_reason="",
                        )
                    )
                    # 零冷却原地刷新：复用刚捕获帧继续重扫该槽位
                    current_frame = next_frame
                    continue

                # 不可交付：记录跳过原因；若允许为居民订单排产补缺则计入净缺口
                skip_reason = free_shortage_reason or "shortage"
                records.append(
                    ResidentOrderRecord(
                        slot_index=tab_idx,
                        items=compact_items,
                        submitted=False,
                        skipped_reason=skip_reason,
                    )
                )
                if not res_cfg.skip_production_required_orders:
                    for item_name, qty in order_needs.items():
                        unmet_demands[item_name] = unmet_demands.get(item_name, 0) + qty
                        avail = max(
                            0, free_inventory.get(item_name, 0) - res_cfg.stock_threshold
                        )
                        short = max(0, qty - avail)
                        if short > 0:
                            remaining_shortages[item_name] = (
                                remaining_shortages.get(item_name, 0) + short
                            )
                break

        self._click(RED_BACK_PT[0], RED_BACK_PT[1], label="stage2:resident:close_plaza")

        return (
            ResidentFulfillmentResult(
                enabled=True,
                submitted_count=submitted_count,
                orders_completed_today=completed_today,
                daily_cap=daily_cap,
                consumed_inventory=consumed_inventory,
                unmet_demands=unmet_demands,
                records=tuple(records),
                shortage_modal_dismissed=shortage_dismissed,
            ),
            remaining_shortages,
        )

    async def run_stage2(
        self,
        stage1: Stage1Result,
        *,
        calibration: FixedReductionCalibration | None = None,
        ship_depart_settle_s: float = 2.0,
    ) -> Stage2Result:
        """执行阶段 2：严格按 demandPriority 履约三类订单、建立跨优先级库存预留并输出拓扑净缺口账本。"""
        self._raise_if_interrupted()

        active_order_priority = tuple(
            src
            for src in self.projection.factory.active_demand_priority
            if src in ORDER_SOURCE_NAMES
        )
        skipped_sources = dict(self.projection.dropped_demand_sources)

        free_inventory: dict[str, int] = {
            str(k): max(0, int(v)) for k, v in stage1.stock.items()
        }
        reservations_by_source: dict[str, dict[str, int]] = {}
        total_reserved: dict[str, int] = {}
        shortages_for_dag: dict[str, dict[str, int]] = {}

        trade_res = TradeFulfillmentResult(enabled=self.projection.trade.enabled)
        guild_res = GuildFulfillmentResult(
            enabled=self.projection.guild_recruitment.enabled,
            effective_daily_limit=self.projection.guild_recruitment.effective_daily_limit,
        )
        resident_res = ResidentFulfillmentResult(enabled=self.projection.resident.enabled)

        for src in active_order_priority:
            self._raise_if_interrupted()
            if src == "trade":
                trade_res, trade_shortages = await self._run_stage2_trade(
                    free_inventory=free_inventory,
                    total_reserved=total_reserved,
                    ship_depart_settle_s=ship_depart_settle_s,
                )
                if trade_res.reserved_inventory:
                    reservations_by_source["trade"] = dict(trade_res.reserved_inventory)
                if trade_shortages:
                    shortages_for_dag["trade"] = trade_shortages
            elif src == "guild":
                guild_res, guild_shortages = await self._run_stage2_guild(
                    free_inventory=free_inventory,
                    total_reserved=total_reserved,
                )
                if guild_res.skipped_reason:
                    skipped_sources["guild"] = guild_res.skipped_reason
                if guild_res.shortage_blocked_by_aid:
                    skipped_sources["guild:shortage_decompose"] = (
                        self.projection.guild_recruitment.shortage_action
                    )
                if guild_res.reserved_inventory:
                    reservations_by_source["guild"] = dict(guild_res.reserved_inventory)
                if guild_shortages:
                    shortages_for_dag["guild"] = guild_shortages
            elif src == "resident":
                resident_res, resident_shortages = await self._run_stage2_resident(
                    free_inventory=free_inventory,
                    total_reserved=total_reserved,
                )
                if resident_shortages:
                    shortages_for_dag["resident"] = resident_shortages

        # 基于剩余净缺口、剩余自由库存（供前置原料扣减）与在产/在田台账，运行四层 DAG 拓扑净缺口拆解
        # 注：顶层父物品已预留库存已提前从 free_inventory 与 shortages_for_dag 中剥离，零重复扣减
        inventory_for_dag = dict(free_inventory)
        for src_needs in shortages_for_dag.values():
            for top_item in src_needs:
                inventory_for_dag[top_item] = 0

        gap_plan = compute_topological_net_gaps(
            self.projection,
            demands_by_source=shortages_for_dag,
            inventory=inventory_for_dag,
            in_production=stage1.in_progress,
            guild_orders_completed_today=guild_res.orders_completed_today,
            guild_has_recommended_city=guild_res.has_recommended_city,
            recipes=self.recipes,
        )

        # 合并当日预判秒产 + 实测秒产集合，将工厂净缺口拆分为「秒产缺口」与「长耗时缺口」供阶段 4 消费
        instant_items: set[str] = set(stage1.observed_instant_items)
        if calibration is not None:
            instant_items.update(calibration.effective_instant_items)

        instant_craft_gaps: dict[str, int] = {}
        instant_craft_gaps_by_building: dict[str, dict[str, int]] = {}
        long_craft_gaps: dict[str, int] = {}
        long_craft_gaps_by_building: dict[str, dict[str, int]] = {}

        for bldg, bldg_gaps in gap_plan.factory_gaps_by_building.items():
            for item_name, qty in bldg_gaps.items():
                if item_name in instant_items:
                    instant_craft_gaps[item_name] = instant_craft_gaps.get(item_name, 0) + qty
                    bmap = instant_craft_gaps_by_building.setdefault(bldg, {})
                    bmap[item_name] = bmap.get(item_name, 0) + qty
                else:
                    long_craft_gaps[item_name] = long_craft_gaps.get(item_name, 0) + qty
                    bmap = long_craft_gaps_by_building.setdefault(bldg, {})
                    bmap[item_name] = bmap.get(item_name, 0) + qty

        return Stage2Result(
            executed_priority=active_order_priority,
            skipped_sources=skipped_sources,
            trade=trade_res,
            guild=guild_res,
            resident=resident_res,
            reservations_by_source=reservations_by_source,
            total_reserved=total_reserved,
            remaining_free_inventory=free_inventory,
            gap_plan=gap_plan,
            instant_craft_gaps=instant_craft_gaps,
            instant_craft_gaps_by_building=instant_craft_gaps_by_building,
            long_craft_gaps=long_craft_gaps,
            long_craft_gaps_by_building=long_craft_gaps_by_building,
            farm_crop_gaps=dict(gap_plan.farm_crop_gaps),
            gatherable_net_gaps=dict(gap_plan.gatherable_net_gaps),
            restricted_raw_needs=dict(gap_plan.restricted_raw_needs),
        )

    async def run_stages_0_to_2(
        self,
        *,
        desired_config: Mapping[str, Any] | None = None,
        factory_loop_direction: str = "next",
        ship_depart_settle_s: float = 2.0,
        max_restarts: int = 8,
    ) -> GuardedCycleOutcome:
        """在 SafetyRuntime 护栏内执行完整阶段 0 -> 阶段 1 -> 阶段 2 前半程巡检。

        任一人工退让、手动暂停、锁屏或断线重连恢复后，自动丢弃半途上下文并从干净 HUD 门禁重开新轮。
        """

        async def _round_callback(_round_idx: int) -> Stage0To2Result:
            # SafetyRuntime.run_guarded_cycle 已在进入回调前通过 resolve_connectivity_and_hud 门禁
            stage0 = await self.run_stage0(
                desired_config=desired_config,
                skip_hud_gate=True,
            )
            if not stage0.hud_gate_passed:
                raise RuntimeError(stage0.circuit_breaker_reason or "Stage 0 HUD gate failed")
            stage1 = await self.run_stage1(factory_loop_direction=factory_loop_direction)
            stage2 = await self.run_stage2(
                stage1,
                calibration=stage0.calibration,
                ship_depart_settle_s=ship_depart_settle_s,
            )
            observed_all = stage0.calibration.observed_instant_items | stage1.observed_instant_items
            predicted_all = stage0.calibration.predicted_instant_items | observed_all
            return Stage0To2Result(
                day_key=stage0.calibration.day_key,
                stage0=stage0,
                stage1=stage1,
                stage2=stage2,
                predicted_instant_items=predicted_all,
                observed_instant_items=observed_all,
            )

        return await self.safety.run_guarded_cycle(
            _round_callback,
            desired_config=desired_config,
            max_restarts=max_restarts,
        )
