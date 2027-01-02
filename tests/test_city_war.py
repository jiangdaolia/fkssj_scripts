"""城战（`cityWar.core`）单测与端到端合成回放：
1. 三舰队倒计时 / 5 秒轮询 / 空闲即动 / 多等待源取 min / 20:00–21:00 时间窗；
2. 左上多条攻防快捷入口仅取第一条、城市弹窗进攻/防守圆环定位；
3. `选择舰队` 耐久不足免费 `维修` 强上下文证明（放行真实免费维修、严拒 `>>` 加速与付费弹窗）；
4. 城战在线奖励 7 宝箱严格跳过第 7 个（右侧无 `>` 箭头），其余可领则领；
5. `CityWarTask` 完整端到端闭环（切世界 → 领宝箱 → 盯三舰队 → 修耐久 → 出征 → 规范撤退）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from backend.engine.core.card_assembler import CardAssembler
from backend.engine.core.context import (
    CycleContext,
    ExecutionTuningConfig,
    TaskExecutionContext,
)
from backend.engine.core.contracts import (
    CardContribution,
    EligibilityView,
    TaskEligibilityStatus,
)
from backend.engine.assembly import build_default_module_registry
from backend.engine.core.registry import ModuleRegistry
from backend.engine.scheduling_projector import project_scheduling_config
from backend.engine.modules.city_war.layout import (
    CITY_WAR_BUTTON_PT,
    CITY_WAR_CHEST_CIRCLE_Y,
    CITY_WAR_MODAL_CLOSE_X_PT,
)
from backend.engine.modules.city_war.loop_logic import (
    CITY_WAR_GARRISON_FALLBACK_COOLDOWN_S,
    CITY_WAR_POLL_INTERVAL_S,
    build_garrison_suppression,
    compute_fleet_wait_s,
    compute_next_step_wait_s,
    is_within_city_war_window,
    next_city_war_window_start_ms,
    reconcile_garrison_suppression,
    resolve_enabled_fleet_indices,
)
from backend.engine.modules.city_war.task import (
    CITY_WAR_MODULE_ID,
    CITY_WAR_TARGET_CARD,
    CITY_WAR_TASK_ID,
    CityWarModule,
    CityWarRunStats,
    CityWarTask,
)
from backend.engine.modules.world.radar import WorldRadarModule
from backend.engine.modules.city_war.vision import (
    ChestState,
    CityWarFleetSlot,
    CityWarFleetState,
    CityWarShortcut,
    find_city_popup_action,
    find_first_city_war_shortcut,
    inspect_fleet_select_durability,
    parse_city_war_chest_modal,
    parse_city_war_fleet_bar,
)
from backend.engine.shared.vision_io import WorldOcrLine
from backend.engine.shared.world_fleet.layout import (
    FLEET_SELECT_DEPART_PT,
    FLEET_SELECT_SAFE_CLOSE_PT,
    WORLD_RETURN_TO_BASE_PT,
)
from backend.vision.calibration import (
    REF_WIN_H,
    REF_WIN_W,
    LayerAHazardBoard,
    StrongContextProof,
)
from backend.vision.pipeline import OpenCVVisionPipeline
from backend.vision.ports import CapturedFrame, OcrLine, PlatformPorts
from backend.vision.templates import VisionTemplateStore

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _shanghai_ms(
    year: int, month: int, day: int, hour: int, minute: int, second: int = 0
) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp()
        * 1000
    )


def _line(
    text: str, x1: int, y1: int, x2: int, y2: int, conf: float = 0.99
) -> WorldOcrLine:
    return WorldOcrLine(text=text, confidence=conf, bbox=(x1, y1, x2, y2))


def _make_chest_track_frame(
    chests: list[tuple[int, str, bool]],
) -> np.ndarray:
    """构造 894×1674 合成 `城市争夺战` 宝箱轨道帧。

    chests: [(center_x, kind, has_right_chevron), ...]
    kind in {"claimed", "claimable", "countdown", "locked"}
    """
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), 25, dtype=np.uint8)
    # 宝箱轨道深青背景（BGR: H≈93, S≈150, V≈120）
    bg_hsv = np.uint8([[[93, 150, 120]]])
    bg_bgr = tuple(int(c) for c in cv2.cvtColor(bg_hsv, cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(frame, (105, 970), (790, 1120), bg_bgr, -1)

    for cx, kind, has_chev in chests:
        cy = CITY_WAR_CHEST_CIRCLE_Y
        if kind == "locked":
            cv2.circle(frame, (cx, cy), 46, (85, 85, 85), -1)
            cv2.circle(frame, (cx, cy), 46, (40, 40, 40), 5)
        elif kind == "countdown":
            cv2.circle(frame, (cx, cy), 46, (70, 110, 180), -1)
            cv2.circle(frame, (cx, cy), 46, (0, 210, 255), 5)
        elif kind == "claimable":
            # 亮金外环 + 彩色宝箱主体，无绿色对勾
            cv2.circle(frame, (cx, cy), 46, (60, 150, 220), -1)
            cv2.circle(frame, (cx, cy), 46, (0, 215, 255), 8)
        elif kind == "claimed":
            # 亮金外环 + 绿色大对勾
            cv2.circle(frame, (cx, cy), 46, (60, 150, 220), -1)
            cv2.circle(frame, (cx, cy), 46, (0, 215, 255), 8)
            cv2.line(frame, (cx - 22, cy + 2), (cx - 4, cy + 20), (60, 230, 80), 10)
            cv2.line(frame, (cx - 4, cy + 20), (cx + 24, cy - 18), (60, 230, 80), 10)
        if has_chev:
            # 右侧白色 `>` 箭头
            pts = np.array(
                [[cx + 62, cy - 16], [cx + 80, cy], [cx + 62, cy + 16]],
                dtype=np.int32,
            )
            cv2.polylines(frame, [pts], False, (255, 255, 255), 5)
    return frame


# ---------------------------------------------------------------------------
# 1. 纯调度与视觉解析单测
# ---------------------------------------------------------------------------


def test_city_war_time_window_and_next_wake() -> None:
    assert is_within_city_war_window(_shanghai_ms(2026, 12, 22, 20, 15))
    assert not is_within_city_war_window(_shanghai_ms(2026, 12, 22, 19, 30))
    assert not is_within_city_war_window(_shanghai_ms(2026, 12, 22, 21, 10))

    wake_before = next_city_war_window_start_ms(_shanghai_ms(2026, 12, 22, 15, 0))
    assert wake_before == _shanghai_ms(2026, 12, 22, 19, 59, 30)

    wake_after = next_city_war_window_start_ms(_shanghai_ms(2026, 12, 22, 21, 10))
    assert wake_after == _shanghai_ms(2026, 12, 23, 19, 59, 30)


def test_fleet_wait_logic_matches_spec() -> None:
    # 1. 任一启用舰队空闲 -> 0.0 立即操作
    slots_idle = (
        CityWarFleetSlot(0, CityWarFleetState.COUNTDOWN, 42),
        CityWarFleetSlot(1, CityWarFleetState.IDLE, None),
        CityWarFleetSlot(2, CityWarFleetState.ACTIVE_BUSY, None),
    )
    assert compute_fleet_wait_s(slots_idle, (0, 1, 2)) == 0.0

    # 2. 无空闲且存在非倒计时非空闲（备战中 / 交战中） -> 固定 5 秒轮询
    slots_busy = (
        CityWarFleetSlot(0, CityWarFleetState.ACTIVE_BUSY, None),
        CityWarFleetSlot(1, CityWarFleetState.COUNTDOWN, 44),
        CityWarFleetSlot(2, CityWarFleetState.COUNTDOWN, 30),
    )
    assert compute_fleet_wait_s(slots_busy, (0, 1, 2)) == CITY_WAR_POLL_INTERVAL_S

    # 3. 全部启用舰队均在倒计时 -> 等最早倒计时清零 (+1s)
    slots_cd = (
        CityWarFleetSlot(0, CityWarFleetState.COUNTDOWN, 45),
        CityWarFleetSlot(1, CityWarFleetState.COUNTDOWN, 18),
        CityWarFleetSlot(2, CityWarFleetState.COUNTDOWN, 60),
    )
    assert compute_fleet_wait_s(slots_cd, (0, 1, 2)) == 19.0

    # 4. 多等待源取最小值（CODING_STANDARDS #5）
    assert compute_next_step_wait_s(fleet_wait_s=45.0, chest_wait_s=12.0) == 12.0
    assert compute_next_step_wait_s(fleet_wait_s=5.0, chest_wait_s=120.0) == 5.0


def test_parse_fleet_bar_handles_ocr_noise_and_active_states() -> None:
    lines = [
        _line("我的", 370, 1345, 415, 1372),
        _line("舰队", 365, 1377, 415, 1406),
        _line("备战中", 73, 1392, 126, 1414),
        _line("空用中", 185, 1392, 238, 1414),
        _line("00:44", 299, 1394, 347, 1414),
    ]
    slots = parse_city_war_fleet_bar(lines)
    assert slots is not None
    assert len(slots) == 3
    assert slots[0].state is CityWarFleetState.ACTIVE_BUSY
    assert slots[1].state is CityWarFleetState.IDLE
    assert slots[2].state is CityWarFleetState.COUNTDOWN
    assert slots[2].countdown_s == 44


def test_find_first_shortcut_picks_only_first_of_many() -> None:
    lines = [
        _line("防守堡垒H5", 44, 620, 151, 648),
        _line("进攻要塞G3", 44, 513, 151, 540),
        _line("进攻城市A1", 44, 710, 151, 738),
    ]
    first = find_first_city_war_shortcut(lines)
    assert first is not None
    assert first.label == "进攻要塞G3"
    assert first.action == "attack"
    assert first.click_pt[1] < 513  # 点击上方号角图标


def test_find_first_shortcut_never_falls_back_to_second_slot_and_uses_icon_fallback() -> None:
    # 第 1 条被背景干扰漏识别，仅识别到第 2 条（y=635）：绝不能静默降级点第 2 条
    only_second = [_line("进攻堡垒E2", 16, 635, 128, 663)]
    assert find_first_city_war_shortcut(only_second) is None

    # 首字误识别（如「洪攻要塞F3」）仍在第 1 槽位内时正常识别
    fuzzy_first = [
        _line("洪攻要塞F3", 16, 511, 126, 539),
        _line("进攻堡垒E2", 16, 635, 128, 663),
    ]
    first = find_first_city_war_shortcut(fuzzy_first)
    assert first is not None
    assert first.action == "attack"
    assert first.click_pt[1] < 511

    # OCR 完全漏识别第 1 槽，但画面第 1 槽存在红黑攻城图标 -> 视觉兜底直点第 1 槽
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), 30, dtype=np.uint8)
    cv2.rectangle(frame, (30, 450), (115, 505), (20, 20, 230), -1)  # BGR 鲜红
    fallback = find_first_city_war_shortcut(only_second, frame_bgr=frame)
    assert fallback is not None
    assert fallback.action == "attack"
    assert fallback.click_pt == (72.0, 478.0)


def test_find_city_popup_action_supports_attack_and_defend() -> None:
    title = [_line("城市:要塞G3", 338, 338, 554, 383)]
    ring = [
        _line("集结", 228, 1068, 294, 1107),
        _line("守军", 476, 1071, 539, 1107),
        _line("进攻", 598, 1068, 661, 1107),
    ]
    act = find_city_popup_action(title, ring, preferred_action="attack")
    assert act is not None
    assert act.action == "attack"
    assert act.click_pt == (629.5, 1026.0)

    ring_def = [
        _line("守军", 476, 1071, 539, 1107),
        _line("防守", 598, 1068, 661, 1107),
    ]
    act_def = find_city_popup_action(title, ring_def, preferred_action="defend")
    assert act_def is not None
    assert act_def.action == "defend"


def test_chest_modal_parser_skips_7th_last_chest_strictly() -> None:
    # 模拟宝箱 4(已领) -> 5(可领, 有>) -> 6(倒计时 00:02:16, 有>) -> 7(可领, 无> 严禁领!)
    frame = _make_chest_track_frame(
        [
            (273, "claimed", True),
            (420, "claimable", True),
            (566, "countdown", True),
            (703, "claimable", False),
        ]
    )
    scan = parse_city_war_chest_modal(
        frame,
        [_line("城市争夺战", 119, 284, 299, 327)],
        [_line("城战进行中", 355, 440, 537, 487)],
        [_line("城战在线奖励", 372, 934, 518, 964)],
        [_line("00:02:16", 520, 1080, 612, 1107)],
    )
    assert scan.modal_open
    assert scan.war_active
    assert len(scan.slots) == 4
    assert scan.slots[0].state is ChestState.CLAIMED
    assert scan.slots[1].state is ChestState.CLAIMABLE and scan.slots[1].safe_to_claim
    assert (
        scan.slots[2].state is ChestState.COUNTDOWN and scan.slots[2].countdown_s == 136
    )
    # 第 7 个宝箱即便处于可领态，也必须被判定为 is_last_chest 且 safe_to_claim=False！
    assert scan.slots[3].is_last_chest
    assert not scan.slots[3].safe_to_claim
    assert [s.center_x for s in scan.claimable_non_last] == [420]
    assert scan.next_claimable_countdown_s == 136


def test_chest_modal_ignores_countdown_on_7th_last_chest() -> None:
    frame = _make_chest_track_frame(
        [
            (273, "claimed", True),
            (420, "claimed", True),
            (566, "claimed", True),
            (703, "countdown", False),
        ]
    )
    scan = parse_city_war_chest_modal(
        frame,
        [_line("城市争夺战", 119, 284, 299, 327)],
        [_line("城战进行中", 355, 440, 537, 487)],
        [_line("城战在线奖励", 372, 934, 518, 964)],
        [_line("00:05:00", 655, 1080, 745, 1107)],
    )
    assert scan.slots[3].is_last_chest
    assert scan.next_claimable_countdown_s is None


# ---------------------------------------------------------------------------
# 2. 安全强上下文证明：`issue_fleet_free_repair_proof`
# ---------------------------------------------------------------------------


def _make_fleet_select_frame_with_blue_repair(row_index: int) -> np.ndarray:
    frame = np.full((REF_WIN_H, REF_WIN_W, 3), 30, dtype=np.uint8)
    # 浅紫弹窗背景
    cv2.rectangle(frame, (100, 320), (800, 1380), (245, 225, 225), -1)
    top = 425 + 260 * row_index
    # 蓝色 `维修` 按钮（HSV≈(113, 180, 240) -> BGR）
    blue_bgr = tuple(
        int(c)
        for c in cv2.cvtColor(np.uint8([[[113, 180, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
    )
    cv2.rectangle(frame, (730, top + 28), (820, top + 82), blue_bgr, -1)
    return frame


def test_free_repair_proof_allows_verified_idle_low_durability_and_blocks_speedup() -> (
    None
):
    store = VisionTemplateStore()
    board = LayerAHazardBoard()
    pipeline = OpenCVVisionPipeline(template_store=store, hazard_board=board)
    frame = _make_fleet_select_frame_with_blue_repair(1)

    ocr_data = [
        OcrLine("选择舰队", 0.99, (269, 155, 445, 208)),
        OcrLine("舰队一", 0.99, (175, 275, 279, 311)),
        OcrLine("00:07", 0.99, (551, 285, 615, 309)),
        OcrLine("耐久不足", 0.99, (24, 455, 114, 482)),
        OcrLine("舰队二", 0.99, (172, 535, 274, 574)),
        OcrLine("220.86万◎空脚中", 0.99, (400, 540, 620, 575)),
        OcrLine("维修", 0.99, (651, 540, 710, 577)),
        OcrLine("耐久不足", 0.99, (24, 712, 114, 743)),
        OcrLine("舰队详情", 0.99, (116, 1111, 292, 1164)),
        OcrLine("出征", 0.99, (474, 1112, 566, 1163)),
    ]
    pipeline.ocr_roi = lambda img, roi, **kw: (  # type: ignore[method-assign]
        ocr_data if kw.get("roi_name") == "world_popup_scan" else []
    )
    pipeline.detect_shortage_modal = lambda img, **kw: (False, "")  # type: ignore[method-assign]

    # Row 1 (空闲 + 耐久不足 + 蓝色维修钮) -> 签发成功，且其余行（如 Row 0 的 >> 加速位）保留 Layer A 硬阻断
    proof = pipeline.world_safety.issue_fleet_free_repair_proof(
        frame, frame_id="f-rep-1", row_index=1
    )
    assert isinstance(proof, StrongContextProof)
    assert proof.context_kind == "world_fleet_free_repair"
    assert proof.action_word == "维修"
    assert board.check(775.0, 480.0) is not None  # Row 0 仍硬阻断
    assert board.check(proof.x, proof.y) is None  # Row 1 仅本次验证通过放行

    # Row 0 (倒计时 00:07，绝非免费维修) -> 严拒签发
    assert (
        pipeline.world_safety.issue_fleet_free_repair_proof(frame, frame_id="f-rep-2", row_index=0)
        is None
    )

    # 若界面混入 `加速` 或 `💎` -> 严拒签发
    ocr_data.append(OcrLine("加速", 0.99, (500, 500, 560, 530)))
    assert (
        pipeline.world_safety.issue_fleet_free_repair_proof(frame, frame_id="f-rep-3", row_index=1)
        is None
    )


def test_free_repair_proof_threshold_mode_without_low_durability_text() -> None:
    store = VisionTemplateStore()
    board = LayerAHazardBoard()
    pipeline = OpenCVVisionPipeline(template_store=store, hazard_board=board)
    frame = _make_fleet_select_frame_with_blue_repair(0)

    # 实机血条低于阈值（如 44%）但未归零时：行内只有「空闲中」与右侧蓝色「维修」钮，无「耐久不足」字样
    ocr_data = [
        OcrLine("选择舰队", 0.99, (269, 155, 445, 208)),
        OcrLine("舰队一", 0.99, (175, 275, 279, 311)),
        OcrLine("150.16万 空闲中", 0.99, (320, 278, 620, 315)),
        OcrLine("维修", 0.99, (651, 280, 710, 316)),
        OcrLine("舰队二", 0.99, (172, 535, 274, 574)),
        OcrLine("00:25", 0.99, (551, 540, 615, 570)),
        OcrLine("舰队详情", 0.99, (116, 1111, 292, 1164)),
        OcrLine("出征", 0.99, (474, 1112, 566, 1163)),
    ]
    pipeline.ocr_roi = lambda img, roi, **kw: (  # type: ignore[method-assign]
        ocr_data if kw.get("roi_name") == "world_popup_scan" else []
    )
    pipeline.detect_shortage_modal = lambda img, **kw: (False, "")  # type: ignore[method-assign]

    # 默认严格模式（城战兼容）在无「耐久不足」文案时仍拒签
    assert (
        pipeline.world_safety.issue_fleet_free_repair_proof(frame, frame_id="f-th-1", row_index=0)
        is None
    )
    # 阈值直修模式（require_low_durability_text=False）正向验明空闲 + 蓝色维修钮 -> 放行第 0 行并锁定其余行
    proof = pipeline.world_safety.issue_fleet_free_repair_proof(
        frame,
        frame_id="f-th-2",
        row_index=0,
        require_low_durability_text=False,
    )
    assert isinstance(proof, StrongContextProof)
    assert proof.context_kind == "world_fleet_free_repair"
    assert proof.action_word == "维修"
    assert board.check(proof.x, proof.y) is None
    assert board.check(775.0, 740.0) is not None  # Row 1 倒计时行仍硬阻断

    # Row 1 有倒计时 00:25 -> 即使放宽文案也绝不放行（严防点到 >> 加速）
    assert (
        pipeline.world_safety.issue_fleet_free_repair_proof(
            frame,
            frame_id="f-th-3",
            row_index=1,
            require_low_durability_text=False,
        )
        is None
    )

    # 出现钻石/加速字样 -> 一律严拒
    ocr_data.append(OcrLine("加速", 0.99, (500, 500, 560, 530)))
    assert (
        pipeline.world_safety.issue_fleet_free_repair_proof(
            frame,
            frame_id="f-th-4",
            row_index=0,
            require_low_durability_text=False,
        )
        is None
    )


def test_free_repair_proof_live_fleet_select_fixture_replay() -> None:
    from tests.helpers.world_radar_fixtures import (
        load_world_radar_frames,
        register_recorded_ocr,
        resolve_world_radar_fixture_root,
    )
    from backend.vision.testing import FixtureOcrBackend

    if resolve_world_radar_fixture_root() is None:
        return
    frames = load_world_radar_frames()
    frame_id = "11_fleet_select_single_default"
    frame = frames[frame_id]
    ocr = FixtureOcrBackend()
    register_recorded_ocr(ocr)
    board = LayerAHazardBoard()
    pipeline = OpenCVVisionPipeline(
        template_store=VisionTemplateStore(),
        ocr_backend=ocr,
        hazard_board=board,
    )
    for row_idx in (0, 1):
        proof = pipeline.world_safety.issue_fleet_free_repair_proof(
            frame,
            frame_id=frame_id,
            row_index=row_idx,
            require_low_durability_text=False,
        )
        assert isinstance(proof, StrongContextProof)
        assert proof.context_kind == "world_fleet_free_repair"
        assert 740.0 <= proof.x <= 850.0
        assert proof.action_word == "维修"


# ---------------------------------------------------------------------------
# 3. 注册表与资格评估契约
# ---------------------------------------------------------------------------


def test_city_war_module_registered_in_default_registry_and_eligibility() -> None:
    reg = build_default_module_registry()
    assert CITY_WAR_MODULE_ID in reg
    assert reg.get_task(CITY_WAR_TASK_ID) is not None

    task = CityWarTask()
    now_in = _shanghai_ms(2026, 12, 22, 20, 20)
    now_out = _shanghai_ms(2026, 12, 22, 18, 0)

    # 总开关关闭 -> DISABLED
    e_off = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-22",
            now_ms=now_in,
            desired_config={"world": {"cityWar": {"enabled": False}}},
        )
    )
    assert e_off.status is TaskEligibilityStatus.DISABLED

    # 开启总开关但未开宝箱也未开任何舰队 -> DISABLED
    e_empty = task.evaluate_eligibility(
        EligibilityView(
            account_id=1,
            day_key="2026-12-22",
            now_ms=now_in,
            desired_config={
                "world": {"cityWar": {"enabled": True, "online": False, "fleets": []}}
            },
        )
    )
    assert e_empty.status is TaskEligibilityStatus.DISABLED

    # 合法配置但在 20:00 之前 -> WAITING_SCHEDULE 至 19:59:30
    cfg_on = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": True,
                "fleets": [{"enabled": True}, {"enabled": True}, {"enabled": True}],
            }
        }
    }
    e_wait = task.evaluate_eligibility(
        EligibilityView(
            account_id=1, day_key="2026-12-22", now_ms=now_out, desired_config=cfg_on
        )
    )
    assert e_wait.status is TaskEligibilityStatus.WAITING_SCHEDULE
    assert e_wait.wake_at_ms == _shanghai_ms(2026, 12, 22, 19, 59, 30)

    # 20:20 活跃时间窗 -> RUNNABLE
    e_run = task.evaluate_eligibility(
        EligibilityView(
            account_id=1, day_key="2026-12-22", now_ms=now_in, desired_config=cfg_on
        )
    )
    assert e_run.status is TaskEligibilityStatus.RUNNABLE
    assert resolve_enabled_fleet_indices(cfg_on["world"]["cityWar"]) == (0, 1, 2)


# ---------------------------------------------------------------------------
# 4. 端到端流程测试：切世界 -> 领宝箱（跳过第 7 个） -> 盯舰队 -> 修耐久 + 出征 -> 撤退
# ---------------------------------------------------------------------------


@dataclass
class _FakeClock:
    now_ms: int

    def advance_s(self, sec: float) -> None:
        self.now_ms += int(round(sec * 1000.0))


@dataclass
class _StubCityWarHarness:
    clock: _FakeClock
    screen: str = "world"
    chest_claimed_5: bool = False
    fleet2_repaired: bool = False
    fleet3_checked: bool = False
    fleet3_dispatched: bool = False
    clicks: list[tuple[str, tuple[float, float]]] = field(default_factory=list)
    proof_clicks: list[str] = field(default_factory=list)
    sleeps: list[float] = field(default_factory=list)
    frame_seq: int = 0

    def capture_frame(self) -> CapturedFrame:
        self.frame_seq += 1
        fid = f"f-{self.frame_seq}"
        if self.screen == "chest_modal":
            c5_state = "claimed" if self.chest_claimed_5 else "claimable"
            img = _make_chest_track_frame(
                [
                    (273, "claimed", True),
                    (420, c5_state, True),
                    (566, "countdown", True),
                    (703, "claimable", False),  # 第 7 个：可领但绝不领
                ]
            )
        elif self.screen == "fleet_select":
            img = _make_fleet_select_frame_with_blue_repair(1)
            # 第 2 行修完后无勾选框；第 3 行初始未勾选，点击切换后变绿色勾选框
            if not self.fleet2_repaired:
                cv2.rectangle(
                    img,
                    (36, 425 + 260 * 1 + 10),
                    (92, 425 + 260 * 1 + 64),
                    (50, 230, 60),
                    -1,
                )
            f3_color = (50, 230, 60) if self.fleet3_checked else (20, 20, 20)
            cv2.rectangle(
                img, (36, 425 + 260 * 2 + 10), (92, 425 + 260 * 2 + 64), f3_color, -1
            )
            if self.fleet3_dispatched:
                img = np.full((REF_WIN_H, REF_WIN_W, 3), 20, dtype=np.uint8)
        else:
            img = np.full((REF_WIN_H, REF_WIN_W, 3), 20, dtype=np.uint8)
        return CapturedFrame(
            frame_id=fid, frame_bgr=img, timestamp_s=self.clock.now_ms / 1000.0
        )

    def check_clean_hud(self, frame_bgr: np.ndarray) -> Any:
        _ = frame_bgr
        return type("H", (), {"is_clean_hud": self.screen == "base"})()

    def match_ui_anchor(self, frame_bgr: np.ndarray, name: str, **kw: Any) -> Any:
        _ = (frame_bgr, kw)
        matched = name == "hud_return_to_base" and self.screen == "world"
        return type("M", (), {"matched": matched, "score": 0.99 if matched else 0.0})()

    @property
    def world_safety(self) -> Any:
        return SimpleNamespace(
            classify_world_overlay=self.classify_world_overlay,
            issue_fleet_free_repair_proof=self.issue_fleet_free_repair_proof,
        )

    def classify_world_overlay(self, frame_bgr: np.ndarray, *, frame_id: str) -> Any:
        _ = (frame_bgr, frame_id)
        if self.screen == "chest_modal":
            return type(
                "O",
                (),
                {
                    "kind": "city_war_modal",
                    "dismiss_pt": CITY_WAR_MODAL_CLOSE_X_PT,
                    "detail": "",
                },
            )()
        return None

    def ocr_roi(
        self,
        frame_bgr: np.ndarray,
        roi: tuple[int, int, int, int],
        *,
        roi_name: str = "",
        **kw: Any,
    ) -> list[OcrLine]:
        _ = (frame_bgr, kw)
        rx1, ry1 = roi[0], roi[1]

        def _rel(text: str, x1: int, y1: int, x2: int, y2: int) -> OcrLine:
            return OcrLine(text, 0.99, (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))

        if self.screen == "chest_modal":
            if roi_name == "city_war_modal_title":
                return [_rel("城市争夺战", 119, 284, 299, 327)]
            if roi_name == "city_war_modal_status":
                return [_rel("城战进行中", 355, 440, 537, 487)]
            if roi_name == "city_war_modal_header":
                return [_rel("城战在线奖励", 372, 934, 518, 964)]
            if roi_name == "city_war_chest_track":
                return [_rel("00:03:00", 520, 1080, 612, 1107)]
            return []

        if self.screen == "world":
            if roi_name == "city_war_status":
                return [_rel("城战进行中", 90, 400, 220, 432)]
            if roi_name == "city_war_shortcut":
                return [
                    _rel("进攻要塞G3", 44, 513, 151, 540),
                    _rel("防守堡垒H5", 44, 620, 151, 648),
                ]
            if roi_name == "world_fleet_bar":
                if not self.fleet2_repaired:
                    return [
                        _rel("我的", 370, 1345, 415, 1372),
                        _rel("舰队", 365, 1377, 415, 1406),
                        _rel("00:15", 73, 1394, 126, 1414),
                        _rel("空闲中", 185, 1392, 238, 1414),
                        _rel("空闲中", 299, 1392, 347, 1414),
                    ]
                # 维修 + 出征后：全部处于倒计时，下轮按 min(countdown)+1 等待
                return [
                    _rel("我的", 370, 1345, 415, 1372),
                    _rel("舰队", 365, 1377, 415, 1406),
                    _rel("00:12", 73, 1394, 126, 1414),
                    _rel("01:50", 185, 1394, 238, 1414),
                    _rel("00:45", 299, 1394, 347, 1414),
                ]
            return []

        if self.screen == "city_popup":
            if roi_name == "city_popup_title":
                return [_rel("城市:要塞G3", 338, 338, 554, 383)]
            if roi_name == "city_popup_ring":
                return [
                    _rel("守军", 476, 1071, 539, 1107),
                    _rel("进攻", 598, 1068, 661, 1107),
                ]
            return []

        if self.screen == "fleet_select":
            if roi_name == "world_popup_scan":
                lines = [
                    _rel("选择舰队", 359, 335, 535, 388),
                    _rel("舰队一", 265, 455, 369, 491),
                    _rel("00:15", 641, 465, 705, 489),
                    _rel("耐久不足", 114, 635, 204, 662),
                    _rel("舰队二", 262, 715, 364, 754),
                    _rel("舰队三", 262, 976, 364, 1015),
                    _rel("空闲中", 635, 978, 715, 1012),
                    _rel("943917/6110", 560, 1235, 700, 1270),
                    _rel("舰队详情", 206, 1291, 382, 1344),
                    _rel("出征", 564, 1292, 656, 1343),
                ]
                if not self.fleet2_repaired:
                    lines.extend(
                        [
                            _rel("空闲中", 635, 718, 715, 753),
                            _rel("维修", 741, 720, 799, 757),
                            _rel("耐久不足", 114, 892, 204, 923),
                        ]
                    )
                else:
                    lines.append(_rel("01:52", 641, 720, 705, 750))
                return lines
            if roi_name == "fleet_select_gasoline":
                return [_rel("943917/6110", 560, 1235, 700, 1270)]
        return []

    def issue_fleet_free_repair_proof(
        self, frame_bgr: np.ndarray, *, frame_id: str, row_index: int
    ) -> Any:
        _ = (frame_bgr, frame_id)
        if (
            self.screen == "fleet_select"
            and row_index == 1
            and not self.fleet2_repaired
        ):
            return {"kind": "world_fleet_free_repair", "row": row_index}
        return None

    def click(self, x: float, y: float, *, label: str = "", **kw: Any) -> None:
        _ = kw
        self.clicks.append((label, (float(x), float(y))))
        if label == "world_nav:enter_world_map":
            self.screen = "world"
        elif label == "city_war:open_chest_modal":
            self.screen = "chest_modal"
        elif label.startswith("city_war:claim_chest_"):
            assert abs(x - 420.0) <= 5.0, f"绝不能点击第 7 个宝箱（实际点击 x={x}）"
            self.chest_claimed_5 = True
        elif label == "city_war:close_chest_modal":
            self.screen = "world"
        elif label.startswith("city_war:click_first_shortcut:"):
            self.screen = "city_popup"
        elif label.startswith("city_war:click_city_"):
            self.screen = "fleet_select"
        elif label == "city_war:toggle_fleet_2":
            pass
        elif label == "city_war:toggle_fleet_3":
            self.fleet3_checked = not self.fleet3_checked
        elif label == "city_war:depart":
            self.fleet3_dispatched = True
            self.screen = "world"
        elif label == "city_war:close_fleet_select":
            self.screen = "world"
        elif label == "world_nav:withdraw:world_to_base":
            self.screen = "base"

    def sleep_interruptible(
        self, seconds: float, *, interrupt_check: Any = None, slice_s: float = 0.05
    ) -> None:
        _ = (interrupt_check, slice_s)
        self.sleeps.append(float(seconds))
        self.clock.advance_s(float(seconds))

    def click_with_context_proof(self, proof: Any, *, label: str = "") -> None:
        assert proof["kind"] == "world_fleet_free_repair"
        self.proof_clicks.append(label)
        self.fleet2_repaired = True


def test_city_war_task_e2e_chest_repair_dispatch_and_countdown() -> None:
    clock = _FakeClock(now_ms=_shanghai_ms(2026, 12, 22, 20, 10, 0))
    harness = _StubCityWarHarness(clock=clock, screen="base")

    ports = PlatformPorts(
        window=harness,  # type: ignore[arg-type]
        input_driver=harness,  # type: ignore[arg-type]
        activity_monitor=harness,  # type: ignore[arg-type]
        overlay_bar=harness,  # type: ignore[arg-type]
        vision=harness,  # type: ignore[arg-type]
        clock=harness,  # type: ignore[arg-type]
        notifier=harness,  # type: ignore[arg-type]
    )
    desired = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": True,
                "fleets": [{"enabled": True}, {"enabled": True}, {"enabled": True}],
            }
        }
    }
    ctx = TaskExecutionContext(
        account_id=1,
        epoch="ep-1",
        day_key="2026-12-22",
        desired_config=desired,
        projection=project_scheduling_config(desired),
        ports=ports,
        clock_fn=lambda: clock.now_ms,
        tuning=ExecutionTuningConfig(post_click_settle_s=0.0),
        current_task_id=CITY_WAR_TASK_ID,
    )
    # 最多运行 2 轮：第 1 轮领宝箱 #5（跳过 #7）+ 修舰队2 + 派舰队3；第 2 轮观测全倒计时并按 min+1=13s 休眠
    mod = CityWarModule(max_iterations=2)
    task = mod.units[0]
    assert isinstance(task, CityWarTask)

    entry = task.enter(ctx)
    assert entry.verified
    assert harness.screen == "world"

    draft = task.execute(ctx, entry=entry)
    assert harness.chest_claimed_5 is True
    assert harness.fleet2_repaired is True
    assert harness.fleet3_dispatched is True
    assert harness.proof_clicks == ["city_war:free_repair_fleet_2"]
    # 第 2 轮观测到 00:12 / 01:50 / 00:45 全倒计时，休眠 min(12+1=13s, chest_wait=182s) = 13.0s
    assert 13.0 in harness.sleeps
    assert draft.wake_at_ms == _shanghai_ms(2026, 12, 23, 19, 59, 30)

    # 验证规范撤退回干净基地
    task.withdraw(ctx, reason="completed")  # type: ignore[arg-type]
    assert harness.screen == "base"
    assert any(pt == WORLD_RETURN_TO_BASE_PT for _, pt in harness.clicks)
    assert any(pt == CITY_WAR_BUTTON_PT for _, pt in harness.clicks)
    assert any(pt == CITY_WAR_MODAL_CLOSE_X_PT for _, pt in harness.clicks)
    assert FLEET_SELECT_SAFE_CLOSE_PT or FLEET_SELECT_DEPART_PT


def test_city_war_build_card_and_composite_world_card_assembly() -> None:
    """回归：城战 build_card 严禁传入非法字段触发 TypeError 降级，并与联盟情报共用「世界」卡片无损合并。"""
    now_ms = _shanghai_ms(2026, 12, 23, 20, 15, 0)
    desired: dict[str, Any] = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": True,
                "fleets": [{"enabled": True}, {"enabled": False}, {"enabled": False}],
            }
        }
    }
    ctx = CycleContext(
        account_id=2,
        epoch="ep-card",
        day_key="2026-12-23",
        desired_config=desired,
        projection=project_scheduling_config(desired),
        sink=None,
        clock_fn=lambda: now_ms,
    )
    registry = ModuleRegistry([WorldRadarModule(), CityWarModule()])
    assembler = CardAssembler(registry)

    # 1. 未产出城战统计时：返回 None，经 CardAssembler 组装绝不触发降级
    mod = CityWarModule()
    assert mod.build_card(ctx) is None
    cards_idle = assembler.assemble_cards(ctx)
    assert CITY_WAR_TARGET_CARD in cards_idle
    assert ctx.degradation.is_module_degraded(CITY_WAR_MODULE_ID) is False
    assert (
        cards_idle[CITY_WAR_TARGET_CARD]["layout"]["projection"]["world"]["radar"][
            "known"
        ]
        is False
    )

    # 2. 产出 CityWarRunStats 后：生成合规 CardContribution 并合并进世界投影 cityWar 字段
    stats = CityWarRunStats(
        war_active=True,
        dispatched_count=3,
        repaired_count=1,
        chests_claimed=2,
        next_wake_at_ms=now_ms + 300_000,
        last_summary="城战巡检完成：出征 3 次、免费维修 1 次、领取在线宝箱 2 个",
        observed_at_ms=now_ms,
    )
    ctx.set_module_output(CITY_WAR_MODULE_ID, stats)

    contrib = mod.build_card(ctx)
    assert isinstance(contrib, CardContribution)
    assert contrib.card_name == CITY_WAR_TARGET_CARD
    assert contrib.module_id == CITY_WAR_MODULE_ID
    assert contrib.latest is not None
    assert contrib.latest["status"] == "success"
    assert "出征 3 次" in contrib.latest["title"]

    cards_active = assembler.assemble_cards(ctx)
    assert ctx.degradation.is_module_degraded(CITY_WAR_MODULE_ID) is False
    world_proj = cards_active[CITY_WAR_TARGET_CARD]["layout"]["projection"]["world"]
    assert "radar" in world_proj
    assert world_proj["cityWar"]["known"] is True
    assert world_proj["cityWar"]["data"]["phase"] == "active"
    assert world_proj["cityWar"]["data"]["dispatchedCount"] == 3
    assert world_proj["cityWar"]["data"]["repairedCount"] == 1
    assert world_proj["cityWar"]["data"]["chestsClaimed"] == 2
    assert world_proj["cityWar"]["data"]["nextOpenAt"] == now_ms + 300_000


def test_city_war_withdraw_dismisses_lingering_congrats_and_chest_modal(
    monkeypatch: Any,
) -> None:
    """实机回归：领宝箱后若滞留「恭喜获得」+「城市争夺战」弹窗，withdraw 须自行关净再回基地，绝不触发降级。"""
    from types import SimpleNamespace
    from backend.engine.core.contracts import WithdrawReason
    from backend.engine.modules.city_war import task as cw_task_mod

    stage = {"screen": "congrats", "nav_withdrawn": False}
    actions: list[str] = []

    task = cw_task_mod.CityWarTask()
    monkeypatch.setattr(
        cw_task_mod,
        "capture_frame",
        lambda ctx: SimpleNamespace(frame_id=stage["screen"], frame_bgr=None),
    )
    monkeypatch.setattr(
        cw_task_mod,
        "is_reward_overlay",
        lambda ctx, frame: stage["screen"] == "congrats",
    )

    def _fake_click(ctx, pt, *, label="", **_kwargs):
        actions.append(label)
        if label == "city_war:dismiss_chest_reward":
            stage["screen"] = "chest_modal"

    monkeypatch.setattr(cw_task_mod, "safe_click_pt", _fake_click)
    monkeypatch.setattr(
        cw_task_mod.CityWarTask,
        "_scan_chest_modal",
        staticmethod(
            lambda ctx, frame: SimpleNamespace(
                modal_open=(stage["screen"] == "chest_modal"),
            )
        ),
    )

    def _fake_close_modal(ctx, frame):
        actions.append("close_chest_modal")
        stage["screen"] = "world_map"

    monkeypatch.setattr(
        cw_task_mod.CityWarTask,
        "_close_chest_modal",
        staticmethod(_fake_close_modal),
    )
    monkeypatch.setattr(
        task._nav,
        "withdraw",
        lambda ctx: (
            actions.append("nav_withdraw"),
            stage.__setitem__("nav_withdrawn", True),
        ),
    )

    ctx = SimpleNamespace()
    task.withdraw(ctx, reason=WithdrawReason.COMPLETED)  # type: ignore[arg-type]
    assert stage["screen"] == "world_map"
    assert stage["nav_withdrawn"] is True
    assert actions == [
        "city_war:dismiss_chest_reward",
        "close_chest_modal",
        "nav_withdraw",
    ]


def test_city_war_window_ends_sharply_at_2100_and_broadcast_banner_filtered() -> None:
    """P0/P1 回归：城战独占窗 21:00:00 准时结束放行 21:00 抢货轮，且系统广播横幅不污染城市标题。"""
    from backend.engine.modules.city_war.loop_logic import (
        current_city_war_window_end_ms,
        is_within_city_war_window,
        is_within_prewar_repair_window,
    )
    from backend.engine.shared.vision_io import WorldOcrLine

    # 1. 20:59:59 仍在城战窗内；21:00:00 准时退出释放独占权
    assert is_within_city_war_window(_shanghai_ms(2026, 12, 26, 20, 59, 59)) is True
    assert is_within_city_war_window(_shanghai_ms(2026, 12, 26, 21, 0, 0)) is False
    assert current_city_war_window_end_ms(
        _shanghai_ms(2026, 12, 26, 20, 30, 0)
    ) == _shanghai_ms(2026, 12, 26, 21, 0, 0)

    # 2. 19:45–19:57 为城战前满血维修窗
    assert (
        is_within_prewar_repair_window(_shanghai_ms(2026, 12, 26, 19, 44, 59)) is False
    )
    assert is_within_prewar_repair_window(_shanghai_ms(2026, 12, 26, 19, 45, 0)) is True
    assert (
        is_within_prewar_repair_window(_shanghai_ms(2026, 12, 26, 19, 57, 59)) is True
    )
    assert (
        is_within_prewar_repair_window(_shanghai_ms(2026, 12, 26, 19, 58, 0)) is False
    )

    # 3. 过滤系统广播横幅，精准选中纯净「城市:堡垒E2」
    title_lines = [
        WorldOcrLine(
            "又谋)小森6705在要塞F3城战中斩获5连胜", 0.99, (100, 120, 700, 150)
        ),
        WorldOcrLine("城市:堡垒E2", 0.99, (340, 420, 540, 460)),
    ]
    ring_lines = [WorldOcrLine("进攻", 0.99, (610, 1030, 675, 1060))]
    act = find_city_popup_action(title_lines, ring_lines, preferred_action="attack")
    assert act is not None
    assert act.city_title == "城市:堡垒E2"


def test_city_war_prewar_repair_coords_blacklist_free_and_live_stats() -> None:
    """校验 19:45 预维修全部坐标零命中黑名单，且 _publish_live_stats 实时刷新输出与里程碑事件。"""
    from pathlib import Path
    from types import SimpleNamespace
    import yaml
    from backend.engine.modules.city_war.prewar_repair import (
        FLEET_DETAIL_REPAIR_SAFE_PT,
        FLEET_DETAIL_SAFE_DISMISS_PT,
        WORLD_FLEET_PORTRAIT_PTS,
        WORLD_FLEET_VIEW_BTN_PT,
    )

    cal = yaml.safe_load(
        Path("backend/assets/vision/calibration/calibration.yaml").read_text(
            encoding="utf-8"
        )
    )
    pts = [
        *WORLD_FLEET_PORTRAIT_PTS,
        WORLD_FLEET_VIEW_BTN_PT,
        FLEET_DETAIL_REPAIR_SAFE_PT,
        FLEET_DETAIL_SAFE_DISMISS_PT,
    ]
    for x, y in pts:
        for z in cal.get("forbidden_click_zones", []):
            assert not (z["x1"] <= x <= z["x2"] and z["y1"] <= y <= z["y2"]), (
                f"Point {(x, y)} hits blacklist zone {z['name']}"
            )

    events: list[dict[str, Any]] = []
    outputs: dict[str, Any] = {}
    ctx = SimpleNamespace(
        account_id=2,
        epoch="ep-live",
        now_ms=lambda: 1_798_287_800_000,
        set_module_output=lambda mid, val: outputs.__setitem__(mid, val),
        sink=SimpleNamespace(
            store=SimpleNamespace(
                insert_event=lambda acc, **kw: events.append({"acc": acc, **kw})
            )
        ),
    )
    stats = CityWarRunStats(
        observed_at_ms=0, dispatched_count=5, repaired_count=1, chests_claimed=2
    )
    CityWarTask._publish_live_stats(ctx, stats, emit_event=True)  # type: ignore[arg-type]
    assert outputs[CITY_WAR_MODULE_ID] is stats
    assert len(events) == 1
    assert "已出征 5 次" in events[0]["desc"]


# ---------------------------------------------------------------------------
# 5. 城战驻防舰队转场出征、防死循环抑制与视觉兜底 15s 冷却回归测试
# ---------------------------------------------------------------------------


def test_garrison_fleet_parsing_wait_and_suppression_rules() -> None:
    # 1. 左下舰队条区分空闲 / 驻防（兼容驻守）/ 备战 / 倒计时
    bar_lines = [
        _line("我的", 370, 1345, 415, 1372),
        _line("舰队", 365, 1377, 415, 1406),
        _line("驻防中", 73, 1392, 126, 1414),
        _line("驻守中", 185, 1392, 238, 1414),
        _line("交战中", 299, 1392, 347, 1414),
    ]
    slots = parse_city_war_fleet_bar(bar_lines)
    assert slots is not None
    assert [s.state for s in slots] == [
        CityWarFleetState.GARRISONED,
        CityWarFleetState.GARRISONED,
        CityWarFleetState.ACTIVE_BUSY,
    ]

    # 2. 等待时长：存在驻防未抑制 -> 0.0；已抑制即使另有倒计时也维持 5s 轻轮询；存在空闲永不受抑制
    mixed_garrison_cd = (
        CityWarFleetSlot(0, CityWarFleetState.GARRISONED, None),
        CityWarFleetSlot(1, CityWarFleetState.COUNTDOWN, 45),
    )
    assert compute_fleet_wait_s(mixed_garrison_cd, (0, 1)) == 0.0
    assert (
        compute_fleet_wait_s(
            mixed_garrison_cd, (0, 1), suppress_garrison_dispatch=True
        )
        == CITY_WAR_POLL_INTERVAL_S
    )
    mixed_idle_garrison = (
        CityWarFleetSlot(0, CityWarFleetState.GARRISONED, None),
        CityWarFleetSlot(1, CityWarFleetState.IDLE, None),
    )
    assert (
        compute_fleet_wait_s(
            mixed_idle_garrison, (0, 1), suppress_garrison_dispatch=True
        )
        == 0.0
    )

    # 3. 选队弹窗耐久行识别 is_garrisoned 且与 is_idle 互斥
    dur = inspect_fleet_select_durability(
        [
            _line("舰队一", 265, 455, 369, 491),
            _line("空闲中", 635, 458, 715, 492),
            _line("舰队二", 262, 715, 364, 754),
            _line("驻防中", 635, 718, 715, 753),
            _line("舰队三", 262, 976, 364, 1015),
            _line("驻守中", 635, 978, 715, 1012),
            _line("耐久不足", 114, 1152, 204, 1183),
            _line("维修", 741, 980, 799, 1017),
        ]
    )
    assert dur[0].is_idle and not dur[0].is_garrisoned
    assert dur[1].is_garrisoned and not dur[1].is_idle and not dur[1].low_durability
    assert dur[2].is_garrisoned and dur[2].low_durability and dur[2].has_repair_button

    # 4. 抑制键演进：同入口同集合保持抑制；集合收缩后再回归立刻解锁；换入口立刻解锁
    sc_g3 = CityWarShortcut("进攻要塞G3", "attack", (72.0, 478.0), (20, 442, 125, 515))
    sc_h5 = CityWarShortcut("防守堡垒H5", "defend", (72.0, 478.0), (20, 442, 125, 515))
    sup = build_garrison_suppression(sc_g3, (0, 1), now_ms=10_000)

    sup2, suppressed, rem = reconcile_garrison_suppression(
        sup, garrisoned_indices=(0, 1), shortcut=sc_g3, now_ms=15_000
    )
    assert suppressed is True and rem is None and sup2 == sup

    # 舰队二离队 -> 收缩记录至 (0,)，仍对舰队一保持抑制
    sup_narrow, suppressed_n, _ = reconcile_garrison_suppression(
        sup2, garrisoned_indices=(0,), shortcut=sc_g3, now_ms=20_000
    )
    assert suppressed_n is True and sup_narrow is not None
    assert sup_narrow.garrisoned_indices == (0,)

    # 舰队二重新回到驻防 -> 不再是 (0,) 的子集 -> 立刻解锁
    sup_unlock_fleet, suppressed_uf, _ = reconcile_garrison_suppression(
        sup_narrow, garrisoned_indices=(0, 1), shortcut=sc_g3, now_ms=25_000
    )
    assert suppressed_uf is False and sup_unlock_fleet is None

    # 左上第 1 条入口换城 -> 立刻解锁
    sup_unlock_city, suppressed_uc, _ = reconcile_garrison_suppression(
        sup, garrisoned_indices=(0, 1), shortcut=sc_h5, now_ms=20_000
    )
    assert suppressed_uc is False and sup_unlock_city is None

    # 5. 视觉兜底入口按 15 秒退避冷却，到期或攻防色切换即解锁
    sc_fb_atk = CityWarShortcut(
        "首个攻城入口(视觉兜底)",
        "attack",
        (72.0, 478.0),
        (20, 442, 125, 515),
        is_visual_fallback=True,
    )
    sc_fb_def = CityWarShortcut(
        "首个守城入口(视觉兜底)",
        "defend",
        (72.0, 478.0),
        (20, 442, 125, 515),
        is_visual_fallback=True,
    )
    fb_sup = build_garrison_suppression(sc_fb_atk, (0,), now_ms=10_000)
    assert fb_sup.shortcut_key is None
    assert fb_sup.retry_after_ms == 10_000 + int(
        CITY_WAR_GARRISON_FALLBACK_COOLDOWN_S * 1000
    )
    _, fb_blocked, fb_rem = reconcile_garrison_suppression(
        fb_sup, garrisoned_indices=(0,), shortcut=sc_fb_atk, now_ms=16_000
    )
    assert fb_blocked is True and fb_rem == 9.0
    _, fb_expired, _ = reconcile_garrison_suppression(
        fb_sup, garrisoned_indices=(0,), shortcut=sc_fb_atk, now_ms=25_000
    )
    assert fb_expired is False
    _, fb_switched, _ = reconcile_garrison_suppression(
        fb_sup, garrisoned_indices=(0,), shortcut=sc_fb_def, now_ms=16_000
    )
    assert fb_switched is False


def test_city_war_mixed_idle_and_garrison_dispatch_skips_garrison_repair() -> None:
    """同屏混编出征：健康空闲 + 可勾选健康驻防合并勾选一次出征；驻防耐久不足绝不触碰免费维修。"""
    clock = _FakeClock(now_ms=_shanghai_ms(2026, 12, 30, 20, 10, 0))

    @dataclass
    class _MixedHarness:
        clock: _FakeClock
        screen: str = "world"
        checked: set[int] = field(default_factory=lambda: {0})
        dispatched_indices: tuple[int, ...] = ()
        clicks: list[tuple[str, tuple[float, float]]] = field(default_factory=list)
        proof_calls: list[int] = field(default_factory=list)
        sleeps: list[float] = field(default_factory=list)
        seq: int = 0

        def capture_frame(self) -> CapturedFrame:
            self.seq += 1
            if self.screen == "fleet_select":
                img = _make_fleet_select_frame_with_blue_repair(2)
                # 舰队 1(空闲) 默认已勾选；舰队 2(驻防其他城) 未勾选；舰队 3(驻防+耐久不足) 隐藏复选框
                for row_idx in (0, 1):
                    color = (50, 230, 60) if row_idx in self.checked else (20, 20, 20)
                    cv2.rectangle(
                        img,
                        (36, 425 + 260 * row_idx + 10),
                        (92, 425 + 260 * row_idx + 64),
                        color,
                        -1,
                    )
            else:
                img = np.full((REF_WIN_H, REF_WIN_W, 3), 25, dtype=np.uint8)
            return CapturedFrame(
                frame_id=f"m-{self.seq}",
                frame_bgr=img,
                timestamp_s=self.clock.now_ms / 1000.0,
            )

        def check_clean_hud(self, frame_bgr: np.ndarray) -> Any:
            _ = frame_bgr
            return type("H", (), {"is_clean_hud": False})()

        def match_ui_anchor(self, frame_bgr: np.ndarray, name: str, **kw: Any) -> Any:
            _ = (frame_bgr, kw)
            matched = name == "hud_return_to_base" and self.screen == "world"
            return type("M", (), {"matched": matched, "score": 0.99 if matched else 0.0})()

        def ocr_roi(
            self,
            frame_bgr: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            roi_name: str = "",
            **kw: Any,
        ) -> list[OcrLine]:
            _ = (frame_bgr, kw)
            rx1, ry1 = roi[0], roi[1]

            def _rel(text: str, x1: int, y1: int, x2: int, y2: int) -> OcrLine:
                return OcrLine(text, 0.99, (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))

            if self.screen == "world":
                if roi_name == "city_war_status":
                    return [_rel("城战进行中", 90, 400, 220, 432)]
                if roi_name == "city_war_shortcut":
                    return [_rel("进攻要塞G3", 44, 513, 151, 540)]
                if roi_name == "world_fleet_bar":
                    if not self.dispatched_indices:
                        return [
                            _rel("我的", 370, 1345, 415, 1372),
                            _rel("舰队", 365, 1377, 415, 1406),
                            _rel("空闲中", 73, 1392, 126, 1414),
                            _rel("驻防中", 185, 1392, 238, 1414),
                            _rel("驻防中", 299, 1392, 347, 1414),
                        ]
                    return [
                        _rel("我的", 370, 1345, 415, 1372),
                        _rel("舰队", 365, 1377, 415, 1406),
                        _rel("00:35", 73, 1394, 126, 1414),
                        _rel("00:40", 185, 1394, 238, 1414),
                        _rel("00:50", 299, 1394, 347, 1414),
                    ]
                return []
            if self.screen == "city_popup":
                if roi_name == "city_popup_title":
                    return [_rel("城市:要塞G3", 338, 338, 554, 383)]
                if roi_name == "city_popup_ring":
                    return [_rel("进攻", 598, 1068, 661, 1107)]
                return []
            if self.screen == "fleet_select":
                if roi_name == "world_popup_scan":
                    return [
                        _rel("选择舰队", 359, 335, 535, 388),
                        _rel("舰队一", 265, 455, 369, 491),
                        _rel("空闲中", 635, 458, 715, 492),
                        _rel("舰队二", 262, 715, 364, 754),
                        _rel("驻防中", 635, 718, 715, 753),
                        _rel("舰队三", 262, 976, 364, 1015),
                        _rel("驻防中", 635, 978, 715, 1012),
                        _rel("耐久不足", 114, 1152, 204, 1183),
                        _rel("维修", 741, 980, 799, 1017),
                        _rel("943917/1000", 560, 1235, 700, 1270),
                        _rel("舰队详情", 206, 1291, 382, 1344),
                        _rel("出征", 564, 1292, 656, 1343),
                    ]
                if roi_name == "fleet_select_gasoline":
                    return [_rel("943917/1000", 560, 1235, 700, 1270)]
            return []

        @property
        def world_safety(self) -> Any:
            return SimpleNamespace(
                issue_fleet_free_repair_proof=self.issue_fleet_free_repair_proof,
            )

        def issue_fleet_free_repair_proof(
            self, frame_bgr: np.ndarray, *, frame_id: str, row_index: int
        ) -> Any:
            _ = (frame_bgr, frame_id)
            self.proof_calls.append(row_index)
            return None

        def click(self, x: float, y: float, *, label: str = "", **kw: Any) -> None:
            _ = kw
            self.clicks.append((label, (float(x), float(y))))
            if label.startswith("city_war:click_first_shortcut:"):
                self.screen = "city_popup"
            elif label.startswith("city_war:click_city_"):
                self.screen = "fleet_select"
            elif label.startswith("city_war:toggle_fleet_"):
                idx = int(label.rsplit("_", 1)[-1]) - 1
                if idx in self.checked:
                    self.checked.remove(idx)
                else:
                    self.checked.add(idx)
            elif label == "city_war:depart":
                self.dispatched_indices = tuple(sorted(self.checked))
                self.screen = "world"
            elif label == "city_war:close_fleet_select":
                self.screen = "world"

        def sleep_interruptible(self, seconds: float, **kw: Any) -> None:
            _ = kw
            self.sleeps.append(float(seconds))
            self.clock.advance_s(float(seconds))

        def click_with_context_proof(self, proof: Any, *, label: str = "") -> None:
            raise AssertionError(f"驻防舰队严禁触发免费维修证明点击: {proof} {label}")

    harness = _MixedHarness(clock=clock)
    ports = PlatformPorts(
        window=harness,  # type: ignore[arg-type]
        input_driver=harness,  # type: ignore[arg-type]
        activity_monitor=harness,  # type: ignore[arg-type]
        overlay_bar=harness,  # type: ignore[arg-type]
        vision=harness,  # type: ignore[arg-type]
        clock=harness,  # type: ignore[arg-type]
        notifier=harness,  # type: ignore[arg-type]
    )
    desired = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": False,
                "fleets": [{"enabled": True}, {"enabled": True}, {"enabled": True}],
            }
        }
    }
    ctx = TaskExecutionContext(
        account_id=1,
        epoch="ep-mixed",
        day_key="2026-12-30",
        desired_config=desired,
        projection=project_scheduling_config(desired),
        ports=ports,
        clock_fn=lambda: clock.now_ms,
        tuning=ExecutionTuningConfig(post_click_settle_s=0.0),
        current_task_id=CITY_WAR_TASK_ID,
    )
    task = CityWarTask(max_iterations=2)
    entry = task.enter(ctx)
    assert entry.verified
    task.execute(ctx, entry=entry)

    assert harness.dispatched_indices == (0, 1)
    assert harness.proof_calls == []
    stats = ctx.get_module_output(CITY_WAR_MODULE_ID)
    assert isinstance(stats, CityWarRunStats)
    assert stats.dispatched_count == 2
    assert stats.repaired_count == 0


def test_city_war_garrison_suppression_prevents_loop_and_dispatches_on_target_switch() -> (
    None
):
    """驻防已在第 1 顺位城池时抑制重复弹窗（保 5s 轻轮询），左上目标一换立刻转场出征。"""
    clock = _FakeClock(now_ms=_shanghai_ms(2026, 12, 30, 20, 15, 0))

    @dataclass
    class _SwitchHarness:
        clock: _FakeClock
        screen: str = "world"
        shortcut_clicks: int = 0
        fleet0_checked: bool = False
        fleet0_dispatched: bool = False
        clicks: list[str] = field(default_factory=list)
        sleeps: list[float] = field(default_factory=list)
        seq: int = 0

        @property
        def target_switched(self) -> bool:
            # 经过 2 次 5s 轻轮询后（+10s），左上第 1 条入口切换为「防守堡垒H5」
            return self.clock.now_ms >= _shanghai_ms(2026, 12, 30, 20, 15, 10)

        def capture_frame(self) -> CapturedFrame:
            self.seq += 1
            if self.screen == "fleet_select":
                img = np.full((REF_WIN_H, REF_WIN_W, 3), 240, dtype=np.uint8)
                # 目标切换前：舰队 1 已驻防在要塞G3，复选框隐藏；切换后：可勾选转场至堡垒H5
                if self.target_switched:
                    color = (50, 230, 60) if self.fleet0_checked else (20, 20, 20)
                    cv2.rectangle(
                        img,
                        (36, 425 + 10),
                        (92, 425 + 64),
                        color,
                        -1,
                    )
            else:
                img = np.full((REF_WIN_H, REF_WIN_W, 3), 25, dtype=np.uint8)
            return CapturedFrame(
                frame_id=f"sw-{self.seq}",
                frame_bgr=img,
                timestamp_s=self.clock.now_ms / 1000.0,
            )

        def check_clean_hud(self, frame_bgr: np.ndarray) -> Any:
            _ = frame_bgr
            return type("H", (), {"is_clean_hud": False})()

        def match_ui_anchor(self, frame_bgr: np.ndarray, name: str, **kw: Any) -> Any:
            _ = (frame_bgr, kw)
            matched = name == "hud_return_to_base" and self.screen == "world"
            return type("M", (), {"matched": matched, "score": 0.99 if matched else 0.0})()

        def ocr_roi(
            self,
            frame_bgr: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            roi_name: str = "",
            **kw: Any,
        ) -> list[OcrLine]:
            _ = (frame_bgr, kw)
            rx1, ry1 = roi[0], roi[1]

            def _rel(text: str, x1: int, y1: int, x2: int, y2: int) -> OcrLine:
                return OcrLine(text, 0.99, (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))

            if self.screen == "world":
                if roi_name == "city_war_status":
                    return [_rel("城战进行中", 90, 400, 220, 432)]
                if roi_name == "city_war_shortcut":
                    if self.target_switched:
                        return [_rel("防守堡垒H5", 44, 513, 151, 540)]
                    return [_rel("进攻要塞G3", 44, 513, 151, 540)]
                if roi_name == "world_fleet_bar":
                    if self.fleet0_dispatched:
                        return [
                            _rel("我的", 370, 1345, 415, 1372),
                            _rel("舰队", 365, 1377, 415, 1406),
                            _rel("00:30", 73, 1394, 126, 1414),
                            _rel("00:40", 185, 1394, 238, 1414),
                        ]
                    return [
                        _rel("我的", 370, 1345, 415, 1372),
                        _rel("舰队", 365, 1377, 415, 1406),
                        _rel("驻防中", 73, 1392, 126, 1414),
                        _rel("00:45", 185, 1394, 238, 1414),
                    ]
                return []
            if self.screen == "city_popup":
                if roi_name == "city_popup_title":
                    title = "城市:堡垒H5" if self.target_switched else "城市:要塞G3"
                    return [_rel(title, 338, 338, 554, 383)]
                if roi_name == "city_popup_ring":
                    word = "防守" if self.target_switched else "进攻"
                    return [_rel(word, 598, 1068, 661, 1107)]
                return []
            if self.screen == "fleet_select":
                if roi_name == "world_popup_scan":
                    return [
                        _rel("选择舰队", 359, 335, 535, 388),
                        _rel("舰队一", 265, 455, 369, 491),
                        _rel("驻防中", 635, 458, 715, 492),
                        _rel("舰队二", 262, 715, 364, 754),
                        _rel("00:45", 641, 720, 705, 750),
                        _rel("943917/500", 560, 1235, 700, 1270),
                        _rel("舰队详情", 206, 1291, 382, 1344),
                        _rel("出征", 564, 1292, 656, 1343),
                    ]
                if roi_name == "fleet_select_gasoline":
                    return [_rel("943917/500", 560, 1235, 700, 1270)]
            return []

        def click(self, x: float, y: float, *, label: str = "", **kw: Any) -> None:
            _ = (x, y, kw)
            self.clicks.append(label)
            if label.startswith("city_war:click_first_shortcut:"):
                self.shortcut_clicks += 1
                self.screen = "city_popup"
            elif label.startswith("city_war:click_city_"):
                self.screen = "fleet_select"
            elif label == "city_war:toggle_fleet_1":
                self.fleet0_checked = not self.fleet0_checked
            elif label == "city_war:depart":
                self.fleet0_dispatched = True
                self.screen = "world"
            elif label == "city_war:close_fleet_select":
                self.screen = "world"

        def sleep_interruptible(self, seconds: float, **kw: Any) -> None:
            _ = kw
            self.sleeps.append(float(seconds))
            self.clock.advance_s(float(seconds))

    harness = _SwitchHarness(clock=clock)
    ports = PlatformPorts(
        window=harness,  # type: ignore[arg-type]
        input_driver=harness,  # type: ignore[arg-type]
        activity_monitor=harness,  # type: ignore[arg-type]
        overlay_bar=harness,  # type: ignore[arg-type]
        vision=harness,  # type: ignore[arg-type]
        clock=harness,  # type: ignore[arg-type]
        notifier=harness,  # type: ignore[arg-type]
    )
    desired = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": False,
                "fleets": [{"enabled": True}, {"enabled": True}, {"enabled": False}],
            }
        }
    }
    ctx = TaskExecutionContext(
        account_id=1,
        epoch="ep-switch",
        day_key="2026-12-30",
        desired_config=desired,
        projection=project_scheduling_config(desired),
        ports=ports,
        clock_fn=lambda: clock.now_ms,
        tuning=ExecutionTuningConfig(post_click_settle_s=0.0),
        current_task_id=CITY_WAR_TASK_ID,
    )
    # Step 0: 试探「进攻要塞G3」无可选船关窗并写入抑制，等 5s
    # Step 1 (+5s): 仍为「进攻要塞G3」且驻防未变 -> 命中抑制，零点击左上角，维持 5s 轻轮询（绝不按舰队二 45s 倒计时长睡）
    # Step 2 (+10s): 切换为「防守堡垒H5」 -> 立刻解除抑制、点左上角并成功转场出征
    # Step 3: 全倒计时 00:30/00:40 -> 按 min+1=31s 休眠
    task = CityWarTask(max_iterations=4)
    entry = task.enter(ctx)
    assert entry.verified
    task.execute(ctx, entry=entry)

    assert harness.shortcut_clicks == 2  # 仅第 1 拍试探 + 目标切换后转场，抑制拍零点击
    assert harness.fleet0_dispatched is True
    assert harness.sleeps[:2] == [5.0, 5.0]
    assert harness.sleeps[-1] == 31.0


def test_city_war_garrison_visual_fallback_uses_15s_cooldown() -> None:
    """左上第 1 槽走视觉兜底（无法辨别城名）时，驻防试探无果后按 15 秒退避冷却重探，绝不永久卡死。"""
    clock = _FakeClock(now_ms=_shanghai_ms(2026, 12, 30, 20, 20, 0))

    @dataclass
    class _FallbackHarness:
        clock: _FakeClock
        screen: str = "world"
        shortcut_clicks: int = 0
        fleet0_checked: bool = False
        fleet0_dispatched: bool = False
        sleeps: list[float] = field(default_factory=list)
        seq: int = 0

        @property
        def became_dispatchable(self) -> bool:
            return self.clock.now_ms >= _shanghai_ms(2026, 12, 30, 20, 20, 15)

        def capture_frame(self) -> CapturedFrame:
            self.seq += 1
            if self.screen == "fleet_select":
                img = np.full((REF_WIN_H, REF_WIN_W, 3), 240, dtype=np.uint8)
                if self.became_dispatchable:
                    color = (50, 230, 60) if self.fleet0_checked else (20, 20, 20)
                    cv2.rectangle(img, (36, 425 + 10), (92, 425 + 64), color, -1)
            else:
                img = np.full((REF_WIN_H, REF_WIN_W, 3), 25, dtype=np.uint8)
                # 第 1 槽红黑攻城图标（OCR 漏识时触发视觉兜底）
                cv2.rectangle(img, (30, 450), (115, 505), (20, 20, 230), -1)
            return CapturedFrame(
                frame_id=f"fb-{self.seq}",
                frame_bgr=img,
                timestamp_s=self.clock.now_ms / 1000.0,
            )

        def check_clean_hud(self, frame_bgr: np.ndarray) -> Any:
            _ = frame_bgr
            return type("H", (), {"is_clean_hud": False})()

        def match_ui_anchor(self, frame_bgr: np.ndarray, name: str, **kw: Any) -> Any:
            _ = (frame_bgr, kw)
            matched = name == "hud_return_to_base" and self.screen == "world"
            return type("M", (), {"matched": matched, "score": 0.99 if matched else 0.0})()

        def ocr_roi(
            self,
            frame_bgr: np.ndarray,
            roi: tuple[int, int, int, int],
            *,
            roi_name: str = "",
            **kw: Any,
        ) -> list[OcrLine]:
            _ = (frame_bgr, kw)
            rx1, ry1 = roi[0], roi[1]

            def _rel(text: str, x1: int, y1: int, x2: int, y2: int) -> OcrLine:
                return OcrLine(text, 0.99, (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1))

            if self.screen == "world":
                if roi_name == "city_war_status":
                    return [_rel("城战进行中", 90, 400, 220, 432)]
                if roi_name == "city_war_shortcut":
                    return []  # OCR 漏识，强制走红图标视觉兜底
                if roi_name == "world_fleet_bar":
                    state_txt = "00:35" if self.fleet0_dispatched else "驻防中"
                    return [
                        _rel("我的", 370, 1345, 415, 1372),
                        _rel("舰队", 365, 1377, 415, 1406),
                        _rel(state_txt, 73, 1392, 126, 1414),
                    ]
                return []
            if self.screen == "city_popup":
                if roi_name == "city_popup_title":
                    return [_rel("城市:要塞F3", 338, 338, 554, 383)]
                if roi_name == "city_popup_ring":
                    return [_rel("进攻", 598, 1068, 661, 1107)]
                return []
            if self.screen == "fleet_select":
                if roi_name == "world_popup_scan":
                    return [
                        _rel("选择舰队", 359, 335, 535, 388),
                        _rel("舰队一", 265, 455, 369, 491),
                        _rel("驻防中", 635, 458, 715, 492),
                        _rel("943917/500", 560, 1235, 700, 1270),
                        _rel("舰队详情", 206, 1291, 382, 1344),
                        _rel("出征", 564, 1292, 656, 1343),
                    ]
                if roi_name == "fleet_select_gasoline":
                    return [_rel("943917/500", 560, 1235, 700, 1270)]
            return []

        def click(self, x: float, y: float, *, label: str = "", **kw: Any) -> None:
            _ = (x, y, kw)
            if label.startswith("city_war:click_first_shortcut:"):
                self.shortcut_clicks += 1
                self.screen = "city_popup"
            elif label.startswith("city_war:click_city_"):
                self.screen = "fleet_select"
            elif label == "city_war:toggle_fleet_1":
                self.fleet0_checked = not self.fleet0_checked
            elif label == "city_war:depart":
                self.fleet0_dispatched = True
                self.screen = "world"
            elif label == "city_war:close_fleet_select":
                self.screen = "world"

        def sleep_interruptible(self, seconds: float, **kw: Any) -> None:
            _ = kw
            self.sleeps.append(float(seconds))
            self.clock.advance_s(float(seconds))

    harness = _FallbackHarness(clock=clock)
    ports = PlatformPorts(
        window=harness,  # type: ignore[arg-type]
        input_driver=harness,  # type: ignore[arg-type]
        activity_monitor=harness,  # type: ignore[arg-type]
        overlay_bar=harness,  # type: ignore[arg-type]
        vision=harness,  # type: ignore[arg-type]
        clock=harness,  # type: ignore[arg-type]
        notifier=harness,  # type: ignore[arg-type]
    )
    desired = {
        "world": {
            "cityWar": {
                "enabled": True,
                "online": False,
                "fleets": [{"enabled": True}, {"enabled": False}, {"enabled": False}],
            }
        }
    }
    ctx = TaskExecutionContext(
        account_id=1,
        epoch="ep-fb",
        day_key="2026-12-30",
        desired_config=desired,
        projection=project_scheduling_config(desired),
        ports=ports,
        clock_fn=lambda: clock.now_ms,
        tuning=ExecutionTuningConfig(post_click_settle_s=0.0),
        current_task_id=CITY_WAR_TASK_ID,
    )
    # t=0: 视觉兜底试探无果，记录 15s 退避并等 5s
    # t=5, t=10: 冷却期内零点击左上角，各等 5s
    # t=15: 满 15s 冷却到期，重新点击左上角并成功转场出征
    # t=15(下拍): 倒计时 00:35 -> 休眠 36s
    task = CityWarTask(max_iterations=5)
    entry = task.enter(ctx)
    assert entry.verified
    task.execute(ctx, entry=entry)

    assert harness.shortcut_clicks == 2
    assert harness.fleet0_dispatched is True
    assert harness.sleeps[:3] == [5.0, 5.0, 5.0]
    assert harness.sleeps[-1] == 36.0
