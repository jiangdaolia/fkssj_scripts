"""Issue #190 工厂标题 OCR 噪声容错与 0.5s 实机复拍兜底 TDD 回归测试。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from backend.engine.core.context import CycleContext
from backend.engine.modules.island import factory as fac
from backend.engine.modules.island._supply_helpers import parse_factory_title
from backend.engine.modules.island.factory import (
    collect_ops as fac_collect_ops,
    navigation as fac_nav,
    task as fac_task,
)
from backend.engine.modules.island.factory.collect_ops import _FactoryRingNavigator
from backend.engine.scheduling_projector import project_scheduling_config
from backend.vision.calibration import REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine, WindowGeometry
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import (
    VirtualClock,
    build_offline_platform_ports,
    default_test_window_geometry,
)


@pytest.mark.parametrize(
    ("ocr_texts", "expected_building", "expected_level"),
    [
        # 实机浮字污染核心样本
        (["中急救包×1 切鱼5级"], "切鱼厂", 5),
        (["•魚油胶裝x1 切鱼5级"], "切鱼厂", 5),
        (["日海藻汁X7 建材/3级"], "建材厂", 3),
        (["海藻泥x3 选种」 5级"], "选种厂", 5),
        (["海藻泥x3 选神」 5级"], "选种厂", 5),
        (["食盐X1 选神」 5级"], "选种厂", 5),
        (["相纸X1 家具作坊 4級"], "家具作坊", 4),
        # 多行拆分与繁简字/噪声标点兼容
        (["中急救包×1", "切鱼5级"], "切鱼厂", 5),
        (["•魚油胶裝x1", "切漁5級"], "切鱼厂", 5),
        (["藥品廠 3級"], "药品厂", 3),
        (["葯品厂2級"], "药品厂", 2),
        (["藝品厂2級"], "药品厂", 2),
        (["木板x1 葯品 2級"], "药品厂", 2),
        (["木板x1 藝品·2级"], "药品厂", 2),
        (["海藻泥x3 「飾品」 2級"], "饰品厂", 2),
        (["粗纸x1 建材\\3级"], "建材厂", 3),
        (["海藻泥x3 |选种~ LV.5"], "选种厂", 5),
        (["切鱼5级 中急救包×1"], "切鱼厂", 5),
        (["中急救包×1切鱼5级"], "切鱼厂", 5),
        # 无歧义 2 字前缀精确命中（含全量 15 厂对应无歧义前缀与军工简称）
        (["切鱼5级"], "切鱼厂", 5),
        (["建材/3级"], "建材厂", 3),
        (["粗铁x2 材料_4级"], "材料厂", 4),
        (["金属/2级"], "金属厂", 2),
        (["木板x1 药品·3级"], "药品厂", 3),
        (["木板x1 饰品•2级"], "饰品厂", 2),
        (["木板x1 玩具|1级"], "玩具厂", 1),
        (["木板x1 家具_4级"], "家具作坊", 4),
        (["木板x1 服装~3级"], "服装作坊", 3),
        (["木板x1 海产·2级"], "海产厨房", 2),
        (["木板x1 海水/2级"], "海水提取厂", 2),
        (["木板x1 日用」3级"], "日用品厂", 3),
        (["木板x1 农作·2级"], "农作物厨房", 2),
        (["木板x1 兵工 3级"], "兵工厂", 3),
        (["木板x1 軍工 3級"], "兵工厂", 3),
        # 3+ 字尾词编辑距离 <= 1 唯一容错
        (["海藻泥x3 选神厂 5级"], "选种厂", 5),
        (["衣作物厨房 3级"], "农作物厨房", 3),
    ],
)
def test_parse_factory_title_handles_contaminated_real_device_samples(
    ocr_texts: list[str],
    expected_building: str,
    expected_level: int,
) -> None:
    lines = [OcrLine(text, 0.85) for text in ocr_texts]
    official, level, raw = parse_factory_title(lines)
    assert official == expected_building
    assert level == expected_level
    assert raw == " ".join(ocr_texts)


@pytest.mark.parametrize(
    "ocr_texts",
    [
        # 无等级纯物品浮字或残缺前缀绝不误识别
        ["中急救包×1"],
        ["海藻泥x3"],
        ["•魚油胶裝x1"],
        ["切鱼"],
        ["建材/"],
        ["金属/"],
        ["选种」"],
        ["藝品厂"],
        ["藝品"],
        ["n 10"],
        ["820/1700"],
        # 歧义 2 字前缀（食品同时对应海产厨房与农作物厨房）绝不误命中
        ["食品 3级"],
        ["海藻泥x3 食品 3级"],
        # 非工厂物品、其他建筑、纯浮字+等级或歧义编辑距离绝不误命中
        ["木材 3级"],
        ["塑料 2级"],
        ["淡水 3级"],
        ["烤鱼 2级"],
        ["农田 3级"],
        ["装备厂 2级"],
        ["废金属 3级"],
        ["小麦种子 3级"],
        ["海藻泥x3 5级"],
        ["日用品 x1 未知屋 3级"],
        ["日用品 x1 3级"],
        ["未知屋 2级"],
        ["某品厂 3级"],
    ],
)
def test_parse_factory_title_rejects_negative_and_ambiguous_samples(
    ocr_texts: list[str],
) -> None:
    lines = [OcrLine(text, 0.9) for text in ocr_texts]
    official, _level, _raw = parse_factory_title(lines)
    assert official is None


class _LiveLikeClock(VirtualClock):
    """零真实睡眠、但标记 `is_virtual = False` 以验证实机时钟分支的确定性时钟。"""

    is_virtual: bool = False


class _LiveLikeWindow:
    """不含离线 `_frames` 夹具属性的实机形态窗口替身，用于验证复拍帧数与截帧顺序。"""

    def __init__(self, sequence: list[tuple[str, np.ndarray]], clock: VirtualClock) -> None:
        self._seq = list(sequence)
        self._clock = clock
        self._geom = default_test_window_geometry()
        self.capture_count: int = 0

    def locate_window(self) -> WindowGeometry:
        return self._geom

    def is_foreground(self) -> bool:
        return True

    def ensure_foreground(self) -> WindowGeometry:
        return self._geom

    def capture_frame(self) -> CapturedFrame:
        idx = min(self.capture_count, len(self._seq) - 1)
        fid, bgr = self._seq[idx]
        self.capture_count += 1
        return CapturedFrame(
            frame_bgr=bgr.copy(),
            timestamp_s=self._clock.monotonic(),
            frame_id=fid,
            geometry=self._geom,
        )


def _blank_ref_bgr() -> np.ndarray:
    return np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)


def _build_nav_ctx(
    *,
    live_clock: bool,
    use_offline_frames_window: bool,
    frame_seq: list[tuple[str, np.ndarray]],
    ocr_by_frame: dict[str, list[OcrLine]],
) -> tuple[Any, Any, Any, Any]:
    bundle = build_offline_platform_ports(
        frames=frame_seq,
        template_store=VisionTemplateStore(),
        start_wall_ms=1_766_000_000_000,
    )
    clock: VirtualClock = (
        _LiveLikeClock(start_wall_ms=1_766_000_000_000)
        if live_clock
        else VirtualClock(start_wall_ms=1_766_000_000_000)
    )
    window: Any = (
        bundle.window
        if use_offline_frames_window
        else _LiveLikeWindow(frame_seq, clock)
    )
    bundle.ocr._resolver = lambda _roi, fid, roi_name, _bbox: (
        list(ocr_by_frame.get(str(fid), [])) if roi_name == "factory_title" else []
    )
    ports = replace(bundle.ports, clock=clock, window=window)
    proj = project_scheduling_config({})
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_title_resilience",
        desired_config={},
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=1_766_000_000_000,
        daily_ledger={},
        runtime_state={},
        ports=ports,
    ).to_task_context(module_id="island.factory")
    return ctx, proj, clock, window


def test_step_once_recaptures_after_half_second_when_live_title_contaminated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """实机时钟下 step_once 首帧标题被浮字污染/为空时，短等 0.5s 复拍 1 帧恢复标题且不跳过。"""
    bgr = _blank_ref_bgr()
    ctx, proj, clock, window = _build_nav_ctx(
        live_clock=True,
        use_offline_frames_window=False,
        frame_seq=[("f_toast", bgr), ("f_clean", bgr)],
        ocr_by_frame={
            "f_toast": [OcrLine("中急救包×1", 0.9)],
            "f_clean": [OcrLine("切鱼厂 5级", 0.95)],
        },
    )
    shortage_checked_frames: list[str] = []
    monkeypatch.setattr(fac_collect_ops, "_step_factory_ring_common", lambda *_a, **_kw: True)

    def _fake_dismiss(_ctx: Any, frame: CapturedFrame, **_kw: Any) -> bool:
        shortage_checked_frames.append(frame.frame_id)
        return False

    monkeypatch.setattr(fac_collect_ops, "_dismiss_shortage_modal_fac", _fake_dismiss)
    monkeypatch.setattr(fac_nav, "_dismiss_shortage_modal_fac", _fake_dismiss)

    init_frame = CapturedFrame(frame_bgr=bgr, timestamp_s=0.0, frame_id="f_init")
    nav = _FactoryRingNavigator(
        ctx,
        initial_frame=init_frame,
        initial_building="金属厂",
        initial_level=5,
        initial_raw_title="金属厂 5级",
        loop_direction="prev",
        proj=proj,
    )

    assert nav.step_once(claim_before_leave=False) is True
    assert nav.building == "切鱼厂"
    assert nav.level == 5
    assert nav.raw_title == "切鱼厂 5级"
    assert nav.frame.frame_id == "f_clean"
    assert window.capture_count == 2
    assert clock.total_slept_s == pytest.approx(0.5)
    assert shortage_checked_frames == ["f_toast", "f_clean"]


def test_step_once_recapture_still_unrecognized_returns_none_building_for_local_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """实机时钟下首帧为空且 0.5s 复拍 1 帧后仍无法识别时，仅复拍 1 次并将 building 置 None 供上层局部跳过。"""
    bgr = _blank_ref_bgr()
    ctx, proj, clock, window = _build_nav_ctx(
        live_clock=True,
        use_offline_frames_window=False,
        frame_seq=[("f_blank_1", bgr), ("f_blank_2", bgr)],
        ocr_by_frame={
            "f_blank_1": [],
            "f_blank_2": [],
        },
    )
    monkeypatch.setattr(fac_collect_ops, "_step_factory_ring_common", lambda *_a, **_kw: True)
    monkeypatch.setattr(fac_nav, "_dismiss_shortage_modal_fac", lambda *_a, **_kw: False)

    init_frame = CapturedFrame(frame_bgr=bgr, timestamp_s=0.0, frame_id="f_init")
    nav = _FactoryRingNavigator(
        ctx,
        initial_frame=init_frame,
        initial_building="金属厂",
        initial_level=5,
        initial_raw_title="金属厂 5级",
        loop_direction="prev",
        proj=proj,
    )

    assert nav.step_once(claim_before_leave=False) is True
    assert nav.building is None
    assert nav.raw_title == ""
    assert nav.frame.frame_id == "f_blank_2"
    assert window.capture_count == 2
    assert clock.total_slept_s == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("live_clock", "use_offline_frames_window"),
    [
        (False, False),  # 虚拟时钟（is_virtual=True）
        (True, True),  # 离线固定 _frames 夹具
    ],
)
def test_step_once_skips_recapture_under_virtual_clock_or_offline_frames(
    monkeypatch: pytest.MonkeyPatch,
    live_clock: bool,
    use_offline_frames_window: bool,
) -> None:
    """离线虚拟时钟或固定 `_frames` 夹具下零额外等待、零额外截帧，不破坏既有单测。"""
    bgr = _blank_ref_bgr()
    ctx, proj, clock, window = _build_nav_ctx(
        live_clock=live_clock,
        use_offline_frames_window=use_offline_frames_window,
        frame_seq=[("f_toast", bgr), ("f_clean", bgr)],
        ocr_by_frame={
            "f_toast": [OcrLine("中急救包×1", 0.9)],
            "f_clean": [OcrLine("切鱼厂 5级", 0.95)],
        },
    )
    monkeypatch.setattr(fac_collect_ops, "_step_factory_ring_common", lambda *_a, **_kw: True)
    monkeypatch.setattr(fac_nav, "_dismiss_shortage_modal_fac", lambda *_a, **_kw: False)

    init_frame = CapturedFrame(frame_bgr=bgr, timestamp_s=0.0, frame_id="f_init")
    nav = _FactoryRingNavigator(
        ctx,
        initial_frame=init_frame,
        initial_building="金属厂",
        initial_level=5,
        initial_raw_title="金属厂 5级",
        loop_direction="prev",
        proj=proj,
    )

    assert nav.step_once(claim_before_leave=False) is True
    assert nav.building is None
    assert nav.frame.frame_id == "f_toast"
    assert clock.total_slept_s == pytest.approx(0.0)
    assert window.capture_count == 1


def test_open_start_factory_common_recaptures_live_toast_and_preserves_offline_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_open_start_factory_common 实机首帧被收获浮字遮挡时 0.5s 复拍恢复；离线夹具保持原补点逻辑零额外复拍。"""
    bgr = _blank_ref_bgr()
    # 1) 实机时钟：首击打开面板但标题被纯浮字污染，无需重复点击，短等 0.5s 复拍即恢复
    ctx_live, _proj, clock_live, window_live = _build_nav_ctx(
        live_clock=True,
        use_offline_frames_window=False,
        frame_seq=[("f_open_toast", bgr), ("f_open_clean", bgr)],
        ocr_by_frame={
            "f_open_toast": [OcrLine("粗铁×1", 0.9)],
            "f_open_clean": [OcrLine("金属厂 5级", 0.95)],
        },
    )
    live_clicks: list[str] = []
    monkeypatch.setattr(
        fac_nav,
        "_safe_click_fac",
        lambda _ctx, _x, _y, *, label, **_kw: live_clicks.append(label),
    )
    monkeypatch.setattr(fac_nav, "_dismiss_shortage_modal_fac", lambda *_a, **_kw: False)

    frame_live, official_live, level_live, raw_live = fac._open_start_factory_common(
        ctx_live, stage_prefix="test_open"
    )
    assert official_live == "金属厂"
    assert level_live == 5
    assert raw_live == "金属厂 5级"
    assert frame_live.frame_id == "f_open_clean"
    assert live_clicks == ["test_open:open_start_factory"]
    assert window_live.capture_count == 2
    assert clock_live.total_slept_s == pytest.approx(0.5)

    # 2) 离线固定 _frames + 虚拟时钟：沿用既有 2 次点击重试，零 0.5s 复拍
    ctx_off, _proj2, clock_off, window_off = _build_nav_ctx(
        live_clock=False,
        use_offline_frames_window=True,
        frame_seq=[("f_bubble", bgr), ("f_panel", bgr)],
        ocr_by_frame={
            "f_bubble": [],
            "f_panel": [OcrLine("金属厂 5级", 0.95)],
        },
    )
    off_clicks: list[str] = []
    monkeypatch.setattr(
        fac_nav,
        "_safe_click_fac",
        lambda _ctx, _x, _y, *, label, **_kw: off_clicks.append(label),
    )

    frame_off, official_off, level_off, raw_off = fac._open_start_factory_common(
        ctx_off, stage_prefix="test_open_off"
    )
    assert official_off == "金属厂"
    assert level_off == 5
    assert raw_off == "金属厂 5级"
    assert frame_off.frame_id == "f_panel"
    assert off_clicks == [
        "test_open_off:open_start_factory",
        "test_open_off:open_start_factory_retry",
    ]
    assert window_off.capture_count == 2
    assert clock_off.total_slept_s == pytest.approx(0.0)


def test_step_once_recaptures_across_multiple_frames_for_persistent_loot_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """实机连续多条收获横幅遮挡标题（如 `农作董膏文 4级` 滞留 1.5~2s）时，多轮 0.5s 复拍等待飘散后成功识别。"""
    bgr = _blank_ref_bgr()
    ctx, proj, clock, window = _build_nav_ctx(
        live_clock=True,
        use_offline_frames_window=False,
        frame_seq=[
            ("f_banner_1", bgr),
            ("f_banner_2", bgr),
            ("f_banner_3", bgr),
            ("f_clear", bgr),
        ],
        ocr_by_frame={
            "f_banner_1": [OcrLine("农作董膏文 4级", 0.85)],
            "f_banner_2": [OcrLine("魚骨x1", 0.88)],
            "f_banner_3": [OcrLine("农作董膏文 4级", 0.85)],
            "f_clear": [OcrLine("农作物厨房 4级", 0.96)],
        },
    )
    monkeypatch.setattr(fac_collect_ops, "_step_factory_ring_common", lambda *_a, **_kw: True)
    monkeypatch.setattr(fac_nav, "_dismiss_shortage_modal_fac", lambda *_a, **_kw: False)

    init_frame = CapturedFrame(frame_bgr=bgr, timestamp_s=0.0, frame_id="f_init")
    nav = _FactoryRingNavigator(
        ctx,
        initial_frame=init_frame,
        initial_building="切鱼厂",
        initial_level=5,
        initial_raw_title="切鱼厂 5级",
        loop_direction="prev",
        proj=proj,
    )

    assert nav.step_once(claim_before_leave=False) is True
    assert nav.building == "农作物厨房"
    assert nav.level == 4
    assert nav.raw_title == "农作物厨房 4级"
    assert nav.frame.frame_id == "f_clear"
    assert window.capture_count == 4
    assert clock.total_slept_s == pytest.approx(1.5)


@pytest.mark.asyncio
async def test_factory_produce_enter_retries_with_forced_camera_reset_when_cached_reset_misses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """当 `_STAGE1_CAMERA_RESET_KEY` 缓存为 True 导致首次进厂点空（OCR=''）时，
    FactoryProduceTask.enter 必须强制清零缓存、补做装备厂镜头复位并成功二次进场，避免误降级。"""
    bgr = _blank_ref_bgr()
    cfg = {
        "island": {
            "factory": {
                "enabled": True,
                "gain": True,
                "produce": True,
                "disabledFactories": [],
            }
        }
    }
    bundle = build_offline_platform_ports(
        frames=[("f_hud", bgr)],
        template_store=VisionTemplateStore(),
        start_wall_ms=1_766_000_000_000,
    )
    proj = project_scheduling_config(cfg)
    ctx = CycleContext.for_snapshot(
        account_id=1,
        epoch="ep_cam_retry",
        desired_config=cfg,
        projection=proj,
        sink=None,  # type: ignore[arg-type]
        now_ms=1_766_000_000_000,
        daily_ledger={},
        runtime_state={},
        ports=bundle.ports,
    ).to_task_context(module_id="island.factory")
    ctx.set_module_output(fac._STAGE1_CAMERA_RESET_KEY, True)

    reset_calls: list[str] = []
    open_calls: list[str] = []

    def _fake_reset(c: Any) -> None:
        if c.get_module_output(fac._STAGE1_CAMERA_RESET_KEY):
            return
        reset_calls.append("forced_reset")
        c.set_module_output(fac._STAGE1_CAMERA_RESET_KEY, True)

    def _fake_open(_c: Any, *, stage_prefix: str) -> tuple[CapturedFrame, str | None, int | None, str]:
        open_calls.append(stage_prefix)
        if len(open_calls) == 1:
            return CapturedFrame(frame_bgr=bgr, timestamp_s=0.0, frame_id="f_miss"), None, None, ""
        return (
            CapturedFrame(frame_bgr=bgr, timestamp_s=1.0, frame_id="f_hit"),
            "金属厂",
            5,
            "金属厂 5级",
        )

    monkeypatch.setattr(fac_task, "_ensure_stage1_camera_reset_fac", _fake_reset)
    monkeypatch.setattr(fac_task, "_open_start_factory_common", _fake_open)

    task = fac.FactoryProduceTask()
    entry = await task.enter(ctx)
    assert entry.verified is True
    assert entry.target_name == "金属厂"
    assert reset_calls == ["forced_reset"]
    assert open_calls == ["task_produce", "task_produce_after_reset"]
