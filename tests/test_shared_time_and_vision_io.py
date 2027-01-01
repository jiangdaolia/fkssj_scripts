"""Unit tests for backend.engine.shared.time_utils and backend.engine.shared.vision_io."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from backend.engine.shared import time_utils, vision_io
from backend.vision.ports import CapturedFrame, OcrLine, OperationInterruptedError

_CST = timezone(timedelta(hours=8))


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=_CST).timestamp() * 1000)


# ---------------------------------------------------------------------------
# time_utils seams
# ---------------------------------------------------------------------------


def test_shanghai_day_and_hour_formatting_boundaries() -> None:
    ts = _ts_ms(2026, 12, 27, 23, 59, 55)
    assert time_utils.format_shanghai_day(ts) == "2026-12-27"
    assert time_utils.today_shanghai_str(ts) == "2026-12-27"
    assert time_utils.format_shanghai_day_int("2026-12-27") == 20261227
    assert time_utils.shanghai_hour_key(ts) == 2026122723
    assert time_utils.format_shanghai_hhmm(ts) == "23:59"
    assert time_utils.format_shanghai_hhmmss(ts) == "23:59:55"
    assert time_utils.format_shanghai_md_hhmm(ts) == "12-27 23:59"
    assert time_utils.format_shanghai_datetime(ts) == "2026/12/27 23:59:55"

    assert time_utils.format_shanghai_hhmm(None) == "--"
    assert time_utils.format_shanghai_hhmm(0) == "--"
    assert time_utils.format_shanghai_hhmmss(-1) == "--"
    assert time_utils.format_shanghai_md_hhmm(None) == "--"
    assert time_utils.format_shanghai_md_hhmm(0) == "--"
    assert time_utils.format_shanghai_datetime(None) == "--"

    with pytest.raises(ValueError):
        time_utils.format_shanghai_day_int("2026-12")


def test_shanghai_formatters_converge_to_single_authoritative_source_in_core_time_window() -> None:
    """`format_shanghai_day` / `format_shanghai_hhmmss` 单一真值源沉淀于 `core/time_window.py`，无重复实现且零 `mock_engine` 寄生导入。"""
    import ast

    from backend.engine.core import time_window
    from backend.engine.safety import models as safety_models
    from tests.helpers.ast_architecture import REPO_ROOT, iter_import_records, module_name_for_path

    # 1. 对象身份唯一性（core.time_window -> shared.time_utils / safety.models 直接复用）
    assert time_utils.format_shanghai_day is time_window.format_shanghai_day
    assert time_utils.format_shanghai_hhmmss is time_window.format_shanghai_hhmmss
    assert safety_models.format_shanghai_day is time_window.format_shanghai_day
    assert safety_models.format_shanghai_hhmmss is time_window.format_shanghai_hhmmss

    # 2. zero_text 边界语义等价
    assert time_window.format_shanghai_hhmmss(None) == "--"
    assert time_window.format_shanghai_hhmmss(0) == "--"
    assert time_window.format_shanghai_hhmmss(-1) == "--"
    assert time_window.format_shanghai_hhmmss(0, zero_text="") == ""
    assert time_window.format_shanghai_hhmmss(0, zero_text=None) == "08:00:00"
    assert time_window.format_shanghai_hhmmss(None, zero_text=None) == "--"

    # 3. AST 检查：shared/time_utils.py 与 safety/models.py 均不得重复定义两个格式化函数
    for rel in ("backend/engine/shared/time_utils.py", "backend/engine/safety/models.py"):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        dup_defs = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {"format_shanghai_day", "format_shanghai_hhmmss"}
        ]
        assert dup_defs == [], f"{rel} 存在重复的上海时区格式化实现：{dup_defs}"

    # 4. AST 检查：backend/engine/runtime/ 与 backend/engine/core/ 不得再从 mock_engine 导入 format_shanghai_day
    mock_day_imports: list[str] = []
    for subdir in ("backend/engine/runtime", "backend/engine/core"):
        for py_path in sorted((REPO_ROOT / subdir).rglob("*.py")):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            for lineno, _scope, target, sym in iter_import_records(
                py_path.read_text(encoding="utf-8"),
                module_name=module_name_for_path(py_path),
                is_package_init=py_path.name == "__init__.py",
                filename=rel,
            ):
                if target == "backend.engine.mock_engine" and sym in {
                    "format_shanghai_day",
                    "format_shanghai_hhmmss",
                }:
                    mock_day_imports.append(f"{rel}:{lineno}: from {target} import {sym}")
    assert mock_day_imports == [], (
        "runtime/ 与 core/ 不应从 mock_engine 导入上海时区格式化函数：\n"
        + "\n".join(mock_day_imports)
    )


def test_normalize_shanghai_day_token_handles_int_and_str_forms() -> None:
    assert time_utils.normalize_shanghai_day_token(20261220) == "2026-12-20"
    assert time_utils.normalize_shanghai_day_token("20261220") == "2026-12-20"
    assert time_utils.normalize_shanghai_day_token(" 2026-12-20 ") == "2026-12-20"
    assert time_utils.normalize_shanghai_day_token(True) is None
    assert time_utils.normalize_shanghai_day_token(None) is None
    assert time_utils.normalize_shanghai_day_token(1234) is None
    assert time_utils.normalize_shanghai_day_token("invalid") is None


def test_next_shanghai_midnight_ms_with_and_without_buffer() -> None:
    from backend.engine.core import time_window

    assert time_utils.next_shanghai_midnight_ms is time_window.next_shanghai_midnight_ms
    ts = _ts_ms(2026, 12, 27, 14, 30, 0)
    expected_midnight = _ts_ms(2026, 12, 28, 0, 0, 0)
    assert time_utils.next_shanghai_midnight_ms(ts) == expected_midnight
    assert time_utils.next_shanghai_midnight_ms(ts, buffer_ms=5_000) == expected_midnight + 5_000


def test_sample_jittered_cooldown_and_positive_jitter_wake_ms() -> None:
    import random

    rng_fixed_low = SimpleNamespace(uniform=lambda lo, hi: lo)
    rng_fixed_high = SimpleNamespace(uniform=lambda lo, hi: hi)
    ctx_low = SimpleNamespace(rng=rng_fixed_low)
    ctx_high = SimpleNamespace(rng=rng_fixed_high)

    base_5h = 5 * 3600 * 1000
    assert time_utils.sample_jittered_cooldown_ms(ctx_low, base_5h, jitter_ratio=0.20) == 4 * 3600 * 1000
    assert time_utils.sample_jittered_cooldown_ms(ctx_high, base_5h, jitter_ratio=0.20) == 6 * 3600 * 1000
    assert time_utils.sample_jittered_cooldown_ms(random.Random(42), base_5h, jitter_ratio=0.0) == base_5h

    base_ts = 1_700_000_000_000
    assert (
        time_utils.sample_positive_jitter_wake_ms(
            base_ts, rng_fixed_low, min_jitter_ms=60_000, max_jitter_ms=600_000
        )
        == base_ts + 60_000
    )
    assert (
        time_utils.sample_positive_jitter_wake_ms(
            base_ts, rng_fixed_high, min_jitter_ms=60_000, max_jitter_ms=600_000
        )
        == base_ts + 600_000
    )
    assert (
        time_utils.sample_positive_jitter_wake_ms(
            base_ts, None, min_jitter_ms=60_000, max_jitter_ms=60_000
        )
        == base_ts + 60_000
    )


def test_parse_duration_seconds_detail_supports_days_precision_and_ocr_digits() -> None:
    # Days + Chinese units with precision flag
    assert time_utils.parse_duration_seconds_detail("5天", allow_days=True) == (5 * 86400, False)
    assert time_utils.parse_duration_seconds_detail("3天10小时", allow_days=True) == (
        3 * 86400 + 10 * 3600,
        False,
    )
    assert time_utils.parse_duration_seconds_detail("9小时15分") == (9 * 3600 + 15 * 60, False)
    assert time_utils.parse_duration_seconds_detail("1分20秒") == (80, True)
    assert time_utils.parse_duration_seconds_detail("00:05:30") == (330, True)
    assert time_utils.parse_duration_seconds_detail("05:30") == (330, True)
    # OCR O/o tolerance & dot separator
    assert time_utils.parse_duration_seconds_detail(
        "O1:02:O3", allow_ocr_letter_digits=True, allow_cn_units=False
    ) == (3723, True)
    assert time_utils.parse_duration_seconds_detail(
        "00.10:24", allow_dot_sep=True, allow_cn_units=False
    ) == (624, True)
    assert time_utils.parse_duration_seconds_detail(
        "25:00:00", allow_cn_units=False, max_hours=24
    ) == (None, True)
    assert time_utils.parse_duration_seconds_detail("无关文本") == (None, True)


def test_second_half_hour_alignment_and_predicate() -> None:
    before_half = _ts_ms(2026, 12, 27, 10, 12, 34)
    half = _ts_ms(2026, 12, 27, 10, 30, 0)
    after_half = _ts_ms(2026, 12, 27, 10, 45, 0)

    assert time_utils.is_in_second_half_hour(before_half) is False
    assert time_utils.align_to_second_half_hour_ms(before_half) == half
    assert time_utils.is_in_second_half_hour(half) is True
    assert time_utils.align_to_second_half_hour_ms(after_half) == after_half


def test_parse_duration_seconds_and_format_duration_hhmmss() -> None:
    assert time_utils.parse_duration_seconds_optional("00:00") == 0
    assert time_utils.parse_duration_seconds_optional("01:02:03") == 3723
    assert time_utils.parse_duration_seconds_optional("00:10 24") == 624
    assert time_utils.parse_duration_seconds_optional("02 28:20") == 2 * 3600 + 28 * 60 + 20
    assert time_utils.parse_duration_seconds_optional("1小时30分15秒") == 5415
    assert time_utils.parse_duration_seconds_optional("12分钟") == 720
    assert time_utils.parse_duration_seconds_optional("无时长文本") is None
    assert time_utils.parse_duration_seconds("无时长文本") == 0

    assert time_utils.format_duration_hhmmss(3723) == "01:02:03"
    assert time_utils.format_duration_hhmmss(0) == "--"
    assert time_utils.format_duration_hhmmss(None) == "--"


def test_parse_hhmm_to_minutes_and_named_counts() -> None:
    assert time_utils.parse_hhmm_to_minutes("08:30") == 510
    assert time_utils.parse_hhmm_to_minutes("24:00", allow_24=False) is None
    assert time_utils.parse_hhmm_to_minutes("24:00", allow_24=True) == 1440
    assert time_utils.parse_hhmm_to_minutes("25:00", allow_24=True) is None

    lines = [
        OcrLine(text="面包 x3", confidence=0.9, bbox=(0, 0, 10, 10)),
        OcrLine(text="面包 ×2", confidence=0.9, bbox=(0, 10, 10, 20)),
        OcrLine(text="木板: 14/50", confidence=0.9, bbox=(0, 20, 10, 30)),
        OcrLine(text="库存: 99", confidence=0.9, bbox=(0, 30, 10, 40)),
        OcrLine(text="玉米 7/20", confidence=0.9, bbox=(0, 40, 10, 50)),
    ]
    assert time_utils.parse_named_counts(lines) == {"面包": 5, "木板": 14, "玉米": 7}


def test_live_now_ms_prefers_platform_clock_over_ctx_fallback() -> None:
    ctx_with_ports = SimpleNamespace(
        ports=SimpleNamespace(clock=SimpleNamespace(now_ms=lambda: 987_654)),
        now_ms=lambda: 111_111,
    )
    assert time_utils.live_now_ms(ctx_with_ports) == 987_654

    ctx_no_ports = SimpleNamespace(ports=None, now_ms=lambda: 222_222)
    assert time_utils.live_now_ms(ctx_no_ports) == 222_222


# ---------------------------------------------------------------------------
# vision_io seams
# ---------------------------------------------------------------------------


def _make_ctx(
    *,
    interrupt: str | None = None,
    preempt: bool = False,
    settle_s: float = 0.2,
) -> SimpleNamespace:
    clock = MagicMock()
    clock.is_virtual = True

    def _sleep_interruptible(duration_s: float, *, interrupt_check, slice_s: float = 0.05) -> None:
        sig = interrupt_check()
        if sig is not None:
            raise OperationInterruptedError(sig, signal_kind=sig)

    clock.sleep_interruptible.side_effect = _sleep_interruptible

    input_driver = MagicMock()
    window = MagicMock()
    vision = SimpleNamespace(
        ocr_backend=None,
        get_frame_ocr_cache=None,
        ocr_roi=MagicMock(
            return_value=[OcrLine(text="hello", confidence=0.95, bbox=(10, 20, 50, 40))]
        ),
        check_clean_hud=MagicMock(return_value=SimpleNamespace(is_clean_hud=True)),
        match_ui_anchor=MagicMock(return_value=SimpleNamespace(matched=True)),
    )

    ports = SimpleNamespace(
        clock=clock,
        input_driver=input_driver,
        window=window,
        vision=vision,
    )
    safety = SimpleNamespace(check_interrupt=lambda: interrupt)
    return SimpleNamespace(
        ports=ports,
        safety=safety,
        tuning=SimpleNamespace(post_click_settle_s=settle_s),
        post_click_settle_s=settle_s,
        dry_run=False,
        daily_ledger={},
        should_preempt=lambda: preempt,
    )


def test_require_ports_and_hard_interrupt_propagation() -> None:
    with pytest.raises(RuntimeError):
        vision_io.require_ports(SimpleNamespace(ports=None))  # type: ignore[arg-type]

    ctx = _make_ctx(interrupt="user_mouse_activity")
    with pytest.raises(OperationInterruptedError) as exc_info:
        vision_io.raise_if_interrupted(ctx)  # type: ignore[arg-type]
    assert exc_info.value.signal_kind == "user_mouse_activity"


def test_sleep_preemptible_distinguishes_soft_preempt_from_hard_interrupt() -> None:
    ctx_preempt = _make_ctx(preempt=True)
    assert vision_io.sleep_preemptible(ctx_preempt, 0.5) is True  # type: ignore[arg-type]

    ctx_hard = _make_ctx(interrupt="manual_pause", preempt=True)
    with pytest.raises(OperationInterruptedError) as exc_info:
        vision_io.sleep_preemptible(ctx_hard, 0.5)  # type: ignore[arg-type]
    assert exc_info.value.signal_kind == "manual_pause"

    ctx_normal = _make_ctx(interrupt=None, preempt=False)
    assert vision_io.sleep_preemptible(ctx_normal, 0.1) is False  # type: ignore[arg-type]


def test_safe_click_and_post_click_settle_scale() -> None:
    ctx = _make_ctx(settle_s=0.2)
    assert vision_io.post_click_settle_s(ctx) == pytest.approx(0.2)  # type: ignore[arg-type]
    assert vision_io.post_click_settle_s(
        ctx, scale=vision_io.WORLD_POST_CLICK_SETTLE_SCALE  # type: ignore[arg-type]
    ) == pytest.approx(0.1)

    vision_io.safe_click_pt(
        ctx,  # type: ignore[arg-type]
        (100.0, 200.0),
        label="test:click",
        settle_scale=vision_io.WORLD_POST_CLICK_SETTLE_SCALE,
    )
    ctx.ports.input_driver.click.assert_called_once_with(
        100.0, 200.0, safe_radius_px=None, label="test:click"
    )
    assert ctx.ports.clock.sleep_interruptible.call_args.args[0] == pytest.approx(0.1)


def test_ocr_roi_caches_per_frame_and_ocr_lines_abs_offsets_bbox() -> None:
    ctx = _make_ctx()
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    frame = CapturedFrame(frame_bgr=img, timestamp_s=1.0, frame_id="f1")

    first = vision_io.ocr_roi(ctx, frame, (10, 20, 80, 90), roi_name="box")  # type: ignore[arg-type]
    second = vision_io.ocr_roi(ctx, frame, (10, 20, 80, 90), roi_name="box")  # type: ignore[arg-type]
    assert len(first) == 1 and first[0].text == "hello"
    assert len(second) == 1
    assert ctx.ports.vision.ocr_roi.call_count == 1

    abs_lines = vision_io.ocr_lines_abs(
        ctx, frame, (100, 200, 300, 400), roi_name="world_roi"  # type: ignore[arg-type]
    )
    assert len(abs_lines) == 1
    assert abs_lines[0].bbox == (110, 220, 150, 240)
    assert abs_lines[0].center == (130.0, 230.0)
    assert abs_lines[0].compact == "hello"
    assert isinstance(abs_lines[0], vision_io.WorldOcrLine)


def test_crop_roi_clamps_bounds_and_frame_mad_handles_mismatch() -> None:
    img = np.full((50, 60, 3), 10, dtype=np.uint8)
    cropped = vision_io.crop_roi(img, (-5, -5, 100, 20))
    assert cropped.shape == (20, 60, 3)

    img2 = np.full((50, 60, 3), 25, dtype=np.uint8)
    assert vision_io.frame_mad(img, img2) == pytest.approx(15.0)
    assert vision_io.frame_mad(img, np.zeros((10, 10, 3), dtype=np.uint8)) == 255.0


def test_is_point_clear_of_forbidden_zones_and_persist_template_gate(tmp_path: Path) -> None:
    # Top diamond bar (300..520, 145..235) is forbidden; safe blank area (447, 1000) is clear
    assert vision_io.is_point_clear_of_forbidden_zones(410.0, 190.0) is False
    assert vision_io.is_point_clear_of_forbidden_zones(447.0, 1000.0) is True

    ctx = _make_ctx()
    isolated_store = SimpleNamespace(override_dir=tmp_path / "isolated")
    assert vision_io.should_persist_learned_item_template(ctx, isolated_store) is True  # type: ignore[arg-type]
    ctx.dry_run = True
    assert vision_io.should_persist_learned_item_template(ctx, isolated_store) is False  # type: ignore[arg-type]


def test_sync_runtime_state_to_ctx_copies_payload_into_single_context() -> None:
    ctx = SimpleNamespace(runtime_state={"old": 1})
    payload = {"cooldowns": {"island.farm:nextWakeAt": 12345}}
    vision_io.sync_runtime_state_to_ctx(ctx, payload)  # type: ignore[arg-type]
    assert ctx.runtime_state == payload
    assert ctx.runtime_state is not payload
