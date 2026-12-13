"""公共接缝测试（Ticket #35 Slice 2）：脱敏异常现场截图裁剪打码、三重 LRU 淘汰、受限预览路由联动与 7 天滚动 JSONL 轨迹。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import httpx
import numpy as np
import pytest

from backend.app import create_app

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int = 12, minute: int = 0, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


@pytest.mark.asyncio
async def test_sanitized_snapshot_crops_sidebar_and_title_masks_sensitive_regions_and_serves_via_http(
    tmp_path: Path,
) -> None:
    """异常截图须裁剪为 9:16 游戏画布、不可逆打码顶栏头像/昵称/钻石栏，并可直接通过 #32 受限预览路由读取。"""
    from backend.vision.artifacts import DEFAULT_REDACTION_COLOR_BGR, SanitizedSnapshotStore
    from backend.vision.calibration import REF_CANVAS_H, REF_CANVAS_W, REF_SIDEBAR_W, REF_TITLE_H, REF_WIN_H, REF_WIN_W
    from backend.vision.testing import VirtualClock

    # 构造展开左侧福利边栏的 1722×1674 原始截图：左侧边栏涂红、游戏画布涂浅蓝，
    # 在顶栏头像/昵称区与钻石栏画高对比隐私色块，在中部画布画可识别的业务特征色块
    raw_expanded = np.full((REF_WIN_H, REF_WIN_W + REF_SIDEBAR_W, 3), (30, 30, 220), dtype=np.uint8)
    raw_expanded[:, REF_SIDEBAR_W:] = (180, 150, 90)
    # 顶栏头像/昵称区 (ref: x=40..280, y=100..210)
    raw_expanded[100:210, REF_SIDEBAR_W + 40 : REF_SIDEBAR_W + 280] = (10, 240, 250)
    # 顶栏钻石区 (ref: x=330..500, y=155..220)
    raw_expanded[155:220, REF_SIDEBAR_W + 330 : REF_SIDEBAR_W + 500] = (255, 40, 240)
    # 业务画面中心保留区 (ref: x=380..520, y=800..950)
    raw_expanded[800:950, REF_SIDEBAR_W + 380 : REF_SIDEBAR_W + 520] = (45, 210, 60)
    raw_copy = raw_expanded.copy()

    clock = VirtualClock(start_wall_ms=_ts_ms(2026, 12, 13, 14, 30, 0))
    artifacts_dir = tmp_path / "data" / "runtime-artifacts"
    snap_store = SanitizedSnapshotStore(artifacts_root=artifacts_dir, clock=clock)

    assert snap_store.max_age_days == 7
    assert snap_store.max_files == 100
    assert snap_store.max_total_bytes == 200 * 1024 * 1024

    saved = snap_store.save_snapshot(
        account_id=7,
        frame_bgr=raw_expanded,
        fault_code="UNKNOWN_BLOCKING_MODAL",
        stage="hud_gate",
    )

    # 原始输入帧不可被原地污染
    assert np.array_equal(raw_expanded, raw_copy)

    # 文件落盘至 snapshots/{account_id}/{filename}，返回安全相对文件名
    assert "/" not in saved.filename and "\\" not in saved.filename
    assert saved.filename.endswith(".png")
    assert saved.file_path == artifacts_dir / "snapshots" / "7" / saved.filename
    assert saved.file_path.is_file()
    assert saved.width == REF_CANVAS_W
    assert saved.height == REF_CANVAS_H

    # 解码落盘图像验证裁剪尺寸、不可逆纯色打码以及非敏感业务区完好保留
    decoded = cv2.imread(str(saved.file_path), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (REF_CANVAS_H, REF_CANVAS_W, 3)

    # 头像/昵称区与钻石栏像素全部被不可逆替换为纯色打码，零原始像素残余
    avatar_patch = decoded[100 - REF_TITLE_H : 210 - REF_TITLE_H, 40:280]
    diamond_patch = decoded[155 - REF_TITLE_H : 220 - REF_TITLE_H, 330:500]
    assert np.all(avatar_patch == np.array(DEFAULT_REDACTION_COLOR_BGR, dtype=np.uint8))
    assert np.all(diamond_patch == np.array(DEFAULT_REDACTION_COLOR_BGR, dtype=np.uint8))

    # 业务中心区完好保留
    gameplay_patch = decoded[800 - REF_TITLE_H : 950 - REF_TITLE_H, 380:520]
    assert np.all(gameplay_patch == np.array((45, 210, 60), dtype=np.uint8))

    # 端到端通过 #32 受限脱敏截图 HTTP 路由读取验证契约 100% 一致
    app = create_app(db_path=tmp_path / "data" / "console.db", runtime_artifacts_dir=artifacts_dir)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.get(f"/api/runtime-artifacts/snapshots/7/{saved.filename}")
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("image/png")
            assert resp.content == saved.file_path.read_bytes()


def test_sanitized_snapshot_store_enforces_count_size_and_age_lru_eviction(tmp_path: Path) -> None:
    """异常截图存储须严格执行 100 张数量上限、总大小上限与 7 天过期三重 LRU 淘汰。"""
    from backend.vision.artifacts import SanitizedSnapshotStore
    from backend.vision.calibration import REF_WIN_H, REF_WIN_W
    from backend.vision.testing import VirtualClock

    base_frame = np.full((REF_WIN_H, REF_WIN_W, 3), (120, 140, 160), dtype=np.uint8)
    clock = VirtualClock(start_wall_ms=_ts_ms(2026, 12, 1, 10, 0, 0))

    # 1. 数量上限（默认 100 张）：连续写入 103 张，仅保留最新 100 张
    store_count = SanitizedSnapshotStore(artifacts_root=tmp_path / "count_test", clock=clock)
    saved_names: list[str] = []
    for idx in range(103):
        clock.advance(1.0)
        res = store_count.save_snapshot(1, base_frame, fault_code=f"f{idx}", stage="gate")
        saved_names.append(res.filename)

    remaining = sorted(p.name for p in (tmp_path / "count_test" / "snapshots" / "1").glob("*.png"))
    assert len(remaining) == 100
    assert saved_names[0] not in remaining
    assert saved_names[1] not in remaining
    assert saved_names[2] not in remaining
    assert saved_names[-1] in remaining

    # 2. 过期上限（7 天）：推进 8 天后写入 1 张新图，8 天前的旧图全部淘汰
    clock.advance(8 * 86400.0)
    fresh = store_count.save_snapshot(1, base_frame, fault_code="fresh", stage="gate")
    remaining_after_age = [
        p.name for p in (tmp_path / "count_test" / "snapshots" / "1").glob("*.png")
    ]
    assert remaining_after_age == [fresh.filename]

    # 3. 总大小上限（LRU）：构造带噪点较大 PNG，设置严格总字节上限，确认最旧文件被按序淘汰
    rng = np.random.default_rng(7)
    noisy_frame = rng.integers(0, 255, size=(REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    store_size = SanitizedSnapshotStore(
        artifacts_root=tmp_path / "size_test",
        clock=clock,
        max_total_bytes=120_000,  # 验证字节 LRU 淘汰机制（单张噪声 PNG > 100KB 或多张总和超限）
    )
    # 先用一张低熵图测单张字节，再动态设置 2.5 张容量
    low_entropy = np.zeros((REF_WIN_H, REF_WIN_W, 3), dtype=np.uint8)
    for row in range(0, REF_WIN_H, 20):
        low_entropy[row : row + 5, :] = (row % 255, 80, 160)
    probe = store_size.save_snapshot(2, low_entropy, fault_code="probe", stage="gate")
    single_size = probe.size_bytes
    assert single_size > 0

    store_budget = SanitizedSnapshotStore(
        artifacts_root=tmp_path / "budget_test",
        clock=clock,
        max_total_bytes=int(single_size * 2.5),
    )
    budget_names: list[str] = []
    for idx in range(5):
        clock.advance(2.0)
        res = store_budget.save_snapshot(2, low_entropy, fault_code=f"b{idx}", stage="gate")
        budget_names.append(res.filename)

    budget_files = list((tmp_path / "budget_test" / "snapshots" / "2").glob("*.png"))
    total_bytes = sum(p.stat().st_size for p in budget_files)
    assert total_bytes <= int(single_size * 2.5)
    assert len(budget_files) == 2
    assert {p.name for p in budget_files} == {budget_names[-2], budget_names[-1]}


def test_rolling_jsonl_trajectory_writes_daily_files_and_prunes_beyond_seven_days(
    tmp_path: Path,
) -> None:
    """7 天滚动 JSONL 轨迹按 Asia/Shanghai 日期落盘并自动清理超期日志，绝不污染 SQLite Web 事件流。"""
    from backend.vision.artifacts import RollingJsonlTrajectoryLogger
    from backend.vision.testing import VirtualClock

    clock = VirtualClock(start_wall_ms=_ts_ms(2026, 12, 1, 23, 50, 0))
    logger = RollingJsonlTrajectoryLogger(artifacts_root=tmp_path / "artifacts", clock=clock)

    # 连续 9 天每天记录 1 条细粒度轨迹
    for day_offset in range(9):
        logger.record_step(
            account_id=3,
            epoch="ep-3-1",
            stage="hud_gate",
            action=f"step_{day_offset}",
            outcome="ok",
            detail=f"day {day_offset}",
            meta={"idx": day_offset},
        )
        if day_offset < 8:
            clock.advance(86400.0)

    traj_dir = tmp_path / "artifacts" / "trajectories" / "3"
    jsonl_files = sorted(p.name for p in traj_dir.glob("*.jsonl"))
    # 第 9 天为 2026-12-09，保留最近 7 天（2026-12-03 .. 2026-12-09），12-01 与 12-02 已被自动清理
    assert jsonl_files == [
        "2026-12-03.jsonl",
        "2026-12-04.jsonl",
        "2026-12-05.jsonl",
        "2026-12-06.jsonl",
        "2026-12-07.jsonl",
        "2026-12-08.jsonl",
        "2026-12-09.jsonl",
    ]

    latest_lines = (traj_dir / "2026-12-09.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(latest_lines) == 1
    payload = json.loads(latest_lines[0])
    assert payload["accountId"] == 3
    assert payload["epoch"] == "ep-3-1"
    assert payload["stage"] == "hud_gate"
    assert payload["action"] == "step_8"
    assert payload["outcome"] == "ok"
    assert payload["dayKey"] == "2026-12-09"
    assert payload["meta"] == {"idx": 8}
