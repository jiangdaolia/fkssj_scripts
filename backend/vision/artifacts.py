"""异常现场脱敏截图存储（裁剪 + 不可逆打码 + 7 天 / 100 张 / 200 MB 三重 LRU）与 7 天滚动 JSONL 轨迹（ADR-0006 / ADR-0007）。

严格对齐 #32 受限只读截图预览契约：
- 目录：<runtime_artifacts_dir>/snapshots/<account_id>/<safe_filename>
- 文件名：纯 ASCII 安全字符（^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\\.(png|webp|jpg|jpeg)$）
- 轨迹目录：<runtime_artifacts_dir>/trajectories/<account_id>/YYYY-MM-DD.jsonl（Asia/Shanghai 跨日滚动）
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from backend.vision.calibration import (
    REF_TITLE_H,
    REF_WIN_H,
    REF_WIN_W,
    Rect,
    normalize_to_ref_frame,
)
from backend.vision.ports import RuntimeClock

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

DEFAULT_REDACTION_COLOR_BGR: tuple[int, int, int] = (24, 28, 36)

# 基准 894×1674 坐标系下的玩家敏感隐私打码区域（头像/昵称/VIP 等级 + 顶部钻石/货币栏）
DEFAULT_REDACTION_RECTS_REF: tuple[Rect, ...] = (
    Rect(0, REF_TITLE_H, 340, 245),  # 顶栏左侧玩家头像、指挥官昵称与等级
    Rect(300, 145, 560, 240),  # 顶栏钻石与金币敏感余额栏
)

_SLUG_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_SAFE_EXTS: frozenset[str] = frozenset({"png", "webp", "jpg", "jpeg"})
_DAILY_JSONL_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})\.jsonl$")

DEFAULT_SNAPSHOT_MAX_AGE_DAYS = 7
DEFAULT_SNAPSHOT_MAX_FILES = 100
DEFAULT_SNAPSHOT_MAX_TOTAL_BYTES = 200 * 1024 * 1024  # 200 MB
DEFAULT_TRAJECTORY_RETENTION_DAYS = 7


@dataclass(frozen=True)
class SavedSnapshot:
    """脱敏异常现场截图落盘回执。"""

    account_id: int
    filename: str
    file_path: Path
    size_bytes: int
    width: int
    height: int
    created_at_ms: int
    evicted_files: tuple[str, ...] = ()


def sanitize_frame_for_snapshot(
    frame_bgr: np.ndarray,
    *,
    redaction_rects: Sequence[Rect] = DEFAULT_REDACTION_RECTS_REF,
    crop_title_bar: bool = True,
    mask_color_bgr: tuple[int, int, int] = DEFAULT_REDACTION_COLOR_BGR,
) -> np.ndarray:
    """裁剪为标准游戏窗口画布并对顶栏头像/昵称/钻石栏执行不可逆纯色打码（不修改原帧）。"""
    norm_ref, _ = normalize_to_ref_frame(frame_bgr)
    sanitized = norm_ref.copy()

    color_arr = np.array(mask_color_bgr, dtype=np.uint8)
    for rect in redaction_rects:
        sanitized[rect.y1 : rect.y2, rect.x1 : rect.x2] = color_arr

    if crop_title_bar:
        return sanitized[REF_TITLE_H:REF_WIN_H, 0:REF_WIN_W].copy()
    return sanitized


def _sanitize_slug(raw: str, *, fallback: str = "fault", max_len: int = 40) -> str:
    cleaned = _SLUG_SANITIZE_RE.sub("_", str(raw or "").strip().lower()).strip("_-")
    if not cleaned:
        return fallback
    return cleaned[:max_len]


class SanitizedSnapshotStore:
    """按角色分目录存盘脱敏异常截图，并执行 7 天 / 100 张 / 200 MB 三重 LRU 淘汰。"""

    def __init__(
        self,
        *,
        artifacts_root: Path | str,
        clock: RuntimeClock | None = None,
        max_age_days: int = DEFAULT_SNAPSHOT_MAX_AGE_DAYS,
        max_files: int = DEFAULT_SNAPSHOT_MAX_FILES,
        max_total_bytes: int = DEFAULT_SNAPSHOT_MAX_TOTAL_BYTES,
        redaction_rects: Sequence[Rect] = DEFAULT_REDACTION_RECTS_REF,
    ) -> None:
        if max_age_days < 1:
            raise ValueError(f"max_age_days must be >= 1, got {max_age_days}")
        if max_files < 1:
            raise ValueError(f"max_files must be >= 1, got {max_files}")
        if max_total_bytes < 1:
            raise ValueError(f"max_total_bytes must be >= 1, got {max_total_bytes}")

        self.artifacts_root = Path(artifacts_root)
        self.snapshots_root = self.artifacts_root / "snapshots"
        self._clock = clock
        self.max_age_days = int(max_age_days)
        self.max_files = int(max_files)
        self.max_total_bytes = int(max_total_bytes)
        self.redaction_rects = tuple(redaction_rects)
        self._seq: int = 0

    def _now_ms(self, now_ms: int | None = None) -> int:
        if now_ms is not None:
            return int(now_ms)
        if self._clock is not None:
            return int(self._clock.now_ms())
        return int(time.time() * 1000)

    def account_dir(self, account_id: int) -> Path:
        if account_id <= 0:
            raise ValueError(f"account_id must be > 0, got {account_id}")
        return self.snapshots_root / str(account_id)

    def save_snapshot(
        self,
        account_id: int,
        frame_bgr: np.ndarray,
        *,
        fault_code: str = "fault",
        stage: str = "runtime",
        now_ms: int | None = None,
        ext: str = "png",
        crop_title_bar: bool = True,
    ) -> SavedSnapshot:
        """脱敏裁剪、安全命名落盘并执行三重 LRU 淘汰，返回可用于受限预览路由的相对文件名。"""
        ts_ms = self._now_ms(now_ms)
        clean_ext = str(ext or "png").strip().lower().lstrip(".")
        if clean_ext not in _SAFE_EXTS:
            raise ValueError(f"Unsupported snapshot extension: {ext!r}")

        sanitized = sanitize_frame_for_snapshot(
            frame_bgr,
            redaction_rects=self.redaction_rects,
            crop_title_bar=crop_title_bar,
        )
        ok, encoded = cv2.imencode(f".{clean_ext}", sanitized)
        if not ok or encoded is None:
            raise RuntimeError(f"Failed to encode sanitized snapshot as .{clean_ext}")
        raw_bytes = encoded.tobytes()

        self._seq += 1
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
        stage_slug = _sanitize_slug(stage, fallback="stage", max_len=24)
        code_slug = _sanitize_slug(fault_code, fallback="fault", max_len=36)
        filename = (
            f"{dt.strftime('%Y%m%d-%H%M%S')}-{self._seq % 1000:03d}"
            f"-{stage_slug}-{code_slug}.{clean_ext}"
        )

        acc_dir = self.account_dir(account_id)
        acc_dir.mkdir(parents=True, exist_ok=True)
        file_path = acc_dir / filename
        file_path.write_bytes(raw_bytes)

        ts_sec = ts_ms / 1000.0
        os.utime(file_path, (ts_sec, ts_sec))

        evicted = self.enforce_retention(
            account_id,
            now_ms=ts_ms,
            protected_filename=filename,
        )
        return SavedSnapshot(
            account_id=account_id,
            filename=filename,
            file_path=file_path,
            size_bytes=len(raw_bytes),
            width=int(sanitized.shape[1]),
            height=int(sanitized.shape[0]),
            created_at_ms=ts_ms,
            evicted_files=tuple(evicted),
        )

    def enforce_retention(
        self,
        account_id: int,
        *,
        now_ms: int | None = None,
        protected_filename: str | None = None,
    ) -> list[str]:
        """按 7 天过期 -> 100 张数量上限 -> 200 MB 总大小上限依次执行 LRU 淘汰。"""
        acc_dir = self.account_dir(account_id)
        if not acc_dir.is_dir():
            return []

        ts_sec = self._now_ms(now_ms) / 1000.0
        cutoff_sec = ts_sec - self.max_age_days * 86400.0

        entries: list[tuple[float, str, int, Path]] = []
        for path in acc_dir.iterdir():
            if not path.is_file():
                continue
            if path.suffix.lower().lstrip(".") not in _SAFE_EXTS:
                continue
            stat = path.stat()
            entries.append((stat.st_mtime, path.name, stat.st_size, path))

        # 按最旧优先排序（mtime 升序，同秒按文件名升序）
        entries.sort(key=lambda item: (item[0], item[1]))

        evicted: list[str] = []
        kept: list[tuple[float, str, int, Path]] = []

        # 1. 淘汰超过 max_age_days 的过期文件
        for item in entries:
            mtime, name, size, path = item
            if mtime < cutoff_sec and name != protected_filename:
                path.unlink(missing_ok=True)
                evicted.append(name)
            else:
                kept.append(item)

        # 2. 超过 max_files 数量上限时从最旧文件开始淘汰
        while len(kept) > self.max_files:
            victim_idx = next(
                (i for i, it in enumerate(kept) if it[1] != protected_filename),
                0,
            )
            _, name, _, path = kept.pop(victim_idx)
            path.unlink(missing_ok=True)
            evicted.append(name)

        # 3. 超过 max_total_bytes 总大小上限时从最旧文件开始淘汰
        total_bytes = sum(it[2] for it in kept)
        while total_bytes > self.max_total_bytes and len(kept) > 1:
            victim_idx = next(
                (i for i, it in enumerate(kept) if it[1] != protected_filename),
                0,
            )
            _, name, size, path = kept.pop(victim_idx)
            path.unlink(missing_ok=True)
            evicted.append(name)
            total_bytes -= size

        return evicted


class RollingJsonlTrajectoryLogger:
    """本地 7 天滚动细粒度单步 JSONL 轨迹日志（按 Asia/Shanghai 日期切分并自动清理过期文件）。"""

    def __init__(
        self,
        *,
        artifacts_root: Path | str,
        clock: RuntimeClock | None = None,
        retention_days: int = DEFAULT_TRAJECTORY_RETENTION_DAYS,
    ) -> None:
        if retention_days < 1:
            raise ValueError(f"retention_days must be >= 1, got {retention_days}")
        self.artifacts_root = Path(artifacts_root)
        self.trajectories_root = self.artifacts_root / "trajectories"
        self._clock = clock
        self.retention_days = int(retention_days)

    def _now_ms(self, now_ms: int | None = None) -> int:
        if now_ms is not None:
            return int(now_ms)
        if self._clock is not None:
            return int(self._clock.now_ms())
        return int(time.time() * 1000)

    def account_dir(self, account_id: int) -> Path:
        if account_id <= 0:
            raise ValueError(f"account_id must be > 0, got {account_id}")
        return self.trajectories_root / str(account_id)

    def record_step(
        self,
        *,
        account_id: int,
        epoch: str,
        stage: str,
        action: str,
        outcome: str,
        detail: str = "",
        meta: Mapping[str, Any] | None = None,
        now_ms: int | None = None,
    ) -> Path:
        """向当日 YYYY-MM-DD.jsonl 追加一条结构化单步执行轨迹，并顺带清理超期日志。"""
        ts_ms = self._now_ms(now_ms)
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ)
        day_key = dt.strftime("%Y-%m-%d")

        acc_dir = self.account_dir(account_id)
        acc_dir.mkdir(parents=True, exist_ok=True)
        log_path = acc_dir / f"{day_key}.jsonl"

        record = {
            "ts": ts_ms,
            "isoTime": dt.isoformat(timespec="milliseconds"),
            "dayKey": day_key,
            "accountId": int(account_id),
            "epoch": str(epoch),
            "stage": str(stage),
            "action": str(action),
            "outcome": str(outcome),
            "detail": str(detail),
            "meta": dict(meta) if meta else {},
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with log_path.open("a", encoding="utf-8") as fp:
            fp.write(line)

        self.prune_expired(account_id, now_ms=ts_ms)
        return log_path

    def prune_expired(
        self,
        account_id: int,
        *,
        now_ms: int | None = None,
    ) -> list[Path]:
        """删除超过 retention_days（默认 7 天）的历史每日 JSONL 文件。"""
        acc_dir = self.account_dir(account_id)
        if not acc_dir.is_dir():
            return []

        ts_ms = self._now_ms(now_ms)
        today = datetime.fromtimestamp(ts_ms / 1000.0, tz=SHANGHAI_TZ).date()

        removed: list[Path] = []
        for path in sorted(acc_dir.iterdir()):
            if not path.is_file():
                continue
            m = _DAILY_JSONL_RE.match(path.name)
            if not m:
                continue
            try:
                file_date = date.fromisoformat(m.group(1))
            except ValueError:
                continue
            if (today - file_date).days >= self.retention_days:
                path.unlink(missing_ok=True)
                removed.append(path)
        return removed


class JsonlContextClickAuditLog:
    """强上下文证明越过 Layer B/C 禁区点击的单文件 JSONL 轨迹审计日志（ADR-0013，逐行追加）。"""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def record_context_click(self, record: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(dict(record), ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as fp:
            fp.write(line)


class TrajectoryContextClickAuditSink:
    """将强上下文证明点击审计并入账号 7 天滚动 JSONL 轨迹（`stage=safety.context_proof`）。"""

    def __init__(
        self,
        logger: RollingJsonlTrajectoryLogger,
        *,
        account_id: int,
        epoch: str,
        stage: str = "safety.context_proof",
    ) -> None:
        self.logger = logger
        self.account_id = int(account_id)
        self.epoch = str(epoch)
        self.stage = str(stage)

    def record_context_click(self, record: Mapping[str, Any]) -> None:
        payload = dict(record)
        self.logger.record_step(
            account_id=self.account_id,
            epoch=self.epoch,
            stage=self.stage,
            action=f"context_click:{payload.get('context_kind', 'unknown')}",
            outcome="clicked",
            detail=f"exempted={','.join(payload.get('exempted_zones') or []) or '-'}",
            meta=payload,
        )
