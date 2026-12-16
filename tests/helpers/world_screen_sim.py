"""世界玩法共享底座离线测试夹具（Issue #104）：点击驱动的屏幕状态机 + `TaskExecutionContext` 装配。

`ClickDrivenScreen` 继承离线帧序列会话：每次截帧前把输入驱动新记录的点击按「当前帧 + 点击落点矩形 → 下一帧」
转移表推进状态，未命中任何转移的点击保持原画面（等价于实机点击无效果）。测试因此只描述界面拓扑，
与被测代码截帧次数解耦。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from backend.engine.core.context import TaskExecutionContext
from backend.engine.safety_runtime import SafetyRuntime
from backend.vision.ports import CapturedFrame, ContextClickAuditSink
from backend.vision.testing import (
    FrameSequenceWindowSession,
    OfflinePlatformBundle,
    RecordingInputDriver,
    build_offline_platform_ports,
)

Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class Transition:
    """在 `source` 帧上点击落入 `rect`（含边界）时切换到 `target` 帧。"""

    source: str
    rect: Rect
    target: str


def around(x: float, y: float, r: float = 20.0) -> Rect:
    return (x - r, y - r, x + r, y + r)


class ClickDrivenScreen(FrameSequenceWindowSession):
    def __init__(
        self,
        frames: Mapping[str, np.ndarray],
        *,
        start: str,
        transitions: Sequence[Transition],
        raw_input: RecordingInputDriver,
        clock: object | None = None,
    ) -> None:
        super().__init__([(start, frames[start])], clock=clock)  # type: ignore[arg-type]
        self._images = dict(frames)
        self._current = start
        self._transitions = tuple(transitions)
        self._raw_input = raw_input
        self._consumed = 0
        self.visited: list[str] = [start]

    @property
    def current(self) -> str:
        return self._current

    def jump_to(self, frame_id: str) -> None:
        self._current = frame_id
        self.visited.append(frame_id)

    def _advance(self) -> None:
        clicks = self._raw_input.clicks
        for click in clicks[self._consumed :]:
            for tr in self._transitions:
                x1, y1, x2, y2 = tr.rect
                if tr.source == self._current and x1 <= click.x <= x2 and y1 <= click.y <= y2:
                    self.jump_to(tr.target)
                    break
        self._consumed = len(clicks)

    def _pop_next_frame(self) -> CapturedFrame | None:
        self._advance()
        base = self._coerce((self._current, self._images[self._current]), 0)
        return base


@dataclass
class WorldTestRig:
    bundle: OfflinePlatformBundle
    ctx: TaskExecutionContext
    safety: SafetyRuntime
    screen: ClickDrivenScreen | None = None
    labels: list[str] = field(default_factory=list)

    @property
    def clicks(self) -> list[tuple[float, float]]:
        return [(c.x, c.y) for c in self.bundle.raw_input.clicks]


def build_world_rig(
    *,
    frames: Mapping[str, np.ndarray],
    start: str,
    transitions: Sequence[Transition] = (),
    desired_config: Mapping[str, object] | None = None,
    epoch: str = "world-test",
    ocr_entries: Mapping[tuple[str, str], Sequence[object]] | None = None,
    register_fixture_ocr: bool = False,
    context_audit_sink: ContextClickAuditSink | None = None,
) -> WorldTestRig:
    bundle = build_offline_platform_ports(
        frames=[(start, frames[start])], jitter_scale=0.0, context_audit_sink=context_audit_sink
    )
    if register_fixture_ocr:
        from tests.helpers.world_radar_fixtures import register_recorded_ocr

        register_recorded_ocr(bundle.ocr)
    for (fid, roi_name), lines in (ocr_entries or {}).items():
        bundle.ocr.register(fid, roi_name, list(lines))  # type: ignore[arg-type]
    screen = ClickDrivenScreen(
        frames, start=start, transitions=transitions, raw_input=bundle.raw_input, clock=bundle.clock
    )
    bundle.window = screen
    bundle.ports.window = screen
    safety = SafetyRuntime(ports=bundle.ports, account_id=1, epoch=epoch, account_name="世界底座测试")
    ctx = TaskExecutionContext.standalone(
        account_id=1,
        epoch=epoch,
        desired_config=dict(desired_config or {}),
        ports=bundle.ports,
        safety=safety,
        clock_fn=lambda: int(bundle.clock.now_ms()),
    )
    return WorldTestRig(bundle=bundle, ctx=ctx, safety=safety, screen=screen)


__all__ = ["ClickDrivenScreen", "Transition", "WorldTestRig", "around", "build_world_rig"]
