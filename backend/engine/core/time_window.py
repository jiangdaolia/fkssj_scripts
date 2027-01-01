"""共享时间窗口对齐工具（Asia/Shanghai 小时后半小时窗口）。

统一收口：
- 避开每小时整点（`:00~:29`）万吨货轮抢船与高优刷新高峰，
  将外海漂浮物打捞、激励广告等耗时/非高优任务对齐至每小时后半小时（`:30~:59`）执行。
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
SECOND_HALF_HOUR_WINDOW_REASON: str = "second_half_hour_window"


def align_to_second_half_hour_ms(ts_ms: int) -> int:
    """将时间戳对齐至 Asia/Shanghai 小时后半小时（:30~:59）；落在前半小时（:00~:29）则顺延至本小时 :30:00，避开整点万吨抢船。"""
    dt = datetime.fromtimestamp(int(ts_ms) / 1000.0, tz=SHANGHAI_TZ)
    if dt.minute >= 30:
        return int(ts_ms)
    aligned = dt.replace(minute=30, second=0, microsecond=0)
    return int(aligned.timestamp() * 1000)


def is_in_second_half_hour(ts_ms: int) -> bool:
    """判断时间戳是否处于 Asia/Shanghai 小时后半小时（:30~:59）。"""
    return align_to_second_half_hour_ms(ts_ms) <= int(ts_ms)


__all__ = [
    "SECOND_HALF_HOUR_WINDOW_REASON",
    "SHANGHAI_TZ",
    "align_to_second_half_hour_ms",
    "is_in_second_half_hour",
]
