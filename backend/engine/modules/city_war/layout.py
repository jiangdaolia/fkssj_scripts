"""城战（`cityWar.core`）界面坐标与 OCR ROI（894×1674 基准，实测自 2026-12-22 城战实机录屏）。

全部静态点击点均已校验零命中 Layer A 禁区：
- 右下世界/基地切换点复用 `WORLD_RETURN_TO_BASE_PT (795, 1645)`（严格 `y >= 1630`）；
- 左上 `城战` 入口 `(300, 250)` 与首条攻防快捷入口均位于左侧安全区；
- `城市争夺战` 弹窗关闭使用左侧安全暗区 `(60, 800)`，零碰右侧商城列；
- `选择舰队` 内免费 `维修` 按钮必须通过视觉管线同帧多锚点验真签发 `world_fleet_free_repair` 强上下文证明点击，
  绝不点击任何 `>>` 钻石加速按钮。
"""

from __future__ import annotations

from backend.engine.shared.world_fleet.layout import (
    FLEET_SELECT_ROW0_TOP,
    FLEET_SELECT_ROW_HEIGHT,
    FLEET_SELECT_ROW_PITCH,
)

# ---------------------------------------------------------------------------
# 世界大地图：城战入口、进行中状态与攻防快捷入口
# ---------------------------------------------------------------------------

# 左上小地图右侧「城战」图标中心（文字中心 (300, 286)，图标在上方）
CITY_WAR_BUTTON_PT: tuple[float, float] = (300.0, 250.0)
CITY_WAR_BUTTON_ROI: tuple[int, int, int, int] = (255, 200, 345, 315)

# 左上小地图下方「城战进行中」状态文字区域
CITY_WAR_STATUS_ROI: tuple[int, int, int, int] = (65, 390, 245, 442)

# 左上攻防快捷入口扫描区：仅锁定最上方第 1 个槽位（放宽左侧至 x=0 避免紧贴文字首字被切，
# 严格截断在 y=565 以上，绝不把第 2 个槽位（y>=566）混入候选）
CITY_WAR_SHORTCUT_ROI: tuple[int, int, int, int] = (0, 440, 225, 565)
# 第 1 个攻防快捷入口图标区域（红黑斜纹号角 / 蓝黑斜纹城墙）与中心点，供 OCR 受背景干扰时视觉兜底
CITY_WAR_FIRST_SHORTCUT_ICON_ROI: tuple[int, int, int, int] = (20, 442, 125, 515)
CITY_WAR_FIRST_SHORTCUT_PT: tuple[float, float] = (72.0, 478.0)
CITY_WAR_FIRST_SHORTCUT_MAX_Y: int = 565
# 快捷入口文字中心向上偏移至号角/盾牌图标中心
CITY_WAR_SHORTCUT_ICON_DY: float = -34.0

# ---------------------------------------------------------------------------
# 城市弹窗（「城市：要塞G3」等）与底部圆环动作区
# ---------------------------------------------------------------------------

CITY_POPUP_TITLE_ROI: tuple[int, int, int, int] = (160, 240, 740, 520)
CITY_POPUP_ACTION_RING_ROI: tuple[int, int, int, int] = (80, 860, 820, 1260)
# 圆环文字顶边向上偏移至圆环按钮中心
CITY_POPUP_ACTION_RING_DY: float = -42.0

# ---------------------------------------------------------------------------
# `选择舰队` 弹窗：行内耐久状态与右侧按钮区域
# ---------------------------------------------------------------------------

# 每行左下「耐久不足」红字 ROI（相对 row_top）
FLEET_SELECT_DURABILITY_X: tuple[int, int] = (80, 235)
FLEET_SELECT_DURABILITY_DY: tuple[int, int] = (195, 245)

# 每行右侧「维修」/「>>」按钮 ROI（相对 row_top）
FLEET_SELECT_RIGHT_BTN_X: tuple[int, int] = (715, 845)
FLEET_SELECT_RIGHT_BTN_DY: tuple[int, int] = (18, 92)

# ---------------------------------------------------------------------------
# `城市争夺战` 在线奖励宝箱弹窗（共 7 个宝箱，第 7 个严禁领取）
# ---------------------------------------------------------------------------

CITY_WAR_MODAL_TITLE_ROI: tuple[int, int, int, int] = (100, 265, 380, 345)
CITY_WAR_MODAL_STATUS_ROI: tuple[int, int, int, int] = (290, 425, 600, 500)
CITY_WAR_MODAL_ONLINE_HEADER_ROI: tuple[int, int, int, int] = (320, 920, 570, 975)
# 宝箱轨道整带（含 4~5 个可见圆形宝箱、箭头 `>` 与下方 `HH:MM:SS` 倒计时）
CITY_WAR_CHEST_TRACK_ROI: tuple[int, int, int, int] = (105, 970, 790, 1120)
CITY_WAR_CHEST_CIRCLE_Y: int = 1032
CITY_WAR_CHEST_COUNTDOWN_Y: tuple[int, int] = (1072, 1118)
# 宝箱轨道安全滑动起止点（位于弹窗中部，零命中禁区）
CITY_WAR_CHEST_SWIPE_LEFT_START: tuple[float, float] = (640.0, 1032.0)
CITY_WAR_CHEST_SWIPE_LEFT_END: tuple[float, float] = (260.0, 1032.0)
CITY_WAR_CHEST_SWIPE_RIGHT_START: tuple[float, float] = (260.0, 1032.0)
CITY_WAR_CHEST_SWIPE_RIGHT_END: tuple[float, float] = (640.0, 1032.0)
# 弹窗右上角红色关闭按钮 `X`（实测 2026-12-23 城战实机截图，弹窗外部暗区无法关闭，必须经 modal_close_x 证明点击红 X）
CITY_WAR_MODAL_CLOSE_X_PT: tuple[float, float] = (786.0, 219.0)
# 兼容旧名：弹窗左侧模态外安全点（保留导出，但关窗主路径使用 CITY_WAR_MODAL_CLOSE_X_PT）
CITY_WAR_MODAL_SAFE_CLOSE_PT: tuple[float, float] = (60.0, 800.0)


def fleet_select_durability_roi(index: int) -> tuple[int, int, int, int]:
    top = FLEET_SELECT_ROW0_TOP + FLEET_SELECT_ROW_PITCH * int(index)
    return (
        FLEET_SELECT_DURABILITY_X[0],
        top + FLEET_SELECT_DURABILITY_DY[0],
        FLEET_SELECT_DURABILITY_X[1],
        top + min(FLEET_SELECT_ROW_HEIGHT, FLEET_SELECT_DURABILITY_DY[1]),
    )


def fleet_select_right_btn_roi(index: int) -> tuple[int, int, int, int]:
    top = FLEET_SELECT_ROW0_TOP + FLEET_SELECT_ROW_PITCH * int(index)
    return (
        FLEET_SELECT_RIGHT_BTN_X[0],
        top + FLEET_SELECT_RIGHT_BTN_DY[0],
        FLEET_SELECT_RIGHT_BTN_X[1],
        top + FLEET_SELECT_RIGHT_BTN_DY[1],
    )


__all__ = [
    "CITY_POPUP_ACTION_RING_DY",
    "CITY_POPUP_ACTION_RING_ROI",
    "CITY_POPUP_TITLE_ROI",
    "CITY_WAR_BUTTON_PT",
    "CITY_WAR_BUTTON_ROI",
    "CITY_WAR_CHEST_CIRCLE_Y",
    "CITY_WAR_CHEST_COUNTDOWN_Y",
    "CITY_WAR_CHEST_SWIPE_LEFT_END",
    "CITY_WAR_CHEST_SWIPE_LEFT_START",
    "CITY_WAR_CHEST_SWIPE_RIGHT_END",
    "CITY_WAR_CHEST_SWIPE_RIGHT_START",
    "CITY_WAR_CHEST_TRACK_ROI",
    "CITY_WAR_FIRST_SHORTCUT_ICON_ROI",
    "CITY_WAR_FIRST_SHORTCUT_MAX_Y",
    "CITY_WAR_FIRST_SHORTCUT_PT",
    "CITY_WAR_MODAL_CLOSE_X_PT",
    "CITY_WAR_MODAL_ONLINE_HEADER_ROI",
    "CITY_WAR_MODAL_SAFE_CLOSE_PT",
    "CITY_WAR_MODAL_STATUS_ROI",
    "CITY_WAR_MODAL_TITLE_ROI",
    "CITY_WAR_SHORTCUT_ICON_DY",
    "CITY_WAR_SHORTCUT_ROI",
    "CITY_WAR_STATUS_ROI",
    "FLEET_SELECT_DURABILITY_DY",
    "FLEET_SELECT_DURABILITY_X",
    "FLEET_SELECT_RIGHT_BTN_DY",
    "FLEET_SELECT_RIGHT_BTN_X",
    "fleet_select_durability_roi",
    "fleet_select_right_btn_roi",
]
