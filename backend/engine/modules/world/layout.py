"""世界玩法共享底座的界面坐标与 OCR ROI（894×1674 基准，实测自 `world_radar_probe_85/86` 41 帧夹具）。

全部静态点击点均经 `VisionCalibration.check_forbidden_click` 校验零命中 10 类付费硬黑名单：
- 选择舰队右侧 `维修` / `>>` 加速列（Layer A 在场付费区 `735..865 × 415..1180`）与行军圆环 `加速` 永不点击；
- 世界大地图切回基地严格点击底栏 `y >= 1630`，避开 `resident_active_refresh`（`730..845 × 1515..1615`）。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# WorldNavigator：入口、撤退与绿勾探针
# ---------------------------------------------------------------------------

# 基地 / 世界大地图左下联盟情报快捷入口（一步直达全屏羊皮卷海图）
RADAR_SHORTCUT_PT: tuple[float, float] = (65.0, 1255.0)
# 全屏海图左下红返回键
RADAR_RED_BACK_PT: tuple[float, float] = (81.0, 1565.0)
# 世界大地图右下「基地」切换安全区（严格 y >= 1630）
WORLD_RETURN_TO_BASE_PT: tuple[float, float] = (795.0, 1645.0)
WORLD_RETURN_TO_BASE_MIN_Y: float = 1630.0
# 左下快捷入口右上绿勾待领奖角标探针区域（围绕 (95, 1222)）
RADAR_CLAIM_BADGE_ROI: tuple[int, int, int, int] = (82, 1196, 114, 1230)

# ---------------------------------------------------------------------------
# WorldRadar：全屏海图解析与大地图弹窗区域
# ---------------------------------------------------------------------------

# 情报等级升级进度条数值（如 `28/50`）
RADAR_LEVEL_PROGRESS_ROI: tuple[int, int, int, int] = (290, 120, 690, 170)
# 展开底卡 OCR 区（覆盖标题 `打捞宝箱` / `击退海盗` / `进行中...` 与奖励一览）
RADAR_BOTTOM_CARD_OCR_ROI: tuple[int, int, int, int] = (20, 1325, 874, 1660)
# 全屏海图有效图钉区（x[80, 860] × y[300, 1320]，涵盖右侧禁区内 (792, 520)）
RADAR_PIN_SCAN_ROI: tuple[int, int, int, int] = (80, 300, 860, 1320)
# 全屏海图右上角装饰罗盘排除区（N/E/S/W 橙黄色纹饰，远高于首行合法图钉 y≈508）
RADAR_COMPASS_EXCLUSION_ROI: tuple[int, int, int, int] = (675, 300, 860, 395)
# 领奖 `恭喜获得` 遮罩安全空白关闭点（严禁命中 10 类付费硬黑名单）
RADAR_REWARD_DISMISS_PT: tuple[float, float] = (442.0, 1450.0)
# 救援难民大地图弹窗需求物品槽横向分布与默认数字带（相对 `解救需求` 动态校正）
REFUGEE_DEMAND_SLOT_X_BANDS: tuple[tuple[int, int], ...] = (
    (315, 440),
    (455, 580),
    (595, 720),
)
REFUGEE_DEMAND_DIGIT_DEFAULT_Y: tuple[int, int] = (470, 515)
REFUGEE_DEMAND_HEADER_TO_DIGIT_DY: tuple[int, int] = (136, 181)

# ---------------------------------------------------------------------------
# WorldFleetService：世界大地图零弹窗读数
# ---------------------------------------------------------------------------

# 世界大地图顶栏粗粒度汽油（如 `30.38万`）
WORLD_GASOLINE_ROI: tuple[int, int, int, int] = (556, 119, 651, 148)
# 世界大地图左下常驻「我的舰队」条（各槽 `空闲中` / 行军 `MM:SS` / `交战中` / `驻防中`）
WORLD_FLEET_BAR_ROI: tuple[int, int, int, int] = (0, 1300, 440, 1432)
# 「我的舰队」条各槽状态文字中心 x（槽距 120px；2 队布局首槽≈ 130，3 队布局首槽左移至≈ 75）
WORLD_FLEET_BAR_SLOT0_X: float = 130.0
WORLD_FLEET_BAR_SLOT0_X_3FLEETS: float = 75.0
WORLD_FLEET_BAR_SLOT_PITCH: float = 120.0

# ---------------------------------------------------------------------------
# WorldFleetService：`选择舰队` 弹窗
# ---------------------------------------------------------------------------

FLEET_SELECT_MAX_ROWS: int = 3
# 舰队行卡片：首行 y∈[425, 665)，行距 260px
FLEET_SELECT_ROW0_TOP: int = 425
FLEET_SELECT_ROW_PITCH: int = 260
FLEET_SELECT_ROW_HEIGHT: int = 240
# 行左上复选框（相对行顶 [5, 70) × x[32, 100)）与点击中心
FLEET_SELECT_CHECKBOX_X: tuple[int, int] = (32, 100)
FLEET_SELECT_CHECKBOX_DY: tuple[int, int] = (5, 70)
FLEET_SELECT_CHECKBOX_CLICK_X: float = 62.0
FLEET_SELECT_CHECKBOX_CLICK_DY: float = 33.0
# 行顶纯战力数值聚焦裁切区（严格避开左侧拳头图标 x<=442 与右侧状态/加速列 x>=625）
FLEET_SELECT_POWER_X: tuple[int, int] = (446, 622)
FLEET_SELECT_POWER_HEIGHT: int = 95
# 底部精确汽油 `余额/耗量`（如 `302939/500`）所在带与避开左侧油桶图标的聚焦纯数字裁切区
FLEET_SELECT_GASOLINE_BAND: tuple[int, int, int, int] = (520, 1215, 760, 1290)
FLEET_SELECT_GASOLINE_FOCUSED_ROI: tuple[int, int, int, int] = (550, 1222, 745, 1282)
# `出征` 按钮参考中心与 OCR 定位容差
FLEET_SELECT_DEPART_PT: tuple[float, float] = (621.0, 1320.0)
FLEET_SELECT_DEPART_TOLERANCE_PX: float = 40.0
# 弹窗左上模态外安全关闭区（绝不碰右上 ✕ 与右侧维修 / >> 加速列）
FLEET_SELECT_SAFE_CLOSE_PT: tuple[float, float] = (200.0, 260.0)
# 舰队最大耐久合理区间（共享于大世界满血维修与货轮耐久阈值计算）
FLEET_MAX_DURABILITY_MIN: int = 500
FLEET_MAX_DURABILITY_MAX: int = 99999


def fleet_select_row_top(index: int) -> int:
    return FLEET_SELECT_ROW0_TOP + FLEET_SELECT_ROW_PITCH * int(index)


def fleet_select_checkbox_pt(index: int) -> tuple[float, float]:
    return (FLEET_SELECT_CHECKBOX_CLICK_X, float(fleet_select_row_top(index)) + FLEET_SELECT_CHECKBOX_CLICK_DY)


def fleet_select_power_roi(index: int) -> tuple[int, int, int, int]:
    top = fleet_select_row_top(index)
    return (FLEET_SELECT_POWER_X[0], top, FLEET_SELECT_POWER_X[1], top + FLEET_SELECT_POWER_HEIGHT)


__all__ = [
    "FLEET_MAX_DURABILITY_MAX",
    "FLEET_MAX_DURABILITY_MIN",
    "FLEET_SELECT_CHECKBOX_CLICK_DY",
    "FLEET_SELECT_CHECKBOX_CLICK_X",
    "FLEET_SELECT_CHECKBOX_DY",
    "FLEET_SELECT_CHECKBOX_X",
    "FLEET_SELECT_DEPART_PT",
    "FLEET_SELECT_DEPART_TOLERANCE_PX",
    "FLEET_SELECT_GASOLINE_BAND",
    "FLEET_SELECT_GASOLINE_FOCUSED_ROI",
    "FLEET_SELECT_MAX_ROWS",
    "FLEET_SELECT_POWER_HEIGHT",
    "FLEET_SELECT_POWER_X",
    "FLEET_SELECT_ROW0_TOP",
    "FLEET_SELECT_ROW_HEIGHT",
    "FLEET_SELECT_ROW_PITCH",
    "FLEET_SELECT_SAFE_CLOSE_PT",
    "RADAR_BOTTOM_CARD_OCR_ROI",
    "RADAR_CLAIM_BADGE_ROI",
    "RADAR_COMPASS_EXCLUSION_ROI",
    "RADAR_LEVEL_PROGRESS_ROI",
    "RADAR_PIN_SCAN_ROI",
    "RADAR_RED_BACK_PT",
    "RADAR_REWARD_DISMISS_PT",
    "RADAR_SHORTCUT_PT",
    "REFUGEE_DEMAND_DIGIT_DEFAULT_Y",
    "REFUGEE_DEMAND_HEADER_TO_DIGIT_DY",
    "REFUGEE_DEMAND_SLOT_X_BANDS",
    "WORLD_FLEET_BAR_ROI",
    "WORLD_FLEET_BAR_SLOT0_X",
    "WORLD_FLEET_BAR_SLOT0_X_3FLEETS",
    "WORLD_FLEET_BAR_SLOT_PITCH",
    "WORLD_GASOLINE_ROI",
    "WORLD_RETURN_TO_BASE_MIN_Y",
    "WORLD_RETURN_TO_BASE_PT",
    "fleet_select_checkbox_pt",
    "fleet_select_power_roi",
    "fleet_select_row_top",
]
