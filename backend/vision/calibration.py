"""基准画布常量、10 类高危付费硬黑名单（Layer A/B/C 三层分级）、强上下文证明、外海安全多边形掩码与画布归一化工具。

所有像素坐标均基于《疯狂水世界》macOS WeChat.app 收起左侧福利边栏的标准 2.0x Retina 整窗基准：
- 基准整窗：894 × 1674 px（顶部白色标题栏 88 px；严格 9:16 游戏画布 894 × 1586 px）
- 展开左侧福利边栏态：左侧边栏宽 828 px，总宽 1722 × 1674 px，取右侧 894 × 1586 px 为游戏画布
- 跨面板物品中心核缩放索引：factory=1.00, resident=0.85, cargo=0.80, guild=0.85

防误充三层分级（ADR-0013 局部演进 ADR-0001）：普通点击/拖拽对 10 类禁区 100% 零豁免；Layer A 任何证明永不豁免；
仅 OpenCVVisionPipeline 签发的单帧单次 `StrongContextProof` 可放行 Layer B/C 内单点。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import secrets
import threading
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import cv2
import numpy as np

REF_WIN_W = 894
REF_WIN_H = 1674
REF_TITLE_H = 88
REF_TITLEBAR_HEIGHT_PT = 44.0
REF_CANVAS_W = 894
REF_CANVAS_H = 1586
REF_SIDEBAR_W = 828
SIDEBAR_EXPANDED_ASPECT_THRESHOLD = 0.78
MIN_CANVAS_W_PX = 388
MIN_CANVAS_H_PX = 690
MIN_CANVAS_ASPECT = 0.53
MAX_CANVAS_ASPECT = 0.60

REQUIRED_FORBIDDEN_ZONE_NAMES: tuple[str, ...] = (
    "top_diamond_bar",
    "right_shop_and_packs_col",
    "shortage_modal_buy_diamond",
    "factory_slot1_speedup",
    "factory_auto_produce_vip",
    "farm_auto_plant_vip",
    "resident_active_refresh",
    "trial_sweep_diamond_btn",
    "material_selectable_pack_use",
    "resource_storage_fill_all",
)

REQUIRED_PANEL_SCALE_NAMES: tuple[str, ...] = (
    "factory",
    "resident",
    "cargo",
    "guild",
)


@dataclass(frozen=True)
class Rect:
    """基准 894×1674 坐标系下的轴对齐矩形 (x1, y1, x2, y2)。"""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        if not (0 <= self.x1 < self.x2 <= REF_WIN_W):
            raise ValueError(
                f"Invalid rect x bounds ({self.x1}, {self.x2}); expected 0 <= x1 < x2 <= {REF_WIN_W}"
            )
        if not (0 <= self.y1 < self.y2 <= REF_WIN_H):
            raise ValueError(
                f"Invalid rect y bounds ({self.y1}, {self.y2}); expected 0 <= y1 < y2 <= {REF_WIN_H}"
            )

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class ForbiddenClickZone:
    """高危付费 / 特权 / 钻石入口坐标硬黑名单矩形。"""

    name: str
    x1: int
    y1: int
    x2: int
    y2: int
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ForbiddenClickZone.name must be non-empty")
        Rect(self.x1, self.y1, self.x2, self.y2)

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2

    def as_rect(self) -> Rect:
        return Rect(self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class SeaMaskConfig:
    """外海漂浮物检测的静态水域多边形掩码与安全内缩配置。"""

    name: str
    mode: Literal["include_polygons", "exclude_polygons"]
    polygons: tuple[tuple[tuple[int, int], ...], ...]
    default_erode_px: int = 20

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("SeaMaskConfig.name must be non-empty")
        if self.mode not in ("include_polygons", "exclude_polygons"):
            raise ValueError(f"Unsupported SeaMaskConfig.mode: {self.mode!r}")
        if not self.polygons:
            raise ValueError(f"SeaMaskConfig {self.name!r} must define at least one polygon")
        for poly in self.polygons:
            if len(poly) < 3:
                raise ValueError(f"Polygon in {self.name!r} must have at least 3 vertices")
            for px, py in poly:
                if not (0 <= px <= REF_WIN_W and 0 <= py <= REF_WIN_H):
                    raise ValueError(
                        f"Polygon vertex ({px}, {py}) in {self.name!r} out of {REF_WIN_W}x{REF_WIN_H}"
                    )
        if not (0 <= self.default_erode_px <= 120):
            raise ValueError(f"Invalid default_erode_px={self.default_erode_px}")


DEFAULT_FORBIDDEN_CLICK_ZONES: tuple[ForbiddenClickZone, ...] = (
    ForbiddenClickZone("top_diamond_bar", 300, 145, 520, 235, "顶部钻石与充值入口"),
    ForbiddenClickZone("right_shop_and_packs_col", 755, 210, 894, 1465, "右侧商城与限时礼包列"),
    ForbiddenClickZone("shortage_modal_buy_diamond", 315, 1215, 585, 1350, "所需产品不足弹窗购买钻石按钮"),
    ForbiddenClickZone("factory_slot1_speedup", 130, 910, 225, 985, "工厂槽位1钻石/沙漏加速按钮"),
    ForbiddenClickZone("factory_auto_produce_vip", 240, 1515, 480, 1620, "工厂VIP自动排产按钮"),
    ForbiddenClickZone("farm_auto_plant_vip", 740, 1190, 885, 1285, "农田VIP自动种植按钮"),
    ForbiddenClickZone("resident_active_refresh", 730, 1515, 845, 1615, "居民订单主动刷新按钮"),
    ForbiddenClickZone("trial_sweep_diamond_btn", 675, 595, 855, 705, "试炼副本钻石扫荡按钮"),
    ForbiddenClickZone("material_selectable_pack_use", 650, 910, 825, 1005, "原料自选包使用按钮"),
    ForbiddenClickZone("resource_storage_fill_all", 655, 1390, 820, 1462, "资源储量弹窗一键补满付费按钮"),
)

DEFAULT_PANEL_ITEM_SCALES: dict[str, float] = {
    "factory": 1.00,
    "resident": 0.85,
    "cargo": 0.80,
    "guild": 0.85,
}

# 8 类直接付费 / 钻石 / VIP / 加速 / 主动刷新 / 扫荡高危入口永远 100% 绝对零豁免；
# 仅背景右侧商城列 `right_shop_and_packs_col` 允许在非 clean_hud 的已验证模态/子面板上下文中，
# 由 OpenCVVisionPipeline / HudGate 基于当前实时帧正向识别签发不可伪造的 VerifiedAnchorProof 覆盖点击。
SHADOWABLE_BACKGROUND_ZONE: str = "right_shop_and_packs_col"
DIRECT_PAID_FORBIDDEN_ZONES: frozenset[str] = frozenset(
    name for name in REQUIRED_FORBIDDEN_ZONE_NAMES if name != SHADOWABLE_BACKGROUND_ZONE
)
MODAL_RIGHT_COL_ANCHOR_NAMES: frozenset[str] = frozenset(
    {
        "shortage_modal_close_x",
        "trade_close_x",
        "hangup_close_x",
        "resource_storage_close_x",
        "modal_close_x",
        "factory_claimable",
        "factory_next_arrow",
    }
)

_PROOF_ISSUER_TOKEN = object()


@dataclass(frozen=True)
class VerifiedAnchorProof:
    """由 OpenCVVisionPipeline / HudGate 基于当前实时帧正向识别签发的不可伪造锚点证明。

    安全红线：
    1. 必须由内部签发器基于非 clean_hud 帧正向识别签发，禁止业务代码或调用方手工构造；
    2. 仅允许在模态/子面板视觉覆盖背景 `right_shop_and_packs_col` 时放行该区域；
    3. 其余 8 类直接付费/钻石/VIP/扫荡禁区永远 100% 绝对零豁免。
    """

    anchor_name: str
    frame_id: str
    x: float
    y: float
    evidence: Literal["template_match", "ocr_verified_panel"]
    score: float = 1.0
    max_offset_px: float = 16.0
    shadowed_zone: Literal["right_shop_and_packs_col"] = "right_shop_and_packs_col"
    _issuer_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._issuer_token is not _PROOF_ISSUER_TOKEN:
            raise PermissionError(
                "VerifiedAnchorProof 必须由 OpenCVVisionPipeline / HudGate 基于当前实时帧正向识别签发，严禁手工伪造"
            )
        if self.anchor_name not in MODAL_RIGHT_COL_ANCHOR_NAMES:
            raise ValueError(f"Unsupported modal control anchor for proof: {self.anchor_name!r}")
        if not str(self.frame_id or "").strip():
            raise ValueError("VerifiedAnchorProof.frame_id must be non-empty")
        if self.shadowed_zone != SHADOWABLE_BACKGROUND_ZONE:
            raise ValueError(f"Only {SHADOWABLE_BACKGROUND_ZONE!r} may be shadowed by a modal proof")
        if self.max_offset_px < 0.0:
            raise ValueError(f"max_offset_px must be >= 0, got {self.max_offset_px}")

    def matches_point(self, x: float, y: float) -> bool:
        return math.hypot(float(x) - float(self.x), float(y) - float(self.y)) <= float(
            self.max_offset_px
        )


# ---------------------------------------------------------------------------
# 10 类防误充禁区三层分级（ADR-0013 局部演进 ADR-0001）
# ---------------------------------------------------------------------------

ForbiddenZoneLayer = Literal["A", "B", "C"]

# Layer A —— 全局永不豁免区：任何证明、任何场景永远 100% 绝对拦截
LAYER_A_GLOBAL_ZONES: frozenset[str] = frozenset({"top_diamond_bar"})
# Layer B —— 背景右侧可遮挡列：模态控件证明或强上下文证明可单帧单点放行
LAYER_B_SHADOWABLE_ZONES: frozenset[str] = frozenset({SHADOWABLE_BACKGROUND_ZONE})
# Layer C —— 他屏局部付费区：仅在工厂/农田/试炼/缺货/储量/居民特定面板生效，
# 普通点击与单点模态证明继续 100% 拦截，仅强上下文证明可单帧单点放行
LAYER_C_LOCAL_PAID_ZONES: frozenset[str] = frozenset(
    name
    for name in REQUIRED_FORBIDDEN_ZONE_NAMES
    if name not in LAYER_A_GLOBAL_ZONES and name not in LAYER_B_SHADOWABLE_ZONES
)
CONTEXT_EXEMPTABLE_ZONES: frozenset[str] = LAYER_B_SHADOWABLE_ZONES | LAYER_C_LOCAL_PAID_ZONES


def forbidden_zone_layer(name: str) -> ForbiddenZoneLayer:
    """返回禁区所属层级；标定 YAML 中未登记的自定义禁区一律按 Layer A（永不豁免）处理。"""
    if name in LAYER_B_SHADOWABLE_ZONES:
        return "B"
    if name in LAYER_C_LOCAL_PAID_ZONES:
        return "C"
    return "A"


# ---------------------------------------------------------------------------
# 强上下文证明（radar_fullscreen_map / world_target_cta）与单帧单次消费签发机构
# ---------------------------------------------------------------------------

ContextKind = Literal[
    "radar_fullscreen_map",
    "world_target_cta",
    "homeland_workshop",
    "world_fleet_free_repair",
    "museum_form_team_duration",
    "world_treasure_loot_entry",
    "activity_week_order_entry",
    "resident_free_refresh",
]
@dataclass(frozen=True)
class StrongContextRule:
    """单类强上下文证明的声明式校验规则（将具体玩法范围约束从底层 Proof 类解耦）。"""

    kind: str
    y_bounds: tuple[float, float] | None = None
    allowed_action_words: tuple[str, ...] | None = None


# 全屏海图有效图钉区（含右侧禁区图钉如 (792, 520) 与他屏局部禁区重叠位如 (668, 955)）
RADAR_PIN_ZONE_Y_RANGE: tuple[float, float] = (300.0, 1320.0)
# 世界大地图目标弹窗动态动作按钮白名单动作词
WORLD_CTA_ACTION_WORDS: tuple[str, ...] = ("打捞", "占领", "征收", "攻击", "探查", "解救", "救助")

STRONG_CONTEXT_RULES: dict[str, StrongContextRule] = {
    "radar_fullscreen_map": StrongContextRule(
        kind="radar_fullscreen_map",
        y_bounds=RADAR_PIN_ZONE_Y_RANGE,
    ),
    "world_target_cta": StrongContextRule(
        kind="world_target_cta",
        allowed_action_words=WORLD_CTA_ACTION_WORDS,
    ),
    "homeland_workshop": StrongContextRule(kind="homeland_workshop"),
    "world_fleet_free_repair": StrongContextRule(kind="world_fleet_free_repair"),
    "museum_form_team_duration": StrongContextRule(kind="museum_form_team_duration"),
    "world_treasure_loot_entry": StrongContextRule(kind="world_treasure_loot_entry"),
    "activity_week_order_entry": StrongContextRule(kind="activity_week_order_entry"),
    "resident_free_refresh": StrongContextRule(kind="resident_free_refresh"),
}

STRONG_CONTEXT_KINDS: frozenset[str] = frozenset(STRONG_CONTEXT_RULES.keys())
CONTEXT_PROOF_MAX_OFFSET_PX: float = 16.0


def register_strong_context_rule(rule: StrongContextRule) -> None:
    """注册或更新一条强上下文证明校验规则。"""
    STRONG_CONTEXT_RULES[rule.kind] = rule


def get_strong_context_rule(context_kind: str) -> StrongContextRule | None:
    """查询指定 `context_kind` 对应的声明式强上下文规则。"""
    return STRONG_CONTEXT_RULES.get(context_kind)


class ContextProofRejectedError(PermissionError):
    """强上下文证明被拒（伪造 / 重放 / 跨帧 / 超容差 / 缺失轨迹审计）时抛出，绝不下发任何点击。"""

    def __init__(self, reason: str, *, context_kind: str = "", frame_id: str = "") -> None:
        self.reason = reason
        self.context_kind = context_kind
        self.frame_id = frame_id
        super().__init__(
            f"Strong context proof rejected ({context_kind or 'unknown'} @ {frame_id or '?'}): {reason}"
        )


_CONTEXT_PROOF_ISSUER_TOKEN = object()


@dataclass(frozen=True, eq=False)
class StrongContextProof:
    """仅由 OpenCVVisionPipeline 基于当前实时帧多锚点正向验真后签发的强上下文证明（ADR-0013）。

    安全红线：
    1. 业务代码禁止手工构造；未经签发机构登记的副本（含 `dataclasses.replace` / `copy`）一律拒绝；
    2. 绑定 `frame_id` 单帧单次消费：任一证明被消费或新帧签发后，该帧全部剩余证明立即作废；
    3. 点击坐标容差 `<= 16px`；仅可豁免 Layer B/C 禁区，Layer A 任何场景永远绝对拦截。
    """

    context_kind: ContextKind
    frame_id: str
    x: float
    y: float
    anchor_scores: Mapping[str, float]
    exempted_zones: frozenset[str]
    nonce: str
    action_word: str = ""
    max_offset_px: float = CONTEXT_PROOF_MAX_OFFSET_PX
    end_x: float | None = None
    end_y: float | None = None
    _issuer_token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._issuer_token is not _CONTEXT_PROOF_ISSUER_TOKEN:
            raise PermissionError(
                "StrongContextProof 仅允许 OpenCVVisionPipeline 基于当前实时帧多锚点正向验真后签发，严禁手工构造"
            )
        rule = get_strong_context_rule(self.context_kind)
        if rule is None:
            raise ValueError(f"Unsupported strong context kind: {self.context_kind!r}")
        if not str(self.frame_id or "").strip():
            raise ValueError("StrongContextProof.frame_id must be non-empty")
        if not (0.0 <= float(self.max_offset_px) <= CONTEXT_PROOF_MAX_OFFSET_PX):
            raise ValueError(
                f"max_offset_px must be within [0, {CONTEXT_PROOF_MAX_OFFSET_PX}], got {self.max_offset_px}"
            )
        zones = frozenset(self.exempted_zones)
        layer_a = sorted(name for name in zones if forbidden_zone_layer(name) == "A")
        if layer_a:
            raise PermissionError(f"Layer A 禁区永不豁免，拒绝签发：{layer_a}")
        if rule.y_bounds is not None:
            lo, hi = rule.y_bounds
            if not (lo <= float(self.y) <= hi):
                raise ValueError(f"{self.context_kind} 目标点 y={self.y} 超出有效区 [{lo}, {hi}]")
        object.__setattr__(self, "exempted_zones", zones)
        object.__setattr__(
            self,
            "anchor_scores",
            MappingProxyType({str(k): float(v) for k, v in dict(self.anchor_scores).items()}),
        )

    def matches_point(self, x: float, y: float) -> bool:
        return math.hypot(float(x) - float(self.x), float(y) - float(self.y)) <= float(self.max_offset_px)

    def matches_drag(
        self, start_x: float, start_y: float, end_x: float, end_y: float
    ) -> bool:
        if self.end_x is None or self.end_y is None:
            return False
        return (
            math.hypot(float(start_x) - float(self.x), float(start_y) - float(self.y))
            <= float(self.max_offset_px)
            and math.hypot(float(end_x) - float(self.end_x), float(end_y) - float(self.end_y))
            <= float(self.max_offset_px)
        )


def _proof_payload(proof: StrongContextProof) -> tuple:
    return (
        proof.context_kind,
        proof.frame_id,
        float(proof.x),
        float(proof.y),
        None if proof.end_x is None else float(proof.end_x),
        None if proof.end_y is None else float(proof.end_y),
        tuple(sorted(proof.exempted_zones)),
        tuple(sorted(proof.anchor_scores.items())),
        proof.action_word,
        float(proof.max_offset_px),
    )


class _StrongContextProofAuthority:
    """进程内唯一的强上下文证明签发/核销机构（仅供视觉管线签发、输入驱动核销）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._salt = secrets.token_hex(8)
        self._counter = itertools.count(1)
        self._current_frame_id: str | None = None
        self._outstanding: dict[str, tuple[StrongContextProof, tuple]] = {}

    def issue(
        self,
        *,
        context_kind: ContextKind,
        frame_id: str,
        x: float,
        y: float,
        anchor_scores: Mapping[str, float],
        exempted_zones: frozenset[str],
        action_word: str = "",
        end_x: float | None = None,
        end_y: float | None = None,
    ) -> StrongContextProof:
        with self._lock:
            if frame_id != self._current_frame_id:
                # 新帧签发即作废所有旧帧未消费证明（单帧绑定）
                self._outstanding.clear()
                self._current_frame_id = frame_id
            nonce = f"{self._salt}-{next(self._counter)}-{secrets.token_hex(6)}"
            proof = StrongContextProof(
                context_kind=context_kind,
                frame_id=frame_id,
                x=float(x),
                y=float(y),
                anchor_scores=anchor_scores,
                exempted_zones=frozenset(exempted_zones),
                nonce=nonce,
                action_word=action_word,
                max_offset_px=CONTEXT_PROOF_MAX_OFFSET_PX,
                end_x=None if end_x is None else float(end_x),
                end_y=None if end_y is None else float(end_y),
                _issuer_token=_CONTEXT_PROOF_ISSUER_TOKEN,
            )
            self._outstanding[nonce] = (proof, _proof_payload(proof))
            return proof

    def is_authentic(self, proof: object) -> bool:
        return (
            isinstance(proof, StrongContextProof)
            and proof._issuer_token is _CONTEXT_PROOF_ISSUER_TOKEN
            and str(proof.nonce).startswith(f"{self._salt}-")
        )

    def redeem(self, proof: object) -> StrongContextProof:
        if not self.is_authentic(proof):
            raise ContextProofRejectedError("非视觉管线签发的伪造证明")
        assert isinstance(proof, StrongContextProof)
        with self._lock:
            entry = self._outstanding.get(proof.nonce)
            if entry is None:
                raise ContextProofRejectedError(
                    "证明已被消费、已被新帧作废或从未登记（重放拦截）",
                    context_kind=proof.context_kind,
                    frame_id=proof.frame_id,
                )
            issued, payload = entry
            if issued is not proof or payload != _proof_payload(proof):
                raise ContextProofRejectedError(
                    "证明副本或字段被篡改（仅接受签发机构登记的原始对象）",
                    context_kind=proof.context_kind,
                    frame_id=proof.frame_id,
                )
            if proof.frame_id != self._current_frame_id:
                raise ContextProofRejectedError(
                    "证明所属帧已非当前帧",
                    context_kind=proof.context_kind,
                    frame_id=proof.frame_id,
                )
            # 单帧单次消费：一次点击后画面即将变化，该帧全部剩余证明一并作废
            self._outstanding.clear()
            return proof


_CONTEXT_PROOF_AUTHORITY = _StrongContextProofAuthority()


def _issue_strong_context_proof(
    *,
    context_kind: ContextKind,
    frame_id: str,
    x: float,
    y: float,
    anchor_scores: Mapping[str, float],
    exempted_zones: frozenset[str],
    action_word: str = "",
    end_x: float | None = None,
    end_y: float | None = None,
) -> StrongContextProof:
    """内部受信任工厂：仅限 OpenCVVisionPipeline 在完成当前帧多锚点正向验真后调用。"""
    return _CONTEXT_PROOF_AUTHORITY.issue(
        context_kind=context_kind,
        frame_id=str(frame_id),
        x=x,
        y=y,
        anchor_scores=anchor_scores,
        exempted_zones=exempted_zones,
        action_word=action_word,
        end_x=end_x,
        end_y=end_y,
    )


def redeem_strong_context_proof(proof: object) -> StrongContextProof:
    """核销（单次消费）强上下文证明；伪造 / 重放 / 跨帧 / 篡改副本一律抛出 ContextProofRejectedError。"""
    return _CONTEXT_PROOF_AUTHORITY.redeem(proof)


def is_authentic_strong_context_proof(proof: object) -> bool:
    """校验对象是否为签发机构签发的强上下文证明（不消费；供离线审计记录器复核）。"""
    return _CONTEXT_PROOF_AUTHORITY.is_authentic(proof)


# ---------------------------------------------------------------------------
# Layer A 在场付费区实时公告板（视觉管线发布 -> 输入驱动动态硬阻断）
# ---------------------------------------------------------------------------

LAYER_A_SCENE_HAZARD_KINDS: tuple[str, ...] = (
    "refugee_item_diamond_buy",  # 解救难民物品来源子卡 `购买 💎`
    "fleet_select_repair_speedup",  # `选择舰队` 右侧 `维修` / `>>` 加速列
    "march_ring_speedup",  # 行军圆环 `加速`
    "fleet_repair_button",  # `远征舰队详情` 等面板内 `维修` 按钮
    "homeland_top_diamond_bar",  # 家园工坊顶栏钻石区
    "homeland_bottom_sell_delete",  # 家园工坊底部卖出/红色删除按钮
    "homeland_vip_auto_merge",  # 家园工坊左下自动合成 VIP 按钮
    "homeland_shop_diamond_zone",  # 家园工坊商店钻石特惠/热卖区
    "homeland_stamina_diamond_row",  # 家园工坊购买体力 100 钻行
    "homeland_stamina_cash_pack",  # 家园工坊购买体力 3 元现金礼包横幅
    "homeland_warehouse_expand_diamond",  # 家园工坊仓库 500 钻扩格按钮
    "homeland_diamond_bubble",  # 家园工坊棋盘或弹窗中的钻石泡泡
)


@dataclass(frozen=True)
class LiveLayerAHazard:
    """当前实时帧中正向识别到的 Layer A 在场付费区矩形。"""

    kind: str
    x1: int
    y1: int
    x2: int
    y2: int
    frame_id: str = ""
    detail: str = ""

    @property
    def zone_name(self) -> str:
        return f"layer_a:{self.kind}"

    def contains(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


class LayerAHazardBoard:
    """视觉管线最近一次 Layer A 在场付费区识别结果的共享公告板。

    输入驱动对任何点击（普通 / 模态证明 / 强上下文证明）均先查询公告板，命中即硬阻断；
    公告内容保持到下一次对新帧的识别覆盖为止（宁可多拦，绝不漏拦）。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame_id: str | None = None
        self._hazards: tuple[LiveLayerAHazard, ...] = ()

    def publish(self, frame_id: str, hazards: Sequence[LiveLayerAHazard]) -> None:
        with self._lock:
            self._frame_id = str(frame_id)
            self._hazards = tuple(hazards)

    @property
    def frame_id(self) -> str | None:
        return self._frame_id

    def snapshot(self) -> tuple[LiveLayerAHazard, ...]:
        with self._lock:
            return self._hazards

    def check(self, x: float, y: float) -> LiveLayerAHazard | None:
        for hazard in self.snapshot():
            if hazard.contains(x, y):
                return hazard
        return None


def check_forbidden_click_under_context(
    x_ref: float,
    y_ref: float,
    *,
    exempted_zones: Sequence[str] | frozenset[str],
    zones: Sequence[ForbiddenClickZone] | None = None,
) -> str | None:
    """强上下文证明点击专用黑名单校验：仅可豁免 Layer B/C，Layer A（含未登记自定义禁区）永不豁免。"""
    active_zones = DEFAULT_FORBIDDEN_CLICK_ZONES if zones is None else zones
    effective_exempt = frozenset(exempted_zones) & CONTEXT_EXEMPTABLE_ZONES
    for zone in active_zones:
        if zone.contains(x_ref, y_ref) and zone.name not in effective_exempt:
            return zone.name
    return None


def _issue_verified_anchor_proof(
    *,
    anchor_name: str,
    frame_id: str,
    x: float,
    y: float,
    evidence: Literal["template_match", "ocr_verified_panel"],
    score: float = 1.0,
    max_offset_px: float = 16.0,
) -> VerifiedAnchorProof:
    """内部受信任工厂：仅限 OpenCVVisionPipeline / HudGate 在完成当前帧正向校验后调用。"""
    return VerifiedAnchorProof(
        anchor_name=anchor_name,
        frame_id=frame_id,
        x=float(x),
        y=float(y),
        evidence=evidence,
        score=float(score),
        max_offset_px=float(max_offset_px),
        shadowed_zone="right_shop_and_packs_col",
        _issuer_token=_PROOF_ISSUER_TOKEN,
    )


def is_valid_verified_anchor_proof(proof: object) -> bool:
    """校验对象是否为受信任视觉管线签发的有效不可伪造证明。"""
    return (
        isinstance(proof, VerifiedAnchorProof)
        and proof._issuer_token is _PROOF_ISSUER_TOKEN
        and proof.anchor_name in MODAL_RIGHT_COL_ANCHOR_NAMES
        and proof.shadowed_zone == SHADOWABLE_BACKGROUND_ZONE
    )

# 6 大 HUD 禁区（含 24 级起向上生长至 y=695 的左侧快捷锚点栏与右侧商城高危付费列）
DEFAULT_HUD_EXCLUSION_RECTS: tuple[Rect, ...] = (
    Rect(0, 0, REF_WIN_W, 235),  # 顶栏与货币区
    Rect(0, 0, 340, 520),  # 左上资源 / VIP / 涂装区
    Rect(0, 695, 135, 1325),  # 左侧快捷锚点栏（上沿 y=695）
    Rect(0, 1335, 475, 1470),  # 左下任务剪贴板横条
    Rect(755, 210, REF_WIN_W, 1470),  # 右侧商城与限时礼包列
    Rect(0, 1460, REF_WIN_W, REF_WIN_H),  # 底部广播与六大导航栏
)

DEFAULT_SEA_MASKS: dict[str, SeaMaskConfig] = {
    "open_sea": SeaMaskConfig(
        name="open_sea",
        mode="include_polygons",
        polygons=(
            (
                (185, 1020),
                (755, 700),
                (755, 1265),
                (565, 1300),
                (385, 1175),
                (185, 1065),
            ),
        ),
        default_erode_px=20,
    ),
    "equip_reset": SeaMaskConfig(
        name="equip_reset",
        mode="exclude_polygons",
        polygons=(
            (
                (0, 825),
                (265, 760),
                (265, 235),
                (894, 235),
                (894, 1470),
                (0, 1470),
            ),
        ),
        default_erode_px=20,
    ),
}


@dataclass(frozen=True)
class VisionCalibration:
    """不可变视觉标定集合（画布基准、9 类硬黑名单、跨面板缩放索引、海面安全掩码）。"""

    ref_win_w: int = REF_WIN_W
    ref_win_h: int = REF_WIN_H
    ref_title_h: int = REF_TITLE_H
    ref_canvas_w: int = REF_CANVAS_W
    ref_canvas_h: int = REF_CANVAS_H
    ref_sidebar_w: int = REF_SIDEBAR_W
    forbidden_zones: tuple[ForbiddenClickZone, ...] = DEFAULT_FORBIDDEN_CLICK_ZONES
    panel_item_scales: Mapping[str, float] = None  # type: ignore[assignment]
    hud_exclusion_rects: tuple[Rect, ...] = DEFAULT_HUD_EXCLUSION_RECTS
    sea_masks: Mapping[str, SeaMaskConfig] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.panel_item_scales is None:
            object.__setattr__(self, "panel_item_scales", dict(DEFAULT_PANEL_ITEM_SCALES))
        else:
            object.__setattr__(self, "panel_item_scales", dict(self.panel_item_scales))
        if self.sea_masks is None:
            object.__setattr__(self, "sea_masks", dict(DEFAULT_SEA_MASKS))
        else:
            object.__setattr__(self, "sea_masks", dict(self.sea_masks))
        self.validate()

    def validate(self) -> None:
        if (self.ref_win_w, self.ref_win_h) != (REF_WIN_W, REF_WIN_H):
            raise ValueError(
                f"Expected reference window {REF_WIN_W}x{REF_WIN_H}, got {self.ref_win_w}x{self.ref_win_h}"
            )
        if self.ref_canvas_w != REF_CANVAS_W or self.ref_canvas_h != REF_CANVAS_H:
            raise ValueError(
                f"Expected 9:16 reference canvas {REF_CANVAS_W}x{REF_CANVAS_H}, "
                f"got {self.ref_canvas_w}x{self.ref_canvas_h}"
            )
        if self.ref_title_h != REF_TITLE_H or self.ref_sidebar_w != REF_SIDEBAR_W:
            raise ValueError("Reference title height or sidebar width does not match empirical baseline")

        zone_names = [z.name for z in self.forbidden_zones]
        if len(zone_names) != len(set(zone_names)):
            raise ValueError("Duplicate forbidden click zone names detected")
        missing_zones = [name for name in REQUIRED_FORBIDDEN_ZONE_NAMES if name not in zone_names]
        if missing_zones:
            raise ValueError(f"Missing required forbidden click zones: {missing_zones}")

        for panel_name in REQUIRED_PANEL_SCALE_NAMES:
            if panel_name not in self.panel_item_scales:
                raise ValueError(f"Missing required panel item scale: {panel_name!r}")
        for panel_name, scale in self.panel_item_scales.items():
            if not isinstance(scale, (int, float)) or not (0.2 <= float(scale) <= 2.0):
                raise ValueError(f"Invalid item scale for panel {panel_name!r}: {scale!r}")

        if "open_sea" not in self.sea_masks:
            raise ValueError("Calibration must define 'open_sea' sea mask")

    def check_forbidden_click(
        self,
        x_ref: float,
        y_ref: float,
        *,
        exempt_zones: Sequence[str] | frozenset[str] = (),
    ) -> str | None:
        return check_forbidden_click(
            x_ref,
            y_ref,
            zones=self.forbidden_zones,
            exempt_zones=exempt_zones,
        )

    def check_forbidden_click_under_context(
        self,
        x_ref: float,
        y_ref: float,
        *,
        exempted_zones: Sequence[str] | frozenset[str],
    ) -> str | None:
        return check_forbidden_click_under_context(
            x_ref,
            y_ref,
            exempted_zones=exempted_zones,
            zones=self.forbidden_zones,
        )

    def zones_containing(self, x_ref: float, y_ref: float) -> tuple[str, ...]:
        """返回包含该基准坐标的全部禁区名（按标定顺序）。"""
        return tuple(zone.name for zone in self.forbidden_zones if zone.contains(x_ref, y_ref))

    def get_panel_scale(self, panel: str) -> float:
        if panel not in self.panel_item_scales:
            raise KeyError(f"Unknown panel scale key: {panel!r}")
        return float(self.panel_item_scales[panel])

    def build_sea_mask(
        self,
        anchor: str = "open_sea",
        erode_px: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if anchor not in self.sea_masks:
            raise KeyError(f"Unknown sea mask anchor: {anchor!r}")
        cfg = self.sea_masks[anchor]
        effective_erode = cfg.default_erode_px if erode_px is None else int(erode_px)
        if effective_erode < 0:
            raise ValueError(f"erode_px must be >= 0, got {effective_erode}")

        if cfg.mode == "include_polygons":
            mask = np.zeros((self.ref_win_h, self.ref_win_w), dtype=np.uint8)
            for poly in cfg.polygons:
                pts = np.array(poly, dtype=np.int32)
                cv2.fillPoly(mask, [pts], 255)
        else:
            mask = np.full((self.ref_win_h, self.ref_win_w), 255, dtype=np.uint8)
            for poly in cfg.polygons:
                pts = np.array(poly, dtype=np.int32)
                cv2.fillPoly(mask, [pts], 0)

        # 叠加全部 HUD 禁区与 9 类硬黑名单矩形，杜绝任何像素漂入禁区
        for rect in self.hud_exclusion_rects:
            mask[rect.y1 : rect.y2, rect.x1 : rect.x2] = 0
        for zone in self.forbidden_zones:
            mask[zone.y1 : zone.y2, zone.x1 : zone.x2] = 0

        if effective_erode == 0:
            return mask, mask.copy()
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (effective_erode * 2 + 1, effective_erode * 2 + 1)
        )
        safe_mask = cv2.erode(mask, kernel)
        return mask, safe_mask


DEFAULT_CALIBRATION = VisionCalibration()


def _resize_bgr(src: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    sh, sw = src.shape[:2]
    if sw == dst_w and sh == dst_h:
        return src
    interp = cv2.INTER_AREA if (sw >= dst_w and sh >= dst_h) else cv2.INTER_LINEAR
    return cv2.resize(src, (dst_w, dst_h), interpolation=interp)


def detect_fullscreen_canvas_roi(
    bgr: np.ndarray,
    *,
    min_channel_threshold: int = 10,
    coarse_ratio_threshold: float = 0.05,
    active_ratio_threshold: float = 0.25,
) -> tuple[int, int, int, int] | None:
    """从全屏整窗原始 BGR 截图中精确检测 9:16 游戏画布边界 (x1, y1, x2, y2)，剔除黑边留白。

    采用两阶段边界定位：先用低阈值粗定位非黑列区间（避免横屏/带鱼屏宽黑边稀释行占比），
    再在有效内容带内用严格占比阈值精修上下与左右边界，并验证结果落在最小画布像素与
    9:16 安全比例门禁 [MIN_CANVAS_ASPECT, MAX_CANVAS_ASPECT] 内。
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
        return None
    h, w = bgr.shape[:2]
    non_black = bgr.max(axis=2) > int(min_channel_threshold)

    col_coarse = np.where(non_black.mean(axis=0) > float(coarse_ratio_threshold))[0]
    if col_coarse.size == 0:
        return None
    cx1_c = int(col_coarse[0])
    cx2_c = int(col_coarse[-1]) + 1

    row_frac = non_black[:, cx1_c:cx2_c].mean(axis=1)
    active_rows = np.where(row_frac > float(active_ratio_threshold))[0]
    if active_rows.size == 0:
        return None
    y1 = int(active_rows[0])
    y2 = int(active_rows[-1]) + 1

    col_frac = non_black[y1:y2, :].mean(axis=0)
    active_cols = np.where(col_frac > float(active_ratio_threshold))[0]
    if active_cols.size == 0:
        return None
    x1 = int(active_cols[0])
    x2 = int(active_cols[-1]) + 1

    cw = x2 - x1
    ch = y2 - y1
    if cw < MIN_CANVAS_W_PX or ch < MIN_CANVAS_H_PX:
        return None
    aspect = cw / max(1, ch)
    if not (MIN_CANVAS_ASPECT <= aspect <= MAX_CANVAS_ASPECT):
        return None
    return (x1, y1, x2, y2)


def normalize_to_ref_frame(
    bgr: np.ndarray,
    *,
    title_px: int | None = None,
    sidebar_expanded: bool | None = None,
    content_roi_px: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, bool]:
    """将任意合法等比缩放尺寸（含左侧栏展开态与全屏带黑边态）的整窗 BGR 截图归一化至 894×1674 基准坐标系（ADR-0018）。

    与 `WindowGeometry.canvas_roi_px()` 保持同口径：
    - 若显式传入 `content_roi_px=(x1, y1, x2, y2)`（全屏模式实测画布边界），直接裁取该 9:16
      画布区域缩放至 `894×1586`，顶部区域按需缩放或补黑至 `894×88` 后拼接输出；
    - 否则按固定标题栏像素高度 `title_px` 分离顶栏与下方 9:16 游戏画布，再分别归一化拼接。
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[0] == 0 or bgr.shape[1] == 0:
        raise ValueError("Expected non-empty 3-channel BGR image array")
    h, w = bgr.shape[:2]

    if content_roi_px is not None:
        rx1 = max(0, min(w - 1, int(content_roi_px[0])))
        ry1 = max(0, min(h - 1, int(content_roi_px[1])))
        rx2 = max(rx1 + 1, min(w, int(content_roi_px[2])))
        ry2 = max(ry1 + 1, min(h, int(content_roi_px[3])))
        raw_canvas = bgr[ry1:ry2, rx1:rx2]
        norm_canvas = _resize_bgr(raw_canvas, REF_CANVAS_W, REF_CANVAS_H)
        if ry1 > 0:
            norm_title = _resize_bgr(bgr[:ry1, rx1:rx2], REF_WIN_W, REF_TITLE_H)
        else:
            norm_title = np.zeros((REF_TITLE_H, REF_WIN_W, bgr.shape[2]), dtype=bgr.dtype)
        return np.vstack([norm_title, norm_canvas]), False

    eff_title_px = (
        max(0, min(h - 1, int(title_px)))
        if title_px is not None
        else (REF_TITLE_H if h > REF_TITLE_H else 0)
    )
    # 展开左侧福利栏时整窗宽高比约为 1722/1674 ≈ 1.028，收起态约为 894/1674 ≈ 0.534
    is_expanded = (
        bool(sidebar_expanded)
        if sidebar_expanded is not None
        else (w / max(1, h)) > SIDEBAR_EXPANDED_ASPECT_THRESHOLD
    )
    if (
        w == REF_WIN_W
        and h == REF_WIN_H
        and eff_title_px == REF_TITLE_H
        and not is_expanded
    ):
        return bgr, False

    raw_title = bgr[:eff_title_px, :]
    raw_canvas = bgr[eff_title_px:, :]
    if is_expanded:
        canvas_h = max(1, h - eff_title_px)
        crop_w = int(round(canvas_h * (REF_CANVAS_W / REF_CANVAS_H)))
        x1 = max(0, w - crop_w)
        raw_title = raw_title[:, x1:w]
        raw_canvas = raw_canvas[:, x1:w]

    norm_canvas = _resize_bgr(raw_canvas, REF_CANVAS_W, REF_CANVAS_H)
    if eff_title_px > 0 and raw_title.shape[0] > 0 and raw_title.shape[1] > 0:
        norm_title = _resize_bgr(raw_title, REF_WIN_W, REF_TITLE_H)
    else:
        norm_title = np.zeros((REF_TITLE_H, REF_WIN_W, bgr.shape[2]), dtype=bgr.dtype)
    norm = np.vstack([norm_title, norm_canvas])
    return norm, is_expanded


def crop_ref(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """安全裁剪基准坐标系下的子矩形 ROI。"""
    h, w = frame.shape[:2]
    cx1 = max(0, min(w, int(x1)))
    cy1 = max(0, min(h, int(y1)))
    cx2 = max(cx1, min(w, int(x2)))
    cy2 = max(cy1, min(h, int(y2)))
    return frame[cy1:cy2, cx1:cx2]


def check_forbidden_click(
    x_ref: float,
    y_ref: float,
    zones: Sequence[ForbiddenClickZone] | None = None,
    *,
    exempt_zones: Sequence[str] | frozenset[str] = (),
) -> str | None:
    """校验 (x_ref, y_ref) 是否命中 9 类高危付费/特权坐标硬黑名单；命中返回区域名，否则 None。

    安全红线：全部 8 类直接付费/钻石/VIP/扫荡禁区永远 100% 绝对零豁免，即便传入 exempt_zones 也会强制拦截。
    """
    active_zones = DEFAULT_FORBIDDEN_CLICK_ZONES if zones is None else zones
    raw_exempt = frozenset(exempt_zones) if exempt_zones else frozenset()
    effective_exempt = raw_exempt - DIRECT_PAID_FORBIDDEN_ZONES
    for zone in active_zones:
        if zone.name in effective_exempt:
            continue
        if zone.contains(x_ref, y_ref):
            return zone.name
    return None


def build_sea_mask_ref(
    anchor: str = "open_sea",
    erode_px: int = 20,
    calibration: VisionCalibration | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """基于标定配置构造标准 894×1674 外海二值掩码及内缩安全带 (raw_sea_mask, safe_click_mask)。"""
    cal = DEFAULT_CALIBRATION if calibration is None else calibration
    return cal.build_sea_mask(anchor=anchor, erode_px=erode_px)
