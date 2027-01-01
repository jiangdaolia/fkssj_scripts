"""防误充三层分级、不可伪造模态锚点证明与进程内强上下文证明签发核销机构（ADR-0013 / #363）。

职责单一且零视觉内部反向依赖：
- 10 类高危付费硬黑名单 Layer A/B/C 三层分级（Layer A 任何场景 100% 永不豁免）；
- 仅限视觉管线 / HudGate 基于当前实时帧签发的 `VerifiedAnchorProof`（覆盖背景右侧可遮挡列）；
- 声明式 `StrongContextRule` 注册表、`StrongContextProof` 与进程内唯一单帧单次消费机构
  `_StrongContextProofAuthority`（防伪造 / 防副本篡改 / 防重放 / 防跨帧复用）。
"""

from __future__ import annotations

import itertools
import math
import secrets
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Mapping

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
# 强上下文证明与单帧单次消费签发核销机构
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
        return math.hypot(float(x) - float(self.x), float(y) - float(self.y)) <= float(
            self.max_offset_px
        )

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


__all__ = [
    "CONTEXT_EXEMPTABLE_ZONES",
    "CONTEXT_PROOF_MAX_OFFSET_PX",
    "ContextKind",
    "ContextProofRejectedError",
    "DIRECT_PAID_FORBIDDEN_ZONES",
    "ForbiddenZoneLayer",
    "LAYER_A_GLOBAL_ZONES",
    "LAYER_B_SHADOWABLE_ZONES",
    "LAYER_C_LOCAL_PAID_ZONES",
    "MODAL_RIGHT_COL_ANCHOR_NAMES",
    "RADAR_PIN_ZONE_Y_RANGE",
    "REQUIRED_FORBIDDEN_ZONE_NAMES",
    "SHADOWABLE_BACKGROUND_ZONE",
    "STRONG_CONTEXT_KINDS",
    "STRONG_CONTEXT_RULES",
    "StrongContextProof",
    "StrongContextRule",
    "VerifiedAnchorProof",
    "WORLD_CTA_ACTION_WORDS",
    "_CONTEXT_PROOF_AUTHORITY",
    "_StrongContextProofAuthority",
    "_issue_strong_context_proof",
    "_issue_verified_anchor_proof",
    "forbidden_zone_layer",
    "get_strong_context_rule",
    "is_authentic_strong_context_proof",
    "is_valid_verified_anchor_proof",
    "redeem_strong_context_proof",
    "register_strong_context_rule",
]
