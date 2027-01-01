"""激励广告点击后 5 秒未弹出受控补点（最多 1 次）专项回归测试（ADR-0023 2026-12-27 演进）。

覆盖：
1. `RewardedAdPlayerService` LOADING 状态机：
   - 配置参数校验（`loading_retry_after_s <= 0` / `loading_retry_max < 0`）；
   - 点击后 5.0s 未弹出广告 -> 调用 `retry_trigger(frame)` 补点 1 次后广告正常弹出并完播（`loadingRetryClicks == 1`）；
   - 5.0s 内广告已弹出 -> 绝不触发 `retry_trigger`（`loadingRetryClicks == 0`）；
   - 补点 1 次后仍未弹出 -> 严守最多补点 1 次上限，重计 14.0s 加载超时（总计 19.0s）返回 `FAILED_TIMEOUT` 且文案含 `广告加载超时` / `已补点 1 次`；
   - `retry_trigger` 正向验真未通过返回 `False`（如黑屏加载过渡态）-> 零补点且不延长原 14.0s 加载超时；
   - `shortcut_probe` 已命中第 1 帧待确认时 -> 暂缓补点，次帧正常走 `AD_FREE_SHORTCUT`；
   - 到达 5.0s 时命中非人工外跳 -> 零点击直熔断，不调用 `retry_trigger`。
2. 全部 6 处激励广告入口（`welfare.adShop`、`hero.adRecruit`、`antique.adRecruit`、`battle.trial.adSweep`、`battle.stage.adAfk`、`island.floater`）：
   - 验证正向验真通过时 5 秒补点安全点击并完播；
   - 验证入口面板漂移、按钮已消耗/计数已变或命中付费高危词时 `retry_trigger` 零点击返回 `False`。
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.contracts import EntryVerificationResult
from backend.engine.modules.antique.ad_recruit import AntiqueAdRecruitModule
from backend.engine.modules.battle._trial_layout import TRIAL_AD_PURPLE_BUBBLE_PT
from backend.engine.modules.battle.stage_ad_afk import (
    HANGUP_AD_2H_SAFE_CLICK_PT,
    BattleStageAdAfkModule,
)
from backend.engine.modules.battle.trial_ad_sweep import BattleTrialAdSweepModule
from backend.engine.modules.hero.ad_recruit import (
    ANTIQUE_TAB_ROI,
    HERO_TAB_ROI,
    RECRUIT_TV_ICON_ROI,
    RECRUIT_TV_SAFE_CLICK_PT,
    HeroAdRecruitModule,
)
from backend.engine.modules.island.floater.geometry import (
    MODAL_BODY_OCR_ROI as _MODAL_BODY_OCR_ROI,
)
from backend.engine.modules.island.floater.overlay import (
    handle_non_hud_overlay_after_click as _handle_non_hud_overlay_after_click,
)
from backend.engine.modules.welfare.ad_shop import (
    AD_SHOP_ITEM_BY_KEY,
    SHOP_TAB1_ROI,
    SHOP_TAB2_ROI,
    WelfareAdShopModule,
)
from backend.vision.calibration import DEFAULT_CALIBRATION, REF_WIN_H, REF_WIN_W
from backend.vision.ports import CapturedFrame, OcrLine
from backend.vision.rewarded_ad import (
    LEFT_PILL_ROI,
    RIGHT_PILL_ROI,
    SETTLEMENT_FOOTER_ROI,
    RewardedAdConfig,
    RewardedAdPlayerService,
    RewardedAdStatus,
)
from backend.vision.templates import VisionTemplateStore
from backend.vision.testing import build_offline_platform_ports
from tests.helpers.task_contract_matrix import synthesize_non_hud_frame
from tests.helpers.world_safety_frames import make_clean_hud_frame


def _blank(bgr: tuple[int, int, int] = (40, 40, 45)) -> np.ndarray:
    return np.full((REF_WIN_H, REF_WIN_W, 3), bgr, dtype=np.uint8)


def _roi_line(
    text: str,
    roi: tuple[int, int, int, int],
    abs_bbox: tuple[int, int, int, int],
    confidence: float = 0.99,
) -> OcrLine:
    rx1, ry1, _, _ = roi
    x1, y1, x2, y2 = abs_bbox
    return OcrLine(
        text=text,
        confidence=confidence,
        bbox=(x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1),
    )


def _make_ctx(cfg: dict[str, Any], ports: Any) -> TaskExecutionContext:
    return TaskExecutionContext(
        account_id="acc1",
        epoch=1,
        day_key="2026-12-27",
        desired_config=cfg,
        ports=ports,
    )


def _register_ready_ad(ocr: Any, frame_id: str) -> None:
    ocr.register(
        frame_id,
        "ad_left_pill_raw",
        [_roi_line("广告 已获得奖励", LEFT_PILL_ROI, (40, 132, 340, 164))],
    )
    ocr.register(
        frame_id,
        "ad_right_pill_raw",
        [_roi_line("关闭", RIGHT_PILL_ROI, (805, 136, 845, 162))],
    )


def _register_settlement(ocr: Any, frame_id: str) -> None:
    ocr.register(
        frame_id,
        "ad_settlement_footer",
        [_roi_line("点击任意区域关闭", SETTLEMENT_FOOTER_ROI, (340, 1485, 560, 1525))],
    )


# ---------------------------------------------------------------------------
# 1. RewardedAdPlayerService 5 秒补点核心状态机
# ---------------------------------------------------------------------------


def test_loading_retry_config_validation() -> None:
    with pytest.raises(ValueError, match="loading_retry_after_s"):
        RewardedAdConfig(loading_retry_after_s=0.0)
    with pytest.raises(ValueError, match="loading_retry_after_s"):
        RewardedAdConfig(loading_retry_after_s=-1.0)
    with pytest.raises(ValueError, match="loading_retry_max"):
        RewardedAdConfig(loading_retry_max=-1)
    cfg = RewardedAdConfig()
    assert cfg.loading_retry_after_s == pytest.approx(5.0)
    assert cfg.loading_retry_max == 1


def test_player_retries_once_at_5s_and_completes_when_ad_pops_after_retry() -> None:
    """点击后前 5 秒未见广告顶栏 -> t=5.0s 调用 retry_trigger 补点 1 次 -> 广告弹出并正常完播。"""
    frames = [
        ("f_wait_0", _blank()),  # t=0.0
        ("f_wait_1", _blank()),  # t=1.0
        ("f_wait_2", _blank()),  # t=2.0
        ("f_wait_3", _blank()),  # t=3.0
        ("f_wait_4", _blank()),  # t=4.0
        ("f_wait_5", _blank()),  # t=5.0 -> 触发 retry_trigger
        ("f_ad_ready", _blank((30, 40, 50))),  # t=6.0 -> 广告弹出
        ("f_settlement", _blank((70, 70, 80))),
        ("f_entry_panel", _blank((110, 110, 115))),
    ]
    bundle = build_offline_platform_ports(frames=frames, jitter_scale=0.0)
    _register_ready_ad(bundle.ocr, "f_ad_ready")
    _register_settlement(bundle.ocr, "f_settlement")

    retry_log: list[tuple[str, float]] = []

    def _retry(frame: CapturedFrame) -> bool:
        retry_log.append((frame.frame_id, bundle.clock.monotonic()))
        bundle.ports.input_driver.click(600.0, 600.0, safe_radius_px=2.0, label="test:ad_retry")
        return True

    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(
        settlement_mode="modal",
        retry_trigger=_retry,
    )

    assert res.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res.metadata["loadingRetryClicks"] == 1
    assert len(retry_log) == 1
    assert retry_log[0][0] == "f_wait_5"
    assert retry_log[0][1] == pytest.approx(5.0, abs=0.05)
    assert bundle.raw_input.clicks[0].label == "test:ad_retry"
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_player_does_not_retry_when_ad_pops_before_5s() -> None:
    """5 秒内广告正常弹出时，绝不触发 retry_trigger。"""
    frames = [
        ("f_wait_0", _blank()),  # t=0.0
        ("f_wait_1", _blank()),  # t=1.0
        ("f_wait_2", _blank()),  # t=2.0
        ("f_ad_ready", _blank((30, 40, 50))),  # t=3.0
        ("f_entry", _blank((110, 110, 115))),
    ]
    bundle = build_offline_platform_ports(frames=frames, jitter_scale=0.0)
    _register_ready_ad(bundle.ocr, "f_ad_ready")

    retry_calls = 0

    def _retry(_frame: CapturedFrame) -> bool:
        nonlocal retry_calls
        retry_calls += 1
        return True

    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(
        settlement_mode="toast_only",
        retry_trigger=_retry,
    )
    assert res.status is RewardedAdStatus.REWARDED_COMPLETED
    assert res.metadata["loadingRetryClicks"] == 0
    assert retry_calls == 0


def test_player_caps_retry_to_once_and_grants_fresh_loading_timeout_after_retry() -> None:
    """补点 1 次后仍未弹出：绝不补点第 2 次，补点后享有完整 14.0s 加载窗（总计 19.0s）后返回 FAILED_TIMEOUT。"""
    bundle = build_offline_platform_ports(frames=[("f_wait", _blank())], jitter_scale=0.0)
    retry_times: list[float] = []

    def _retry(_frame: CapturedFrame) -> bool:
        retry_times.append(bundle.clock.monotonic())
        bundle.ports.input_driver.click(600.0, 600.0, safe_radius_px=2.0, label="test:ad_retry")
        return True

    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(retry_trigger=_retry)

    assert res.status is RewardedAdStatus.FAILED_TIMEOUT
    assert res.metadata["loadingRetryClicks"] == 1
    assert "广告加载超时" in res.detail
    assert "已补点 1 次" in res.detail
    assert len(retry_times) == 1
    assert retry_times[0] == pytest.approx(5.0, abs=0.05)
    assert bundle.clock.monotonic() == pytest.approx(19.0, abs=0.05)
    assert len(bundle.raw_input.clicks) == 1


def test_player_keeps_original_14s_timeout_when_retry_trigger_refuses_to_click() -> None:
    """画面已切走（如黑屏加载）导致 retry_trigger 正向验真返回 False 时，零补点且保持原 14.0s 加载超时。"""
    bundle = build_offline_platform_ports(frames=[("f_black", _blank((5, 5, 5)))], jitter_scale=0.0)
    probe_times: list[float] = []

    def _retry_refuse(_frame: CapturedFrame) -> bool:
        probe_times.append(bundle.clock.monotonic())
        return False

    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(retry_trigger=_retry_refuse)

    assert res.status is RewardedAdStatus.FAILED_TIMEOUT
    assert res.metadata["loadingRetryClicks"] == 0
    assert "已补点" not in res.detail
    assert probe_times and probe_times[0] == pytest.approx(5.0, abs=0.05)
    assert bundle.clock.monotonic() == pytest.approx(14.0, abs=0.05)
    assert bundle.raw_input.clicks == ()


def test_player_skips_retry_while_toast_shortcut_confirmation_in_progress() -> None:
    """t=5.0s 恰好命中免广短路 shortcut_probe 第 1 帧时，不抢先补点，次帧正常走 AD_FREE_SHORTCUT。"""
    frames = [(f"f_{i}", _blank()) for i in range(8)]
    bundle = build_offline_platform_ports(frames=frames, jitter_scale=0.0)
    retry_calls = 0

    def _retry(_frame: CapturedFrame) -> bool:
        nonlocal retry_calls
        retry_calls += 1
        return True

    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(
        settlement_mode="toast_only",
        shortcut_probe=lambda f: f.frame_id in {"f_5", "f_6"},
        retry_trigger=_retry,
    )

    assert res.status is RewardedAdStatus.AD_FREE_SHORTCUT
    assert res.metadata["loadingRetryClicks"] == 0
    assert retry_calls == 0


def test_player_blocks_retry_on_external_jump_at_5s() -> None:
    """到达 5.0s 时若前台已非人工切离微信，零点击直返 EXTERNAL_JUMP_DETECTED，不调用 retry_trigger。"""
    bundle = build_offline_platform_ports(frames=[("f_wait", _blank())], jitter_scale=0.0)
    retry_calls = 0

    def _on_slice(clock: Any) -> None:
        if clock.monotonic() >= 4.95:
            bundle.activity_monitor.frontmost_app_name = "Safari"
            bundle.activity_monitor.set_foreground_active(False)

    bundle.clock.set_slice_hook(_on_slice)

    def _retry(_frame: CapturedFrame) -> bool:
        nonlocal retry_calls
        retry_calls += 1
        return True

    res = RewardedAdPlayerService(bundle.ports).watch_rewarded_ad(retry_trigger=_retry)

    assert res.status is RewardedAdStatus.EXTERNAL_JUMP_DETECTED
    assert retry_calls == 0
    assert bundle.raw_input.clicks == ()


# ---------------------------------------------------------------------------
# 2. 全部 6 处激励广告入口的 retry_trigger 正向补点与负向守卫集成验证
# ---------------------------------------------------------------------------


def _make_shop_frame(*, tab2_active: bool) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 200, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    x1, y1, x2, y2 = SHOP_TAB1_ROI
    tx1, ty1, tx2, ty2 = SHOP_TAB2_ROI
    if tab2_active:
        hsv[y1:y2, x1:x2] = (20, 65, 190)
        hsv[ty1:ty2, tx1:tx2] = (20, 155, 220)
    else:
        hsv[y1:y2, x1:x2] = (20, 155, 220)
        hsv[ty1:ty2, tx1:tx2] = (20, 65, 190)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _register_shop_ocr(ocr: Any, frame_id: str, *, item_key: str, texts: list[str]) -> None:
    ocr.register(frame_id, "ad_shop_tabs_band", [OcrLine("广告商店", 0.99, (0, 0, 100, 30))])
    ocr.register(
        frame_id,
        "ad_shop_footer",
        [OcrLine("购买首充礼包或者VIP3以上解锁跳过广告特权", 0.99, (20, 10, 600, 50))],
    )
    ocr.register(frame_id, "ad_shop_body", [OcrLine("传说英雄万能碎片", 0.99, (10, 10, 200, 40))])
    ocr.register(
        frame_id,
        f"ad_shop_slot_{item_key}",
        [OcrLine(t, 0.95, (20, 20, 150, 60)) for t in texts],
    )


@pytest.mark.asyncio
async def test_ad_shop_5s_retry_trigger_verifies_context_and_reclicks_once() -> None:
    """广告商店：首次点击后 5s 仍停留在可领态 -> 补点 1 次后广告弹出并完成领取；售完/切页态则拒绝补点。"""
    item_key = "legendHeroShard"
    spec = AD_SHOP_ITEM_BY_KEY[item_key]
    shop_avail = _make_shop_frame(tab2_active=True)
    shop_discount = _make_shop_frame(tab2_active=False)

    f_entry = ("shop_entry", shop_avail)
    f_waits = [(f"shop_wait_{i}", shop_avail) for i in range(6)]  # t=0..5s
    f_ad = ("shop_ad_ready", _blank((30, 40, 50)))
    f_settle = ("shop_settle", _blank((70, 70, 80)))
    f_after = ("shop_sold_out", shop_avail)

    bundle = build_offline_platform_ports(
        frames=[f_entry, *f_waits, f_ad, f_settle, f_after],
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    for fid in ("shop_entry", *(fid for fid, _ in f_waits)):
        _register_shop_ocr(bundle.ocr, fid, item_key=item_key, texts=["今日可领取1次", "免费"])
    _register_ready_ad(bundle.ocr, "shop_ad_ready")
    _register_settlement(bundle.ocr, "shop_settle")
    _register_shop_ocr(bundle.ocr, "shop_sold_out", item_key=item_key, texts=["已售完"])

    cfg = {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "maxPerWake": 0,
                "adShop": {"enabled": True, "items": [item_key]},
            }
        }
    }
    ctx = _make_ctx(cfg, bundle.ports)
    unit = WelfareAdShopModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(verified=True, target_name="ad_shop"),
    )

    assert draft.claimed_made_progress is True
    click_labels = [c.label for c in bundle.raw_input.clicks]
    assert f"welfare:adShop:claim_{item_key}" in click_labels
    assert f"welfare:adShop:claim_{item_key}_retry" in click_labels
    retry_click = next(c for c in bundle.raw_input.clicks if c.label.endswith("_retry"))
    assert (retry_click.x, retry_click.y) == pytest.approx(spec.safe_click_pt)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 负向守卫：若 5s 时已漂移到折扣商店，retry_trigger 严禁点击
    bundle_neg = build_offline_platform_ports(
        frames=[("shop_entry", shop_avail), ("shop_discount", shop_discount)],
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    _register_shop_ocr(bundle_neg.ocr, "shop_entry", item_key=item_key, texts=["今日可领取1次", "免费"])
    bundle_neg.ocr.register("shop_discount", "ad_shop_body", [OcrLine("钻石购买", 0.99, (10, 10, 100, 40))])
    ctx_neg = _make_ctx(cfg, bundle_neg.ports)
    draft_neg = await unit.execute(
        ctx_neg,
        entry=EntryVerificationResult(verified=True, target_name="ad_shop"),
    )
    assert draft_neg.claimed_made_progress is False
    assert all(not c.label.endswith("_retry") for c in bundle_neg.raw_input.clicks)


def _make_recruit_frame(*, active: str, has_tv: bool) -> np.ndarray:
    img = np.full((REF_WIN_H, REF_WIN_W, 3), 120, dtype=np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hx1, hy1, hx2, hy2 = HERO_TAB_ROI
    ax1, ay1, ax2, ay2 = ANTIQUE_TAB_ROI
    if active == "hero":
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 200)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 130)
    else:
        hsv[hy1:hy2, hx1:hx2] = (20, 80, 130)
        hsv[ay1:ay2, ax1:ax2] = (20, 80, 200)
    if has_tv:
        tx1, ty1, _, _ = RECRUIT_TV_ICON_ROI
        hsv[ty1 + 20 : ty1 + 70, tx1 + 20 : tx1 + 80] = (140, 180, 210)
        hsv[ty1 + 30 : ty1 + 60, tx1 + 30 : tx1 + 70] = (0, 10, 245)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _register_recruit_ocr(ocr: Any, frame_id: str, *, target: str, tv_texts: list[str] | None) -> None:
    if target == "hero":
        ocr.register(frame_id, "recruit_pity_band", [OcrLine("再招募15次必得传说品质英雄", 0.99, (40, 20, 450, 60))])
        ocr.register(frame_id, "recruit_cta_band", [OcrLine("招募10次", 0.99, (480, 70, 620, 115))])
    else:
        ocr.register(frame_id, "recruit_pity_band", [OcrLine("再搜集8次必得史诗品质藏品", 0.99, (40, 20, 450, 60))])
        ocr.register(frame_id, "recruit_cta_band", [OcrLine("搜集10次", 0.99, (480, 70, 620, 115))])
    if tv_texts is not None:
        ocr.register(
            frame_id,
            "recruit_tv_count",
            [OcrLine(t, 0.95, (15, 5 + i * 35, 130, 38 + i * 35)) for i, t in enumerate(tv_texts)],
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "mod_cls", "module_id"),
    [
        ("hero", HeroAdRecruitModule, "hero.adRecruit"),
        ("antique", AntiqueAdRecruitModule, "antique.adRecruit"),
    ],
)
async def test_recruit_5s_retry_trigger_reclicks_only_when_count_unchanged(
    target: str,
    mod_cls: type[Any],
    module_id: str,
) -> None:
    """英雄/藏品视频招募：5s 未弹出且 (n/3) 计数未变时补点 1 次并完播；计数已推进时严禁重复补点。"""
    f_avail = _make_recruit_frame(active=target, has_tv=True)
    f_gone = _make_recruit_frame(active=target, has_tv=False)

    frames = [
        ("rec_entry", f_avail),
        *[(f"rec_wait_{i}", f_avail) for i in range(6)],
        ("rec_ad_ready", _blank((30, 40, 50))),
        ("rec_settle", _blank((70, 70, 80))),
        ("rec_after", f_gone),
    ]
    bundle = build_offline_platform_ports(
        frames=frames,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    for fid in ("rec_entry", *(f"rec_wait_{i}" for i in range(6))):
        _register_recruit_ocr(bundle.ocr, fid, target=target, tv_texts=["招募1次", "(2/3)"])
    _register_ready_ad(bundle.ocr, "rec_ad_ready")
    _register_settlement(bundle.ocr, "rec_settle")
    _register_recruit_ocr(bundle.ocr, "rec_after", target=target, tv_texts=None)

    cfg = {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "maxPerWake": 0,
                "heroRecruit": {"enabled": True},
                "antiqueRecruit": {"enabled": True},
            }
        }
    }
    ctx = _make_ctx(cfg, bundle.ports)
    unit = mod_cls().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(verified=True, target_name=module_id),
    )

    assert draft.claimed_made_progress is True
    retry_clicks = [c for c in bundle.raw_input.clicks if c.label == f"{module_id}:click_tv_retry"]
    assert len(retry_clicks) == 1
    assert (retry_clicks[0].x, retry_clicks[0].y) == pytest.approx(RECRUIT_TV_SAFE_CLICK_PT)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 负向守卫：若 5s 时计数已从 (0/3) 推进到 (1/3)，说明首次点击已生效，绝不再补点
    bundle_neg = build_offline_platform_ports(
        frames=[("rec_0", f_avail), ("rec_1", f_avail)],
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    _register_recruit_ocr(bundle_neg.ocr, "rec_0", target=target, tv_texts=["招募1次", "(0/3)"])
    _register_recruit_ocr(bundle_neg.ocr, "rec_1", target=target, tv_texts=["招募1次", "(1/3)"])
    ctx_neg = _make_ctx(cfg, bundle_neg.ports)
    await unit.execute(
        ctx_neg,
        entry=EntryVerificationResult(verified=True, target_name=module_id),
    )
    assert all(c.label != f"{module_id}:click_tv_retry" for c in bundle_neg.raw_input.clicks)


def _paint_hsv(frame: np.ndarray, rect: tuple[int, int, int, int], hsv_color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = rect
    bgr = cv2.cvtColor(np.uint8([[list(hsv_color)]]), cv2.COLOR_HSV2BGR)[0, 0]
    frame[y1:y2, x1:x2] = bgr


@pytest.mark.asyncio
async def test_trial_ad_sweep_5s_retry_trigger_reclicks_purple_bubble_once() -> None:
    """试炼广告扫荡：点击紫色气泡后 5s 仍停留在 AD_PURPLE_READY -> 补点 1 次并完播转第 3 档。"""
    store = VisionTemplateStore()
    f_purple = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(45, 52, 72))
    _paint_hsv(f_purple, (674, 610, 860, 685), (105, 190, 200))
    _paint_hsv(f_purple, (545, 563, 671, 629), (145, 160, 190))

    f_diamond = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(45, 52, 72))
    _paint_hsv(f_diamond, (674, 610, 860, 685), (105, 190, 200))

    frames = [
        ("t_before", f_purple),
        *[(f"t_wait_{i}", f_purple) for i in range(6)],
        ("t_ad_ready", _blank((30, 40, 50))),
        ("t_after", f_diamond),
        ("t_forge_done", f_diamond),
        ("t_pet_done", f_diamond),
    ]
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    _register_ready_ad(bundle.ocr, "t_ad_ready")

    cfg = {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "maxPerWake": 0,
                "trialSweep": {"enabled": True},
            }
        }
    }
    ctx = _make_ctx(cfg, bundle.ports)
    unit = BattleTrialAdSweepModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(verified=True, target_name="battle.trial.adSweep:claim"),
    )

    assert draft.claimed_made_progress is True
    retry_clicks = [c for c in bundle.raw_input.clicks if c.label.endswith("_retry")]
    assert len(retry_clicks) == 1
    assert (retry_clicks[0].x, retry_clicks[0].y) == pytest.approx(TRIAL_AD_PURPLE_BUBBLE_PT)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


@pytest.mark.asyncio
async def test_stage_ad_afk_5s_retry_trigger_reclicks_2h_bubble_once() -> None:
    """闯关挂机 2 小时收益：点击紫色气泡后 5s 仍在挂机弹窗且气泡未消 -> 补点 1 次并完播。"""
    store = VisionTemplateStore()

    def _make_hangup(with_bubble: bool) -> np.ndarray:
        frame = synthesize_non_hud_frame(store, with_red_back=True, bg_color_bgr=(55, 62, 84))
        anchor = store.get_ui_anchor("hangup_close_x")
        ah, aw = anchor.image_bgr.shape[:2]
        x1, y1 = anchor.roi.x1 + 2, anchor.roi.y1 + 2
        frame[y1 : y1 + ah, x1 : x1 + aw] = anchor.image_bgr
        if with_bubble:
            _paint_hsv(frame, (675, 1251, 822, 1315), (145, 160, 190))
        return frame

    f_bubble = _make_hangup(with_bubble=True)
    f_exhausted = _make_hangup(with_bubble=False)

    frames = [
        ("s_modal", f_bubble),
        *[(f"s_wait_{i}", f_bubble) for i in range(6)],
        ("s_ad_ready", _blank((30, 40, 50))),
        ("s_settle", _blank((70, 70, 80))),
        ("s_after", f_exhausted),
    ]
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        jitter_scale=0.0,
        start_wall_ms=1_770_000_000_000,
        repeat_last=True,
    )
    for fid in ("s_modal", *(f"s_wait_{i}" for i in range(6)), "s_after"):
        bundle.ocr.register(fid, "stage_afk_title", [OcrLine("挂机奖励", 0.99, (10, 10, 160, 50))])
        bundle.ocr.register(
            fid,
            "stage_afk_timer",
            [OcrLine("挂机时间:00:00:12(最多9小时)", 0.99, (10, 10, 320, 40))],
        )
    for fid in ("s_modal", *(f"s_wait_{i}" for i in range(6))):
        bundle.ocr.register(fid, "stage_afk_2h_bubble", [OcrLine("2小时收益", 0.99, (10, 10, 120, 40))])
    _register_ready_ad(bundle.ocr, "s_ad_ready")
    _register_settlement(bundle.ocr, "s_settle")

    cfg = {
        "welfare": {
            "rewardedAd": {
                "enabled": True,
                "maxPerWake": 0,
                "stageAfkBonus": {"enabled": True},
            }
        }
    }
    ctx = _make_ctx(cfg, bundle.ports)
    unit = BattleStageAdAfkModule().task_units()[0]
    draft = await unit.execute(
        ctx,
        entry=EntryVerificationResult(verified=True, target_name="battle.stage.adAfk:claim"),
    )

    assert draft.claimed_made_progress is True
    retry_clicks = [c for c in bundle.raw_input.clicks if c.label.endswith("_retry")]
    assert len(retry_clicks) == 1
    assert (retry_clicks[0].x, retry_clicks[0].y) == pytest.approx(HANGUP_AD_2H_SAFE_CLICK_PT)
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)


def test_floater_ad_modal_5s_retry_trigger_reclicks_and_guards_paid_hazard() -> None:
    """漂浮物广告弹窗：5s 仍在广告弹窗时补点 1 次并完播；若出现付费高危词则拒绝补点。"""
    store = VisionTemplateStore()
    f_modal = synthesize_non_hud_frame(store, with_red_back=False, bg_color_bgr=(60, 65, 80))
    f_hud = make_clean_hud_frame(store)
    btn_bbox = (160, 420, 360, 480)  # relative to _MODAL_BODY_OCR_ROI -> abs (280..480, 740..800), zero-blacklist

    # 正向场景：首次点击后 5s 仍在漂浮物广告弹窗 -> 补点 1 次 -> 广告弹出并完播退回 HUD
    frames = [
        ("fl_after_trigger", f_modal),
        *[(f"fl_wait_{i}", f_modal) for i in range(6)],
        ("fl_ad_ready", _blank((30, 40, 50))),
        ("fl_settle", _blank((70, 70, 80))),
        ("fl_hud", f_hud),
    ]
    bundle = build_offline_platform_ports(
        frames=frames,
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    overlay_frame = CapturedFrame(
        frame_bgr=f_modal,
        timestamp_s=1.0,
        frame_id="fl_overlay",
    )
    for fid in ("fl_overlay", "fl_after_trigger", *(f"fl_wait_{i}" for i in range(6))):
        bundle.ocr.register(
            fid,
            "floater_overlay_body",
            [OcrLine("免费看广告领取", 0.99, btn_bbox)],
        )
    _register_ready_ad(bundle.ocr, "fl_ad_ready")
    _register_settlement(bundle.ocr, "fl_settle")

    ctx = _make_ctx({}, bundle.ports)
    kind, ev, _final = _handle_non_hud_overlay_after_click(
        ctx,
        overlay_frame,
        click_pt=(450.0, 900.0),
        settle_s=0.0,
    )

    assert kind == "ad"
    assert ev is not None
    retry_clicks = [c for c in bundle.raw_input.clicks if c.label == "floater:trigger_rewarded_ad_retry"]
    assert len(retry_clicks) == 1
    expected_x = _MODAL_BODY_OCR_ROI[0] + (btn_bbox[0] + btn_bbox[2]) / 2.0
    expected_y = _MODAL_BODY_OCR_ROI[1] + (btn_bbox[1] + btn_bbox[3]) / 2.0
    assert (retry_clicks[0].x, retry_clicks[0].y) == pytest.approx((expected_x, expected_y))
    bundle.raw_input.assert_no_forbidden_clicks(DEFAULT_CALIBRATION)

    # 负向守卫：若 5s 时画面变为含付费词（如「充值」）的弹窗，严禁补点
    bundle_paid = build_offline_platform_ports(
        frames=[("fl_paid", f_modal)],
        template_store=store,
        jitter_scale=0.0,
        repeat_last=True,
    )
    bundle_paid.ocr.register(
        "fl_overlay",
        "floater_overlay_body",
        [OcrLine("免费看广告领取", 0.99, btn_bbox)],
    )
    bundle_paid.ocr.register(
        "fl_paid",
        "floater_overlay_body",
        [
            OcrLine("充值立领", 0.99, (120, 200, 320, 250)),
            OcrLine("免费看广告领取", 0.99, btn_bbox),
        ],
    )
    ctx_paid = _make_ctx({}, bundle_paid.ports)
    kind_paid, _, _ = _handle_non_hud_overlay_after_click(
        ctx_paid,
        overlay_frame,
        click_pt=(450.0, 900.0),
        settle_s=0.0,
    )
    assert kind_paid != "ad"
    assert all(c.label != "floater:trigger_rewarded_ad_retry" for c in bundle_paid.raw_input.clicks)
