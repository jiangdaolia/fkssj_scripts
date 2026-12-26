"""海兽培育室一期自动领取、自动培育与每日养一只模块（`island.pet.breed`）。

职责边界（一期核心闭环）：
- 注册薄宿主 `IslandPetBreedModule(module_id="island.pet.breed", target_card="海兽")`，
  暴露一等自治任务单元 `island.pet.breed:breed`（`P3` / `CYCLE` / `preemptible=True` / `leaves_clean_hud=True`）；
- 冷却门禁：从 `runtime_state["cooldowns"]["island.pet.breed:breed_next_due_at"]` 读取下次唤醒时间戳，
  未到期返回 `waiting_schedule(persistent=True)` 零点击跳过；
- 到期流程：
  1. 从干净主界面点击左侧快捷栏 `PET_SHORTCUT_PT (65, 775)` 进入海兽培育室并验真；
  2. 若面板顶部右侧存在「可领取」卡片且 `claim=True`，点击左偏零黑名单安全点 `(730, 585)`，
     消解「恭喜获得」弹窗并复核「可领取」消失作为正交证据；
  3. 遍历已解锁空槽（严格跳过 `locked` 锁位）：
     - 若开启 `dailyBreed` 且今日（`Asia/Shanghai`）尚未完成每日养一只，优先按 `daily_only=True`
       安排最低品质（不升档）培育，成功后落盘当日计数（重连不重置）；
     - 若开启 `breed`，按 `breedMinQuality` 上限由低到高（蓝→紫→橙→红）、同品质按 `breedSpecies` 轮换，
       结合 `universal` 精确同步「快速兑换」勾选框，点击安全右半区 `(525, 1575)` 启动培育；
     - 每次点击后以槽位状态跃迁（进入 `breeding` 态或空槽减少）作为正交证据；
  4. 汇总所有 `breeding` 槽位最短剩余倒计时，通过 `EngineSink.update_module_cooldowns` 持久化精准唤醒时间；
- 严守零付费红线：绝不点击「自动培育」、「升级」、「兑换」、「海兽一览」、「喂养TA」或任何钻石弹窗。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any

from backend.engine.core.context import CycleContext, TaskExecutionContext
from backend.engine.core.contracts import (
    ActionEvidence,
    AutonomousTaskUnit,
    BaseAutonomousTask,
    BaseGameplayModule,
    CardContribution,
    EligibilityView,
    EntryVerificationResult,
    FinishScope,
    ModuleDescriptor,
    PriorityTier,
    TaskDescriptor,
    TaskEligibility,
    TaskEventContribution,
    TaskExecutionDraft,
    TaskRole,
    WithdrawReason,
)
from backend.engine.mock_engine import SHANGHAI_TZ
from backend.engine.modules.island._pet_breed_vision import (
    PET_BREED_COOLDOWN_KEY,
    PET_BREED_DEFAULT_RETRY_COOLDOWN_S,
    PET_BREED_FINISH_BUFFER_MS,
    PET_CLAIM_CARD_SAFE_PT,
    PET_CONGRATS_FOOTER_ROI,
    PET_CONGRATS_ROI,
    PET_DEFAULT_SPECIES_TABS,
    PET_QUALITY_BY_CODE,
    PET_QUALITY_SPECS,
    PET_REWARD_DISMISS_PT,
    PET_SHORTCUT_PT,
    PET_START_BREED_SAFE_PT,
    PET_UNIVERSAL_CHECKBOX_PT,
    PetBreedPanelObservation,
    PetBreedResult,
    PetGeneStockSlot,
    choose_pet_breed_candidate,
    default_pet_gene_name,
    is_pet_congrats_modal,
    is_pet_universal_checkbox_checked,
    normalize_pet_species_list,
    observe_pet_breed_panel,
    resolve_allowed_pet_qualities,
    resolve_pet_card_center,
    resolve_rotated_pet_species,
)
from backend.engine.modules.island._pet_card import (
    PET_BREED_RUNTIME_SNAPSHOT_KEY,
    PET_CARD_NAME,
    build_pet_breed_card,
)
from backend.engine.modules.island._supply_helpers import (
    _STAGE1_CAMERA_RESET_KEY,
    live_now_ms,
)
from backend.engine.modules.island._vision_helpers import (
    RED_BACK_PT,
    capture_frame,
    is_clean_hud_frame,
    ocr_roi,
    post_click_settle_s,
    raise_if_interrupted,
    safe_click,
)
from backend.vision.ports import CapturedFrame

PET_BREED_MODULE_ID = "island.pet.breed"
PET_BREED_TASK_ID = "island.pet.breed:breed"
_PET_BREED_OUTPUT_KEY = "island.pet.breed:breed"
_ENTRY_OBS_KEY = "island.pet.breed:_entry_obs"
_MAX_RECENT_OPS = 10
_MAX_BREED_SLOTS_PER_RUN = 3


def _has_red_back_button(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    ports = getattr(ctx, "ports", None)
    if ports is None:
        return False
    try:
        return bool(ports.vision.check_clean_hud(frame.frame_bgr).has_red_back_button)
    except RuntimeError:
        return False


def _pet_cfg_slice(cfg_source: Any) -> Mapping[str, Any]:
    raw = cfg_source.get_config_slice("island", "pet")
    return raw if isinstance(raw, Mapping) else {}


def is_pet_breed_enabled(cfg_source: Any) -> bool:
    cfg = _pet_cfg_slice(cfg_source)
    if not bool(cfg.get("enabled", False)):
        return False
    return (
        bool(cfg.get("claim", True))
        or bool(cfg.get("breed", False))
        or bool(cfg.get("dailyBreed", False))
    )


def _today_shanghai_str(now_ms: int) -> str:
    return datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%Y-%m-%d")


def _next_shanghai_midnight_ms(now_ms: int) -> int:
    dt = datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ)
    next_day = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return int(next_day.timestamp() * 1000) + 5_000


def _format_op_time(now_ms: int) -> str:
    return datetime.fromtimestamp(now_ms / 1000.0, tz=SHANGHAI_TZ).strftime("%H:%M:%S")


def _read_stored_next_due_ms(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> int | None:
    if not isinstance(runtime_state, Mapping):
        return None
    cooldowns = runtime_state.get("cooldowns")
    if not isinstance(cooldowns, Mapping):
        return None
    raw = cooldowns.get(f"{module_id}:{PET_BREED_COOLDOWN_KEY}")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _read_snapshot_dict(runtime_state: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(runtime_state, Mapping):
        return {}
    raw = runtime_state.get(PET_BREED_RUNTIME_SNAPSHOT_KEY)
    return dict(raw) if isinstance(raw, Mapping) else {}


def _read_daily_state_dict(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
) -> dict[str, Any]:
    if not isinstance(runtime_state, Mapping):
        return {}
    ds = runtime_state.get("daily_state")
    if isinstance(ds, Mapping):
        mod_ds = ds.get(module_id)
        if isinstance(mod_ds, Mapping):
            return dict(mod_ds)
    return {}


def _is_daily_breed_done_today(
    runtime_state: Mapping[str, Any] | None,
    module_id: str,
    now_ms: int,
) -> bool:
    today = _today_shanghai_str(now_ms)
    daily_state = _read_daily_state_dict(runtime_state, module_id)
    if daily_state.get("dailyBreedDate") == today and bool(daily_state.get("dailyBreedDone")):
        return True
    snap = _read_snapshot_dict(runtime_state)
    return snap.get("dailyBreedDate") == today and bool(snap.get("dailyBreedDone"))


async def _persist_pet_breed_state(
    ctx: TaskExecutionContext,
    *,
    module_id: str,
    next_due_at_ms: int,
    now_ms: int,
    snapshot_payload: Mapping[str, Any],
    daily_breed_done: bool,
    last_bred_species: str | None,
) -> None:
    """持久化海兽培育室冷却时间戳、`dailyBreed` 当日计数与轮换游标。"""
    namespaced_key = f"{module_id}:{PET_BREED_COOLDOWN_KEY}"
    cooldowns = dict(ctx.runtime_state.get("cooldowns") or {})
    cooldowns[namespaced_key] = int(next_due_at_ms)

    today = _today_shanghai_str(now_ms)
    daily_payload = {
        "dailyBreedDate": today if daily_breed_done else snapshot_payload.get("dailyBreedDate", ""),
        "dailyBreedDone": bool(daily_breed_done),
        "lastBredSpecies": last_bred_species,
    }
    daily_state_all = dict(ctx.runtime_state.get("daily_state") or {})
    daily_state_all[module_id] = dict(daily_payload)

    if hasattr(ctx, "update_module_cooldowns"):
        if ctx.sink is None or hasattr(ctx.sink, "update_module_cooldowns"):
            await ctx.update_module_cooldowns(
                module_id,
                {PET_BREED_COOLDOWN_KEY: int(next_due_at_ms)},
            )
    if ctx.sink is not None and hasattr(ctx.sink, "update_module_daily_state"):
        await ctx.sink.update_module_daily_state(
            ctx.account_id,
            module_id,
            daily_payload,
            now_ms=now_ms,
        )

    updated_rt = dict(ctx.runtime_state)
    merged_cooldowns = dict(updated_rt.get("cooldowns") or {})
    merged_cooldowns[namespaced_key] = int(next_due_at_ms)
    updated_rt["cooldowns"] = merged_cooldowns
    updated_rt["daily_state"] = daily_state_all
    updated_rt[PET_BREED_RUNTIME_SNAPSHOT_KEY] = dict(snapshot_payload)
    ctx.runtime_state = updated_rt
    legacy = ctx.as_legacy_cycle_context() if hasattr(ctx, "as_legacy_cycle_context") else None
    if legacy is not None:
        legacy.runtime_state = dict(updated_rt)


def _update_gene_slots_from_obs(
    gene_slots: dict[tuple[str, str], PetGeneStockSlot],
    obs: PetBreedPanelObservation,
    *,
    tab_species: str | None,
) -> None:
    """将当前帧卡面与详情观测合入海兽基因库存矩阵（详情栏优先覆盖卡面数字）。"""
    effective_species = obs.active_species or tab_species
    if not effective_species:
        return

    if obs.card_fractions:
        for spec in PET_QUALITY_SPECS:
            if spec.code not in obs.card_fractions:
                continue
            card_stock, card_need, card_center = obs.card_fractions[spec.code]
            key = (effective_species, spec.code)
            existing = gene_slots.get(key)
            gene_slots[key] = PetGeneStockSlot(
                species=effective_species,
                quality_code=spec.code,
                material_name=(
                    existing.material_name
                    if (existing and existing.material_name)
                    else default_pet_gene_name(effective_species, spec.code)
                ),
                material_stock=(
                    existing.material_stock
                    if (existing and existing.material_stock is not None)
                    else card_stock
                ),
                material_need=card_need or spec.material_need,
                universal_stock=(existing.universal_stock if existing is not None else None),
                gold_cost=(existing.gold_cost if existing is not None else spec.gold_cost),
                duration_text=(
                    existing.duration_text
                    if existing is not None
                    else spec.default_duration_text
                ),
                card_center=card_center,
            )

    if obs.active_quality in PET_QUALITY_BY_CODE:
        q_code = obs.active_quality
        spec = PET_QUALITY_BY_CODE[q_code]
        key = (effective_species, q_code)
        existing = gene_slots.get(key)
        gene_slots[key] = PetGeneStockSlot(
            species=effective_species,
            quality_code=q_code,
            material_name=obs.material_name
            or (existing.material_name if existing else default_pet_gene_name(effective_species, q_code)),
            material_stock=(
                obs.dedicated_stock
                if obs.dedicated_stock is not None
                else (existing.material_stock if existing else None)
            ),
            material_need=obs.material_need or spec.material_need,
            universal_stock=(
                obs.universal_stock
                if obs.universal_stock is not None
                else (existing.universal_stock if existing else None)
            ),
            gold_cost=obs.gold_cost or spec.gold_cost,
            duration_text=obs.duration_text or spec.default_duration_text,
            card_center=resolve_pet_card_center(q_code, obs.card_fractions),
        )


def _sync_universal_for_quality(
    gene_slots: dict[tuple[str, str], PetGeneStockSlot],
    *,
    quality_code: str,
    universal_stock: int | None,
) -> None:
    """同品质万能海兽图纸跨品种共享，读取一次后同步补齐。"""
    if universal_stock is None:
        return
    for key, slot in list(gene_slots.items()):
        if key[1] == quality_code and slot.universal_stock is None:
            gene_slots[key] = PetGeneStockSlot(
                species=slot.species,
                quality_code=slot.quality_code,
                material_name=slot.material_name,
                material_stock=slot.material_stock,
                material_need=slot.material_need,
                universal_stock=universal_stock,
                gold_cost=slot.gold_cost,
                duration_text=slot.duration_text,
                card_center=slot.card_center,
            )


def _check_congrats_overlay(ctx: TaskExecutionContext, frame: CapturedFrame) -> bool:
    top_lines = ocr_roi(ctx, frame, PET_CONGRATS_ROI, roi_name="pet_breed_congrats_top")
    if is_pet_congrats_modal(top_lines):
        return True
    foot_lines = ocr_roi(ctx, frame, PET_CONGRATS_FOOTER_ROI, roi_name="pet_breed_congrats_footer")
    return is_pet_congrats_modal(foot_lines)


def _resolve_retry_cooldown_s(ctx: TaskExecutionContext) -> int:
    basic_cfg = ctx.get_config_slice("basic")
    if isinstance(basic_cfg, Mapping):
        raw = basic_cfg.get("reconnectInterval")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            return max(300, min(PET_BREED_DEFAULT_RETRY_COOLDOWN_S, int(raw) * 60))
    return PET_BREED_DEFAULT_RETRY_COOLDOWN_S


class IslandPetBreedTask(BaseAutonomousTask):
    """海兽培育室一期自动领取、自动培育与每日养一只自治任务单元（`island.pet.breed:breed`）。"""

    descriptor = TaskDescriptor(
        task_id=PET_BREED_TASK_ID,
        display_name="海兽培育室自动培育",
        group_display_name="海兽",
        role=TaskRole.STANDALONE,
        default_tier=PriorityTier.P3,
        default_order=60,
        finish_scope=FinishScope.CYCLE,
        preemptible=True,
        leaves_clean_hud=True,
        watched_config_paths=(
            ("island", "pet", "enabled"),
            ("island", "pet", "claim"),
            ("island", "pet", "breed"),
            ("island", "pet", "breedSpecies"),
            ("island", "pet", "breedMinQuality"),
            ("island", "pet", "universal"),
            ("island", "pet", "dailyBreed"),
            ("basic", "reconnectInterval"),
        ),
        implemented_config_paths=(
            "island.pet.enabled",
            "island.pet.claim",
            "island.pet.breed",
            "island.pet.breedSpecies",
            "island.pet.breedMinQuality",
            "island.pet.universal",
            "island.pet.dailyBreed",
        ),
    )

    def __init__(self, *, module_id: str = PET_BREED_MODULE_ID) -> None:
        self._module_id = module_id

    def evaluate_eligibility(self, view: EligibilityView) -> TaskEligibility:
        if not is_pet_breed_enabled(view):
            return TaskEligibility.disabled("switch_disabled")
        next_due = _read_stored_next_due_ms(view.runtime_state, self._module_id)
        if next_due is not None and view.now_ms < next_due:
            return TaskEligibility.waiting_schedule(
                next_due,
                reason="pet_breed_cooldown",
                persistent=True,
            )
        return TaskEligibility.runnable()

    async def enter(
        self,
        ctx: TaskExecutionContext,
        *,
        session: Any = None,
    ) -> EntryVerificationResult:
        _ = session
        raise_if_interrupted(ctx)
        ctx.set_module_output(_ENTRY_OBS_KEY, None)

        wait_s = post_click_settle_s(ctx)
        settle = max(0.8, wait_s) if wait_s > 0.0 else wait_s

        # 点击左侧快捷栏海兽培育室入口（最多尝试 2 次，兼容先消解意外浮层）
        for attempt in range(2):
            raise_if_interrupted(ctx)
            safe_click(
                ctx,
                PET_SHORTCUT_PT[0],
                PET_SHORTCUT_PT[1],
                label=f"pet_breed:open_shortcut_{attempt + 1}",
                settle_s=settle,
            )
            frame = capture_frame(ctx)
            obs = observe_pet_breed_panel(ctx, frame)
            if obs.is_pet_breed_panel:
                ctx.set_module_output(_ENTRY_OBS_KEY, obs)
                return EntryVerificationResult.ok()
            if _check_congrats_overlay(ctx, frame):
                safe_click(
                    ctx,
                    PET_REWARD_DISMISS_PT[0],
                    PET_REWARD_DISMISS_PT[1],
                    label="pet_breed:dismiss_entry_congrats",
                    settle_s=settle,
                )

        return EntryVerificationResult.failed("pet_breed_panel_not_verified")

    async def execute(
        self,
        ctx: TaskExecutionContext,
        *,
        entry: EntryVerificationResult | None = None,
        session: Any = None,
    ) -> TaskExecutionDraft:
        _ = (entry, session)
        raise_if_interrupted(ctx)
        now_ms = live_now_ms(ctx)
        cfg = _pet_cfg_slice(ctx)
        allow_claim = bool(cfg.get("claim", True))
        allow_breed = bool(cfg.get("breed", False))
        allow_universal = bool(cfg.get("universal", False))
        daily_breed_enabled = bool(cfg.get("dailyBreed", False))
        configured_species = normalize_pet_species_list(
            cfg.get("breedSpecies") if isinstance(cfg.get("breedSpecies"), list) else ()
        )
        breed_min_quality = cfg.get("breedMinQuality")
        allowed_qualities = resolve_allowed_pet_qualities(breed_min_quality)

        snap = _read_snapshot_dict(ctx.runtime_state)
        daily_state = _read_daily_state_dict(ctx.runtime_state, self._module_id)
        if not daily_state and ctx.sink is not None and hasattr(ctx.sink, "get_module_daily_state"):
            persisted_ds = await ctx.sink.get_module_daily_state(
                ctx.account_id, self._module_id, now_ms=now_ms
            )
            if isinstance(persisted_ds, Mapping):
                daily_state = dict(persisted_ds)
        last_bred_species: str | None = (
            str(daily_state.get("lastBredSpecies") or snap.get("lastBredSpecies") or "").strip()
            or None
        )
        today_str = _today_shanghai_str(now_ms)
        daily_breed_done = (
            daily_state.get("dailyBreedDate") == today_str
            and bool(daily_state.get("dailyBreedDone"))
        ) or _is_daily_breed_done_today(ctx.runtime_state, self._module_id, now_ms)
        recent_ops: list[dict[str, Any]] = (
            list(snap.get("recentOps", [])) if isinstance(snap.get("recentOps"), list) else []
        )

        wait_s = post_click_settle_s(ctx)
        settle = max(0.7, wait_s) if wait_s > 0.0 else wait_s

        cached_entry = ctx.get_module_output(_ENTRY_OBS_KEY)
        obs = (
            cached_entry
            if isinstance(cached_entry, PetBreedPanelObservation) and cached_entry.is_pet_breed_panel
            else observe_pet_breed_panel(ctx, capture_frame(ctx))
        )
        if not obs.is_pet_breed_panel:
            res = PetBreedResult(
                verified=False,
                panel_state="unknown",
                daily_breed_done=daily_breed_done,
                skipped_reason="未检测到海兽培育室面板",
            )
            ctx.set_module_output(_PET_BREED_OUTPUT_KEY, res)
            return TaskExecutionDraft.degraded(
                reason="pet_breed_panel_lost",
            )

        claimed_count = 0
        bred_count = 0
        bred_entries: list[dict[str, Any]] = []
        daily_breed_triggered = False
        skipped_reason = ""
        gene_slots: dict[tuple[str, str], PetGeneStockSlot] = {}

        # ------------------------------------------------------------------
        # Step 1: 自动领取成熟海兽（顶部右侧「可领取」卡片，有界最多 3 次防分批领取）
        # ------------------------------------------------------------------
        if obs.has_claimable:
            if allow_claim:
                for claim_round in range(_MAX_BREED_SLOTS_PER_RUN):
                    if not obs.has_claimable:
                        break
                    raise_if_interrupted(ctx)
                    safe_click(
                        ctx,
                        PET_CLAIM_CARD_SAFE_PT[0],
                        PET_CLAIM_CARD_SAFE_PT[1],
                        label=f"pet_breed:claim_ready_pets_{claim_round + 1}",
                        settle_s=settle,
                    )
                    post_claim_frame = capture_frame(ctx)
                    saw_congrats = _check_congrats_overlay(ctx, post_claim_frame)
                    if saw_congrats:
                        safe_click(
                            ctx,
                            PET_REWARD_DISMISS_PT[0],
                            PET_REWARD_DISMISS_PT[1],
                            label=f"pet_breed:dismiss_claim_congrats_{claim_round + 1}",
                            settle_s=settle,
                        )
                        post_claim_frame = capture_frame(ctx)
                    obs_after_claim = observe_pet_breed_panel(ctx, post_claim_frame)
                    if not obs_after_claim.is_pet_breed_panel:
                        break
                    if saw_congrats or not obs_after_claim.has_claimable:
                        claimed_count += 1
                        recent_ops.insert(
                            0,
                            {
                                "time": _format_op_time(live_now_ms(ctx)),
                                "action": "领取成熟海兽",
                                "detail": "已领出成熟海兽",
                            },
                        )
                        obs = obs_after_claim
                    else:
                        obs = obs_after_claim
                        break
            else:
                skipped_reason = "存在可领取海兽但自动领取开关未开启"

        # ------------------------------------------------------------------
        # Step 2: 多空槽自动培育（含每日养一只优先安排）
        # ------------------------------------------------------------------
        preempted = False
        for _slot_round in range(_MAX_BREED_SLOTS_PER_RUN):
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                preempted = True
                break

            need_daily = daily_breed_enabled and not daily_breed_done
            if not allow_breed and not need_daily:
                break
            if not configured_species or not allowed_qualities:
                skipped_reason = "未配置培育种类或最低品质，跳过自动培育"
                break
            empty_indices = obs.empty_slot_indices
            if not empty_indices:
                break

            # 若当前处于培育中槽位视图，先切换到首个空槽
            target_slot_idx = empty_indices[0]
            target_slot = next(s for s in obs.slots if s.slot_index == target_slot_idx)
            if obs.view_mode != "empty_slot":
                safe_click(
                    ctx,
                    target_slot.center[0],
                    target_slot.center[1],
                    label=f"pet_breed:select_empty_slot_{target_slot_idx}",
                    settle_s=settle,
                )
                obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
                if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                    skipped_reason = "切换空槽培育视图未验真"
                    break

            # 扫描配置品种与允许品质的基因库存（优先增量复用已扫数据）
            daily_only_round = need_daily
            scan_qualities = (allowed_qualities[0],) if daily_only_round else allowed_qualities
            rotated_species = resolve_rotated_pet_species(configured_species, last_bred_species)

            obs = self._scan_gene_matrix(
                ctx,
                obs=obs,
                gene_slots=gene_slots,
                species_order=rotated_species,
                qualities=scan_qualities,
                allow_universal=allow_universal,
                settle=settle,
            )
            if ctx.should_preempt():
                preempted = True
                break

            candidate = choose_pet_breed_candidate(
                gene_slots,
                configured_species=configured_species,
                breed_min_quality=breed_min_quality,
                allow_universal=allow_universal,
                current_gold=obs.gold,
                last_bred_species=last_bred_species,
                daily_only=daily_only_round,
            )

            # 若 daily_only 模式缺料，严禁升档；普通模式也不越过 dailyBreed 的等待语义
            if candidate is None and daily_only_round and allow_breed:
                # 仅在普通自动培育也开启且已扫描完毕时保持等待，不替每日养一只升档
                skipped_reason = "每日养一只最低品质材料或金币不足，等待补齐"
                break
            if candidate is None:
                skipped_reason = "所选品种与品质档基因碎片或金币不足，跳过培育"
                break

            # 选中目标品种与目标品质卡，强校验目标一致性防误育非白名单品种或升档
            obs = self._select_species_and_quality(
                ctx,
                obs=obs,
                species=candidate.species,
                quality_code=candidate.quality_code,
                settle=settle,
            )
            if (
                not obs.is_pet_breed_panel
                or obs.view_mode != "empty_slot"
                or obs.active_species != candidate.species
                or obs.active_quality != candidate.quality_code
            ):
                skipped_reason = (
                    f"目标品种/品质卡未通过一致性验真"
                    f"（期望 {candidate.species}/{candidate.quality_code}，"
                    f"实际 {obs.active_species}/{obs.active_quality}），放弃培育"
                )
                break

            obs = self._sync_universal_checkbox(
                ctx,
                obs=obs,
                want_checked=candidate.needs_universal,
                settle=settle,
            )
            if obs.universal_checked != candidate.needs_universal:
                skipped_reason = "快速兑换勾选状态同步未验真，放弃本次培育"
                break

            prev_empty_count = len(obs.empty_slot_indices)
            safe_click(
                ctx,
                PET_START_BREED_SAFE_PT[0],
                PET_START_BREED_SAFE_PT[1],
                label=f"pet_breed:start_{candidate.species}_{candidate.quality_code}",
                settle_s=max(1.0, settle) if settle > 0.0 else settle,
            )
            post_obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
            if not post_obs.is_pet_breed_panel:
                skipped_reason = "点击培育后离开培育室面板"
                break

            # 正交证据：空槽数减少 或 进入培育中槽位视图
            verified_started = (
                len(post_obs.empty_slot_indices) < prev_empty_count
                or post_obs.view_mode == "breeding_slot"
            )
            if not verified_started:
                skipped_reason = "点击培育后槽位未跃迁至培育中"
                obs = post_obs
                break

            obs = post_obs
            bred_count += 1
            last_bred_species = candidate.species
            if need_daily:
                daily_breed_done = True
                daily_breed_triggered = True
            q_label = PET_QUALITY_BY_CODE[candidate.quality_code].label
            bred_entries.append(
                {
                    "species": candidate.species,
                    "qualityCode": candidate.quality_code,
                    "usedUniversal": candidate.needs_universal,
                    "dailyBreed": need_daily,
                }
            )
            recent_ops.insert(
                0,
                {
                    "time": _format_op_time(live_now_ms(ctx)),
                    "action": "每日养一只" if need_daily else "自动培育",
                    "detail": f"{q_label}{candidate.species}"
                    + ("（万能图纸）" if candidate.needs_universal else ""),
                },
            )
            # 扣减内存基因矩阵，供下一空槽选单使用
            self._deduct_gene_slot_after_breed(
                gene_slots,
                species=candidate.species,
                quality_code=candidate.quality_code,
                need=candidate.material_need,
                used_universal=candidate.needs_universal,
            )

        # ------------------------------------------------------------------
        # Step 3: 计算精确冷却唤醒点（严格对所有有效独立等待源取 min(...)）
        # ------------------------------------------------------------------
        finish_now_ms = live_now_ms(ctx)
        retry_s = _resolve_retry_cooldown_s(ctx)
        retry_due_ms = finish_now_ms + retry_s * 1000
        shortest_s = obs.shortest_breeding_remaining_s

        wake_candidates: list[int] = []
        if shortest_s is not None and shortest_s > 0:
            wake_candidates.append(
                finish_now_ms + shortest_s * 1000 + PET_BREED_FINISH_BUFFER_MS
            )
            panel_state = "breeding"
        else:
            panel_state = "idle"

        # 存在未完成的可执行目标（有空槽仍待开育、或有可领取未完成）时纳入复检窗口取 min
        has_pending_empty_work = bool(obs.empty_slot_indices) and (
            allow_breed or (daily_breed_enabled and not daily_breed_done)
        )
        has_pending_claim = allow_claim and obs.has_claimable
        if has_pending_empty_work or has_pending_claim:
            wake_candidates.append(retry_due_ms)

        # 有空槽且今日每日养一只已完成时，次日 Asia/Shanghai 00:00 可立即再开育
        if bool(obs.empty_slot_indices) and daily_breed_enabled and daily_breed_done and not allow_breed:
            wake_candidates.append(_next_shanghai_midnight_ms(finish_now_ms))

        next_due_ms = min(wake_candidates) if wake_candidates else retry_due_ms

        result = PetBreedResult(
            verified=True,
            panel_state=panel_state,
            claimed_count=claimed_count,
            bred_count=bred_count,
            bred_entries=tuple(bred_entries),
            daily_breed_done=daily_breed_done,
            daily_breed_triggered=daily_breed_triggered,
            slots=obs.slots,
            shortest_remaining_s=shortest_s,
            next_due_at_ms=next_due_ms,
            breed_level=obs.breed_level,
            breed_exp_current=obs.breed_exp_current,
            breed_exp_total=obs.breed_exp_total,
            gold=obs.gold,
            gene_slots=gene_slots,
            skipped_reason=skipped_reason,
            recent_ops=tuple(recent_ops[:_MAX_RECENT_OPS]),
        )
        ctx.set_module_output(_PET_BREED_OUTPUT_KEY, result)
        ctx.set_module_output(_STAGE1_CAMERA_RESET_KEY, True)

        snapshot_payload = {
            "panelState": result.panel_state,
            "breedLevel": result.breed_level,
            "breedExpCurrent": result.breed_exp_current,
            "breedExpTotal": result.breed_exp_total,
            "gold": result.gold,
            "lastBredSpecies": last_bred_species,
            "dailyBreedDate": _today_shanghai_str(finish_now_ms)
            if daily_breed_done
            else snap.get("dailyBreedDate", ""),
            "dailyBreedDone": daily_breed_done,
            "breedSlots": [s.to_dict() for s in result.slots],
            "geneSlots": [s.to_dict() for s in gene_slots.values()],
            "recentOps": list(result.recent_ops),
        }
        await _persist_pet_breed_state(
            ctx,
            module_id=self._module_id,
            next_due_at_ms=next_due_ms,
            now_ms=finish_now_ms,
            snapshot_payload=snapshot_payload,
            daily_breed_done=daily_breed_done,
            last_bred_species=last_bred_species,
        )

        made_progress = (claimed_count > 0) or (bred_count > 0)
        if preempted:
            return TaskExecutionDraft.preempted(
                claimed_made_progress=made_progress,
                action_evidences=(
                    ActionEvidence(
                        kind="pet_breed",
                        summary=f"preempted: claim={claimed_count}, breed={bred_count}",
                        delta=claimed_count + bred_count,
                        verified=True,
                    ),
                ),
            )
        if not made_progress:
            return TaskExecutionDraft.waiting_schedule(
                next_due_ms,
                wait_summary=skipped_reason or "海兽培育中，等待最早槽位成熟",
                persistent=True,
                verified_noop=True,
                verified_noop_reason="pet_breed_cooldown",
            )
        return TaskExecutionDraft.completed(
            finish_scope=FinishScope.CYCLE,
            claimed_made_progress=True,
            action_evidences=(
                ActionEvidence(
                    kind="pet_breed",
                    summary=f"claim={claimed_count}, breed={bred_count}, next_due={next_due_ms}",
                    delta=claimed_count + bred_count,
                    verified=True,
                ),
            ),
        )

    @staticmethod
    def _ingest_obs_gene_slots(
        gene_slots: dict[tuple[str, str], PetGeneStockSlot],
        obs: PetBreedPanelObservation,
        *,
        tab_species: str | None,
    ) -> None:
        _update_gene_slots_from_obs(gene_slots, obs, tab_species=tab_species)
        if obs.active_quality and obs.universal_stock is not None:
            _sync_universal_for_quality(
                gene_slots,
                quality_code=obs.active_quality,
                universal_stock=obs.universal_stock,
            )

    def _scan_gene_matrix(
        self,
        ctx: TaskExecutionContext,
        *,
        obs: PetBreedPanelObservation,
        gene_slots: dict[tuple[str, str], PetGeneStockSlot],
        species_order: tuple[str, ...],
        qualities: tuple[str, ...],
        allow_universal: bool,
        settle: float,
    ) -> PetBreedPanelObservation:
        """按需扫描候选品种 × 允许品质的基因库存与万能图纸。"""
        self._ingest_obs_gene_slots(gene_slots, obs, tab_species=obs.active_species)

        for sp in species_order:
            raise_if_interrupted(ctx)
            if ctx.should_preempt():
                return obs
            # 若该品种所有目标品质已有完整库存（含所需万能图纸），跳过重扫
            if all(
                (sp, q) in gene_slots
                and gene_slots[(sp, q)].material_stock is not None
                and (not allow_universal or gene_slots[(sp, q)].universal_stock is not None)
                for q in qualities
            ):
                continue

            tab_pt = obs.visible_species_tabs.get(sp) or PET_DEFAULT_SPECIES_TABS.get(sp)
            if tab_pt is None:
                continue
            if obs.active_species != sp:
                safe_click(
                    ctx,
                    tab_pt[0],
                    tab_pt[1],
                    label=f"pet_breed:scan_species_{sp}",
                    settle_s=settle,
                )
                obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
                if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                    return obs
                self._ingest_obs_gene_slots(gene_slots, obs, tab_species=sp)

            for q in qualities:
                slot = gene_slots.get((sp, q))
                need_detail = (
                    slot is None
                    or slot.material_stock is None
                    or (allow_universal and slot.universal_stock is None)
                )
                if not need_detail:
                    continue
                if obs.active_quality != q:
                    card_pt = resolve_pet_card_center(q, obs.card_fractions)
                    safe_click(
                        ctx,
                        card_pt[0],
                        card_pt[1],
                        label=f"pet_breed:scan_quality_{sp}_{q}",
                        settle_s=settle,
                    )
                    obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
                    if not obs.is_pet_breed_panel or obs.view_mode != "empty_slot":
                        return obs
                    self._ingest_obs_gene_slots(gene_slots, obs, tab_species=sp)
        return obs

    def _select_species_and_quality(
        self,
        ctx: TaskExecutionContext,
        *,
        obs: PetBreedPanelObservation,
        species: str,
        quality_code: str,
        settle: float,
    ) -> PetBreedPanelObservation:
        if obs.active_species != species:
            tab_pt = obs.visible_species_tabs.get(species) or PET_DEFAULT_SPECIES_TABS.get(species)
            if tab_pt is not None:
                safe_click(
                    ctx,
                    tab_pt[0],
                    tab_pt[1],
                    label=f"pet_breed:select_species_{species}",
                    settle_s=settle,
                )
                obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
        if obs.is_pet_breed_panel and obs.view_mode == "empty_slot" and obs.active_quality != quality_code:
            card_pt = resolve_pet_card_center(quality_code, obs.card_fractions)
            safe_click(
                ctx,
                card_pt[0],
                card_pt[1],
                label=f"pet_breed:select_quality_{quality_code}",
                settle_s=settle,
            )
            obs = observe_pet_breed_panel(ctx, capture_frame(ctx))
        return obs

    def _sync_universal_checkbox(
        self,
        ctx: TaskExecutionContext,
        *,
        obs: PetBreedPanelObservation,
        want_checked: bool,
        settle: float,
    ) -> PetBreedPanelObservation:
        if obs.universal_checked == want_checked:
            return obs
        safe_click(
            ctx,
            PET_UNIVERSAL_CHECKBOX_PT[0],
            PET_UNIVERSAL_CHECKBOX_PT[1],
            label=f"pet_breed:toggle_universal_{int(want_checked)}",
            settle_s=settle,
        )
        frame = capture_frame(ctx)
        next_obs = observe_pet_breed_panel(ctx, frame)
        if next_obs.is_pet_breed_panel:
            return next_obs
        # 兜底仅基于复选框绿像素更新
        checked_now = is_pet_universal_checkbox_checked(frame.frame_bgr)
        return PetBreedPanelObservation(
            **{**obs.__dict__, "universal_checked": checked_now}
        )

    @staticmethod
    def _deduct_gene_slot_after_breed(
        gene_slots: dict[tuple[str, str], PetGeneStockSlot],
        *,
        species: str,
        quality_code: str,
        need: int,
        used_universal: bool,
    ) -> None:
        key = (species, quality_code)
        slot = gene_slots.get(key)
        if slot is None or slot.material_stock is None:
            return
        if not used_universal:
            new_stock = max(0, slot.material_stock - need)
            new_univ = slot.universal_stock
        else:
            deficit = max(0, need - slot.material_stock)
            new_stock = 0
            new_univ = (
                max(0, slot.universal_stock - deficit)
                if slot.universal_stock is not None
                else None
            )
        gene_slots[key] = PetGeneStockSlot(
            species=slot.species,
            quality_code=slot.quality_code,
            material_name=slot.material_name,
            material_stock=new_stock,
            material_need=slot.material_need,
            universal_stock=new_univ,
            gold_cost=slot.gold_cost,
            duration_text=slot.duration_text,
            card_center=slot.card_center,
        )
        if used_universal and new_univ is not None:
            for k, s in list(gene_slots.items()):
                if k[1] == quality_code and k != key:
                    gene_slots[k] = PetGeneStockSlot(
                        species=s.species,
                        quality_code=s.quality_code,
                        material_name=s.material_name,
                        material_stock=s.material_stock,
                        material_need=s.material_need,
                        universal_stock=new_univ,
                        gold_cost=s.gold_cost,
                        duration_text=s.duration_text,
                        card_center=s.card_center,
                    )

    async def withdraw(
        self,
        ctx: TaskExecutionContext,
        *,
        reason: WithdrawReason,
        session: Any = None,
    ) -> None:
        _ = (reason, session)
        wait_s = post_click_settle_s(ctx)
        settle = max(0.6, wait_s) if wait_s > 0.0 else wait_s
        for step in range(4):
            frame = capture_frame(ctx)
            if is_clean_hud_frame(ctx, frame):
                return
            if _has_red_back_button(ctx, frame):
                safe_click(
                    ctx,
                    RED_BACK_PT[0],
                    RED_BACK_PT[1],
                    label=f"pet_breed:withdraw_red_back_{step + 1}",
                    settle_s=settle,
                )
            else:
                safe_click(
                    ctx,
                    PET_REWARD_DISMISS_PT[0],
                    PET_REWARD_DISMISS_PT[1],
                    label=f"pet_breed:withdraw_dismiss_{step + 1}",
                    settle_s=settle,
                )

    def build_event(
        self,
        ctx: TaskExecutionContext,
        outcome: Any,
    ) -> TaskEventContribution | None:
        _ = outcome
        result = ctx.get_module_output(_PET_BREED_OUTPUT_KEY)
        if not isinstance(result, PetBreedResult):
            return None
        if not result.verified:
            return TaskEventContribution(
                module=PET_CARD_NAME,
                title="海兽培育室巡检异常",
                status="warning",
                desc=result.skipped_reason or "海兽培育室界面验真失败",
            )
        if result.bred_count > 0:
            names = "、".join(
                f"{PET_QUALITY_BY_CODE[e['qualityCode']].label if e.get('qualityCode') in PET_QUALITY_BY_CODE else ''}{e.get('species', '')}"
                for e in result.bred_entries
            )
            claim_tag = f"领取 {result.claimed_count} 次并" if result.claimed_count > 0 else ""
            daily_tag = "（含每日养一只）" if result.daily_breed_triggered else ""
            rem_desc = (
                f"最早约 {result.shortest_remaining_s // 60} 分 {result.shortest_remaining_s % 60} 秒后成熟"
                if (result.shortest_remaining_s is not None and result.shortest_remaining_s > 0)
                else "已按倒计时排程"
            )
            return TaskEventContribution(
                module=PET_CARD_NAME,
                title=f"海兽培育室：{claim_tag}开始培育 {names}{daily_tag}",
                status="success",
                desc=rem_desc,
                meta={
                    "claimedCount": result.claimed_count,
                    "bredCount": result.bred_count,
                    "dailyBreedTriggered": result.daily_breed_triggered,
                    "shortestRemainingSeconds": result.shortest_remaining_s,
                },
            )
        if result.claimed_count > 0:
            return TaskEventContribution(
                module=PET_CARD_NAME,
                title=f"海兽培育室：已领取成熟海兽（{result.claimed_count} 次）",
                status="success",
                desc=result.skipped_reason or "本轮领取完成",
            )
        return TaskEventContribution(
            module=PET_CARD_NAME,
            title="海兽培育室巡检完成",
            status="info",
            desc=result.skipped_reason or "当前培育进行中，已按最短倒计时排程",
        )


class IslandPetBreedModule(BaseGameplayModule):
    """海兽培育室一期玩法模块薄宿主（`island.pet.breed`）。"""

    descriptor = ModuleDescriptor(
        module_id=PET_BREED_MODULE_ID,
        target_card=PET_CARD_NAME,
        domain="island",
        priority=60,
        demand_source=None,
        establishes_reservation=False,
        capability_status="partial",
    )

    def __init__(self) -> None:
        self._breed_task = IslandPetBreedTask(module_id=PET_BREED_MODULE_ID)
        self.units: tuple[AutonomousTaskUnit, ...] = (self._breed_task,)

    def build_card(self, ctx: CycleContext) -> CardContribution | None:
        result = ctx.get_module_output(_PET_BREED_OUTPUT_KEY)
        typed_result = result if isinstance(result, PetBreedResult) else None
        return build_pet_breed_card(
            ctx,
            module_id=self.descriptor.module_id,
            result=typed_result,
            enabled=is_pet_breed_enabled(ctx),
            now_ms=live_now_ms(ctx),
        )


__all__ = [
    "IslandPetBreedModule",
    "IslandPetBreedTask",
    "PET_BREED_MODULE_ID",
    "PET_BREED_TASK_ID",
    "is_pet_breed_enabled",
]
