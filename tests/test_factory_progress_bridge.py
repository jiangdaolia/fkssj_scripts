"""工厂进度账本桥接与共享账本跨模块消耗同步测试（ADR-0016）。"""

from __future__ import annotations

from pathlib import Path

from backend.engine.core.context import TaskExecutionContext
from backend.engine.core.ledger import SharedResourceLedger
from backend.engine.core.registry import ModuleRegistry
from backend.engine.factory_progress_bridge import (
    apply_factory_progress_external_consumption,
    build_factory_progress_consumer,
    init_factory_progress_store,
    invalidate_factory_non_instant_calibration,
    invalidate_factory_progress_on_human_yield,
    resolve_factory_progress_state,
)
from backend.engine.factory_progress_ledger import (
    AccountFactoryProgressState,
    BuildingQueueState,
    FactoryProgressStore,
)
from backend.engine.modules.island.factory import (
    DEFAULT_INSTANT_STAY_INTERVAL_S,
    FACT_BASIC_FIXED_REDUCTION,
    FACTORY_PRODUCE_DURATION_ROI,
    _sync_factory_daily_calibration_fac,
    parse_produce_button_duration_seconds,
)
from backend.engine.scheduling_projector import project_scheduling_config
from backend.schema.assets import load_static_asset_bundle
from backend.vision.cli import build_parser
from backend.vision.ports import OcrLine


def _ctx(account_id: int = 1, *, store: FactoryProgressStore | None = None) -> TaskExecutionContext:
    return TaskExecutionContext.standalone(
        account_id=account_id,
        now_ms=1_765_872_000_000,
        factory_progress_store=store,
    )


def test_parse_produce_button_duration_seconds_real_ocr_texts() -> None:
    def _p(text: str) -> float | None:
        return parse_produce_button_duration_seconds([OcrLine(text, 0.99)])

    assert _p("20分钟") == 1200.0
    assert _p("1小时30分") == 5400.0
    assert _p("L 20分钟") == 1200.0
    assert _p("45秒") == 45.0
    assert _p("2小时15分钟30秒") == 8130.0
    assert _p("") is None
    assert _p("   ") is None
    assert _p("生产") is None


def test_produce_duration_roi_is_four_ints() -> None:
    assert isinstance(FACTORY_PRODUCE_DURATION_ROI, tuple)
    assert len(FACTORY_PRODUCE_DURATION_ROI) == 4
    assert all(isinstance(v, int) for v in FACTORY_PRODUCE_DURATION_ROI)


def test_default_instant_stay_interval_is_ten_seconds() -> None:
    assert DEFAULT_INSTANT_STAY_INTERVAL_S == 10.0


def test_cli_run_task_exposes_progress_state_dir() -> None:
    parser = build_parser()
    args = parser.parse_args(["run-task", "island.factory:produce", "--progress-state-dir", "/tmp/fp"])
    assert args.progress_state_dir == "/tmp/fp"


def test_resolve_progress_state_in_memory_and_rollover() -> None:
    ctx = _ctx(account_id=7)
    state = resolve_factory_progress_state(ctx)
    assert isinstance(state, AccountFactoryProgressState)
    assert state.account_id == 7
    assert state.dynamic.calibrated is False
    assert ctx.factory_progress_state is state

    # 跨日自动清空动态账本
    state.dynamic.calibrated = True
    state.dynamic.stock["淡水"] = 3
    ctx.day_key = "2026-12-17"
    state2 = resolve_factory_progress_state(ctx)
    assert state2 is state
    assert state2.daily.day_key == "2026-12-17"
    assert state2.dynamic.calibrated is False
    assert state2.dynamic.stock == {}


def test_resolve_progress_state_uses_store_roundtrip(tmp_path: Path) -> None:
    store = FactoryProgressStore(tmp_path)
    ctx = _ctx(account_id=42, store=store)
    state = resolve_factory_progress_state(ctx)
    state.dynamic.calibrated = True
    state.daily.base_durations_s["粗铁"] = 600.0
    store.save(state)

    ctx2 = _ctx(account_id=42, store=store)
    loaded = resolve_factory_progress_state(ctx2)
    assert loaded.dynamic.calibrated is True
    assert loaded.daily.base_durations_s == {"粗铁": 600.0}


def test_init_factory_progress_store_persistence_isolation() -> None:
    # 显式目录始终落盘
    assert isinstance(init_factory_progress_store(progress_state_dir="/tmp/x", ports=None, db_path=None), FactoryProgressStore)
    # 真机（ports=None）且存在 db_path 时落 db 同目录 runtime_cache
    store = init_factory_progress_store(
        progress_state_dir=None, ports=None, db_path=Path("/a/b/console.db")
    )
    assert isinstance(store, FactoryProgressStore)
    assert store.state_dir == Path("/a/b/runtime_cache")
    # 离线测试（ports 非空）未显式传入时仅内存
    assert init_factory_progress_store(progress_state_dir=None, ports=object(), db_path=None) is None


def test_init_factory_progress_store_is_live_run_override() -> None:
    # cli.py 真机路径：注入 active_ports 但显式声明 is_live_run=True 时按 db_path 落盘
    live_store = init_factory_progress_store(
        progress_state_dir=None,
        ports=object(),
        db_path=Path("/a/b/console.db"),
        is_live_run=True,
    )
    assert isinstance(live_store, FactoryProgressStore)
    assert live_store.state_dir == Path("/a/b/runtime_cache")
    # cli.py 离线路径：--frame/--dry-run 或注入 ports 时显式 is_live_run=False 仅内存
    assert (
        init_factory_progress_store(
            progress_state_dir=None,
            ports=None,
            db_path=Path("/a/b/console.db"),
            is_live_run=False,
        )
        is None
    )


def test_sync_daily_calibration_preserves_zero_reduction() -> None:
    """合法 0.0 减时/加速不得被 falsy 短路吞掉（Issue #136）。"""
    ctx = _ctx(account_id=1)
    state = resolve_factory_progress_state(ctx)

    class _FactStore:
        def get_value(self, key: str):
            assert key == FACT_BASIC_FIXED_REDUCTION
            return {"total_fixed_reduction_secs": 0.0, "speed_bonus_ratio": 0.0}

    ctx.fact_store = _FactStore()
    _sync_factory_daily_calibration_fac(ctx, state)
    assert state.daily.fixed_reduction_secs == 0.0
    assert state.daily.speed_bonus_ratio == 0.0
    assert state.daily.reduction_calibrated is True


def test_human_yield_invalidation_keeps_daily_clears_dynamic() -> None:
    ctx = _ctx(account_id=3)
    state = resolve_factory_progress_state(ctx)
    state.daily.fixed_reduction_secs = 1800.0
    state.daily.base_durations_s["布匹"] = 1200.0
    state.dynamic.calibrated = True
    state.dynamic.stock["布匹"] = 5
    state.dynamic.buildings["材料厂"] = None  # type: ignore[assignment]
    invalidate_factory_progress_on_human_yield(ctx)
    assert state.daily.fixed_reduction_secs == 1800.0
    assert state.daily.base_durations_s["布匹"] == 1200.0
    assert state.dynamic.calibrated is False
    assert state.dynamic.stock == {}
    assert state.dynamic.buildings == {}


def test_ledger_negative_delta_syncs_factory_progress_consumption() -> None:
    ctx = _ctx(account_id=1)
    state = resolve_factory_progress_state(ctx)
    state.dynamic.calibrated = True
    state.dynamic.stock = {"布匹": 10, "淡水": 5}

    cfg = load_static_asset_bundle().clone_default_desired_config()
    registry = ModuleRegistry()
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger(registry=registry, projection=projection)
    ledger.set_inventory_snapshot(stock={"布匹": 10, "淡水": 5})
    ledger.bind_factory_progress_consumer(build_factory_progress_consumer(ctx))

    # 贸易/居民订单扣减 4 件布匹
    ledger.record_stock_delta({"布匹": -4})
    assert state.dynamic.stock["布匹"] == 6
    assert state.dynamic.stock["淡水"] == 5

    # set_inventory_snapshot 扣减也应同步
    ledger.set_inventory_snapshot(stock={"布匹": 6, "淡水": 2})
    assert state.dynamic.stock["淡水"] == 2

    # 正增量不触发外部消耗同步
    ledger.record_stock_delta({"布匹": 3})
    assert state.dynamic.stock["布匹"] == 6


def test_ledger_notify_factory_progress_false_prevents_double_deduction_while_default_true_syncs_external() -> None:
    """notify_factory_progress=False 时不重复扣减工厂动态库存；外部模块（默认 True）仍正常同步。"""
    ctx = _ctx(account_id=1)
    state = resolve_factory_progress_state(ctx)
    state.dynamic.calibrated = True
    state.dynamic.stock = {"淡水": 50, "布匹": 10}

    cfg = load_static_asset_bundle().clone_default_desired_config()
    registry = ModuleRegistry()
    projection = project_scheduling_config(cfg, module_registry=registry)
    ledger = SharedResourceLedger(registry=registry, projection=projection)
    ledger.set_inventory_snapshot(stock={"淡水": 50, "布匹": 10})
    ledger.bind_factory_progress_consumer(build_factory_progress_consumer(ctx))

    # 模拟工厂内部已同步扣减 state.dynamic.stock["淡水"] -= 4，调 ledger 传 notify_factory_progress=False
    state.dynamic.stock["淡水"] -= 4
    ledger.record_stock_delta({"淡水": -4, "粗铁": 1}, notify_factory_progress=False)
    assert ledger.stock["淡水"] == 46
    assert state.dynamic.stock["淡水"] == 46  # 绝不双扣成 42

    # 外部模块（如 trade）默认 notify_factory_progress=True 仍自动扣减工厂动态账本
    ledger.record_stock_delta({"布匹": -3})
    assert ledger.stock["布匹"] == 7
    assert state.dynamic.stock["布匹"] == 7


def test_apply_external_consumption_ignores_missing_state() -> None:
    ctx = _ctx(account_id=1)
    # 未解析状态时（factory_progress_state 为 None）安全空转
    apply_factory_progress_external_consumption(ctx, {"布匹": 3})
    assert ctx.factory_progress_state is None


def test_human_yield_invalidation_clears_next_claim_and_preserves_permanent_and_daily_persisted(
    tmp_path: Path,
) -> None:
    """人工退让经 bridge 落盘时清空动态层（含 next_claim_at_ms），保留永久秒产表与当日耗时表。"""
    store = FactoryProgressStore(tmp_path)
    ctx = _ctx(account_id=11, store=store)
    state = resolve_factory_progress_state(ctx)
    state.permanent.permanent_instant_items.add("淡水")
    state.daily.observed_effective_durations_s["食盐"] = 480.0
    state.daily.daily_non_instant_items.add("食盐")
    state.dynamic.calibrated = True
    state.dynamic.stock["食盐"] = 9
    state.dynamic.buildings["海水提取厂"] = BuildingQueueState(
        official_name="海水提取厂",
        queue_slots=("食盐",),
        slot1_remaining_s=400.0,
        recorded_at_ms=1_765_872_000_000,
        queue_capacity=6,
        level=3,
        next_claim_at_ms=1_765_872_400_000,
    )
    store.save(state)

    invalidate_factory_progress_on_human_yield(ctx, reason="human_yield")
    assert state.dynamic.calibrated is False
    assert state.dynamic.buildings == {}
    assert state.dynamic.dirty_reason == "human_yield"
    assert state.permanent.permanent_instant_items == {"淡水"}
    assert state.daily.observed_effective_durations_s == {"食盐": 480.0}

    # 重新从磁盘加载同样验证清空与保留一致
    reloaded = resolve_factory_progress_state(_ctx(account_id=11, store=store))
    assert reloaded.dynamic.calibrated is False
    assert reloaded.dynamic.buildings == {}
    assert reloaded.permanent.permanent_instant_items == {"淡水"}
    assert reloaded.daily.observed_effective_durations_s == {"食盐": 480.0}
    assert reloaded.daily.daily_non_instant_items == {"食盐"}


def test_bridge_weekly_rollover_and_manual_non_instant_refresh(tmp_path: Path) -> None:
    """桥接层遵循 7 天周期跨日保留/重置，且支持主动手动刷新并原子落盘。"""
    store = FactoryProgressStore(tmp_path)
    ctx = _ctx(account_id=15, store=store)
    ctx.day_key = "2026-12-01"

    state = resolve_factory_progress_state(ctx)
    state.permanent.permanent_instant_items.add("淡水")
    state.daily.base_durations_s["食盐"] = 1800.0
    state.daily.observed_effective_durations_s["食盐"] = 480.0
    state.daily.unlocked_items_by_building["海水提取厂"] = ("淡水", "食盐")
    state.daily.daily_non_instant_items.add("食盐")
    state.daily.fixed_reduction_secs = 120.0
    state.daily.reduction_calibrated = True
    state.dynamic.calibrated = True
    state.dynamic.stock["食盐"] = 7
    store.save(state)

    # 跨 6 天：保留非秒产表、实测耗时与原锚点，仅清动态层
    ctx.day_key = "2026-12-07"
    st_d7 = resolve_factory_progress_state(ctx)
    assert st_d7.daily.day_key == "2026-12-07"
    assert st_d7.daily.non_instant_calibrated_day_key == "2026-12-01"
    assert st_d7.daily.daily_non_instant_items == {"食盐"}
    assert st_d7.daily.observed_effective_durations_s == {"食盐": 480.0}
    assert st_d7.permanent.permanent_instant_items == {"淡水"}
    assert st_d7.dynamic.calibrated is False
    assert st_d7.dynamic.stock == {}

    # 7 天内主动手动刷新：立即清空非秒产表、实测耗时与动态层，保留永久秒产表、原始耗时与已解锁列表，并原子落盘
    st_d7.dynamic.calibrated = True
    st_d7.dynamic.stock["食盐"] = 5
    refreshed = invalidate_factory_non_instant_calibration(
        ctx, reason="manual_non_instant_refresh"
    )
    assert refreshed is st_d7
    assert refreshed.permanent.permanent_instant_items == {"淡水"}
    assert refreshed.daily.day_key == "2026-12-07"
    assert refreshed.daily.non_instant_calibrated_day_key == "2026-12-07"
    assert refreshed.daily.daily_non_instant_items == set()
    assert refreshed.daily.observed_effective_durations_s == {}
    assert refreshed.daily.fixed_reduction_secs == 0.0
    assert refreshed.daily.reduction_calibrated is False
    assert refreshed.daily.base_durations_s == {"食盐": 1800.0}
    assert refreshed.daily.unlocked_items_by_building == {"海水提取厂": ("淡水", "食盐")}
    assert refreshed.dynamic.calibrated is False
    assert refreshed.dynamic.dirty_reason == "manual_non_instant_refresh"

    # 从磁盘重新加载验证落盘结果
    ctx_reload = _ctx(account_id=15, store=store)
    ctx_reload.day_key = "2026-12-07"
    reloaded = resolve_factory_progress_state(ctx_reload)
    assert reloaded.permanent.permanent_instant_items == {"淡水"}
    assert reloaded.daily.non_instant_calibrated_day_key == "2026-12-07"
    assert reloaded.daily.daily_non_instant_items == set()
    assert reloaded.daily.observed_effective_durations_s == {}
    assert reloaded.daily.unlocked_items_by_building == {"海水提取厂": ("淡水", "食盐")}
    assert reloaded.dynamic.dirty_reason == "manual_non_instant_refresh"

    # 写入新非秒产后跨满 7 天（2026-12-14）：自动清空非秒产与实测耗时，保留永久秒产
    reloaded.daily.daily_non_instant_items.add("粗铁")
    reloaded.daily.observed_effective_durations_s["粗铁"] = 600.0
    ctx_reload.day_key = "2026-12-14"
    st_week2 = resolve_factory_progress_state(ctx_reload)
    assert st_week2.daily.day_key == "2026-12-14"
    assert st_week2.daily.non_instant_calibrated_day_key == "2026-12-14"
    assert st_week2.daily.daily_non_instant_items == set()
    assert st_week2.daily.observed_effective_durations_s == {}
    assert st_week2.permanent.permanent_instant_items == {"淡水"}

