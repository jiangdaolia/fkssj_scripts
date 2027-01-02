"""居民订单独立开关 `skipSeedProducts`（跳过农产品衍生物/耗种子产物）TDD 回归测试（ADR-0038）。"""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

import pytest

from backend.engine.recipe_dag import (
    CANONICAL_CROP_ORDER,
    CANONICAL_SEED_ITEMS,
    DEFAULT_RECIPE_CATALOG,
    GATHERABLE_RAW_MATERIALS,
    RESTRICTED_RAW_MATERIALS,
    RecipeNode,
    collect_crop_derivative_items,
    compute_topological_net_gaps,
    is_crop_derivative_item,
)
from backend.engine.scheduling_projector import (
    ResidentOrderProjection,
    project_scheduling_config,
)
from backend.schema.assets import load_static_asset_bundle

# 攻略《种子篇》28 种耗种子产物（含官方名「海藻酒」，攻略俗称「海草酒」）+ 配方图谱第 29 种「珊瑚手串」
EXPECTED_29_CROP_DERIVATIVES: frozenset[str] = frozenset(
    {
        "酒精",
        "海藻酒",
        "面包",
        "爆米花",
        "仰望星空",
        "鱼胶汤",
        "蔬菜鸡尾酒",
        "什锦菜",
        "豆浆",
        "火鸡面",
        "鱼香茄子煲",
        "能量棒",
        "罗宋汤",
        "急救包",
        "维生素补剂",
        "防狼喷雾",
        "消炎药",
        "海鲜披萨",
        "鱼饼汉堡",
        "薯条",
        "南瓜派",
        "海鲜豆腐煲",
        "橡胶手套",
        "可可香氛",
        "橡胶圈",
        "防水地板",
        "马桶",
        "制冰机",
        "珊瑚手串",
    }
)


def test_collect_and_check_crop_derivative_items_exact_29_from_recipes_dag() -> None:
    """配方 DAG 单源判定精准覆盖 29 种农产品衍生物，严格排除 13 农作物、13 作物种子、底层原料及非农产物。"""
    assert len(EXPECTED_29_CROP_DERIVATIVES) == 29

    # 使用只读视图验证纯函数绝不修改输入映射
    readonly_catalog = MappingProxyType(DEFAULT_RECIPE_CATALOG)
    collected = collect_crop_derivative_items(readonly_catalog)
    assert collected == EXPECTED_29_CROP_DERIVATIVES

    for item_name in EXPECTED_29_CROP_DERIVATIVES:
        assert is_crop_derivative_item(readonly_catalog, item_name) is True, item_name

    # 13 种原农作物由 skipCropOrders 独立控制，绝不归入农产品衍生物
    for crop in CANONICAL_CROP_ORDER:
        assert is_crop_derivative_item(readonly_catalog, crop) is False, crop

    # 13 种选种厂作物种子排除在农产品衍生物之外
    for seed in CANONICAL_SEED_ITEMS:
        assert is_crop_derivative_item(readonly_catalog, seed) is False, seed

    # 7 种基础原料与绿洲原种排除
    for raw in (*GATHERABLE_RAW_MATERIALS.keys(), *RESTRICTED_RAW_MATERIALS):
        assert is_crop_derivative_item(readonly_catalog, raw) is False, raw

    # 非农作物链路的常规制作材料（木板、布匹、粗铁、淡水、生鱼片、长绳、电机等）排除
    for non_crop_crafted in ("木板", "布匹", "粗铁", "淡水", "生鱼片", "长绳", "电机"):
        assert non_crop_crafted in DEFAULT_RECIPE_CATALOG
        assert is_crop_derivative_item(readonly_catalog, non_crop_crafted) is False, non_crop_crafted

    # 未知物品与空白名安全返回 False
    assert is_crop_derivative_item(readonly_catalog, "") is False
    assert is_crop_derivative_item(readonly_catalog, "   ") is False
    assert is_crop_derivative_item(readonly_catalog, "不存在的神秘物品") is False


def test_is_crop_derivative_item_cycle_safe_and_handles_direct_restricted_raw() -> None:
    """带环合成图绝不无限递归，且能识别直接或间接消耗绿洲原种（restricted_raw）的成品制作材料。"""
    cyclic_recipes = MappingProxyType(
        {
            "环甲": RecipeNode(
                item="环甲",
                category="crafted",
                building_official="材料厂",
                ingredients=(("环乙", 1),),
            ),
            "环乙": RecipeNode(
                item="环乙",
                category="crafted",
                building_official="材料厂",
                ingredients=(("环甲", 1),),
            ),
            "含环但耗农物": RecipeNode(
                item="含环但耗农物",
                category="crafted",
                building_official="材料厂",
                ingredients=(("环甲", 1), ("间接原种制品", 1)),
            ),
            "间接原种制品": RecipeNode(
                item="间接原种制品",
                category="crafted",
                building_official="药品厂",
                ingredients=(("绿洲原种", 2),),
            ),
            "选种厂直耗原种": RecipeNode(
                item="选种厂直耗原种",
                category="crafted",
                building_official="选种厂",
                ingredients=(("绿洲原种", 1),),
            ),
            "绿洲原种": RecipeNode(
                item="绿洲原种",
                category="restricted_raw",
            ),
        }
    )

    assert is_crop_derivative_item(cyclic_recipes, "环甲") is False
    assert is_crop_derivative_item(cyclic_recipes, "环乙") is False
    assert is_crop_derivative_item(cyclic_recipes, "选种厂直耗原种") is False
    assert is_crop_derivative_item(cyclic_recipes, "间接原种制品") is True
    assert is_crop_derivative_item(cyclic_recipes, "含环但耗农物") is True
    assert collect_crop_derivative_items(cyclic_recipes) == frozenset(
        {"间接原种制品", "含环但耗农物"}
    )
    assert collect_crop_derivative_items({}) == frozenset()


def test_schema_and_projector_expose_independent_skip_seed_products_default_false() -> None:
    """schema.json 紧邻 skipCropOrders 暴露独立布尔字段 skipSeedProducts（默认 false），投影器与算账同步透传。"""
    assets = load_static_asset_bundle()
    defaults = assets.clone_default_desired_config()
    assert defaults["island"]["resident"]["skipCropOrders"] is False
    assert defaults["island"]["resident"]["skipSeedProducts"] is False

    island_tab = next(t for t in assets.schema["tabs"] if t["key"] == "island")
    resident_grp = next(g for g in island_tab["groups"] if g["label"] == "居民需求")
    paths = [f["path"] for f in resident_grp["fields"]]
    assert "island.resident.skipCropOrders" in paths
    assert "island.resident.skipSeedProducts" in paths
    assert paths.index("island.resident.skipSeedProducts") == (
        paths.index("island.resident.skipCropOrders") + 1
    )

    crop_field = next(
        f for f in resident_grp["fields"] if f["path"] == "island.resident.skipCropOrders"
    )
    seed_field = next(
        f for f in resident_grp["fields"] if f["path"] == "island.resident.skipSeedProducts"
    )
    assert seed_field["kind"] == "switch"
    assert seed_field["default"] is False
    assert seed_field["when"] == ["island.resident.enabled"]
    assert not seed_field.get("hidden")
    assert "农产品衍生物" in seed_field["label"]
    assert "island.resident.skipseedproducts" in seed_field["search"]["text"]
    assert "农作物" in crop_field["tooltip"]

    # share-schema.json 同步放行 skipSeedProducts 布尔键
    share_props = assets.share_schema["configSchema"]["properties"]["island"]["properties"][
        "resident"
    ]["properties"]
    assert share_props["skipSeedProducts"] == {"type": "boolean"}

    # 默认投影与默认值校验
    proj_default = project_scheduling_config(defaults)
    assert isinstance(proj_default.resident, ResidentOrderProjection)
    assert proj_default.resident.skip_crop_orders is False
    assert proj_default.resident.skip_seed_products is False
    assert proj_default.to_summary_dict()["resident"]["skipSeedProducts"] is False

    # 开启 skipSeedProducts（关闭 skipCropOrders）时投影与拓扑算账同步过滤衍生物但放行原农作物
    cfg_seed = assets.clone_default_desired_config()
    cfg_seed["island"]["resident"]["enabled"] = True
    cfg_seed["island"]["resident"]["skipCropOrders"] = False
    cfg_seed["island"]["resident"]["skipSeedProducts"] = True
    cfg_seed["island"]["resident"]["stockThreshold"] = 0
    cfg_seed["island"]["factory"]["enabled"] = True
    cfg_seed["island"]["factory"]["demandProduce"] = True
    cfg_seed["island"]["farm"]["enabled"] = True
    proj_seed = project_scheduling_config(cfg_seed)
    assert proj_seed.resident.skip_crop_orders is False
    assert proj_seed.resident.skip_seed_products is True
    assert proj_seed.to_summary_dict()["resident"]["skipSeedProducts"] is True

    gap_plan = compute_topological_net_gaps(
        proj_seed,
        demands_by_source={"resident": {"小麦": 5, "面包": 3, "珊瑚手串": 2, "木板": 4}},
        inventory={"小麦": 10, "面包": 10, "珊瑚手串": 10, "木板": 10},
    )
    assert gap_plan.resident_consumed_inventory == {"小麦": 5, "木板": 4}


def test_resident_dual_switch_independence_instant_override_and_unidentified_guard(
    tmp_path: Path,
) -> None:
    """双开关严格独立：skipCropOrders 仅拦 13 种原农作物，skipSeedProducts 仅拦 29 种衍生物（秒产照常拦截、未识别受守卫）。"""
    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.factory_progress_ledger import (
        AccountFactoryProgressState,
        FactoryDailyCalibration,
        FactoryDynamicProgress,
        FactoryPermanentCalibration,
        FactoryProgressStore,
    )
    from backend.engine.modules.island.resident.loop import FREE_REFRESHABLE_REASONS
    from backend.engine.modules.island.resident.vision import ResidentOrderSnapshot
    from backend.engine.modules.island.resident import (
        IslandResidentDeliverTask,
        _evaluate_order_snapshot,
        _resolve_resident_settings,
    )

    assert "skip_seed_product" in FREE_REFRESHABLE_REASONS
    assert (
        "island.resident.skipSeedProducts"
        in IslandResidentDeliverTask.descriptor.implemented_config_paths
    )

    assets = load_static_asset_bundle()

    def _make_ctx(
        *,
        skip_crop: bool,
        skip_seed: bool,
        permanent_instant: set[str] | None = None,
        with_projection: bool = True,
    ) -> TaskExecutionContext:
        cfg = assets.clone_default_desired_config()
        cfg["island"]["resident"]["enabled"] = True
        cfg["island"]["resident"]["stockThreshold"] = 10
        cfg["island"]["resident"]["skipCropOrders"] = skip_crop
        cfg["island"]["resident"]["skipSeedProducts"] = skip_seed
        cfg["island"]["resident"]["skipMetalOrders"] = False
        cfg["island"]["resident"]["blockedMaterials"] = []
        proj = project_scheduling_config(cfg) if with_projection else None

        store: FactoryProgressStore | None = None
        if permanent_instant is not None:
            store = FactoryProgressStore(tmp_path / f"fp_{skip_crop}_{skip_seed}")
            store.save(
                AccountFactoryProgressState(
                    account_id=1,
                    daily=FactoryDailyCalibration(day_key="2025-12-10"),
                    dynamic=FactoryDynamicProgress(),
                    permanent=FactoryPermanentCalibration(
                        permanent_instant_items=set(permanent_instant)
                    ),
                )
            )
        return TaskExecutionContext.standalone(
            account_id=1,
            desired_config=cfg,
            projection=proj,
            module_services={"island.factory.progress_store": store},
        )

    # 0. _resolve_resident_settings 两条路径（projection 与 raw slice）均准确透传 skip_seed_products
    ctx_proj_true = _make_ctx(skip_crop=False, skip_seed=True, with_projection=True)
    assert _resolve_resident_settings(ctx_proj_true).skip_seed_products is True
    ctx_raw_true = _make_ctx(skip_crop=False, skip_seed=True, with_projection=False)
    assert _resolve_resident_settings(ctx_raw_true).skip_seed_products is True

    # 1. 仅开启 skipSeedProducts=True（skipCropOrders=False）：
    #    - 全部 13 种原农作物放行交付
    #    - 全部 29 种农产品衍生物均拦截为 skip_seed_product
    #    - 非农产物（如木板）正常放行
    res_only_seed = _resolve_resident_settings(ctx_proj_true)
    for crop in CANONICAL_CROP_ORDER:
        can_sub, reason, _, _ = _evaluate_order_snapshot(
            ctx_proj_true,
            ResidentOrderSnapshot(
                items=((crop, 30, 2, False),), green_btn=True, blue_btn=False, active_tab=0
            ),
            res_only_seed,
            forbidden_items=frozenset(),
        )
        assert can_sub is True and reason == "", (crop, reason)

    for deriv in EXPECTED_29_CROP_DERIVATIVES:
        can_sub, reason, _, _ = _evaluate_order_snapshot(
            ctx_proj_true,
            ResidentOrderSnapshot(
                items=((deriv, 30, 2, False),), green_btn=True, blue_btn=False, active_tab=0
            ),
            res_only_seed,
            forbidden_items=frozenset(),
        )
        assert can_sub is False and reason == "skip_seed_product", (deriv, reason)

    can_plank, reason_plank, _, _ = _evaluate_order_snapshot(
        ctx_proj_true,
        ResidentOrderSnapshot(
            items=(("木板", 30, 2, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_only_seed,
        forbidden_items=frozenset(),
    )
    assert can_plank is True and reason_plank == ""

    # 2. 仅开启 skipCropOrders=True（skipSeedProducts=False）：
    #    - 全部 13 种原农作物拦截为 skip_crop_order
    #    - 全部 29 种农产品衍生物均放行交付
    ctx_only_crop = _make_ctx(skip_crop=True, skip_seed=False)
    res_only_crop = _resolve_resident_settings(ctx_only_crop)
    for crop in CANONICAL_CROP_ORDER:
        can_sub, reason, _, _ = _evaluate_order_snapshot(
            ctx_only_crop,
            ResidentOrderSnapshot(
                items=((crop, 30, 2, False),), green_btn=True, blue_btn=False, active_tab=0
            ),
            res_only_crop,
            forbidden_items=frozenset(),
        )
        assert can_sub is False and reason == "skip_crop_order", (crop, reason)

    for deriv in EXPECTED_29_CROP_DERIVATIVES:
        can_sub, reason, _, _ = _evaluate_order_snapshot(
            ctx_only_crop,
            ResidentOrderSnapshot(
                items=((deriv, 30, 2, False),), green_btn=True, blue_btn=False, active_tab=0
            ),
            res_only_crop,
            forbidden_items=frozenset(),
        )
        assert can_sub is True and reason == "", (deriv, reason)

    # 3. 即使农产品衍生物（面包、酒精）已进入永久秒产表，开启 skipSeedProducts 时仍在秒产豁免之前拦截
    ctx_instant_deriv = _make_ctx(
        skip_crop=False,
        skip_seed=True,
        permanent_instant={"面包", "酒精", "木板"},
    )
    res_instant_deriv = _resolve_resident_settings(ctx_instant_deriv)
    for inst_deriv in ("面包", "酒精"):
        can_sub, reason, has_short, _ = _evaluate_order_snapshot(
            ctx_instant_deriv,
            ResidentOrderSnapshot(
                items=((inst_deriv, 2, 2, False),), green_btn=True, blue_btn=False, active_tab=0
            ),
            res_instant_deriv,
            forbidden_items=frozenset(),
        )
        assert can_sub is False
        assert reason == "skip_seed_product"
        assert has_short is False

    # 同配置下非农秒产（木板）仍正常豁免留底直接提交
    can_inst_plank, reason_inst_plank, _, _ = _evaluate_order_snapshot(
        ctx_instant_deriv,
        ResidentOrderSnapshot(
            items=(("木板", 2, 2, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_instant_deriv,
        forbidden_items=frozenset(),
    )
    assert can_inst_plank is True and reason_inst_plank == ""

    # 4. 仅开启 skipSeedProducts=True 时未识别物品同样受 has_item_guard_rules 保护，绝不误交
    can_unk, reason_unk, _, _ = _evaluate_order_snapshot(
        ctx_proj_true,
        ResidentOrderSnapshot(
            items=((None, 50, 2, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        res_only_seed,
        forbidden_items=frozenset(),
    )
    assert can_unk is False and reason_unk == "unidentified_item_filter_guard"

    # 双开关与其余守卫全关闭时，未识别物品不触发 unidentified_item_filter_guard
    ctx_all_off = _make_ctx(skip_crop=False, skip_seed=False)
    can_unk_off, reason_unk_off, _, _ = _evaluate_order_snapshot(
        ctx_all_off,
        ResidentOrderSnapshot(
            items=((None, 50, 2, False),), green_btn=True, blue_btn=False, active_tab=0
        ),
        _resolve_resident_settings(ctx_all_off),
        forbidden_items=frozenset(),
    )
    assert can_unk_off is True and reason_unk_off == ""


@pytest.mark.asyncio
async def test_resident_slot_loop_free_refreshes_instant_seed_product_while_submitting_raw_crop(
    tmp_path: Path,
) -> None:
    """端到端闭环：开启 skipSeedProducts（关闭 skipCropOrders）时，秒产衍生物（面包）经强证明免费刷新，原农作物（小麦）照常交付。"""
    import numpy as np

    from backend.engine.core.context import TaskExecutionContext
    from backend.engine.factory_progress_ledger import (
        AccountFactoryProgressState,
        FactoryDailyCalibration,
        FactoryDynamicProgress,
        FactoryPermanentCalibration,
        FactoryProgressStore,
    )
    from backend.engine.modules.island.resident.loop import (
        ResidentVisitSession,
        run_resident_slot_loop,
    )
    from backend.engine.modules.island.resident import _evaluate_order_snapshot
    from backend.vision.artifacts import JsonlContextClickAuditLog
    from backend.vision.ports import CapturedFrame, OcrLine
    from backend.vision.templates import VisionTemplateStore
    from backend.vision.testing import build_offline_platform_ports
    from tests.test_resident_orders_refactor import _make_resident_frame

    store = VisionTemplateStore(override_dir=tmp_path / "tpl_overrides")
    # 离线注册高对比度内存模板：农作物「小麦」与农产品衍生物「面包」
    wheat_bgra = np.zeros((72, 72, 4), dtype=np.uint8)
    wheat_bgra[10:62, 14:58, :3] = (20, 215, 245)
    wheat_bgra[10:62, 14:58, 3] = 255
    for k in range(14, 58, 8):
        wheat_bgra[14:58, k : k + 3, :3] = (15, 110, 175)
    store.register_learned_item_template(
        "小麦", wheat_bgra, reference_panel="factory", persist=False
    )

    bread_bgra = np.zeros((72, 72, 4), dtype=np.uint8)
    bread_bgra[12:60, 10:62, :3] = (180, 60, 220)
    bread_bgra[12:60, 10:62, 3] = 255
    for k in range(16, 56, 10):
        bread_bgra[k : k + 4, 16:56, :3] = (240, 240, 40)
    store.register_learned_item_template(
        "面包", bread_bgra, reference_panel="factory", persist=False
    )

    state: dict[str, object] = {
        "active_tab": 0,
        "tab0_refreshed": False,
        "tab1_submitted": False,
        "submits": [],
        "refreshes": [],
        "seq": 0,
    }

    def _render_frame() -> tuple[str, np.ndarray]:
        state["seq"] = int(state["seq"]) + 1  # type: ignore[arg-type]
        seq = int(state["seq"])  # type: ignore[arg-type]
        t = int(state["active_tab"])  # type: ignore[arg-type]
        if t == 0:
            if state["tab0_refreshed"]:
                return f"t0_cd_{seq}", _make_resident_frame(store, active_tab=0, btn_mode="cooldown")
            return f"t0_bread_{seq}", _make_resident_frame(
                store, active_tab=0, btn_mode="green", slot_count=1, item_names=("面包",)
            )
        if t == 1:
            if state["tab1_submitted"]:
                return f"t1_cd_{seq}", _make_resident_frame(store, active_tab=1, btn_mode="cooldown")
            return f"t1_wheat_{seq}", _make_resident_frame(
                store, active_tab=1, btn_mode="green", slot_count=1, item_names=("小麦",)
            )
        return f"t{t}_cd_{seq}", _make_resident_frame(store, active_tab=t, btn_mode="cooldown")

    def _ocr_resolver(
        _roi: object, _frame_id: str | None, roi_name: str | None, _bb: object
    ) -> list[OcrLine]:
        t = int(state["active_tab"])  # type: ignore[arg-type]
        in_cd = (
            (t == 0 and bool(state["tab0_refreshed"]))
            or (t == 1 and bool(state["tab1_submitted"]))
            or t >= 2
        )
        if roi_name == "resident_plaza_title":
            done = 11 if state["tab1_submitted"] else 10
            return [OcrLine(f"今日满足需求: {done}/40", 0.99)]
        if in_cd:
            if roi_name == "resident_cooldown_hint":
                return [OcrLine("正在与居民协商改变需求,倒计时:", 0.99)]
            if roi_name == "resident_cooldown_timer":
                return [OcrLine("9分50秒", 0.99)]
            if roi_name == "resident_cooldown_speedup":
                return [OcrLine("立即完成", 0.99)]
            return []
        if roi_name == "resident_order_header":
            return [OcrLine("居民需求", 0.99)]
        if roi_name == "resident_refresh_label":
            return [OcrLine("刷新", 0.99)]
        if roi_name == "resident_cooldown_hint":
            return [OcrLine("奖励:", 0.95)]
        if roi_name == "resident_cooldown_timer":
            return [OcrLine("居民需求", 0.95)]
        if roi_name == "resident_cooldown_speedup":
            return [OcrLine("满足TA", 0.99)]
        if roi_name == "resident_fraction_row":
            return [OcrLine("25/2", 0.99, bbox=(250, 20, 310, 44))]
        return []

    audit_path = tmp_path / "audit.jsonl"
    first_fid, first_img = _render_frame()
    bundle = build_offline_platform_ports(
        frames=[(first_fid, first_img)],
        template_store=store,
        jitter_scale=0.0,
        context_audit_sink=JsonlContextClickAuditLog(audit_path),
    )
    bundle.ocr._resolver = _ocr_resolver

    orig_capture = bundle.window.capture_frame
    orig_click = bundle.raw_input.click

    def _dynamic_capture() -> CapturedFrame:
        base = orig_capture()
        fid, img = _render_frame()
        return CapturedFrame(
            frame_bgr=img,
            timestamp_s=base.timestamp_s,
            frame_id=fid,
            geometry=base.geometry,
            sidebar_expanded=False,
        )

    def _dynamic_click(
        x: float, y: float, *, safe_radius_px: float | None = None, label: str = ""
    ) -> None:
        orig_click(x, y, safe_radius_px=safe_radius_px, label=label)
        if "resident:select_tab_" in label:
            state["active_tab"] = int(label.rsplit("_", 1)[-1])
        elif "resident:free_refresh_tab_" in label:
            t = int(state["active_tab"])  # type: ignore[arg-type]
            state["refreshes"].append(t)  # type: ignore[union-attr]
            if t == 0:
                state["tab0_refreshed"] = True
                state["active_tab"] = 1
        elif "resident:submit_tab_" in label:
            t = int(state["active_tab"])  # type: ignore[arg-type]
            state["submits"].append(t)  # type: ignore[union-attr]
            if t == 1:
                state["tab1_submitted"] = True

    bundle.window.capture_frame = _dynamic_capture  # type: ignore[method-assign]
    bundle.raw_input.click = _dynamic_click  # type: ignore[method-assign]

    assets = load_static_asset_bundle()
    cfg = assets.clone_default_desired_config()
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["skipCropOrders"] = False
    cfg["island"]["resident"]["skipSeedProducts"] = True
    cfg["island"]["resident"]["stockThreshold"] = 10
    proj = project_scheduling_config(cfg)

    fp_store = FactoryProgressStore(tmp_path / "fp_e2e")
    fp_store.save(
        AccountFactoryProgressState(
            account_id=1,
            daily=FactoryDailyCalibration(day_key="2025-12-10"),
            dynamic=FactoryDynamicProgress(),
            permanent=FactoryPermanentCalibration(permanent_instant_items={"面包"}),
        )
    )

    ctx = TaskExecutionContext.standalone(
        account_id=1,
        desired_config=cfg,
        projection=proj,
        ports=bundle.ports,
        daily_ledger={"residentOrdersCompleted": 10},
        module_services={"island.factory.progress_store": fp_store},
    )
    init_frame = bundle.window.capture_frame()
    st = ResidentVisitSession(
        res_cfg=proj.resident,
        is_custom_lower_cap=False,
        wait_s=0.0,
        submit_wait_s=0.0,
        completed_today=10,
        current_frame=init_frame,
        cached_snap=None,
        prev_submitted_wave=0,
        prev_refreshed_wave=0,
        prev_milestones_wave=0,
        consumed_inventory={},
        cur_tab=0,
        last_tab_idx=0,
    )

    await run_resident_slot_loop(
        ctx,
        st,
        forbidden_items=frozenset(),
        evaluate_order_fn=lambda c, s, rcfg, forb: _evaluate_order_snapshot(
            c, s, rcfg, forbidden_items=forb
        ),
    )

    assert state["refreshes"] == [0]
    assert state["submits"] == [1]
    assert st.refreshed_this_visit == 1
    assert st.submitted_this_visit == 1
    assert any(
        r.slot_index == 0 and r.skipped_reason == "skip_seed_product" for r in st.refreshed_records
    )
    assert any(r.slot_index == 1 and r.submitted is True for r in st.submitted_records)
