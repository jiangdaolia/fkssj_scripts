"""后端公开接缝测试（Ticket #28）：真实执行引擎能力声明、内部排产配置裁剪投影、拓扑净缺口计算与跨引擎切换零污染闭环。"""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from backend.app import create_app
from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    DEFAULT_25_CARD_MODULES,
    build_default_capabilities,
)
from backend.engine.assembly import build_default_module_registry
from backend.engine.core import ModuleRegistry
from backend.engine.modules.island.factory import IslandFactoryModule
from backend.engine.real_engine import RealExecutionEngine
from backend.engine.scheduling_projector import (
    CANONICAL_ARSENAL_ITEMS,
    CANONICAL_SEED_ITEMS,
    FACTORY_OFFICIAL_TO_SHORT,
    FACTORY_SHORT_TO_OFFICIAL,
    compute_topological_net_gaps,
    normalize_factory_to_official,
    normalize_factory_to_short,
    plan_arsenal_factory_restock,
    plan_seed_factory_restock,
    project_scheduling_config,
)
from backend.schema.assets import load_static_asset_bundle


def _base_config() -> dict[str, Any]:
    assets = load_static_asset_bundle()
    return assets.clone_default_desired_config()


def test_factory_types_bidirectional_normalization_covers_all_15_buildings() -> None:
    """15 类 factoryTypes 简称 <-> 官方中文生产建筑名双向归一。"""
    assets = load_static_asset_bundle()
    catalog_factories = assets.seed_catalog["options"]["factoryTypes"]
    assert len(catalog_factories) == 15
    assert len(FACTORY_SHORT_TO_OFFICIAL) == 15
    assert len(FACTORY_OFFICIAL_TO_SHORT) == 15

    expected_pairs = {
        "种子厂": "选种厂",
        "食品厂B": "农作物厨房",
        "金属厂": "金属厂",
        "材料厂": "材料厂",
        "建材厂": "建材厂",
        "切鱼厂": "切鱼厂",
        "海水厂": "海水提取厂",
        "食品厂": "海产厨房",
        "服装厂": "服装作坊",
        "家具厂": "家具作坊",
        "玩具厂": "玩具厂",
        "日用品厂": "日用品厂",
        "饰品厂": "饰品厂",
        "药品厂": "药品厂",
        "军工厂": "兵工厂",
    }
    assert FACTORY_SHORT_TO_OFFICIAL == expected_pairs
    for short_name, official_name in expected_pairs.items():
        assert normalize_factory_to_official(short_name) == official_name
        assert normalize_factory_to_official(official_name) == official_name
        assert normalize_factory_to_short(official_name) == short_name
        assert normalize_factory_to_short(short_name) == short_name

    # 支持带说明括号的词典展示标签归一
    assert normalize_factory_to_short("选种厂（赛季前期或者种子紧张时选择）") == "种子厂"
    assert normalize_factory_to_official("选种厂（赛季前期或者种子紧张时选择）") == "选种厂"


def test_read_only_12_demand_priority_pruning_zero_ghost_reservations_and_topological_net_gaps() -> None:
    """12 类需求源只读裁剪（原配置零改动）、零幽灵库存预留与 3 级配方拓扑净缺口拆解。"""
    cfg = _base_config()
    # 用户在前端自定义 12 项排序：把多个尚未实现的模块排在最前面
    user_priority = [
        "museum",
        "guildShip",
        "trade",
        "heroRaid",
        "guild",
        "weekOrder",
        "resident",
        "building",
        "refugee",
        "petAdvance",
        "petFeed",
        "factory",
    ]
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["demandProduce"] = True
    cfg["island"]["factory"]["demandPriority"] = list(user_priority)
    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "demand"
    cfg["island"]["farm"]["seedFactory"] = True
    cfg["island"]["farm"]["demandPriority"] = list(user_priority)

    # 仅开启 trade 与 resident（保持 guild 关闭以验证「已实现但开关未开启」也被裁剪）；
    # 同时开启 museum / guildShip 等 unimplemented 模块的开关，验证仍必须被彻底剔除！
    cfg["island"]["cargo"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 0
    cfg["guild"]["enabled"] = False
    cfg["guild"]["order"] = True
    cfg["island"]["museum"]["enabled"] = True
    cfg["guild"]["merchant"]["enabled"] = True

    snapshot_before = copy.deepcopy(cfg)
    caps = build_default_capabilities("wechat_vision")
    assert caps["island.cargo"] == "connected"

    projection = project_scheduling_config(cfg, capabilities=caps, native_stock_cap=50)

    # 1. 只读不变量：原始配置字典 100% 未被修改，保留用户 12 项完整排序
    assert cfg == snapshot_before
    assert cfg["island"]["factory"]["demandPriority"] == user_priority
    assert cfg["island"]["farm"]["demandPriority"] == user_priority

    # 2. 投影输出仅保留「connected 且玩法开关开启」的需求源，且维持用户相对次序
    assert projection.factory.active_demand_priority == ("trade", "resident", "factory")
    assert projection.farm.active_demand_priority == ("trade", "resident", "factory")
    dropped = dict(projection.dropped_demand_sources)
    assert dropped["museum"] == "unimplemented"
    assert dropped["guildShip"] == "unimplemented"
    assert dropped["heroRaid"] == "unimplemented"
    assert dropped["weekOrder"] == "switch_disabled"
    assert dropped["building"] == "unimplemented"
    assert dropped["refugee"] == "unimplemented"
    assert dropped["petAdvance"] == "unimplemented"
    assert dropped["petFeed"] == "unimplemented"
    assert dropped["guild"] == "switch_disabled"

    # 3. 跨优先级库存预留与零幽灵预留：
    #    即使 museum / guildShip / guild 传入了高额需求，绝不锁定任何库存预留；
    #    库存 5 个布匹全部可供已开启的 resident 自由消费（而非被排在前面的 museum 抢占）。
    #    同时测试 3 级配方 DAG 拓扑净缺口：
    #      trade 需要 海藻酒 × 3，已有库存 1、在产 1 -> 净缺口仅 1 瓶！
    #      仅对这 1 瓶净缺口拆解子原料：海藻 × 6 + 酒精 × 1（绝不把已在产那 1 瓶的原料重复计算）；
    #      酒精 无库存无在产 -> 拆解 小麦 × 3 + 玻璃 × 20 + 木材 × 20；
    #      小麦 库存 1 -> 净缺口 2 -> 农田每块地产出 5 -> 需种 1 块地；
    #      小麦种子 库存 0 -> 因 farm.seedFactory=True，向上需制 1 份小麦种子 -> 绿洲原种 1700。
    gap_plan = compute_topological_net_gaps(
        projection,
        demands_by_source={
            "museum": {"布匹": 50, "海藻酒": 10},
            "guildShip": {"布匹": 30},
            "guild": {"布匹": 20},
            "trade": {"海藻酒": 3},
            "resident": {"布匹": 5},
        },
        inventory={
            "布匹": 5,
            "海藻酒": 1,
            "小麦": 1,
            "小麦种子": 0,
            "玻璃": 5,
            "木材": 0,
            "海藻": 2,
        },
        in_production={
            "海藻酒": 1,
        },
    )

    # 零幽灵库存预留与 GLOSSARY 预留分账验证：
    # 库存预留专属于高优未完结贸易订单/联盟募兵，居民订单自由库存扣减单独记入 resident_consumed_inventory
    assert "museum" not in gap_plan.reservations_by_source
    assert "guildShip" not in gap_plan.reservations_by_source
    assert "guild" not in gap_plan.reservations_by_source
    assert "resident" not in gap_plan.reservations_by_source
    assert gap_plan.reservations_by_source["trade"] == {"海藻酒": 1}
    assert gap_plan.total_reserved == {"海藻酒": 1}
    assert gap_plan.resident_consumed_inventory == {"布匹": 5}
    assert gap_plan.factory_net_gaps.get("布匹", 0) == 0

    # 3 级拓扑净缺口精确验证（消除在产重复拆解）
    assert gap_plan.factory_net_gaps["海藻酒"] == 1
    assert gap_plan.factory_net_gaps["酒精"] == 1
    assert gap_plan.farm_crop_gaps["小麦"].net_gap == 2
    assert gap_plan.farm_crop_gaps["小麦"].plots_needed == 1
    assert gap_plan.factory_net_gaps["小麦种子"] == 1
    assert gap_plan.gatherable_net_gaps["海藻"] == 4  # 需 6 - 库存 2
    assert gap_plan.gatherable_net_gaps["玻璃"] == 15  # 需 20 - 库存 5
    assert gap_plan.gatherable_net_gaps["木材"] == 20  # 需 20 - 库存 0
    assert gap_plan.restricted_raw_needs["绿洲原种"] == 1700


def test_production_buildings_keep_stock_cap_fresh_water_gain_decoupling_seed_dual_track_and_arsenal() -> None:
    """常规厂 min(keepStock, 库存上限)、淡水优先补仓、gain 收货解耦、选种厂双轨/解除与兵工厂 6 品水位。"""
    cfg = _base_config()
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["gain"] = True
    cfg["island"]["factory"]["produce"] = True
    cfg["island"]["factory"]["keepStock"] = 80
    cfg["island"]["factory"]["freshWaterStock"] = 60
    cfg["island"]["factory"]["seedStockMin"] = 6
    cfg["island"]["factory"]["seedRestock"] = True
    cfg["island"]["factory"]["seedStock"]["小麦种子"] = 18
    cfg["island"]["factory"]["seedStock"]["玉米种子"] = 65  # 超过原生库存上限 50 -> 应截断为 50
    cfg["island"]["factory"]["seedStock"]["橡胶种子"] = 0
    cfg["island"]["factory"]["arsenalStock"]["耐火砖"] = 12
    cfg["island"]["factory"]["arsenalStock"]["炮弹"] = 70  # 超过原生库存上限 50 -> 应截断为 50
    cfg["island"]["factory"]["arsenalStock"]["液态金属"] = 0
    # 默认禁用 种子厂、军工厂，额外禁用 金属厂 验证 gain 收货保留
    cfg["island"]["factory"]["disabledFactories"] = ["种子厂", "军工厂", "金属厂"]

    cfg["island"]["farm"]["enabled"] = True
    cfg["island"]["farm"]["plantingEnabled"] = True
    cfg["island"]["farm"]["plantMode"] = "custom"
    cfg["island"]["farm"]["seedFactory"] = True

    proj = project_scheduling_config(cfg, native_stock_cap=50)

    # 1. 常规厂水位取 min(keepStock=80, 原生上限=50) = 50；淡水优先补仓水位取 min(60, 50) = 50
    assert proj.factory.effective_keep_stock == 50
    assert proj.factory.fresh_water.enabled is True
    assert proj.factory.fresh_water.effective_stock == 50
    mat_factory = proj.factory.get_building("材料厂")
    assert mat_factory is not None
    assert mat_factory.produce_enabled is True
    assert mat_factory.idle_restock_enabled is True
    assert mat_factory.effective_keep_stock == 50
    assert mat_factory.collect_enabled is True

    # 2. 开启 island.factory.gain 时，已禁用排产的常规厂（金属厂）及选种厂/兵工厂依然保留收货
    metal_factory = proj.factory.get_building("金属厂")
    assert metal_factory is not None
    assert metal_factory.is_disabled_for_regular_restock is True
    assert metal_factory.produce_enabled is False
    assert metal_factory.idle_restock_enabled is False
    assert metal_factory.collect_enabled is True

    # 3. 选种厂（"种子厂"）在 disabledFactories 中：关闭常规冲上限囤货，改为双轨驱动
    sf = proj.factory.seed_factory
    assert sf.mode == "dual_track_protected"
    assert sf.regular_cap_restock_enabled is False
    assert sf.effective_regular_keep_stock == 0
    assert sf.collect_enabled is True
    assert sf.farm_on_demand_seed_enabled is True
    assert sf.seed_stock_min == 6
    assert sf.per_seed_restock_enabled is True
    assert len(sf.seed_stock_targets) == len(CANONICAL_SEED_ITEMS) == 13
    assert sf.seed_stock_target_map["小麦种子"] == 18
    assert sf.seed_stock_target_map["玉米种子"] == 50
    assert sf.seed_stock_target_map["橡胶种子"] == 0

    # 双轨补种实算：小麦种子库存 10 在产 2 -> 补 6 到水位 18；土豆种子无水位（设为 0）但农田需 2 且低于下限 6 -> 按需补足
    cfg_track1_only = copy.deepcopy(cfg)
    cfg_track1_only["island"]["factory"]["seedRestock"] = False
    proj_t1 = project_scheduling_config(cfg_track1_only, native_stock_cap=50)
    t1_plan = plan_seed_factory_restock(
        proj_t1,
        seed_inventory={"小麦种子": 4, "玉米种子": 10},
        seed_in_production={"小麦种子": 0},
        farm_seed_demands={"小麦种子": 2},
    )
    # 需种 2 后余 2，低于 seedStockMin=6 -> 补 4 份维持下限（不冲 50 上限，保护绿洲原种）
    assert t1_plan == {"小麦种子": 4}

    t2_plan = plan_seed_factory_restock(
        proj,
        seed_inventory={"小麦种子": 10, "玉米种子": 48, "橡胶种子": 0},
        seed_in_production={"小麦种子": 2},
        farm_seed_demands={},
    )
    assert t2_plan["小麦种子"] == 6  # 18 - (10 + 2)
    assert t2_plan["玉米种子"] == 2  # 50 - 48
    assert "橡胶种子" not in t2_plan  # 水位 0 不备货

    # 4. 兵工厂（"军工厂"）在 disabledFactories 中：改按 6 种军工品 arsenalStock 水位排产
    af = proj.factory.arsenal_factory
    assert af.mode == "arsenal_stock"
    assert af.regular_cap_restock_enabled is False
    assert af.arsenal_restock_enabled is True
    assert af.collect_enabled is True
    assert len(af.arsenal_stock_targets) == len(CANONICAL_ARSENAL_ITEMS) == 6
    assert af.arsenal_stock_target_map["耐火砖"] == 12
    assert af.arsenal_stock_target_map["炮弹"] == 50
    assert af.arsenal_stock_target_map["液态金属"] == 0
    arsenal_plan = plan_arsenal_factory_restock(
        proj,
        inventory={"耐火砖": 5, "炮弹": 45, "高温合金": 5},
        in_production={"耐火砖": 2},
    )
    assert arsenal_plan["耐火砖"] == 5  # 12 - (5 + 2)
    assert arsenal_plan["炮弹"] == 5  # 50 - 45
    assert "高温合金" not in arsenal_plan
    assert "液态金属" not in arsenal_plan

    # 5. 用户主动将 "种子厂" 与 "军工厂" 从 disabledFactories 移除 -> 允许常规备货（min(keepStock, cap)）
    cfg_unlocked = copy.deepcopy(cfg)
    cfg_unlocked["island"]["factory"]["disabledFactories"] = []
    cfg_unlocked["island"]["factory"]["keepStock"] = 35
    proj_unlocked = project_scheduling_config(cfg_unlocked, native_stock_cap=50)
    assert proj_unlocked.factory.seed_factory.mode == "regular_restock"
    assert proj_unlocked.factory.seed_factory.regular_cap_restock_enabled is True
    assert proj_unlocked.factory.seed_factory.effective_regular_keep_stock == 35
    assert proj_unlocked.factory.seed_factory.per_seed_restock_enabled is False
    assert proj_unlocked.factory.arsenal_factory.mode == "regular_restock"
    assert proj_unlocked.factory.arsenal_factory.regular_cap_restock_enabled is True
    assert proj_unlocked.factory.arsenal_factory.effective_regular_keep_stock == 35


def test_farm_three_plant_modes_and_crop_settings_mapping() -> None:
    """农田 demand / custom / automatic 三模式与 cropSettings 优先级水位映射。"""
    # Mode 1: demand（按需求优先级种植）
    cfg_demand = _base_config()
    cfg_demand["island"]["farm"]["enabled"] = True
    cfg_demand["island"]["farm"]["harvest"] = True
    cfg_demand["island"]["farm"]["plantingEnabled"] = True
    cfg_demand["island"]["farm"]["plantMode"] = "demand"
    cfg_demand["island"]["farm"]["seedFactory"] = True
    cfg_demand["island"]["cargo"] = True
    proj_demand = project_scheduling_config(cfg_demand)
    assert proj_demand.farm.plant_mode == "demand"
    assert proj_demand.farm.active_strategy == "demand_priority"
    assert proj_demand.farm.disable_native_auto_plant is True
    assert proj_demand.farm.use_seed_factory_on_shortage is True
    assert proj_demand.farm.active_demand_priority == ("trade",)

    # Mode 2: custom（自定义种植，按 cropSettings priority 升序与水位目标）
    cfg_custom = _base_config()
    cfg_custom["island"]["farm"]["enabled"] = True
    cfg_custom["island"]["farm"]["plantingEnabled"] = True
    cfg_custom["island"]["farm"]["plantMode"] = "custom"
    cfg_custom["island"]["farm"]["seedFactory"] = False
    cfg_custom["island"]["farm"]["cropSettings"] = [
        {"itemId": "土豆", "priority": 2, "stock": 120},
        {"itemId": "小麦", "priority": 1, "stock": 180},
        {"itemId": "橡胶", "priority": 3, "stock": 0},
    ]
    proj_custom = project_scheduling_config(cfg_custom)
    assert proj_custom.farm.plant_mode == "custom"
    assert proj_custom.farm.active_strategy == "custom_watermark"
    assert proj_custom.farm.disable_native_auto_plant is True
    assert proj_custom.farm.use_seed_factory_on_shortage is False
    assert [c.item_id for c in proj_custom.farm.crop_targets] == ["小麦", "土豆", "橡胶"]
    assert [(c.item_id, c.stock, c.seed_item) for c in proj_custom.farm.active_crop_targets] == [
        ("小麦", 180, "小麦种子"),
        ("土豆", 120, "土豆种子"),
    ]

    # Mode 3: automatic（自动种植：保留原生自动种植，且不再压制选种厂逐种备货与缺种借用）
    cfg_auto = _base_config()
    cfg_auto["island"]["factory"]["enabled"] = True
    cfg_auto["island"]["factory"]["produce"] = True
    cfg_auto["island"]["factory"]["seedRestock"] = True
    cfg_auto["island"]["farm"]["enabled"] = True
    cfg_auto["island"]["farm"]["plantingEnabled"] = True
    cfg_auto["island"]["farm"]["plantMode"] = "automatic"
    cfg_auto["island"]["farm"]["seedFactory"] = True
    proj_auto = project_scheduling_config(cfg_auto)
    assert proj_auto.farm.plant_mode == "automatic"
    assert proj_auto.farm.active_strategy == "automatic_native_or_sequential"
    assert proj_auto.farm.disable_native_auto_plant is False
    assert proj_auto.farm.use_seed_factory_on_shortage is True
    assert proj_auto.factory.seed_factory.farm_on_demand_seed_enabled is True
    assert proj_auto.factory.seed_factory.per_seed_restock_enabled is True
    assert proj_auto.factory.seed_factory.suppressed_by_farm_automatic is False


def test_guild_recruitment_daily_limit_circuit_breaker_and_aid_no_factory_decomposition() -> None:
    """联盟募兵 orderDailyLimit (>0 vs ==0 熔断兜底) 与 orderShortage='aid' 缺货不拆解工厂排产缺口。"""
    # 1. orderDailyLimit == 0 -> 触发真实引擎默认安全熔断（每日默认 5 次，不再设单槽需求量上限）
    cfg_zero = _base_config()
    cfg_zero["guild"]["enabled"] = True
    cfg_zero["guild"]["order"] = True
    cfg_zero["guild"]["orderDailyLimit"] = 0
    cfg_zero["guild"]["orderShortage"] = "produce"
    cfg_zero["island"]["factory"]["enabled"] = True
    cfg_zero["island"]["factory"]["produce"] = True
    cfg_zero["island"]["factory"]["demandProduce"] = True
    cfg_zero["island"]["resident"]["enabled"] = True
    cfg_zero["island"]["resident"]["stockThreshold"] = 0
    cfg_zero["island"]["resident"]["skipProductionRequiredOrders"] = True
    proj_zero = project_scheduling_config(cfg_zero)

    gr_zero = proj_zero.guild_recruitment
    assert gr_zero.enabled is True
    assert gr_zero.configured_daily_limit == 0
    assert gr_zero.effective_daily_limit == 5
    assert gr_zero.using_default_circuit_breaker is True
    assert gr_zero.decompose_shortage_to_factory is True

    # 当日已完成 5 次触及熔断 -> 跳过募兵预留与拆解，库存留给低优 resident 自由消耗（不混入预留账本）
    plan_hit_daily = compute_topological_net_gaps(
        proj_zero,
        demands_by_source={"guild": {"吊床": 3}, "resident": {"吊床": 2}},
        inventory={"吊床": 2},
        guild_orders_completed_today=5,
    )
    assert "guild" not in plan_hit_daily.reservations_by_source
    assert "resident" not in plan_hit_daily.reservations_by_source
    assert plan_hit_daily.total_reserved == {}
    assert plan_hit_daily.skipped_sources["guild"] == "guild_daily_limit_reached"
    assert plan_hit_daily.resident_consumed_inventory == {"吊床": 2}
    assert plan_hit_daily.factory_net_gaps == {}

    # 单槽需求量 15（> 10）不再触发单槽熔断，正常建立预留并向下拆解排产
    plan_large_slot = compute_topological_net_gaps(
        proj_zero,
        demands_by_source={"guild": {"吊床": 15}, "resident": {"吊床": 2}},
        inventory={"吊床": 2},
        guild_orders_completed_today=2,
    )
    assert "guild" not in plan_large_slot.skipped_sources
    assert plan_large_slot.reservations_by_source["guild"] == {"吊床": 2}
    assert plan_large_slot.factory_net_gaps["吊床"] == 13
    assert plan_large_slot.resident_consumed_inventory == {}

    # 无联盟推荐募兵城市且未开启非推荐城回退 -> 默认跳过募兵且不建立任何库存预留
    plan_no_rec_city = compute_topological_net_gaps(
        proj_zero,
        demands_by_source={"guild": {"吊床": 3}, "resident": {"吊床": 2}},
        inventory={"吊床": 2},
        guild_orders_completed_today=0,
        guild_has_recommended_city=False,
    )
    assert "guild" not in plan_no_rec_city.reservations_by_source
    assert plan_no_rec_city.total_reserved == {}
    assert plan_no_rec_city.skipped_sources["guild"] == "guild_no_recommended_city"
    assert plan_no_rec_city.resident_consumed_inventory == {"吊床": 2}

    # 未触及熔断且 orderShortage == "produce" -> 正常建立预留并向下拆解工厂净缺口
    plan_produce = compute_topological_net_gaps(
        proj_zero,
        demands_by_source={"guild": {"吊床": 3}},
        inventory={"吊床": 1},
        guild_orders_completed_today=2,
    )
    assert plan_produce.reservations_by_source["guild"] == {"吊床": 1}
    assert plan_produce.factory_net_gaps["吊床"] == 2
    assert plan_produce.factory_net_gaps["布匹"] == 2
    assert plan_produce.factory_net_gaps["长绳"] == 2

    # 2. orderDailyLimit > 0 -> 按网页设定值封顶（如 8 次），不再受单槽数量限制
    cfg_explicit = copy.deepcopy(cfg_zero)
    cfg_explicit["guild"]["orderDailyLimit"] = 8
    proj_explicit = project_scheduling_config(cfg_explicit)
    assert proj_explicit.guild_recruitment.effective_daily_limit == 8
    assert proj_explicit.guild_recruitment.using_default_circuit_breaker is False
    assert proj_explicit.guild_recruitment.daily_limit_source == "user_config"

    # 已完成 7 次时，单槽需求量 8 与 12 均可正常执行
    plan_7 = compute_topological_net_gaps(
        proj_explicit,
        demands_by_source={"guild": {"布匹": 8}},
        inventory={"布匹": 2},
        guild_orders_completed_today=7,
    )
    assert plan_7.reservations_by_source["guild"] == {"布匹": 2}
    assert plan_7.factory_net_gaps["布匹"] == 6

    plan_7_large_slot = compute_topological_net_gaps(
        proj_explicit,
        demands_by_source={"guild": {"布匹": 12}},
        inventory={"布匹": 2},
        guild_orders_completed_today=7,
    )
    assert "guild" not in plan_7_large_slot.skipped_sources
    assert plan_7_large_slot.reservations_by_source["guild"] == {"布匹": 2}
    assert plan_7_large_slot.factory_net_gaps["布匹"] == 10

    plan_8 = compute_topological_net_gaps(
        proj_explicit,
        demands_by_source={"guild": {"布匹": 4}},
        inventory={"布匹": 2},
        guild_orders_completed_today=8,
    )
    assert plan_8.skipped_sources["guild"] == "guild_daily_limit_reached"
    assert plan_8.factory_net_gaps == {}

    # 3. orderShortage == "aid" 且联盟互助（guild.aidAndTech）尚未实现 -> 募兵缺货绝不向下拆解工厂排产缺口
    cfg_aid = copy.deepcopy(cfg_zero)
    cfg_aid["guild"]["orderShortage"] = "aid"
    proj_aid = project_scheduling_config(cfg_aid)
    assert proj_aid.guild_recruitment.guild_aid_connected is False
    assert proj_aid.guild_recruitment.decompose_shortage_to_factory is False
    assert proj_aid.guild_recruitment.shortage_action == "skip_unimplemented_aid"

    plan_aid = compute_topological_net_gaps(
        proj_aid,
        demands_by_source={"guild": {"吊床": 4}},
        inventory={"吊床": 1},
        guild_orders_completed_today=1,
    )
    # 现有库存 1 件可供募兵预留，但剩余缺口 3 件不向下拆解工厂排产缺口
    assert plan_aid.reservations_by_source["guild"] == {"吊床": 1}
    assert plan_aid.factory_net_gaps == {}
    assert plan_aid.gatherable_net_gaps == {}
    assert plan_aid.skipped_sources["guild:shortage_decompose"] == "skip_unimplemented_aid"


def test_demand_produce_and_farm_mode_gate_topological_gaps_while_preserving_high_priority_reservations() -> None:
    """验证高优库存预留与下游生产排产解耦：关闭 factory.demandProduce 时不输出工厂净缺口，农田缺口严格受 farm.enabled 与 plantMode 门控。"""
    cfg = _base_config()
    cfg["island"]["cargo"] = True
    cfg["guild"]["enabled"] = True
    cfg["guild"]["order"] = True
    cfg["island"]["resident"]["enabled"] = True
    cfg["island"]["resident"]["stockThreshold"] = 0
    cfg["island"]["factory"]["enabled"] = True
    cfg["island"]["factory"]["produce"] = True
    # 关键：关闭工厂「按需优先生产」开关
    cfg["island"]["factory"]["demandProduce"] = False
    # 农田默认未开启
    cfg["island"]["farm"]["enabled"] = False
    cfg["island"]["farm"]["plantingEnabled"] = False

    proj_no_demand_prod = project_scheduling_config(cfg)
    assert proj_no_demand_prod.factory.demand_produce_enabled is False

    plan_no_demand_prod = compute_topological_net_gaps(
        proj_no_demand_prod,
        demands_by_source={
            "trade": {"海藻酒": 3, "小麦": 12},
            "guild": {"吊床": 4},
            "resident": {"吊床": 5, "布匹": 2},
        },
        inventory={"海藻酒": 1, "吊床": 2, "布匹": 2, "小麦": 2},
    )
    # 1. 高优贸易与联盟募兵库存预留照常锁定（吊床 2 件全锁给高优 guild，resident 拿不到吊床，只能用自由布匹 2）
    assert plan_no_demand_prod.reservations_by_source == {
        "trade": {"海藻酒": 1, "小麦": 2},
        "guild": {"吊床": 2},
    }
    assert plan_no_demand_prod.total_reserved == {"海藻酒": 1, "小麦": 2, "吊床": 2}
    assert plan_no_demand_prod.resident_consumed_inventory == {"布匹": 2}
    # 2. 因 factory.demandProduce=False 且 farm.enabled=False，严禁输出工厂排产净缺口、前置原料拆解与农田净缺口
    assert plan_no_demand_prod.factory_net_gaps == {}
    assert plan_no_demand_prod.factory_gaps_by_building == {}
    assert plan_no_demand_prod.farm_crop_gaps == {}
    assert plan_no_demand_prod.gatherable_net_gaps == {}

    # 3. 保持 factory.demandProduce=False，开启农田自动种植 (automatic) -> 外部订单农作物缺口仍进入刚性 farm_crop_gaps，空闲满仓进入 idle_farm_crop_gaps
    cfg_farm_auto = copy.deepcopy(cfg)
    cfg_farm_auto["island"]["farm"]["enabled"] = True
    cfg_farm_auto["island"]["farm"]["plantingEnabled"] = True
    cfg_farm_auto["island"]["farm"]["plantMode"] = "automatic"
    plan_farm_auto = compute_topological_net_gaps(
        project_scheduling_config(cfg_farm_auto),
        demands_by_source={"trade": {"小麦": 12}},
        inventory={"小麦": 2},
    )
    assert plan_farm_auto.farm_crop_gaps["小麦"].net_gap == 10
    assert plan_farm_auto.farm_crop_gaps["小麦"].plots_needed == 2
    # 空闲满仓在外部请求结算后按剩余自由库存计算（小麦 2 已被贸易扣净）
    assert plan_farm_auto.idle_farm_crop_gaps["小麦"].net_gap == 250

    # 4. 开启农田按需种植 (demand) -> 直接订单农作物净缺口正常输出，但工厂按需关闭时仍不生成工厂缺口
    cfg_farm_demand = copy.deepcopy(cfg_farm_auto)
    cfg_farm_demand["island"]["farm"]["plantMode"] = "demand"
    plan_farm_demand = compute_topological_net_gaps(
        project_scheduling_config(cfg_farm_demand),
        demands_by_source={"trade": {"海藻酒": 3, "小麦": 12}},
        inventory={"小麦": 2},
    )
    assert plan_farm_demand.factory_net_gaps == {}
    assert plan_farm_demand.farm_crop_gaps["小麦"].net_gap == 10
    assert plan_farm_demand.farm_crop_gaps["小麦"].plots_needed == 2

    # 5. 开启农田自定义水位种植 (custom) -> 外部订单农作物进入刚性 farm_crop_gaps，custom 水位进入 idle_farm_crop_gaps
    cfg_farm_custom = copy.deepcopy(cfg_farm_auto)
    cfg_farm_custom["island"]["farm"]["plantMode"] = "custom"
    cfg_farm_custom["island"]["farm"]["cropSettings"] = [
        {"itemId": "玉米", "priority": 1, "stock": 25},
        {"itemId": "大豆", "priority": 2, "stock": 0},
    ]
    plan_farm_custom = compute_topological_net_gaps(
        project_scheduling_config(cfg_farm_custom),
        demands_by_source={"trade": {"小麦": 12}},
        inventory={"玉米": 10},
        in_production={"玉米": 5},
    )
    assert plan_farm_custom.farm_crop_gaps["小麦"].net_gap == 12
    assert plan_farm_custom.farm_crop_gaps["小麦"].plots_needed == 3
    assert "玉米" not in plan_farm_custom.farm_crop_gaps
    assert plan_farm_custom.idle_farm_crop_gaps["玉米"].net_gap == 10
    assert plan_farm_custom.idle_farm_crop_gaps["玉米"].plots_needed == 2


SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _ts_ms(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> int:
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=SHANGHAI_TZ).timestamp() * 1000
    )


@pytest.mark.asyncio
async def test_real_execution_engine_explicit_capabilities_cross_engine_rebind_zero_mock_pollution_and_hot_recompute(
    tmp_path: Path,
) -> None:
    """端到端验收：RealExecutionEngine 能力声明、跨引擎切换新 epoch 零污染、热保存/回滚/批量 patch 重算排产投影。"""
    db_path = tmp_path / "real_engine_e2e" / "console.db"
    clock_now = [_ts_ms(2026, 12, 13, 14, 0, 0)]

    app = create_app(
        db_path=db_path,
        clock=lambda: clock_now[0],
        mock_seed=20261228,
        enable_mock_background_loop=False,
    )
    from backend.vision.testing import build_offline_platform_ports

    app.state.engines["wechat_vision"] = RealExecutionEngine(
        app.state.sink,
        clock=lambda: clock_now[0],
        platform_ports=build_offline_platform_ports(frames=[]).ports,
        enable_background_loop=False,
    )

    async with app.router.lifespan_context(app):
        real_engine = app.state.engines["wechat_vision"]
        assert isinstance(real_engine, RealExecutionEngine)

        # 1. 真实执行引擎显式声明全量能力槽位（完全由默认 ModuleRegistry 动态推导，不依赖硬编码 MVP 常量）
        expected_connected = {
            mod.descriptor.effective_capability_id
            for mod in build_default_module_registry()
            if mod.descriptor.effective_capability_id
            and mod.descriptor.capability_status == "connected"
        }
        expected_partial = {
            mod.descriptor.effective_capability_id
            for mod in build_default_module_registry()
            if mod.descriptor.effective_capability_id
            and mod.descriptor.capability_status == "partial"
        }
        declared_caps = dict(real_engine.get_capabilities())
        assert set(declared_caps.keys()) == set(ALL_CAPABILITY_MODULE_IDS)
        assert {k for k, v in declared_caps.items() if v == "connected"} == expected_connected
        assert {k for k, v in declared_caps.items() if v == "partial"} == expected_partial
        assert all(
            v == "unimplemented"
            for k, v in declared_caps.items()
            if k not in expected_connected and k not in expected_partial
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 2. 创建角色先以 MockEngine 启动，产生完整 25 类模拟快照、聊天、世界子面板与模拟事件历史
            role_a = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "双引擎切换测试号",
                        "channel": "微信小游戏",
                        "serverName": "801服",
                        "engineBinding": {"engineType": "mock"},
                    },
                )
            ).json()["data"]
            aid = role_a["id"]

            await client.post(f"/api/game-accounts/{aid}/start", json={})
            mock_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            mock_hist = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")
            ).json()["data"]
            mock_epoch = mock_state["epoch"]
            mock_cursor = mock_hist["liveCursor"]
            assert mock_cursor is not None
            assert len(mock_state["modules"]) >= 25
            assert "世界" in mock_state["modules"]
            assert "聊天" in mock_state["modules"]
            assert mock_state["roleEntities"] is not None
            assert len(mock_hist["events"]) > 0

            # 3. 停止后切换引擎绑定至 wechat_vision 真实执行引擎并启动 -> 生成新 epoch，彻底清空 Mock 残留
            await client.post(f"/api/game-accounts/{aid}/stop", json={})
            clock_now[0] += 5_000
            rebind_resp = await client.patch(
                f"/api/game-accounts/{aid}",
                json={
                    "engineBinding": {
                        "engineType": "wechat_vision",
                        "windowTitle": "WeChat.app · 疯狂水世界",
                    }
                },
            )
            assert rebind_resp.status_code == 200
            rebind_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            rebind_epoch = rebind_state["epoch"]
            assert rebind_epoch != mock_epoch
            assert rebind_state["modules"] == {}
            assert rebind_state["roleEntities"] is None

            # 旧 mock 事件流在切引擎后已被彻底清理，持旧游标访问返回 410 Gone，无游标查询零 Mock 事件混入
            stale_hist_resp = await client.get(
                f"/api/game-accounts/evt-history?id={aid}&cursor={mock_cursor}"
            )
            assert stale_hist_resp.status_code == 410
            clean_hist_before_start = (
                await client.get(f"/api/game-accounts/evt-history?id={aid}&limit=50")
            ).json()["data"]
            assert clean_hist_before_start["events"] == []

            # 启动真实执行引擎 -> 再次分配全新运行 epoch，仅投射 connected 模块，零 unimplemented 假数据
            clock_now[0] += 5_000
            start_real = await client.post(f"/api/game-accounts/{aid}/start", json={})
            assert start_real.status_code == 200

            real_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            real_epoch = real_state["epoch"]
            assert real_epoch != mock_epoch
            assert real_epoch != rebind_epoch
            assert real_state["engineType"] == "wechat_vision"
            assert real_state["online"] is True
            assert real_state["runStatus"] == "running"
            assert real_state["roleEntities"] is None

            # 核验全界面 9 页签 / 68 分组 / 12 需求源 / 25 日志卡片能力声明零隐藏三态联动
            cap_data = (await client.get(f"/api/game-accounts/{aid}/capabilities")).json()["data"]
            assert len(cap_data["tabs"]) == 9
            assert len(cap_data["sections"]) == 68
            assert len(cap_data["demandSources"]) == 12
            assert len(cap_data["logCards"]) == 25
            assert set(cap_data["logCards"].keys()) == set(DEFAULT_25_CARD_MODULES)
            assert cap_data["tabs"]["welfare"]["status"] == "partial"
            assert cap_data["sections"]["welfare:激励广告"] == "connected"
            assert cap_data["logCards"]["福利"] == "partial"
            assert cap_data["logCards"]["英雄"] == "partial"
            assert cap_data["logCards"]["藏品"] == "partial"
            assert cap_data["logCards"]["闯关"] == "unimplemented"
            assert cap_data["tabs"]["island"]["status"] == "partial"
            assert cap_data["tabs"]["battle"]["status"] == "partial"
            assert cap_data["tabs"]["guild"]["status"] == "partial"
            assert cap_data["sections"]["guild:联盟"] == "partial"
            assert cap_data["sections"]["island:采集"] == "partial"
            assert cap_data["sections"]["hero:英雄"] == "partial"
            assert cap_data["sections"]["antique:藏品"] == "partial"
            assert cap_data["logCards"]["联盟"] == "partial"
            assert cap_data["logCards"]["资源"] == "partial"
            assert cap_data["logCards"]["世界"] == "partial"
            assert cap_data["logCards"]["活动"] == "partial"
            assert cap_data["tabs"]["world"]["status"] == "partial"
            assert cap_data["tabs"]["activity"]["status"] == "partial"
            assert cap_data["tabs"]["activity"]["label"] == "部分实现 2/16"
            assert cap_data["sections"]["activity:不差钱商人"] == "partial"
            assert cap_data["sections"]["activity:周（每日）活动"] == "partial"
            assert cap_data["demandSources"]["weekOrder"] == "connected"

            # 所有 unimplemented 日志卡片严格不含任何模块数据（零 Mock 模拟污染）；
            # connected 与 partial 共 19 张卡片由真实引擎投射，剩余 6 张未实现
            unimplemented_cards = {
                card for card, st in cap_data["logCards"].items() if st == "unimplemented"
            }
            active_real_cards = {
                card for card, st in cap_data["logCards"].items() if st in ("connected", "partial")
            }
            assert len(unimplemented_cards) == 6
            assert len(active_real_cards) == 19
            for u_card in unimplemented_cards:
                assert u_card not in real_state["modules"], f"未实现卡片 {u_card} 不应混入快照数据"
            for c_card in active_real_cards:
                assert c_card in real_state["modules"], f"已接入卡片 {c_card} 应由真实引擎投射"

            # 4. 运行态保存期望配置 -> 即时触发 on_config_updated 热重算排产投影，且数据库保留 12 项原排序
            proj_ver_1 = real_engine.get_projection_version(aid)
            assert proj_ver_1 == 1

            cfg_resp = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]
            custom_12 = [
                "museum",
                "guild",
                "trade",
                "guildShip",
                "resident",
                "heroRaid",
                "weekOrder",
                "building",
                "refugee",
                "petAdvance",
                "petFeed",
                "factory",
            ]
            updated_cfg = copy.deepcopy(cfg_resp["desiredConfig"])
            updated_cfg["island"]["factory"]["enabled"] = True
            updated_cfg["island"]["factory"]["produce"] = True
            updated_cfg["island"]["factory"]["demandProduce"] = True
            updated_cfg["island"]["factory"]["demandPriority"] = list(custom_12)
            updated_cfg["island"]["farm"]["demandPriority"] = list(custom_12)
            updated_cfg["island"]["cargo"] = True
            updated_cfg["island"]["resident"]["enabled"] = True
            updated_cfg["guild"]["enabled"] = True
            updated_cfg["guild"]["order"] = True
            updated_cfg["guild"]["orderDailyLimit"] = 0
            updated_cfg["guild"]["orderShortage"] = "aid"
            updated_cfg["island"]["museum"]["enabled"] = True
            # 顺便测试托管时间窗热切托管休息（当前 14:00 位于 22:00-02:00 之外）
            updated_cfg["basic"]["hostingTime"] = "22:00-02:00"

            clock_now[0] += 5_000
            put_resp = await client.put(
                f"/api/game-accounts/{aid}/config",
                json={"desiredConfig": updated_cfg, "note": "运行态热更新排产策略"},
            )
            assert put_resp.status_code == 200
            rev_after_put = put_resp.json()["data"]["configRevision"]
            assert real_engine.get_projection_version(aid) == 2
            assert real_engine.get_config_revision(aid) == rev_after_put

            # 验证持久化配置 100% 保留用户 12 项原始排序，但实时投影只保留 connected + 开启的 4 项
            persisted_after = (await client.get(f"/api/game-accounts/{aid}/config")).json()["data"]
            assert persisted_after["desiredConfig"]["island"]["factory"]["demandPriority"] == custom_12

            live_proj = real_engine.get_scheduling_projection(aid)
            assert live_proj is not None
            assert live_proj.factory.active_demand_priority == ("guild", "trade", "resident", "factory")
            assert live_proj.guild_recruitment.using_default_circuit_breaker is True
            assert live_proj.guild_recruitment.effective_daily_limit == 5
            assert live_proj.guild_recruitment.decompose_shortage_to_factory is False

            # 验证公开只读排产投影接口与 evt-state（同 epoch 热更新、进入 resting）
            proj_http = (
                await client.get(f"/api/game-accounts/{aid}/scheduling-projection")
            ).json()["data"]
            assert proj_http["configRevision"] == rev_after_put
            assert proj_http["epoch"] == real_epoch
            assert proj_http["projection"]["activeFactoryDemandPriority"] == [
                "guild",
                "trade",
                "resident",
                "factory",
            ]
            assert proj_http["projection"]["guildRecruitment"]["shortageAction"] == "skip_unimplemented_aid"

            state_after_put = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert state_after_put["epoch"] == real_epoch
            assert state_after_put["revision"] > real_state["revision"]
            assert state_after_put["runStatus"] == "resting"

            # 5. 运行态回滚配置 -> 即时再次触发 on_config_updated 热重算（恢复默认全天运行与关闭开关）
            clock_now[0] += 5_000
            rb_resp = await client.post(
                f"/api/game-accounts/{aid}/config/rollback",
                json={"revision": 1, "note": "回滚初始默认配置"},
            )
            assert rb_resp.status_code == 200
            assert real_engine.get_projection_version(aid) == 3
            live_proj_after_rb = real_engine.get_scheduling_projection(aid)
            assert live_proj_after_rb is not None
            assert live_proj_after_rb.factory.active_demand_priority == ()
            state_after_rb = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert state_after_rb["runStatus"] == "running"

            # 6. 运行态批量 patch -> 即时触发 on_config_updated 热重算
            patch_payload = copy.deepcopy(updated_cfg)
            patch_payload["basic"]["hostingTime"] = "00:00-24:00"
            patch_payload["guild"]["orderDailyLimit"] = 9
            patch_payload["guild"]["orderShortage"] = "produce"
            clock_now[0] += 5_000
            batch_resp = await client.post(
                "/api/console/batch-patch",
                json={
                    "targetAccountIds": [aid],
                    "jsonPayload": patch_payload,
                    "tabs": ["island", "guild"],
                    "note": "批量热推排产方案",
                },
            )
            assert batch_resp.status_code == 200
            assert batch_resp.json()["data"]["results"][0]["notifiedEngine"] is True
            assert real_engine.get_projection_version(aid) == 4
            live_proj_after_batch = real_engine.get_scheduling_projection(aid)
            assert live_proj_after_batch is not None
            assert live_proj_after_batch.guild_recruitment.effective_daily_limit == 9
            assert live_proj_after_batch.guild_recruitment.decompose_shortage_to_factory is True

            # 7. 运行中切回 mock 模拟引擎 -> 先停旧引擎、复位 isStarted=False 并清空旧快照，显式启动后生成全新 mock epoch
            clock_now[0] += 5_000
            switch_back = await client.patch(
                f"/api/game-accounts/{aid}",
                json={"engineBinding": {"engineType": "mock"}},
            )
            assert switch_back.status_code == 200
            assert switch_back.json()["data"]["isStarted"] is False
            assert real_engine.get_scheduling_projection(aid) is None
            rebound_stopped_state = (
                await client.get(f"/api/game-accounts/evt-state?id={aid}")
            ).json()["data"]
            assert rebound_stopped_state["online"] is False
            assert rebound_stopped_state["modules"] == {}

            clock_now[0] += 5_000
            await client.post(f"/api/game-accounts/{aid}/start", json={})
            back_mock_state = (await client.get(f"/api/game-accounts/evt-state?id={aid}")).json()["data"]
            assert back_mock_state["engineType"] == "mock"
            assert back_mock_state["epoch"] != real_epoch
            assert back_mock_state["epoch"] != mock_epoch
            assert len(back_mock_state["modules"]) >= 25
            assert all(v == "mock" for v in back_mock_state["capabilities"].values())


@pytest.mark.asyncio
async def test_dynamic_module_handlers_respect_explicit_unimplemented_and_http_polling_reads_pure_store_projections(
    tmp_path: Path,
) -> None:
    """验证 RealExecutionEngine 动态处理器派生能力、严格尊重显式 unimplemented，且 HTTP 轮询零同步回调引擎实例。"""
    from backend.engine.protocol import EngineSink
    from backend.store.database import StateStore

    store_unit = StateStore(tmp_path / "unit_caps.db")
    sink_unit = EngineSink(store_unit)

    # 1. 空 ModuleRegistry -> 全部模块必须派生为 unimplemented，绝不被硬编码列表反向升格
    empty_real = RealExecutionEngine(sink_unit, module_registry=ModuleRegistry())
    empty_caps = dict(empty_real.get_capabilities())
    assert all(v == "unimplemented" for v in empty_caps.values())

    # 2. 自定义单个子模块注册表 -> 仅该模块为 connected，其余均为 unimplemented
    custom_real = RealExecutionEngine(
        sink_unit,
        module_registry=ModuleRegistry([IslandFactoryModule()]),
    )
    assert custom_real.get_capabilities()["island.factory"] == "connected"
    assert custom_real.get_capabilities()["island.farm"] == "unimplemented"
    assert custom_real.get_capabilities()["guild.order"] == "unimplemented"

    # 3. 绑定返回 {"default": "unimplemented"} 的最小引擎适配器时，后端必须 100% 保持 unimplemented
    class ExplicitUnimplementedEngine:
        def get_capabilities(self) -> dict[str, str]:
            return {"default": "unimplemented"}

        async def start(self, account_id: int, desired_config: dict[str, Any], config_revision: int) -> None:
            return None

        async def stop(self, account_id: int) -> None:
            return None

        async def on_config_updated(self, account_id: int, desired_config: dict[str, Any], config_revision: int) -> None:
            return None

        async def on_redeem_codes_updated(self) -> None:
            return None

    app_unimp = create_app(
        db_path=tmp_path / "unimp" / "console.db",
        engines={"wechat_vision": ExplicitUnimplementedEngine()},
        enable_mock_background_loop=False,
    )
    async with app_unimp.router.lifespan_context(app_unimp):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_unimp), base_url="http://testserver"
        ) as client:
            r_u = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "显式空实现引擎号",
                        "channel": "微信小游戏",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            u_caps = (
                await client.get(f"/api/game-accounts/{r_u['id']}/capabilities")
            ).json()["data"]
            assert all(v == "unimplemented" for v in u_caps["modules"].values())
            assert all(v == "unimplemented" for v in u_caps["sections"].values())
            assert all(v == "unimplemented" for v in u_caps["demandSources"].values())
            assert all(v == "unimplemented" for v in u_caps["logCards"].values())
            assert all(t["status"] == "unimplemented" for t in u_caps["tabs"].values())

    # 4. 验证 evt-state、capabilities 与 scheduling-projection 均直读状态仓投射，不在 HTTP 读取时同步回调引擎实例
    app_store_only = create_app(
        db_path=tmp_path / "store_only" / "console.db",
        enable_mock_background_loop=False,
    )
    from backend.vision.testing import build_offline_platform_ports

    app_store_only.state.engines["wechat_vision"] = RealExecutionEngine(
        app_store_only.state.sink,
        platform_ports=build_offline_platform_ports(frames=[]).ports,
        enable_background_loop=False,
    )
    async with app_store_only.router.lifespan_context(app_store_only):
        real_eng = app_store_only.state.engines["wechat_vision"]
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_store_only), base_url="http://testserver"
        ) as client:
            r_s = (
                await client.post(
                    "/api/game-accounts",
                    json={
                        "nickname": "纯状态仓直读测试号",
                        "channel": "微信小游戏",
                        "engineBinding": {"engineType": "wechat_vision"},
                    },
                )
            ).json()["data"]
            sid = r_s["id"]
            await client.post(f"/api/game-accounts/{sid}/start", json={})
            await app_store_only.state.lifecycle.drain()

            # 封禁引擎上的同步读方法以证明 HTTP 轮询与投影查询 100% 直读状态仓
            def _forbidden_sync_call(*_a: Any, **_kw: Any) -> Any:
                raise AssertionError("HTTP 读取路由严禁同步回调执行引擎实例")

            real_eng.get_capabilities = _forbidden_sync_call  # type: ignore[method-assign]
            real_eng.get_scheduling_projection = _forbidden_sync_call  # type: ignore[attr-defined]

            st_resp = await client.get(f"/api/game-accounts/evt-state?id={sid}")
            assert st_resp.status_code == 200
            assert st_resp.json()["data"]["capabilities"]["联盟"] == "partial"

            cap_resp = await client.get(f"/api/game-accounts/{sid}/capabilities")
            assert cap_resp.status_code == 200
            assert cap_resp.json()["data"]["sections"]["guild:联盟"] == "partial"

            proj_resp = await client.get(f"/api/game-accounts/{sid}/scheduling-projection")
            assert proj_resp.status_code == 200
            assert proj_resp.json()["data"]["projectionVersion"] == 1

