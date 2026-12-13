#!/usr/bin/env python3
"""Merge static options-catalog.json (#13) with live dynamic /api/game-config/options,
world-map scenario geometry, and sanitized formation/hero/pet entity catalog into
a single offline static seed dictionary bundle for the web console."""

import json
import subprocess
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
SEED_DIR = WT / "seed-dictionaries"
RT_DIR = WT / "runtime-samples"

QUALITY_MAP = {
    "blue": "rare",
    "purple": "epic",
    "orange": "legendary",
    "red": "mythic",
    "green": "uncommon",
    "white": "common",
}


def norm_id_name_list(items: list[dict]) -> list[dict]:
    out = []
    for it in items:
        desc = it.get("description") if isinstance(it.get("description"), str) else ""
        name = it["name"]
        label = f"{name}（{desc}）" if desc else name
        entry = {"value": it["id"], "label": label}
        if desc:
            entry["description"] = desc
        if "color" in it and isinstance(it["color"], str):
            c = it["color"]
            if c.lower() in QUALITY_MAP:
                entry["quality"] = c.lower()
            entry["color"] = c
        for extra in ("min", "max", "default", "step", "season"):
            if extra in it:
                entry[extra] = it[extra]
        out.append(entry)
    return out


def main() -> None:
    static_cat = json.loads(
        subprocess.check_output(
            [
                "git",
                "show",
                "origin/research/web-console-config-schema:docs/research/web-console-config-schema/options-catalog.json",
            ]
        )
    )
    merged_options = dict(static_cat["options"])

    dyn = json.loads((SEED_DIR / "options-global.json").read_text(encoding="utf-8"))["data"]
    role_cat = json.loads((SEED_DIR / "role-entity-catalog.json").read_text(encoding="utf-8"))
    wm1 = json.loads((SEED_DIR / "world-map-scenario-1.json").read_text(encoding="utf-8"))["data"]

    merged_options["antiqueSuits"] = norm_id_name_list(dyn["antiqueSuits"])
    merged_options["cargoRewards"] = norm_id_name_list(dyn["treasureLootRewards"])
    merged_options["buildingTypes"] = norm_id_name_list(dyn["disabledBuildings"])
    merged_options["demandSources"] = norm_id_name_list(dyn["factoryDemandSources"])
    merged_options["farmDemandSources"] = norm_id_name_list(dyn["farmDemandSources"])
    merged_options["orderMaterials"] = norm_id_name_list(dyn["orderMaterials"])
    merged_options["seedStockItems"] = norm_id_name_list(dyn["seedStockItems"])
    merged_options["uniqueLotteryRewards"] = [
        {
            "value": x["value"],
            "label": f"{x['label']}（S{x['season']}）",
            "rawLabel": x["label"],
            "season": x["season"],
        }
        for x in dyn["uniqueLotteryRewards"]
    ]
    merged_options["homelandProducts"] = [
        {"value": x["id"], "label": x["name"]} for x in dyn["homeland"]["products"]
    ]
    merged_options["homelandCoinPriority"] = [
        {"value": x["id"], "label": x["name"]} for x in dyn["homeland"]["coinPriority"]
    ]
    merged_options["homelandFurnitureOrders"] = [
        {"value": x["id"], "label": x["name"]} for x in dyn["homeland"]["furnitureOrders"]
    ]

    if "factoryTypes" in merged_options:
        bmap = {x["value"]: x["label"] for x in merged_options["buildingTypes"]}
        new_ft = []
        for ft in merged_options["factoryTypes"]:
            lbl = bmap.get(ft["value"], ft["label"])
            if ft["value"] == "种子厂" and lbl.startswith("种子厂"):
                lbl = "选种厂" + lbl[len("种子厂") :]
            new_ft.append({**ft, "label": lbl})
        merged_options["factoryTypes"] = new_ft

    empty_after = [k for k, v in merged_options.items() if not v]

    merged_bundle = {
        "catalogVersion": 1,
        "description": "托管控制台离线静态种子词典（融合公开构建 82 组基础候选、已登录态 /api/game-config/options 21 组动态词典、/api/game-config/world-map 场景几何及阵型/英雄/海兽通用实体目录）",
        "stats": {
            "optionSetsCount": len(merged_options),
            "emptyOptionSets": empty_after,
            "antiqueSuitsCount": len(merged_options["antiqueSuits"]),
            "cargoRewardsCount": len(merged_options["cargoRewards"]),
            "buildingTypesCount": len(merged_options["buildingTypes"]),
            "orderMaterialsCount": len(merged_options["orderMaterials"]),
            "seedStockItemsCount": len(merged_options["seedStockItems"]),
            "uniqueLotteryRewardsCount": len(merged_options["uniqueLotteryRewards"]),
            "cityWarMapsCount": len(dyn["cityWar"]["maps"]),
            "cityWarScenario1Cities": len(dyn["cityWar"]["maps"][0]["cities"]),
            "cityWarScenario2Cities": len(dyn["cityWar"]["maps"][1]["cities"]),
            "ultraTrialStagesCount": len(dyn["ultraTrial"]["stages"]),
            "ultraTrialAffixGroupsCount": len(dyn["ultraTrial"]["groups"]),
            "discountShopProductsCount": len(dyn["discountShop"]["products"]),
            "heroSupplyAttributesCount": len(dyn["heroSupply"]["attributes"]),
            "formationPresetsCount": role_cat["presetsCount"],
            "seedHeroesCount": role_cat["heroesCount"],
            "seedPetsCount": role_cat["petsCount"],
            "worldMapScenario1Cities": len(wm1["cities"]),
            "worldMapScenario1TerritoryRuns": len(wm1["territoryRuns"]),
        },
        "options": merged_options,
        "dynamicSubCatalogs": {
            "homeland": dyn["homeland"],
            "discountShop": dyn["discountShop"],
            "heroSupply": dyn["heroSupply"],
            "cityWar": dyn["cityWar"],
            "ultraTrial": dyn["ultraTrial"],
            "formationAndEntities": {
                "maxHeroes": role_cat["maxHeroes"],
                "presets": role_cat["presets"],
                "heroes": role_cat["heroes"],
                "pets": role_cat["pets"],
            },
        },
        "worldMapScenarios": {
            "1": {
                "id": wm1["id"],
                "name": "疯狂水世界",
                "mapInfo": wm1["mapInfo"],
                "citiesCount": len(wm1["cities"]),
                "territoryRunsCount": len(wm1["territoryRuns"]),
                "refFile": "world-map-scenario-1.json",
            },
            "2": {
                "id": 2,
                "name": "黑潮侵袭",
                "citiesFromCityWarCatalogCount": len(dyn["cityWar"]["maps"][1]["cities"]),
                "note": "城池清单（含城池 ID 与名称）已完整包含于 dynamicSubCatalogs.cityWar.maps[1].cities；世界地图领地栅格仅在 S2 角色同步时下发，控制台离线渲染可支持按场景配置增量扩展或回退城池列表视图。",
            },
        },
    }

    (SEED_DIR / "merged-offline-seed-catalog.json").write_text(
        json.dumps(merged_bundle, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Merged seed stats:", json.dumps(merged_bundle["stats"], ensure_ascii=False, indent=2))

    # Clean port=="水之都" in 海商王 table[3] if present and check 资源 module layout
    st_path = RT_DIR / "evt-state.sanitized.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    sea_tables = st["data"]["modules"].get("海商王", {}).get("layout", {}).get("tables", [])
    if len(sea_tables) > 3:
        for r in sea_tables[3].get("rows", []):
            if r.get("port") == "水之都":
                r["port"] = "潮汐同盟_03"
    st_path.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("资源 layout:", json.dumps(st["data"]["modules"].get("资源", {}).get("layout"), ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
