"""激励广告全链路配置资产（schema / share-schema / editors / capabilities）、旧分享码安全导入与福利卡片能力投影测试。"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from backend.engine.capabilities import (
    ALL_CAPABILITY_MODULE_IDS,
    COMPOSITE_LOG_CARD_CAPABILITY_MODULES,
    COMPOSITE_SECTION_CAPABILITY_MODULES,
    SECTION_TO_CAPABILITY_MODULE,
    resolve_account_capabilities,
    resolve_account_card_capabilities,
)
from backend.engine.core.contracts import ModuleDescriptor
from backend.engine.rewarded_ad_ledger import (
    AD_SHOP_ITEM_KEYS,
    REWARDED_AD_MODULE_IDS,
    REWARDED_AD_TASK_IDS,
)
from backend.schema.assets import load_static_asset_bundle
from backend.schema.normalizer import (
    ConfigValidationError,
    normalize_desired_config,
    validate_and_finalize_desired_config,
)
from backend.schema.share_codec import (
    encode_fkssj1_token,
    export_config_share,
    parse_share_input,
    prepare_sanitized_import_payload,
    preview_apply_to_target,
)
from backend.schema.task_priorities import (
    load_task_priorities_spec,
    resolve_effective_task_priority_tiers,
)


def _build_legacy_share_code(
    delta: dict[str, Any],
    share_schema: dict[str, Any],
    tabs: list[str] | None = None,
) -> str:
    """构造不含 `welfare.rewardedAd` 的旧版 `fkssj1.` 分享码。"""
    envelope = {
        "v": 1,
        "project": "fkssj",
        "schemaVersion": 1,
        "tabs": tabs or ["hero", "antique", "welfare"],
        "delta": delta,
    }
    return encode_fkssj1_token(envelope, share_schema)


def test_schema_welfare_rewarded_ad_group_defaults_validation_and_legacy_tooltips() -> None:
    bundle = load_static_asset_bundle()
    schema = bundle.schema

    assert schema["fieldCount"] == 682
    welfare_tab = next(t for t in schema["tabs"] if t["key"] == "welfare")
    assert welfare_tab["fieldCount"] == 26
    group_labels = [g["label"] for g in welfare_tab["groups"]]
    assert group_labels == ["福利", "激励广告"]

    expected_default = {
        "enabled": False,
        "maxPerWake": 0,
        "adShop": {
            "enabled": True,
            "items": list(AD_SHOP_ITEM_KEYS),
        },
        "heroRecruit": {"enabled": True},
        "antiqueRecruit": {"enabled": True},
        "trialSweep": {"enabled": True},
        "stageAfkBonus": {"enabled": True},
    }
    assert schema["defaults"]["welfare"]["rewardedAd"] == expected_default

    ad_group = next(g for g in welfare_tab["groups"] if g["label"] == "激励广告")
    ad_paths = [f["path"] for f in ad_group["fields"]]
    assert ad_paths == [
        "welfare.rewardedAd.enabled",
        "welfare.rewardedAd.maxPerWake",
        "welfare.rewardedAd.adShop.enabled",
        "welfare.rewardedAd.adShop.items",
        "welfare.rewardedAd.heroRecruit.enabled",
        "welfare.rewardedAd.antiqueRecruit.enabled",
        "welfare.rewardedAd.trialSweep.enabled",
        "welfare.rewardedAd.stageAfkBonus.enabled",
    ]

    # 校验合法与非法 adShop.items
    cfg_ok = bundle.clone_default_desired_config()
    cfg_ok["welfare"]["rewardedAd"]["enabled"] = True
    cfg_ok["welfare"]["rewardedAd"]["maxPerWake"] = 4
    cfg_ok["welfare"]["rewardedAd"]["adShop"]["items"] = ["legendHeroShard", "blueprint"]
    finalized, unknowns = validate_and_finalize_desired_config(cfg_ok, bundle, bundle.seed_catalog)
    assert unknowns == []
    assert finalized["welfare"]["rewardedAd"]["enabled"] is True
    assert finalized["welfare"]["rewardedAd"]["maxPerWake"] == 4
    assert finalized["welfare"]["rewardedAd"]["adShop"]["items"] == ["legendHeroShard", "blueprint"]

    cfg_bad = bundle.clone_default_desired_config()
    cfg_bad["welfare"]["rewardedAd"]["adShop"]["items"] = ["legendHeroShard", "notARealAdItem"]
    with pytest.raises(ConfigValidationError, match="welfare.rewardedAd.adShop.items"):
        validate_and_finalize_desired_config(cfg_bad, bundle, bundle.seed_catalog)

    # 历史混绑字段保持向后兼容默认 false，且 tooltip 显式收口纯免费、绝不触发激励广告
    all_fields = {
        f["path"]: f
        for t in schema["tabs"]
        for g in t["groups"]
        for f in g["fields"]
    }
    for legacy_path in ("hero.recruit.enabled", "antique.recruit.enabled", "welfare.otherRewards"):
        f = all_fields[legacy_path]
        assert f["default"] is False
        tip = str(f.get("tooltip") or "")
        assert "激励广告" in tip
        assert "绝不触发激励广告" in tip or "仅" in tip


def test_legacy_json_and_share_code_import_keep_rewarded_ad_disabled_and_roundtrip_new_fields() -> None:
    bundle = load_static_asset_bundle()

    # 1. 旧版 JSON（缺省 welfare.rewardedAd，且旧免费开关全开）导入 -> rewardedAd.enabled 严格为 False
    legacy_json = bundle.clone_default_desired_config()
    del legacy_json["welfare"]["rewardedAd"]
    legacy_json["welfare"]["otherRewards"] = True
    legacy_json["hero"]["recruit"]["enabled"] = True
    legacy_json["antique"]["recruit"]["enabled"] = True
    normalized_legacy = normalize_desired_config(legacy_json, bundle, bundle.seed_catalog)
    normalized_legacy, _ = validate_and_finalize_desired_config(
        normalized_legacy, bundle, bundle.seed_catalog
    )
    assert normalized_legacy["welfare"]["rewardedAd"]["enabled"] is False
    assert normalized_legacy["welfare"]["rewardedAd"]["maxPerWake"] == 0
    assert normalized_legacy["welfare"]["rewardedAd"]["adShop"]["items"] == list(AD_SHOP_ITEM_KEYS)

    # 2. 旧版分享码（不含 welfare.rewardedAd）导入 -> rewardedAd.enabled 严格为 False
    base_cfg = bundle.clone_default_desired_config()
    legacy_token = _build_legacy_share_code(
        {
            "hero": {"recruit": {"enabled": True}},
            "antique": {"recruit": {"enabled": True}},
            "welfare": {"otherRewards": True},
        },
        bundle.share_schema,
        tabs=["hero", "antique", "welfare"],
    )
    parsed_legacy = parse_share_input(
        share_text=legacy_token,
        json_payload=None,
        requested_tabs=None,
        share_schema=bundle.share_schema,
    )
    scoped_legacy, stripped_legacy, ignored_legacy = prepare_sanitized_import_payload(
        parsed_legacy, bundle, bundle.seed_catalog
    )
    legacy_prev = preview_apply_to_target(
        base_cfg,
        parsed_legacy,
        scoped_legacy,
        stripped_legacy,
        ignored_legacy,
        bundle,
        bundle.seed_catalog,
    )
    assert legacy_prev["mergedConfig"]["welfare"]["otherRewards"] is True
    assert legacy_prev["mergedConfig"]["welfare"]["rewardedAd"]["enabled"] is False

    # 3. 新版含 welfare.rewardedAd 增量分享码导出 + 导入预览完整往返，且 Diff 展示中文标签
    custom_cfg = copy.deepcopy(base_cfg)
    custom_cfg["welfare"]["rewardedAd"]["enabled"] = True
    custom_cfg["welfare"]["rewardedAd"]["maxPerWake"] = 3
    custom_cfg["welfare"]["rewardedAd"]["adShop"]["items"] = ["legendHeroShard", "speedup"]
    custom_cfg["welfare"]["rewardedAd"]["trialSweep"]["enabled"] = False
    custom_cfg["welfare"]["rewardedAd"]["stageAfkBonus"]["enabled"] = False

    exported = export_config_share(
        custom_cfg,
        bundle,
        bundle.seed_catalog,
        tabs=["welfare"],
    )
    assert exported["delta"]["welfare"]["rewardedAd"]["enabled"] is True
    assert exported["delta"]["welfare"]["rewardedAd"]["maxPerWake"] == 3
    assert exported["delta"]["welfare"]["rewardedAd"]["adShop"]["items"] == [
        "legendHeroShard",
        "speedup",
    ]

    parsed_new = parse_share_input(
        share_text=exported["shareCode"],
        json_payload=None,
        requested_tabs=None,
        share_schema=bundle.share_schema,
    )
    scoped_new, stripped_new, ignored_new = prepare_sanitized_import_payload(
        parsed_new, bundle, bundle.seed_catalog
    )
    preview = preview_apply_to_target(
        base_cfg,
        parsed_new,
        scoped_new,
        stripped_new,
        ignored_new,
        bundle,
        bundle.seed_catalog,
    )
    merged_ad = preview["mergedConfig"]["welfare"]["rewardedAd"]
    assert merged_ad["enabled"] is True
    assert merged_ad["maxPerWake"] == 3
    assert merged_ad["adShop"]["items"] == ["legendHeroShard", "speedup"]
    assert merged_ad["trialSweep"]["enabled"] is False
    assert merged_ad["stageAfkBonus"]["enabled"] is False
    assert merged_ad["heroRecruit"]["enabled"] is True

    ad_diff_group = next(
        g for g in preview["groups"] if g["tabKey"] == "welfare" and g["sectionLabel"] == "激励广告"
    )
    changed_by_path = {c["path"]: c for c in ad_diff_group["changes"]}
    assert "welfare.rewardedAd.enabled" in changed_by_path
    assert "welfare.rewardedAd.adShop.items" in changed_by_path
    assert "传说英雄万能碎片" in changed_by_path["welfare.rewardedAd.adShop.items"]["newText"]
    assert "加速器" in changed_by_path["welfare.rewardedAd.adShop.items"]["newText"]


def test_editors_task_priorities_includes_five_rewarded_ad_tasks_at_p3_tail() -> None:
    bundle = load_static_asset_bundle()
    tp_editor = next(e for e in bundle.editors["editors"] if e["path"] == "basic.taskPriorities")
    group_ids = [g["id"] for g in tp_editor["defaultGroups"]]
    assert tuple(group_ids[-5:]) == REWARDED_AD_TASK_IDS

    tp_spec = load_task_priorities_spec(bundle.editors)
    eff_tiers = resolve_effective_task_priority_tiers({}, tp_spec)
    assert tuple(eff_tiers["P3"][-5:]) == REWARDED_AD_TASK_IDS


def test_capabilities_welfare_rewarded_ad_composite_and_zero_cross_card_pollution() -> None:
    bundle = load_static_asset_bundle()

    assert SECTION_TO_CAPABILITY_MODULE["welfare:激励广告"] == "welfare.adShop"
    assert COMPOSITE_SECTION_CAPABILITY_MODULES["welfare:激励广告"] == REWARDED_AD_MODULE_IDS
    assert COMPOSITE_LOG_CARD_CAPABILITY_MODULES["福利"] == (
        "welfare.daily",
        *REWARDED_AD_MODULE_IDS,
    )
    for mod_id in REWARDED_AD_MODULE_IDS:
        assert mod_id in ALL_CAPABILITY_MODULE_IDS
        assert ModuleDescriptor(module_id=mod_id).target_card == "福利"

    # 1. 仅注册 welfare.daily -> 「福利」卡片 partial，welfare:福利 partial (6/18)，welfare:激励广告 unimplemented
    daily_only = resolve_account_capabilities(bundle, {"welfare.daily": "connected"}, "wechat_vision")
    assert daily_only["sections"]["welfare:福利"] == "partial"
    assert daily_only["sections"]["welfare:激励广告"] == "unimplemented"
    assert daily_only["logCards"]["福利"] == "partial"
    assert daily_only["tabs"]["welfare"]["status"] == "partial"
    assert daily_only["tabs"]["welfare"]["label"] == "部分实现 1/2"

    # 2. 注册部分广告模块 -> welfare:激励广告 partial，「福利」卡片 partial，绝不污染英雄/藏品/试炼/闯关
    partial_ads = resolve_account_capabilities(
        bundle,
        {
            "welfare.daily": "connected",
            "welfare.adShop": "connected",
            "hero.adRecruit": "connected",
        },
        "wechat_vision",
    )
    assert partial_ads["sections"]["welfare:激励广告"] == "partial"
    assert partial_ads["logCards"]["福利"] == "partial"
    assert partial_ads["logCards"]["英雄"] == "unimplemented"
    assert partial_ads["logCards"]["藏品"] == "unimplemented"
    assert partial_ads["logCards"]["试炼副本"] == "unimplemented"
    assert partial_ads["logCards"]["闯关"] == "unimplemented"

    # 3. 全部 5 个广告模块 + welfare.daily -> welfare:激励广告 connected (8/8)，welfare:福利与「福利」卡片诚实保持 partial（VIP/月卡/邮件/转盘等未实现），
    #    且 hero.growth / antique.core / battle.stage 仍准确保持 unimplemented
    all_welfare = resolve_account_capabilities(
        bundle,
        {
            "welfare.daily": "connected",
            **{m: "connected" for m in REWARDED_AD_MODULE_IDS},
        },
        "wechat_vision",
    )
    assert all_welfare["sections"]["welfare:激励广告"] == "connected"
    assert all_welfare["logCards"]["福利"] == "partial"
    assert all_welfare["tabs"]["welfare"]["status"] == "partial"
    assert all_welfare["modules"]["hero.growth"] == "unimplemented"
    assert all_welfare["modules"]["antique.core"] == "unimplemented"
    assert all_welfare["modules"]["battle.stage"] == "unimplemented"
    assert all_welfare["logCards"]["英雄"] == "unimplemented"
    assert all_welfare["logCards"]["藏品"] == "unimplemented"
    assert all_welfare["logCards"]["试炼副本"] == "unimplemented"
    assert all_welfare["logCards"]["闯关"] == "unimplemented"
    assert (
        resolve_account_card_capabilities(
            "wechat_vision",
            {"welfare.daily": "connected", **{m: "connected" for m in REWARDED_AD_MODULE_IDS}},
        )["福利"]
        == "partial"
    )
