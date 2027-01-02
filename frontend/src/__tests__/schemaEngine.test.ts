import { describe, expect, it } from 'vitest'
import rawCapabilities from '@assets/capabilities.json'
import {
  ALL_SCHEMA_FIELDS,
  FIELD_BY_PATH,
  HIDDEN_SCHEMA_FIELDS,
  SCHEMA_TABS,
  VISIBLE_SCHEMA_FIELDS,
  cloneDefaultDesiredConfig,
  evaluateWhenClause,
  getByPath,
  getHourCellTriState,
  getUnmetPrerequisites,
  isFieldVisible,
  migrateAndNormalizeDraftConfig,
  parseHostingTimeMask,
  satisfyPrerequisites,
  searchSchemaFields,
  serializeHostingTimeMask,
  setByPath,
  toggleHourInMask,
} from '../engine/schemaEngine'
import {
  buildFallbackAccountCapabilities,
  deriveAccountCapabilitiesFromModules,
  formatCapabilityBadgeText,
  getDemandSourceCapability,
  getFieldCapability,
  getSectionCapability,
  getSectionProgress,
  getTabCapabilitySummary,
} from '../engine/capabilities'

describe('Schema 声明式引擎、双向同步、@派生、NFKC 搜索与最小前置解锁', () => {
  it('完整加载 9 大页签、68 个分组与 683 项期望配置（635 可见 + 48 隐藏）及 12 命名空间默认树', () => {
    expect(SCHEMA_TABS.map((t) => t.key)).toEqual([
      'island',
      'hero',
      'antique',
      'battle',
      'world',
      'guild',
      'activity',
      'welfare',
      'cityWar',
    ])
    const totalGroups = SCHEMA_TABS.reduce((acc, tab) => acc + tab.groups.length, 0)
    expect(totalGroups).toBe(68)
    expect(ALL_SCHEMA_FIELDS).toHaveLength(683)
    expect(VISIBLE_SCHEMA_FIELDS).toHaveLength(635)
    expect(HIDDEN_SCHEMA_FIELDS).toHaveLength(48)

    const defaults = cloneDefaultDesiredConfig()
    expect(Object.keys(defaults).sort()).toEqual([
      'activity',
      'antique',
      'basic',
      'battle',
      'gather',
      'guild',
      'hero',
      'island',
      'proxy',
      'shop',
      'welfare',
      'world',
    ])
    expect(defaults.island.factory.demandPriority).toHaveLength(12)
    expect(defaults.island.farm.demandPriority).toEqual(defaults.island.factory.demandPriority)
  })

  it('工厂与农田 12 类需求优先级双向同步、各自独立保留加速/催熟子集，且清空为 [] 后不弹回默认项', () => {
    const draft = cloneDefaultDesiredConfig()
    setByPath(draft, 'island.factory.demandSpeedUpSources', ['trade', 'resident'])
    setByPath(draft, 'island.farm.demandSpeedUpSources', ['guild', 'trade'])

    // 从工厂侧调整顺序并精简为 3 项 -> 农田侧顺序自动一致，被移除的 resident 从工厂加速子集中剔除
    setByPath(draft, 'island.factory.demandPriority', ['guild', 'trade', 'factory'])
    expect(getByPath(draft, 'island.farm.demandPriority')).toEqual(['guild', 'trade', 'factory'])
    expect(getByPath(draft, 'island.factory.demandSpeedUpSources')).toEqual(['trade'])
    expect(getByPath(draft, 'island.farm.demandSpeedUpSources')).toEqual(['guild', 'trade'])

    // 从农田侧逆向重排 -> 工厂侧同步更新
    setByPath(draft, 'island.farm.demandPriority', ['factory', 'guild'])
    expect(getByPath(draft, 'island.factory.demandPriority')).toEqual(['factory', 'guild'])
    expect(getByPath(draft, 'island.factory.demandSpeedUpSources')).toEqual([])
    expect(getByPath(draft, 'island.farm.demandSpeedUpSources')).toEqual(['guild'])

    // 清空列表并经归一化管线后仍保持 []，绝不被动补回默认 12 项
    setByPath(draft, 'island.factory.demandPriority', [])
    expect(getByPath(draft, 'island.farm.demandPriority')).toEqual([])
    const normalized = migrateAndNormalizeDraftConfig(draft)
    expect(normalized.island.factory.demandPriority).toEqual([])
    expect(normalized.island.farm.demandPriority).toEqual([])
  })

  it('准确计算全部 7 项 @ 派生状态并支持 @recruit / @guildAid 派生开关双向写穿', () => {
    const draft = cloneDefaultDesiredConfig()

    // 1. @recruit
    expect(getByPath(draft, '@recruit')).toBe(false)
    setByPath(draft, '@recruit', true)
    expect(draft.hero.fragRecruit).toBe(true)
    expect(draft.hero.recruit.enabled).toBe(true)
    expect(getByPath(draft, '@recruit')).toBe(true)

    // 2. @guildAid & 3. @guildHelpActive
    expect(getByPath(draft, '@guildAid')).toBe(false)
    expect(getByPath(draft, '@guildHelpActive')).toBe(false)
    setByPath(draft, 'guild.ask', true)
    expect(getByPath(draft, '@guildAid')).toBe(true)
    expect(getByPath(draft, '@guildHelpActive')).toBe(false)
    setByPath(draft, 'guild.continueHelp', true)
    expect(getByPath(draft, '@guildHelpActive')).toBe(true)
    setByPath(draft, '@guildAid', false)
    expect(draft.guild.help).toBe(false)
    expect(draft.guild.ask).toBe(false)
    expect(getByPath(draft, '@guildHelpActive')).toBe(false)

    // 4. @supplyRetained（空英雄列表或任一英雄空属性时为 null，全部非空时为属性去重并集）
    expect(getByPath(draft, '@supplyRetained')).toBeNull()
    setByPath(draft, 'hero.supply.puzzle.heroes', [
      { heroId: '101', attributes: [5, 4], thresholds: {} },
      { heroId: '102', attributes: [4, 10], thresholds: {} },
    ])
    expect(getByPath(draft, '@supplyRetained')).toEqual([5, 4, 10])
    setByPath(draft, 'hero.supply.puzzle.heroes', [
      { heroId: '101', attributes: [5], thresholds: {} },
      { heroId: '102', attributes: [], thresholds: {} },
    ])
    expect(getByPath(draft, '@supplyRetained')).toBeNull()

    // 5~7. @cargoAvoid0..2
    expect(getByPath(draft, '@cargoAvoid0')).toBe(false)
    expect(getByPath(draft, '@cargoAvoid1')).toBe(false)
    expect(getByPath(draft, '@cargoAvoid2')).toBe(false)
    setByPath(draft, 'world.treasureLoot.fleets.0.avoidGuild', 2)
    setByPath(draft, 'world.treasureLoot.fleets.1.avoidPlayers', '  榜一大哥 ')
    expect(getByPath(draft, '@cargoAvoid0')).toBe(true)
    expect(getByPath(draft, '@cargoAvoid1')).toBe(true)
    expect(getByPath(draft, '@cargoAvoid2')).toBe(false)
  })

  it('NFKC 跨页签分词搜索排除 48 项隐藏字段、保留折叠项并支持全量 625 项可见字段一键最小前置解锁', () => {
    const draft = cloneDefaultDesiredConfig()

    // NFKC 全角字符 + 多词空格分词检索（标题命中优先，且隐藏字段机械蛞蝓不混入搜索结果）
    const slugHits = searchSchemaFields('机械蛞蝓', draft)
    expect(slugHits).toHaveLength(0)

    const fullWidthHits = searchSchemaFields('搁浅　货轮 舰队１ 避战', draft)
    expect(fullWidthHits.length).toBeGreaterThan(0)
    const delayHit = fullWidthHits.find(
      (h) => h.field.path === 'world.treasureLoot.fleets.0.avoidDelaySeconds'
    )
    expect(delayHit).toBeDefined()
    expect(delayHit!.visibleNow).toBe(false)
    expect(delayHit!.unmet.length).toBeGreaterThanOrEqual(3)

    // 「帮助谁」别名能检索到联盟互刷指定昵称字段
    const whoHits = searchSchemaFields('帮助谁', draft)
    expect(whoHits.some((h) => h.field.path === 'guild.meritNickname')).toBe(true)

    // 复杂 @guildHelpActive 前置列出并最小解锁
    const helpLimitField = FIELD_BY_PATH.get('guild.helpDailyLimit')!
    expect(isFieldVisible(helpLimitField, draft)).toBe(false)
    const unmetHelp = getUnmetPrerequisites(helpLimitField, draft)
    expect(unmetHelp.map((u) => u.path)).toContain('guild.enabled')
    satisfyPrerequisites(helpLimitField, draft)
    expect(isFieldVisible(helpLimitField, draft)).toBe(true)
    expect(draft.guild.enabled).toBe(true)
    expect(draft.guild.help).toBe(true)
    // 最小前置解锁：无需多余开启求助 ask
    expect(draft.guild.ask).toBe(false)

    // 对全部 625 项可见交互字段逐一校验：satisfyPrerequisites 执行后目标字段必须 100% 变为可见
    for (const field of VISIBLE_SCHEMA_FIELDS) {
      const freshDraft = cloneDefaultDesiredConfig()
      // 模拟把取反开关反向打开的极端情况（如 emptyOnly = true）
      if (field.when?.some((w) => w.startsWith('!'))) {
        for (const clause of field.when) {
          if (clause.startsWith('!')) {
            setByPath(freshDraft, clause.slice(1), true)
          }
        }
      }
      satisfyPrerequisites(field, freshDraft)
      expect(
        isFieldVisible(field, freshDraft),
        `字段 ${field.path} (${field.when?.join(', ')}) 解锁后仍不可见`
      ).toBe(true)
    }
  })

  it('支持前端草稿 52 条旧键迁移及 1440 位分钟级托管时间窗三态点击不破坏邻格边界', () => {
    const migrated = migrateAndNormalizeDraftConfig({
      reconnectInterval: 120000,
      island: {
        factory: { keepBusy: true, disabledFactories: ['选种厂'] },
        farm: { plant: true },
      },
      activity: {
        extremeTrial: { enabled: true, autoClaim: true },
      },
    })
    expect(migrated.basic.reconnectInterval).toBe(120000)
    expect(migrated.island.factory.produce).toBe(true)
    expect(migrated.island.factory.disabledFactories).toEqual(['种子厂'])
    expect(migrated.island.farm.plantMode).toBe('custom')
    expect(migrated.activity.ultraTrial.enabled).toBe(true)
    expect(migrated.activity.ultraTrial.autoReward).toBe(true)
    expect(evaluateWhenClause('island.farm.plantMode:demand|custom', migrated)).toBe(true)

    // 08:30-10:00 -> 小时 8 为 partial，小时 9 为 full，小时 10 为 empty；切换小时 10 不抹平 08:30 的分钟级起点
    const parsed = parseHostingTimeMask('08:30-10:00')
    expect(parsed.valid).toBe(true)
    expect(getHourCellTriState(parsed.mask, 8)).toBe('partial')
    expect(getHourCellTriState(parsed.mask, 9)).toBe('full')
    expect(getHourCellTriState(parsed.mask, 10)).toBe('empty')

    const toggled = toggleHourInMask(parsed.mask, 10)
    expect(serializeHostingTimeMask(toggled)).toBe('08:30-11:00')
  })

  it('工厂自动领取与自动生产开关声明永久锁定开启，前端草稿归一化强兜底旧 false 值且保留总开关与禁用列表自由编辑 (ADR-0024)', () => {
    const enabledField = FIELD_BY_PATH.get('island.factory.enabled')
    const gainField = FIELD_BY_PATH.get('island.factory.gain')
    const produceField = FIELD_BY_PATH.get('island.factory.produce')
    const disabledField = FIELD_BY_PATH.get('island.factory.disabledFactories')

    expect(enabledField?.locked).toBeFalsy()
    expect(disabledField?.locked).toBeFalsy()

    expect(gainField?.locked).toBe(true)
    expect(gainField?.lockedValue).toBe(true)
    expect(gainField?.notice).toContain('原子工厂')
    expect(gainField?.tooltip).toContain('离开')

    expect(produceField?.locked).toBe(true)
    expect(produceField?.lockedValue).toBe(true)
    expect(produceField?.notice).toContain('原子工厂')
    expect(produceField?.tooltip).toContain('恒定开启')

    const migratedEnabled = migrateAndNormalizeDraftConfig({
      island: {
        factory: {
          enabled: true,
          gain: false,
          produce: false,
          disabledFactories: ['材料厂'],
        },
      },
    })
    expect(migratedEnabled.island.factory.enabled).toBe(true)
    expect(migratedEnabled.island.factory.gain).toBe(true)
    expect(migratedEnabled.island.factory.produce).toBe(true)
    expect(migratedEnabled.island.factory.disabledFactories).toEqual(['材料厂'])

    const migratedDisabled = migrateAndNormalizeDraftConfig({
      island: {
        factory: {
          enabled: false,
          gain: false,
          produce: false,
          disabledFactories: [],
        },
      },
    })
    expect(migratedDisabled.island.factory.enabled).toBe(false)
    expect(migratedDisabled.island.factory.gain).toBe(true)
    expect(migratedDisabled.island.factory.produce).toBe(true)
    expect(migratedDisabled.island.factory.disabledFactories).toEqual([])
  })

  it('农田自动收割与开启种植双开关保持双向联动并声明联动说明文案（Issue #268）', () => {
    const harvestField = FIELD_BY_PATH.get('island.farm.harvest')
    const plantingField = FIELD_BY_PATH.get('island.farm.plantingEnabled')

    expect(harvestField?.locked).toBeFalsy()
    expect(plantingField?.locked).toBeFalsy()
    expect(harvestField?.notice).toContain('双向联动')
    expect(plantingField?.notice).toContain('双向联动')
    expect(harvestField?.tooltip).toContain('开启种植')
    expect(plantingField?.tooltip).toContain('自动收割')

    const cfg = cloneDefaultDesiredConfig()
    expect(cfg.island.farm.harvest).toBe(true)
    expect(cfg.island.farm.plantingEnabled).toBe(true)

    // 关闭自动收割 -> 同步关闭开启种植
    setByPath(cfg, 'island.farm.harvest', false)
    expect(cfg.island.farm.harvest).toBe(false)
    expect(cfg.island.farm.plantingEnabled).toBe(false)

    // 打开开启种植 -> 同步打开自动收割
    setByPath(cfg, 'island.farm.plantingEnabled', true)
    expect(cfg.island.farm.harvest).toBe(true)
    expect(cfg.island.farm.plantingEnabled).toBe(true)

    // 关闭开启种植 -> 同步关闭自动收割
    setByPath(cfg, 'island.farm.plantingEnabled', false)
    expect(cfg.island.farm.harvest).toBe(false)
    expect(cfg.island.farm.plantingEnabled).toBe(false)

    // 草稿归一化：单边传入跟随单边，双边不一致时取逻辑与
    const onlyHarvestOff = migrateAndNormalizeDraftConfig({
      island: { farm: { enabled: true, harvest: false } },
    })
    expect(onlyHarvestOff.island.farm.harvest).toBe(false)
    expect(onlyHarvestOff.island.farm.plantingEnabled).toBe(false)

    const legacyMismatch = migrateAndNormalizeDraftConfig({
      island: { farm: { enabled: true, harvest: true, plantingEnabled: false } },
    })
    expect(legacyMismatch.island.farm.harvest).toBe(false)
    expect(legacyMismatch.island.farm.plantingEnabled).toBe(false)
  })

  it('严格派生「全量零隐藏 + 尚未实现」规范文案（覆盖 67 分组、12 需求源、联盟复合部分实现与保守空态回退）', () => {
    const mockCaps = buildFallbackAccountCapabilities('mock')
    const conservativeRealFallback = buildFallbackAccountCapabilities('wechat_vision')

    // 未拉取到后端声明时，真实引擎保守回退全量 unimplemented，绝不硬编码升格 MVP 列表
    expect(Object.values(conservativeRealFallback.modules).every((s) => s === 'unimplemented')).toBe(true)
    expect(Object.values(conservativeRealFallback.sections).every((s) => s === 'unimplemented')).toBe(true)
    expect(Object.values(conservativeRealFallback.logCards).every((s) => s === 'unimplemented')).toBe(true)

    const realCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'island.basic': 'connected',
      'island.building': 'connected',
      'island.factory': 'connected',
      'island.farm': 'connected',
      'island.gather.salvage': 'connected',
      'island.gather.fishing': 'connected',
      'island.gather.diving': 'connected',
      'island.floater': 'connected',
      'island.resident': 'connected',
      'island.cargo': 'connected',
      'guild.order': 'connected',
      'welfare.daily': 'connected',
      'battle.trial': 'connected',
    })

    // ADR-0029：mock 角色配置分组/字段/页签不再强制盖成 mock，仅日志卡片保留 mock 模拟数据标识
    expect(formatCapabilityBadgeText(getSectionCapability(mockCaps, 'island', '博物馆'))).toBe(
      '尚未实现'
    )
    expect(getFieldCapability(mockCaps, 'island.building.build', 'mock')).toBe('unimplemented')
    expect(formatCapabilityBadgeText(getSectionCapability(realCaps, 'island', '工厂'))).toBe(
      '已实现'
    )
    expect(getSectionCapability(realCaps, 'island', '采集')).toBe('partial')
    expect(formatCapabilityBadgeText(getSectionCapability(realCaps, 'island', '采集'))).toBe(
      '部分实现'
    )
    expect(getSectionProgress(realCaps, 'island', '采集').status).toBe('partial')
    expect(formatCapabilityBadgeText(getSectionCapability(realCaps, 'guild', '联盟'))).toBe(
      '部分实现'
    )
    expect(formatCapabilityBadgeText(getSectionCapability(realCaps, 'island', '博物馆'))).toBe(
      '尚未实现'
    )
    expect(formatCapabilityBadgeText(getDemandSourceCapability(realCaps, 'trade'))).toBe('已实现')
    expect(formatCapabilityBadgeText(getDemandSourceCapability(realCaps, 'museum'))).toBe(
      '尚未实现'
    )

    const islandTab = SCHEMA_TABS.find((t) => t.key === 'island')!
    const guildTab = SCHEMA_TABS.find((t) => t.key === 'guild')!
    const welfareTab = SCHEMA_TABS.find((t) => t.key === 'welfare')!
    const worldTab = SCHEMA_TABS.find((t) => t.key === 'world')!

    expect(getTabCapabilitySummary(realCaps, islandTab).label).toBe('部分实现 7/17')
    expect(getTabCapabilitySummary(realCaps, guildTab).label).toBe('部分实现 1/3')
    expect(getTabCapabilitySummary(realCaps, welfareTab).label).toBe('部分实现 1/2')
    expect(getTabCapabilitySummary(realCaps, worldTab).label).toBe('尚未实现')
    expect(getTabCapabilitySummary(mockCaps, worldTab).label).toBe('尚未实现')

    // 全量 25 类日志卡片能力映射零遗漏（真实引擎「资源」因 island:采集 含未实现 extras 子模块与配置分组同口径为 partial；模拟引擎全量 mock）
    expect(Object.keys(realCaps.logCards)).toHaveLength(25)
    expect(Object.values(realCaps.logCards).filter((s) => s === 'connected')).toHaveLength(7)
    expect(realCaps.logCards['资源']).toBe('partial')
    expect(realCaps.logCards['联盟']).toBe('partial')
    expect(realCaps.logCards['福利']).toBe('partial')
    expect(Object.values(realCaps.logCards).filter((s) => s === 'unimplemented')).toHaveLength(15)
    expect(Object.values(mockCaps.logCards).every((s) => s === 'mock')).toBe(true)
  })

  it('同源消费共享 capabilities.json：覆盖复合分组/卡片三态聚合与别名规范化', () => {
    const emptyCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {})
    expect(Object.keys(emptyCaps.sections).sort()).toEqual(
      Object.keys(rawCapabilities.sections).sort()
    )
    expect(Object.keys(emptyCaps.demandSources).sort()).toEqual(
      Object.keys(rawCapabilities.demandSources).sort()
    )
    expect(Object.keys(emptyCaps.logCards).sort()).toEqual(
      Object.keys(rawCapabilities.logCards).sort()
    )

    // 复合分组与复合卡片：全未实现 -> unimplemented
    expect(emptyCaps.sections['guild:联盟']).toBe('unimplemented')
    expect(emptyCaps.logCards['联盟']).toBe('unimplemented')
    expect(emptyCaps.logCards['海兽']).toBe('unimplemented')

    // 混合已实现/未实现 -> partial
    const mixedCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'guild.order': 'connected',
      'island.pet.breed': 'connected',
    })
    expect(mixedCaps.sections['guild:联盟']).toBe('partial')
    expect(mixedCaps.logCards['联盟']).toBe('partial')
    expect(mixedCaps.logCards['海兽']).toBe('partial')

    // 全部子模块已实现 -> connected
    const fullCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'guild.order': 'connected',
      'guild.aidAndTech': 'connected',
      'guild.fortification': 'connected',
      'island.pet.breed': 'connected',
      'island.pet.combat': 'connected',
    })
    expect(fullCaps.sections['guild:联盟']).toBe('connected')
    expect(fullCaps.logCards['联盟']).toBe('connected')
    expect(fullCaps.logCards['海兽']).toBe('connected')

    // 别名规范化（与后端 capabilities.json aliasToCanonical / cardAliases 同源）
    const aliasedCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'welfare.free': 'connected',
      'island.harbor': 'connected',
      guild: 'connected',
    })
    expect(aliasedCaps.modules['welfare.daily']).toBe('connected')
    expect(aliasedCaps.sections['welfare:福利']).toBe('connected')
    expect(aliasedCaps.logCards['福利']).toBe('connected')

    // 激励广告分组与「福利」复合卡片聚合：零污染英雄/藏品/试炼/闯关卡片，旧草稿默认 rewardedAd.enabled === false
    const rewardedPartial = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'welfare.daily': 'connected',
      'welfare.adShop': 'connected',
    })
    expect(rewardedPartial.sections['welfare:激励广告']).toBe('partial')
    expect(rewardedPartial.logCards['福利']).toBe('partial')
    expect(rewardedPartial.logCards['英雄']).toBe('unimplemented')
    expect(rewardedPartial.logCards['藏品']).toBe('unimplemented')
    expect(rewardedPartial.logCards['试炼副本']).toBe('unimplemented')
    expect(rewardedPartial.logCards['闯关']).toBe('unimplemented')

    const rewardedFull = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'welfare.daily': 'connected',
      'welfare.adShop': 'connected',
      'hero.adRecruit': 'connected',
      'antique.adRecruit': 'connected',
      'battle.trial.adSweep': 'connected',
      'battle.stage.adAfk': 'connected',
    })
    expect(rewardedFull.sections['welfare:激励广告']).toBe('connected')
    expect(rewardedFull.logCards['福利']).toBe('connected')
    expect(rewardedFull.modules['hero.growth']).toBe('unimplemented')
    expect(rewardedFull.modules['antique.core']).toBe('unimplemented')
    expect(rewardedFull.modules['battle.stage']).toBe('unimplemented')

    const legacyDraft = cloneDefaultDesiredConfig()
    delete legacyDraft.welfare.rewardedAd
    const normalizedLegacy = migrateAndNormalizeDraftConfig(legacyDraft)
    expect(normalizedLegacy.welfare.rewardedAd.enabled).toBe(false)
    expect(normalizedLegacy.welfare.rewardedAd.maxPerWake).toBe(0)
    expect(normalizedLegacy.welfare.rewardedAd.adShop.items).toHaveLength(6)
    expect(aliasedCaps.modules['island.cargo']).toBe('connected')
    expect(aliasedCaps.sections['island:贸易港口']).toBe('connected')
    expect(aliasedCaps.demandSources.trade).toBe('connected')
    expect(aliasedCaps.logCards['贸易港口']).toBe('connected')
    expect(aliasedCaps.logCards['联盟']).toBe('connected')

    // 方案 6A：island:采集 复合分组与「资源」复合卡片三态聚合 + 防 island.basic 别名短路 + island.gather/resources 兼容别名
    const basicOnlyCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'island.basic': 'connected',
    })
    expect(basicOnlyCaps.logCards['登录与连接']).toBe('connected')
    expect(basicOnlyCaps.logCards['资源']).toBe('unimplemented')
    expect(basicOnlyCaps.sections['island:采集']).toBe('unimplemented')

    const gatherSubsetCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'island.basic': 'connected',
      'island.gather.salvage': 'connected',
      'island.floater': 'connected',
    })
    expect(gatherSubsetCaps.sections['island:采集']).toBe('partial')
    expect(formatCapabilityBadgeText(gatherSubsetCaps.sections['island:采集'])).toBe('部分实现')
    expect(gatherSubsetCaps.logCards['资源']).toBe('partial')

    const fourGatherCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'island.basic': 'connected',
      'island.gather.salvage': 'connected',
      'island.gather.fishing': 'connected',
      'island.gather.diving': 'connected',
      'island.floater': 'connected',
    })
    expect(fourGatherCaps.sections['island:采集']).toBe('partial')
    expect(fourGatherCaps.logCards['资源']).toBe('partial')

    const legacyGatherAliasCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'island.gather': 'connected',
    })
    expect(legacyGatherAliasCaps.logCards['资源']).toBe('connected')

    const legacyResourcesAliasCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      resources: 'connected',
    })
    expect(legacyResourcesAliasCaps.logCards['资源']).toBe('connected')
  })

  it('「世界」复合卡片与后端同源聚合：零世界模块 unimplemented、仅 world.radar partial、九子面板全齐 connected、模拟引擎 mock', () => {
    const noneCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'island.basic': 'connected',
    })
    expect(noneCaps.logCards['世界']).toBe('unimplemented')

    const radarOnlyCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'world.radar': 'connected',
    })
    expect(radarOnlyCaps.logCards['世界']).toBe('partial')
    expect(radarOnlyCaps.sections['world:联盟情报']).toBe('connected')

    const allWorldCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      'world.fleet': 'connected',
      'world.report': 'connected',
      'world.treasureLoot': 'connected',
      'world.chipMine': 'connected',
      'world.worldBoss': 'connected',
      'world.pirate': 'connected',
      'world.radar': 'connected',
      'world.resField': 'connected',
      'cityWar.core': 'connected',
    })
    expect(allWorldCaps.logCards['世界']).toBe('connected')

    const legacyWorldAliasCaps = deriveAccountCapabilitiesFromModules('wechat_vision', {
      world: 'connected',
    })
    expect(legacyWorldAliasCaps.logCards['世界']).toBe('connected')

    expect(buildFallbackAccountCapabilities('mock').logCards['世界']).toBe('mock')
  })

  it('前端配置迁移完整清理全部 8 条废弃字段并补齐后端已有旧键/字面量迁移 (#372)', () => {
    const migrated = migrateAndNormalizeDraftConfig({
      island: {
        factory: {
          rawReserve: 20,
          demandRush: true,
          demandSpeedUpMinStock: 5,
          stockReserve: 12,
        },
        farm: {
          stockReserve: 8,
          demandPlant: true,
        },
        building: {
          disabledBuildings: ['仓库', '仓储中心', '1'],
        },
      },
      world: {
        treasureLoot: {
          fleets: [
            { helpAlly: true, emptyOnly: true, avoidGuild: '太阳岛' },
            { helpAlly: false, emptyOnly: true, avoidGuild: '铁锈湾' },
            { helpAlly: true, emptyOnly: false },
          ],
        },
        chipMine: {
          fleets: [{ chaseGuilds: ['太阳岛', '雄水城', '峰水城'] }, {}, {}],
        },
        pirate: {
          targetGuilds: ['水之都', '天水城'],
          attackTime: ['08:00', '22:00'],
          sweepTime: { startTime: '09:30', endTime: '23:00' },
        },
      },
      battle: {
        arena: {
          chaseGuilds: ['风栖港', 4],
          challengeTime: ['10:00', '21:00'],
        },
      },
      hero: {
        appointPriority: ['production', 'training', 'trade', 'farming', 'pet', 'equipment'],
        supply: {
          production: {
            reserves: { WHITE: 10, ORANGE: 2 },
          },
          puzzle: {
            excludedAttributes: ['attack', 'hp', 'attack'],
            heroes: [
              {
                heroId: ' 101 ',
                attributes: ['attack', 'hp', 'attack'],
                thresholds: { attack: 500, skillPower: 999 },
              },
              { heroId: '101', attributes: ['hp'], thresholds: {} },
              { heroId: '', attributes: ['attack'], thresholds: {} },
            ],
          },
        },
      },
      welfare: {
        luckyFlip: {
          enabled: true,
          buyTickets: true,
          keepTickets: 5,
          draw: 'gold_box',
          prize: 'red_hero',
        },
      },
      activity: {
        ultraTrial: {
          manual: {
            difficulty: 1,
            affixIds: [101, 202],
          },
        },
      },
    })

    // 1. 全部 8 条废弃字段已彻底清理
    expect('rawReserve' in migrated.island.factory).toBe(false)
    expect('demandRush' in migrated.island.factory).toBe(false)
    expect('demandSpeedUpMinStock' in migrated.island.factory).toBe(false)
    expect('stockReserve' in migrated.island.factory).toBe(false)
    expect('stockReserve' in migrated.island.farm).toBe(false)
    expect('demandPlant' in migrated.island.farm).toBe(false)
    for (const fleet of migrated.world.treasureLoot.fleets) {
      expect('helpAlly' in fleet).toBe(false)
      expect('emptyOnly' in fleet).toBe(false)
    }

    // 2. welfare.luckyFlip -> welfare.uniqueLottery
    expect('luckyFlip' in migrated.welfare).toBe(false)
    expect(migrated.welfare.uniqueLottery.enabled).toBe(true)
    expect(migrated.welfare.uniqueLottery.buyTickets).toBe(true)
    expect(migrated.welfare.uniqueLottery.keepTickets).toBe(5)
    expect(migrated.welfare.uniqueLottery.prize).toBe('gold_box')
    expect(migrated.welfare.uniqueLottery.reward).toBe('red_hero')

    // 3. activity.ultraTrial.manual 旧 difficulty/affixIds -> difficulties
    expect(migrated.activity.ultraTrial.manual.difficulties).toEqual({
      '0': { affixIds: [], incremental: false, affixPriority: [] },
      '1': { affixIds: [101, 202], incremental: false, affixPriority: [] },
      '2': { affixIds: [], incremental: false, affixPriority: [] },
    })

    // 4. hero.appointPriority 旧六项缺 building 时插入索引 3
    expect(migrated.hero.appointPriority).toEqual([
      'production',
      'training',
      'trade',
      'building',
      'farming',
      'pet',
      'equipment',
    ])

    // 5. hero.supply.production.reserves / excludedAttributes / heroes 去重与 thresholds 键映射
    expect(migrated.hero.supply.production.reserves).toMatchObject({
      普通补给材料: 10,
      传说补给材料: 2,
    })
    expect('WHITE' in migrated.hero.supply.production.reserves).toBe(false)
    expect('ORANGE' in migrated.hero.supply.production.reserves).toBe(false)
    expect(migrated.hero.supply.puzzle.excludedAttributes).toEqual([5, 4])
    expect(migrated.hero.supply.puzzle.heroes).toEqual([
      {
        heroId: '101',
        attributes: [5, 4],
        thresholds: { '5': 500 },
      },
    ])

    // 6. 联盟名旧字面量映射与 timeRange 归一
    expect(migrated.world.treasureLoot.fleets[0].avoidGuild).toBe(1)
    expect(migrated.world.treasureLoot.fleets[1].avoidGuild).toBe(2)
    expect(migrated.world.chipMine.fleets[0].chaseGuilds).toEqual([1, 2])
    expect(migrated.world.pirate.targetGuilds).toEqual([3, 8])
    expect(migrated.battle.arena.chaseGuilds).toEqual([4])
    expect(migrated.world.pirate.attackTime).toEqual({ start: '08:00', end: '22:00' })
    expect(migrated.world.pirate.sweepTime).toEqual({ start: '09:30', end: '23:00' })
    expect(migrated.battle.arena.challengeTime).toEqual({ start: '10:00', end: '21:00' })
  })
})
