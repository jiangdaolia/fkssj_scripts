import { describe, expect, it } from 'vitest'
import {
  ALL_SCHEMA_FIELDS,
  FIELD_BY_PATH,
  SCHEMA_FIELD_COUNT,
  VISIBLE_SCHEMA_FIELDS,
  cloneDefaultDesiredConfig,
  getByPath,
  migrateAndNormalizeDraftConfig,
  searchSchemaFields,
  setByPath,
} from '../engine/schemaEngine'
import {
  BOOTSTRAP_TASK_IDS,
  DEFAULT_TASK_PRIORITY_GROUPS,
  TASK_PRIORITY_TIERS,
  isDefaultTaskPriorities,
  moveTaskPriorityItem,
  moveTaskPriorityItemByDelta,
  normalizeTaskPrioritiesObject,
  resetTaskPrioritiesToDefault,
  resolveEffectiveTaskPriorityView,
} from '../engine/subEditors/taskPrioritiesDomain'

describe('全局调度优先级 (basic.taskPriorities) 纯域逻辑与双向联动', () => {
  it('解析 682 字段 Schema、注册 basic.taskPriorities 子编辑器字段并支持关键词搜索', () => {
    expect(SCHEMA_FIELD_COUNT).toBe(682)
    expect(ALL_SCHEMA_FIELDS).toHaveLength(682)
    expect(VISIBLE_SCHEMA_FIELDS).toHaveLength(634)

    const field = FIELD_BY_PATH.get('basic.taskPriorities')
    expect(field).toBeDefined()
    expect(field?.kind).toBe('taskPriorities')
    expect(field?.tab).toBe('island')
    expect(field?.section).toBe('基础设置')
    expect(field?.default).toEqual({})

    const defaults = cloneDefaultDesiredConfig()
    expect(defaults.basic.taskPriorities).toEqual({})

    const hits = searchSchemaFields('调度优先级', defaults)
    expect(hits.some((h) => h.field.path === 'basic.taskPriorities')).toBe(true)
  })

  it('默认 34 项可排档分组（覆盖全部已实现非 bootstrap 自治任务、贸易 3 泊位折叠、2 项 bootstrap 绝不入表）并支持跨档/档内调序与一键恢复默认', () => {
    expect(TASK_PRIORITY_TIERS).toEqual(['P0', 'P1', 'P2', 'P3'])
    expect(DEFAULT_TASK_PRIORITY_GROUPS).toHaveLength(34)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'hero.growth:star_up')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'activity.weekOrder:deliver')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'island.equip:forge')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'island.pet.breed:breed')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'world.treasureLoot:loot')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'cityWar.core:battle')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'world.radar')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'battle.arena:sweep')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'battle.league:hangup_reward')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'battle.league:challenge')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'island.homeland:workshop')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'island.museum:explore')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'hero.recruit:free')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'antique.recruit:free')).toBe(true)
    expect(DEFAULT_TASK_PRIORITY_GROUPS.some((g) => g.id === 'antique.core:cultivate')).toBe(true)
    expect(BOOTSTRAP_TASK_IDS).toEqual(
      new Set([
        'island.basic:calibration',
        'island.building:collector',
      ])
    )

    // 稀疏默认 {} 展开视图：P0 含城战，P1 含贸易/联盟/居民，P2 含工厂/联盟情报，P3 含农田补种与全部外围/周期/补采/激励广告任务
    expect(isDefaultTaskPriorities({})).toBe(true)
    const defaultView = resolveEffectiveTaskPriorityView({})
    expect(defaultView.isDefault).toBe(true)
    expect(defaultView.tiers.P0.map((x) => x.id)).toEqual([
      'cityWar.core:battle',
      'world.treasureLoot:loot',
    ])
    expect(defaultView.tiers.P1.map((x) => x.id)).toEqual([
      'island.cargo',
      'guild.order:recruit',
      'island.resident:deliver',
      'activity.weekOrder:deliver',
    ])
    expect(defaultView.tiers.P2.map((x) => x.id)).toEqual([
      'island.factory:produce',
      'world.radar',
    ])
    expect(defaultView.tiers.P3).toHaveLength(26)
    expect(defaultView.tiers.P3.some((x) => x.id === 'hero.growth:star_up')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'island.equip:forge')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'island.pet.breed:breed')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'battle.arena:sweep')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'battle.league:hangup_reward')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'battle.league:challenge')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'island.homeland:workshop')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'island.museum:explore')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'hero.recruit:free')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'antique.recruit:free')).toBe(true)
    expect(defaultView.tiers.P3.some((x) => x.id === 'antique.core:cultivate')).toBe(true)
    expect(defaultView.tiers.P3.slice(-5).map((x) => x.id)).toEqual([
      'welfare.adShop:claim',
      'hero.adRecruit:claim',
      'antique.adRecruit:claim',
      'battle.trial.adSweep:claim',
      'battle.stage.adAfk:claim',
    ])

    // 泊位别名自动折叠，bootstrap 任务绝不入表
    const cleaned = normalizeTaskPrioritiesObject({
      P0: ['island.cargo:berth_2', 'island.building:collector', 'island.cargo:berth_1'],
      P1: ['island.basic:calibration', 'guild.order:recruit'],
    })
    expect(cleaned.P0).toEqual(['island.cargo'])
    expect(cleaned.P1).toEqual(['guild.order:recruit'])

    // 跨档调序：将 battle.trial:sweep 从 P3 调至 P0，再在 P1 内上移 guild.order:recruit
    const movedToP0 = moveTaskPriorityItem({}, 'battle.trial:sweep', 'P0')
    expect(isDefaultTaskPriorities(movedToP0)).toBe(false)
    expect(movedToP0.P0).toEqual([
      'cityWar.core:battle',
      'world.treasureLoot:loot',
      'battle.trial:sweep',
    ])
    expect(movedToP0.P3).not.toContain('battle.trial:sweep')

    const viewAfterMove = resolveEffectiveTaskPriorityView(movedToP0)
    const trialItem = viewAfterMove.tiers.P0.find((x) => x.id === 'battle.trial:sweep')
    expect(trialItem?.isCustomTier).toBe(true)
    expect(trialItem?.defaultTier).toBe('P3')

    const reorderedInP1 = moveTaskPriorityItemByDelta(movedToP0, 'guild.order:recruit', -1)
    expect(reorderedInP1.P1.slice(0, 2)).toEqual(['guild.order:recruit', 'island.cargo'])

    // 一键恢复默认清空回 {}
    const restored = resetTaskPrioritiesToDefault()
    expect(restored).toEqual({})
    expect(isDefaultTaskPriorities(restored)).toBe(true)
  })

  it('未来新模块上线时未在用户定制列表出现的任务自动按默认档位与顺位补位，不覆盖既有定制', () => {
    const userCustom = {
      P0: ['island.cargo'],
      P1: ['guild.order:recruit', 'island.resident:deliver'],
      P2: ['island.farm:replant', 'island.factory:produce'],
      P3: ['battle.trial:sweep'],
    }
    const extraFutureModules = [
      {
        id: 'world.crossServer:war',
        label: '跨服远征战',
        defaultTier: 'P0' as const,
        defaultOrder: 5,
      },
      {
        id: 'world.boss:fight',
        label: '世界 BOSS',
        defaultTier: 'P0' as const,
        defaultOrder: 15,
      },
    ]

    const view = resolveEffectiveTaskPriorityView(userCustom, extraFutureModules)
    // 既有定制 island.cargo 仍在 P0 首位，默认/未来模块按默认档位与顺位自动补位在后
    expect(view.tiers.P0.map((x) => x.id)).toEqual([
      'island.cargo',
      'cityWar.core:battle',
      'world.crossServer:war',
      'world.treasureLoot:loot',
      'world.boss:fight',
    ])
    expect(view.tiers.P1.map((x) => x.id)).toEqual([
      'guild.order:recruit',
      'island.resident:deliver',
      'activity.weekOrder:deliver',
    ])
  })

  it('通过 setByPath 与 demandPriority 实时双向槽位原地置换、移出落 P2 末尾、一键恢复默认及冲突静默对齐', () => {
    const draft = cloneDefaultDesiredConfig()

    // 1. 修改 basic.taskPriorities -> 原地置换 demandPriority 中的共有消费源槽位，未实现源与 factory 索引不变
    setByPath(draft, 'basic.taskPriorities', {
      P0: ['guild.order:recruit'],
      P1: ['island.resident:deliver', 'island.cargo'],
      P2: ['island.farm:replant', 'island.factory:produce'],
      P3: [],
    })
    expect(getByPath(draft, 'island.factory.demandPriority')).toEqual([
      'guild',
      'museum',
      'guildShip',
      'heroRaid',
      'resident',
      'trade',
      'weekOrder',
      'building',
      'refugee',
      'petAdvance',
      'petFeed',
      'factory',
    ])
    expect(getByPath(draft, 'island.farm.demandPriority')).toEqual(
      getByPath(draft, 'island.factory.demandPriority')
    )

    // 2. 反向修改 demandPriority 跨档换序（trade 排最前、guild 排最后）-> 交换 (P0,0) 与 (P1,1) 槽位防倒挂
    setByPath(draft, 'island.factory.demandPriority', [
      'trade',
      'museum',
      'guildShip',
      'heroRaid',
      'resident',
      'guild',
      'weekOrder',
      'building',
      'refugee',
      'petAdvance',
      'petFeed',
      'factory',
    ])
    expect(getByPath(draft, 'basic.taskPriorities').P0).toEqual(['island.cargo'])
    expect(getByPath(draft, 'basic.taskPriorities').P1).toEqual([
      'island.resident:deliver',
      'guild.order:recruit',
      'activity.weekOrder:deliver',
    ])

    // 3. 从 demandPriority 移除 resident -> island.resident:deliver 自动落入 P2 末尾
    setByPath(
      draft,
      'island.farm.demandPriority',
      getByPath(draft, 'island.factory.demandPriority').filter((s: string) => s !== 'resident')
    )
    expect(getByPath(draft, 'basic.taskPriorities').P1).toEqual([
      'guild.order:recruit',
      'activity.weekOrder:deliver',
    ])
    expect(getByPath(draft, 'basic.taskPriorities').P2.at(-1)).toBe('island.resident:deliver')

    // 4. 一键恢复默认回 {} -> demandPriority 共有源复位为 trade > guild
    setByPath(draft, 'basic.taskPriorities', resetTaskPrioritiesToDefault())
    expect(getByPath(draft, 'basic.taskPriorities')).toEqual({})
    const dpAfterReset = getByPath(draft, 'island.factory.demandPriority') as string[]
    expect(dpAfterReset.indexOf('trade')).toBeLessThan(dpAfterReset.indexOf('guild'))

    // 5. 草稿归一化遇到双边冲突 -> 以上层 basic.taskPriorities 为准静默对齐 demandPriority
    const conflictingDraft = migrateAndNormalizeDraftConfig({
      basic: {
        taskPriorities: {
          P0: ['island.resident:deliver'],
          P1: ['guild.order:recruit', 'island.cargo'],
        },
      },
      island: {
        factory: {
          demandPriority: ['trade', 'museum', 'guild', 'resident', 'factory'],
        },
      },
    })
    expect(conflictingDraft.island.factory.demandPriority).toEqual([
      'resident',
      'museum',
      'guild',
      'trade',
      'factory',
    ])
    expect(conflictingDraft.island.farm.demandPriority).toEqual([
      'resident',
      'museum',
      'guild',
      'trade',
      'factory',
    ])
  })

  it('所有任务分组描述全面对齐 GLOSSARY 最新术语且 basic.reconnectInterval 与 demandPriority 路径向后兼容', () => {
    const forbiddenLegacyPhrases = [
      '优先级继承',
      '库存预留',
      '资源请求',
      '需求缺口',
      '空闲囤货',
      '刚性',
    ]
    for (const group of DEFAULT_TASK_PRIORITY_GROUPS) {
      const desc = group.description || ''
      for (const phrase of forbiddenLegacyPhrases) {
        expect(desc, `${group.id} 描述不应包含废弃术语「${phrase}」`).not.toContain(phrase)
      }
    }

    const factoryGroup = DEFAULT_TASK_PRIORITY_GROUPS.find((g) => g.id === 'island.factory:produce')
    const farmGroup = DEFAULT_TASK_PRIORITY_GROUPS.find((g) => g.id === 'island.farm:replant')
    const residentGroup = DEFAULT_TASK_PRIORITY_GROUPS.find((g) => g.id === 'island.resident:deliver')
    expect(factoryGroup?.description).toContain('模块需求表')
    expect(factoryGroup?.description).toContain('闲时补库')
    expect(farmGroup?.description).toContain('模块需求表')
    expect(residentGroup?.description).toContain('按表礼让')

    // 验证 basic.reconnectInterval 与 demandPriority 配置路径及旧存档草稿归一化 100% 兼容
    const reconnectField = FIELD_BY_PATH.get('basic.reconnectInterval')
    expect(reconnectField?.default).toBe(300000)
    expect(reconnectField?.min).toBe(60000)
    expect(reconnectField?.max).toBe(59940000)

    const legacyNormalized = migrateAndNormalizeDraftConfig({
      basic: { reconnectInterval: 180000 },
      island: {
        factory: { demandPriority: ['guild', 'trade', 'resident', 'factory'] },
      },
    })
    expect(legacyNormalized.basic.reconnectInterval).toBe(180000)
    expect(legacyNormalized.island.factory.demandPriority).toEqual([
      'guild',
      'trade',
      'resident',
      'factory',
    ])
    expect(legacyNormalized.island.farm.demandPriority).toEqual([
      'guild',
      'trade',
      'resident',
      'factory',
    ])
  })
})
