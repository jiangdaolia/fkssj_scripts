import { describe, expect, it } from 'vitest'
import { DEFAULT_SEED_CATALOG, cloneDefaultDesiredConfig } from '../engine/schemaEngine'
import {
  CITY_WAR_ROLES,
  CITY_WAR_TARGET_MODES,
  applyCityWarMapScenarioSwitch,
  createDefaultCityWarOrder,
  detectCityWarMapSwitchConflict,
  getCityOptionsForScenario,
  inspectFleetOrdersState,
  sanitizeCityWarOrder,
  setFleetOrdersExplicitEmpty,
  upgradeLegacyFleetOrders,
} from '../engine/subEditors/cityWarFleetsDomain'

describe('子编辑器 4：城战三舰队战术指令编排、空指令显式不派兵、旧档升级与 S1/S2 切图冲突处理 (cityWarFleetsDomain)', () => {
  it('严格锁定角色与目标模式规范枚举，明确区分缺失 orders 键的历史存档与 orders: [] 显式不自动派兵', () => {
    expect(CITY_WAR_ROLES.map((r) => r.value)).toEqual(['attack', 'defend', 'assemble'])
    expect(CITY_WAR_ROLES.map((r) => r.label)).toEqual(['进攻', '驻防', '跟随集结'])
    expect(CITY_WAR_TARGET_MODES.map((m) => m.value)).toEqual(['conditions', 'cities', 'follow'])
    expect(CITY_WAR_TARGET_MODES.map((m) => m.label)).toEqual([
      '按条件选城',
      '指定城池',
      '跟随玩家',
    ])
    for (const item of [...CITY_WAR_ROLES, ...CITY_WAR_TARGET_MODES]) {
      expect(item.label).not.toMatch(/\([a-zA-Z]+\)/)
    }

    const draft = cloneDefaultDesiredConfig()
    const fleet0 = draft.world.cityWar.fleets[0]
    // 默认历史兼容结构缺失 orders 键
    expect('orders' in fleet0).toBe(false)
    expect(inspectFleetOrdersState(fleet0)).toBe('legacy_missing_orders')

    // 模拟含旧版 goto 角色与 gotoCityId=12 的历史舰队一键升级
    fleet0.roles = ['defend', 'goto']
    fleet0.gotoCityId = 12
    const upgraded = upgradeLegacyFleetOrders(fleet0, true)
    expect(inspectFleetOrdersState(upgraded)).toBe('active_orders')
    expect(upgraded.orders).toEqual([
      {
        ...createDefaultCityWarOrder(),
        role: 'defend',
        targetMode: 'cities',
        cityIds: [12],
        reattack: true,
      },
    ])

    // 设为显式空数组 orders: [] -> 状态为 explicit_no_dispatch（绝不删除 orders 键回退旧字段）
    const emptyFleet = setFleetOrdersExplicitEmpty(upgraded)
    expect(Object.prototype.hasOwnProperty.call(emptyFleet, 'orders')).toBe(true)
    expect(emptyFleet.orders).toEqual([])
    expect(inspectFleetOrdersState(emptyFleet)).toBe('explicit_no_dispatch')

    // 数值边界清洗与城市 ID 正整数去重保序
    const cleaned = sanitizeCityWarOrder({
      ...createDefaultCityWarOrder(),
      targetMode: 'cities',
      cityIds: [9, 3, 9, -2, 0],
      excludeCityIds: [5, 5],
      defenderPowerPct: 900,
      minDefenders: 0,
      followFleet: 9,
      minOwnDefenders: -10,
    })
    expect(cleaned.cityIds).toEqual([9, 3])
    expect(cleaned.excludeCityIds).toEqual([5])
    expect(cleaned.defenderPowerPct).toBe(500)
    expect(cleaned.minDefenders).toBe(1)
    expect(cleaned.followFleet).toBe(3)
    expect(cleaned.minOwnDefenders).toBe(0)
  })

  it('加载 S1 (97 城) 与 S2 (281 城) 名录，并在存在非空城池时检测切图冲突、支持清空或原样保留', () => {
    const s1Cities = getCityOptionsForScenario(DEFAULT_SEED_CATALOG, 1)
    const s2Cities = getCityOptionsForScenario(DEFAULT_SEED_CATALOG, 2)
    expect(s1Cities.length).toBe(97)
    expect(s2Cities.length).toBe(281)

    const draft = cloneDefaultDesiredConfig()
    // 初始无已选城池：S1 -> S2 无冲突
    expect(detectCityWarMapSwitchConflict(draft.world.cityWar, 2).hasConflict).toBe(false)

    // 舰队 1 选了 S1 城池 [1, 20]，舰队 2 排除城池 [5]
    draft.world.cityWar.fleets[0].orders = [
      { ...createDefaultCityWarOrder(), targetMode: 'cities', cityIds: [1, 20] },
    ]
    draft.world.cityWar.fleets[1].orders = [
      { ...createDefaultCityWarOrder(), targetMode: 'conditions', excludeCityIds: [5] },
    ]

    const conflict = detectCityWarMapSwitchConflict(draft.world.cityWar, 2)
    expect(conflict).toEqual({
      hasConflict: true,
      affectedFleetNumbers: [1, 2],
      totalCityCount: 3,
    })

    // 分支 A：用户选择原样保留已有城池 ID
    const keptDraft = JSON.parse(JSON.stringify(draft))
    applyCityWarMapScenarioSwitch(keptDraft, 2, 'keep_cities')
    expect(keptDraft.world.cityWar.mapScenarioId).toBe(2)
    expect(keptDraft.world.cityWar.fleets[0].orders[0].cityIds).toEqual([1, 20])
    expect(keptDraft.world.cityWar.fleets[1].orders[0].excludeCityIds).toEqual([5])

    // 分支 B：用户选择一键清空旧图城池
    const clearedDraft = JSON.parse(JSON.stringify(draft))
    applyCityWarMapScenarioSwitch(clearedDraft, 2, 'clear_cities')
    expect(clearedDraft.world.cityWar.mapScenarioId).toBe(2)
    expect(clearedDraft.world.cityWar.fleets[0].orders[0].cityIds).toEqual([])
    expect(clearedDraft.world.cityWar.fleets[1].orders[0].excludeCityIds).toEqual([])
  })
})
