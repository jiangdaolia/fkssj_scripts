import { describe, expect, it } from 'vitest'
import { DEFAULT_SEED_CATALOG } from '../engine/schemaEngine'
import {
  type HeroSupplyPuzzleItem,
  computeSupplyRetainedState,
  loadSupplyHeroesIncremental,
  moveHeroAttributeOrder,
  moveSupplyHeroOrder,
  setHeroSupplyThreshold,
  toggleHeroSupplyAttr,
  validateSupplyRetainLevelRange,
} from '../engine/subEditors/heroSupplyPuzzleDomain'

describe('子编辑器 3：英雄补给属性拼图双层排序、增量读取、阈值清理与 @supplyRetained 扩权警示 (heroSupplyPuzzleDomain)', () => {
  it('支持英雄与属性双层优先级调序、0..100000 内联阈值编辑，且取消属性时自动清理对应阈值键', () => {
    let heroes: HeroSupplyPuzzleItem[] = [
      { heroId: '北境大帝', attributes: [42, 5, 4], thresholds: { '42': 800, '5': 1500 } },
      { heroId: '蜜雪', attributes: [6], thresholds: { '6': 300 } },
    ]

    // 1. 英雄优先级下移/上移
    heroes = moveSupplyHeroOrder(heroes, 1, -1)
    expect(heroes.map((h) => h.heroId)).toEqual(['蜜雪', '北境大帝'])

    // 2. 单名英雄内部属性优先级调序（将北境大帝的属性 4 前移到第 2 位）
    let emperor = moveHeroAttributeOrder(heroes[1], 2, -1)
    expect(emperor.attributes).toEqual([42, 4, 5])

    // 3. 内联阈值编辑（0..100000 边界保护，0 表示不限并移除冗余键）
    emperor = setHeroSupplyThreshold(emperor, 4, 150000)
    expect(emperor.thresholds['4']).toBe(100000)
    emperor = setHeroSupplyThreshold(emperor, 42, 0)
    expect('42' in emperor.thresholds).toBe(false)

    // 4. 取消勾选属性 5 时，自动从 thresholds 中删除 '5'
    emperor = toggleHeroSupplyAttr(emperor, 5)
    expect(emperor.attributes).toEqual([42, 4])
    expect('5' in emperor.thresholds).toBe(false)
  })

  it('「读取英雄名单」优先快照 roleEntities.heroes、离线降级词典 44 英雄，且严格纯增量追加不覆盖已有配置', () => {
    const existing = [
      {
        heroId: '蜜雪',
        attributes: [42, 43],
        thresholds: { '42': 2200 },
      },
    ]

    // 1. 在线存在快照 roleEntities.heroes 时优先读取快照，已存在的「蜜雪」保持原首位、原属性与原阈值
    const withSnapshot = loadSupplyHeroesIncremental(existing, DEFAULT_SEED_CATALOG, {
      heroes: [
        { heroId: '蜜雪', name: '蜜雪儿' },
        { heroId: '北境大帝', name: '北境大帝' },
        { heroId: '新快照英雄_S4', name: '新快照英雄' },
      ],
    })
    expect(withSnapshot.source).toBe('snapshot')
    expect(withSnapshot.addedCount).toBe(2)
    expect(withSnapshot.heroes.map((h) => h.heroId)).toEqual([
      '蜜雪',
      '北境大帝',
      '新快照英雄_S4',
    ])
    expect(withSnapshot.heroes[0]).toEqual({
      heroId: '蜜雪',
      attributes: [42, 43],
      thresholds: { '42': 2200 },
    })

    // 2. 离线无快照时降级读取候选词典 44 名英雄增量追加
    const offlineLoaded = loadSupplyHeroesIncremental(existing, DEFAULT_SEED_CATALOG, null)
    expect(offlineLoaded.source).toBe('catalog')
    expect(offlineLoaded.heroes.length).toBe(44)
    expect(offlineLoaded.heroes[0]).toEqual({
      heroId: '蜜雪',
      attributes: [42, 43],
      thresholds: { '42': 2200 },
    })
  })

  it('实时计算 @supplyRetained 派生值、在任一英雄未选属性时触发扩权警示，并校验保留等级下限不大于上限', () => {
    // 空英雄列表 -> null + 扩权警示
    const emptyState = computeSupplyRetainedState([], DEFAULT_SEED_CATALOG)
    expect(emptyState.retainedAttributeIds).toBeNull()
    expect(emptyState.isExpandAllWarning).toBe(true)
    expect(emptyState.warningMessage).toContain('自动合成将保留全部属性')

    // 所有英雄均指定了属性 -> 按优先级并集保留
    const unionState = computeSupplyRetainedState(
      [
        { heroId: '北境大帝', attributes: [42, 5], thresholds: {} },
        { heroId: '蜜雪', attributes: [5, 6], thresholds: {} },
      ],
      DEFAULT_SEED_CATALOG
    )
    expect(unionState.isExpandAllWarning).toBe(false)
    expect(unionState.retainedAttributeIds).toEqual([42, 5, 6])

    // 新增一名未勾选任何属性的英雄 -> @supplyRetained 立即退化为 null 并触发扩权警示
    const expandedState = computeSupplyRetainedState(
      [
        { heroId: '北境大帝', attributes: [42, 5], thresholds: {} },
        { heroId: '狂鲨', attributes: [], thresholds: {} },
      ],
      DEFAULT_SEED_CATALOG
    )
    expect(expandedState.retainedAttributeIds).toBeNull()
    expect(expandedState.isExpandAllWarning).toBe(true)
    expect(expandedState.warningMessage).toContain('自动合成将保留全部属性')

    // 保留等级校验
    expect(validateSupplyRetainLevelRange(2, 8).valid).toBe(true)
    expect(validateSupplyRetainLevelRange(5, 5).valid).toBe(true)
    const badRange = validateSupplyRetainLevelRange(7, 3)
    expect(badRange.valid).toBe(false)
    expect(badRange.error).toContain('不能大于')
  })
})
