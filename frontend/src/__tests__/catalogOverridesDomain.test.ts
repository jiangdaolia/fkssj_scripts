import { describe, expect, it } from 'vitest'
import { createCatalogOverridesApi } from '../api/catalogOverridesApi'
import {
  applyLocalOverridesToCatalog,
  buildQuickRegisterOverridePatch,
  collectDraftUnknownCatalogRefs,
  extractSnapshotSubEditorContext,
} from '../engine/catalogOverridesDomain'
import { DEFAULT_SEED_CATALOG, cloneDefaultDesiredConfig } from '../engine/schemaEngine'

describe('离线候选词典本地覆写与 unknownCatalogRefs 纯逻辑接缝 (catalogOverridesDomain)', () => {
  it('实时扫描配置草稿中 10 类未收录开放游戏实体引用，并在应用快捷登记补丁后自动消退', () => {
    const draft = cloneDefaultDesiredConfig()
    draft.battle.formationPlans = [
      {
        id: 'plan-1',
        name: '新赛季先锋队',
        formation: {
          presetId: 1,
          petUid: 'species:幻光水母',
          heroPositions: [{ heroId: '海渊女皇_S4', pos: { x: 4, y: 4 } }],
        },
      },
    ]
    draft.hero.supply.puzzle.heroes = [
      {
        heroId: '海渊女皇_S4',
        attributes: [42, 99],
        thresholds: { '99': 1800 },
      },
    ]
    draft.island.factory.seedStock['星芒海草种子'] = 20
    draft.island.factory.speedUpItems = ['纳米海盐']
    draft.island.building.disabledBuildings = ['深渊灯塔']
    draft.antique.suit.priority = [99088]
    draft.world.treasureLoot.fleets[0].rewardFilter = ['传说海兽晶核']
    draft.world.cityWar.mapScenarioId = 1
    draft.world.cityWar.fleets[0].orders = [
      {
        role: 'attack',
        targetMode: 'cities',
        cityIds: [888],
        excludeCityIds: [],
      },
    ]
    draft.activity.ultraTrial.manual.difficulties = {
      '0': { affixIds: [9501], incremental: false, affixPriority: [1] },
      '1': { affixIds: [], incremental: false, affixPriority: [] },
      '2': { affixIds: [], incremental: false, affixPriority: [] },
    }

    const refs = collectDraftUnknownCatalogRefs(draft, DEFAULT_SEED_CATALOG)
    const keysAndVals = new Set(refs.map((r) => `${r.catalogKey}:${r.value}`))

    expect(keysAndVals.has('heroes:海渊女皇_S4')).toBe(true)
    expect(keysAndVals.has('petSpecies:幻光水母')).toBe(true)
    expect(keysAndVals.has('supplyAttributes:99')).toBe(true)
    expect(keysAndVals.has('seedStockItems:星芒海草种子')).toBe(true)
    expect(keysAndVals.has('materials:纳米海盐')).toBe(true)
    expect(keysAndVals.has('buildingTypes:深渊灯塔')).toBe(true)
    expect(keysAndVals.has('antiqueSuits:99088')).toBe(true)
    expect(keysAndVals.has('cargoRewards:传说海兽晶核')).toBe(true)
    expect(keysAndVals.has('cities:888')).toBe(true)
    expect(keysAndVals.has('ultraTrialAffixes:9501')).toBe(true)

    // 对每一条未收录引用生成一键登记补丁并叠加到候选词典，验证未知引用全部消退
    let nextCatalog = DEFAULT_SEED_CATALOG
    for (const ref of refs) {
      const patch = buildQuickRegisterOverridePatch(ref, `已登记_${ref.value}`, {
        mapScenarioId: draft.world.cityWar.mapScenarioId,
      })
      nextCatalog = applyLocalOverridesToCatalog(nextCatalog, patch)
    }

    const afterRefs = collectDraftUnknownCatalogRefs(draft, nextCatalog)
    expect(afterRefs).toEqual([])
  })

  it('从运行快照 evt-state 载荷中安全提取阵型/补给 roleEntities 与极限试炼在线 raidId', async () => {
    const calls: Array<{ url: string; method: string }> = []
    const api = createCatalogOverridesApi((async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method || 'GET'
      calls.push({ url, method })
      if (url.startsWith('/api/game-accounts/evt-state')) {
        return new Response(
          JSON.stringify({
            code: 200,
            success: true,
            data: {
              online: true,
              roleEntities: {
                heroes: [{ heroId: '北境大帝', name: '北境大帝' }],
                pets: [{ uid: 'pet_live_1', name: '深海霸主' }],
                currentTeams: [
                  {
                    name: '当前一队',
                    presetId: 2,
                    petUid: 'pet_live_1',
                    heroPositions: [{ heroId: '北境大帝', pos: { x: 4, y: 6 } }],
                  },
                ],
              },
              modules: {
                运行状态: {
                  layout: {
                    projection: {
                      activities: {
                        ultraTrial: { raidId: 1005 },
                      },
                    },
                  },
                },
              },
            },
          }),
          { status: 200 }
        )
      }
      return new Response(
        JSON.stringify({
          code: 200,
          success: true,
          data: {
            overrides: { options: {}, dynamicSubCatalogs: {} },
            stats: {
              optionGroupCount: 82,
              subCatalogCount: 6,
              overriddenOptionEntries: 0,
              overriddenSubCatalogs: [],
            },
            catalog: DEFAULT_SEED_CATALOG,
          },
        }),
        { status: 200 }
      )
    }) as typeof fetch)

    const snap = await api.getAccountRuntimeSnapshot(7)
    const ctx = extractSnapshotSubEditorContext(snap)
    expect(ctx.online).toBe(true)
    expect(ctx.onlineUltraTrialRaidId).toBe(1005)
    expect(ctx.roleEntities?.currentTeams?.length).toBe(1)

    await api.patchOverrides({
      options: { heroes: [{ value: '新英雄', label: '新英雄' }] },
    })
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      'GET /api/game-accounts/evt-state?id=7',
      'PATCH /api/console/options-overrides',
    ])
  })
})
