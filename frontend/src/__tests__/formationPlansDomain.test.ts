import { describe, expect, it } from 'vitest'
import { DEFAULT_SEED_CATALOG, cloneDefaultDesiredConfig } from '../engine/schemaEngine'
import {
  assignOrSwapHeroAtSlot,
  createDefaultFormationPlan,
  deleteFormationPlanWithCascade,
  importCurrentTeamToDraft,
  resolveFormationCatalogContext,
  setFormationPetUid,
  switchPresetPreservingSlotOrder,
} from '../engine/subEditors/formationPlansDomain'

describe('子编辑器 2：10 套队伍阵型棋盘、保位切预设、同方案英雄互换与跨页签级联清理 (formationPlansDomain)', () => {
  it('切换 6 套内置预设时严格按槽位序号 1..5 保位重映射 6×7 棋盘坐标，且点选已上阵英雄自动互换槽位', () => {
    const ctx = resolveFormationCatalogContext(DEFAULT_SEED_CATALOG, null)
    expect(ctx.presets.length).toBe(6)

    // 以预设 1（默认阵型：#1(4,4), #2(1,3), #3(1,5), #4(1,1), #5(4,2)）初始化 3 名英雄在 #1, #2, #4 槽位
    const preset1 = ctx.presets.find((p) => p.id === 1)!
    const preset2 = ctx.presets.find((p) => p.id === 2)!
    let plan = {
      id: 'plan-alpha',
      name: '主力队',
      formation: {
        presetId: 1,
        petUid: '0',
        heroPositions: [
          { heroId: '北境大帝', pos: { ...preset1.slots[0].pos } }, // slot #1 (4,4)
          { heroId: '蜜雪', pos: { ...preset1.slots[1].pos } }, // slot #2 (1,3)
          { heroId: '狂鲨', pos: { ...preset1.slots[3].pos } }, // slot #4 (1,1)
        ],
      },
    }

    // 1. 切换至预设 2（护甲增强：#1(4,6), #2(4,4), #3(4,2), #4(1,5), #5(1,3)）-> 保持 #1, #2, #4 槽位号重映射
    plan = switchPresetPreservingSlotOrder(plan, preset1, preset2)
    expect(plan.formation.presetId).toBe(2)
    expect(plan.formation.heroPositions).toEqual([
      { heroId: '北境大帝', pos: { x: 4, y: 6 } },
      { heroId: '蜜雪', pos: { x: 4, y: 4 } },
      { heroId: '狂鲨', pos: { x: 1, y: 5 } },
    ])

    // 2. 在槽位 #1 (4,6) 选择已在槽位 #4 (1,5) 上阵的「狂鲨」-> 两槽位英雄自动互换，无重复英雄
    plan = assignOrSwapHeroAtSlot(plan, { x: 4, y: 6 }, '狂鲨', ctx.maxHeroes)
    expect(plan.formation.heroPositions).toEqual([
      { heroId: '狂鲨', pos: { x: 4, y: 6 } },
      { heroId: '蜜雪', pos: { x: 4, y: 4 } },
      { heroId: '北境大帝', pos: { x: 1, y: 5 } },
    ])

    // 3. 在空槽位 #3 (4,2) 选择已在 #2 (4,4) 上阵的「蜜雪」-> 蜜雪移动到空槽位 #3，不重复
    plan = assignOrSwapHeroAtSlot(plan, { x: 4, y: 2 }, '蜜雪', ctx.maxHeroes)
    expect(plan.formation.heroPositions).toEqual([
      { heroId: '狂鲨', pos: { x: 4, y: 6 } },
      { heroId: '蜜雪', pos: { x: 4, y: 2 } },
      { heroId: '北境大帝', pos: { x: 1, y: 5 } },
    ])

    // 4. 海兽支持 "0"、实例 uid 与 species:<海兽名>
    plan = setFormationPetUid(plan, 'species:声波海豚')
    expect(plan.formation.petUid).toBe('species:声波海豚')
    plan = setFormationPetUid(plan, 'pet_live_901')
    expect(plan.formation.petUid).toBe('pet_live_901')
    plan = setFormationPetUid(plan, '0')
    expect(plan.formation.petUid).toBe('0')
  })

  it('支持从快照 roleEntities.currentTeams 一键导入至草稿并严格遵守 10 套上限', () => {
    const draft = cloneDefaultDesiredConfig()
    const ctx = resolveFormationCatalogContext(DEFAULT_SEED_CATALOG, {
      maxHeroes: 5,
      heroes: [{ heroId: '深海猎手', name: '深海猎手' }],
      pets: [{ uid: 'pet_inst_77', name: '战备巨章' }],
      currentTeams: [
        {
          id: 'team_1',
          name: '快照在线一队',
          presetId: 3,
          petUid: 'pet_inst_77',
          heroPositions: [{ heroId: '深海猎手', pos: { x: 5, y: 3 } }],
        },
      ],
    })

    expect(ctx.currentTeams.length).toBe(1)
    expect(ctx.petOptions.some((p) => p.uid === 'pet_inst_77')).toBe(true)
    expect(ctx.petOptions.some((p) => p.uid === 'species:声波海豚')).toBe(true)

    const imported = importCurrentTeamToDraft(draft, ctx.currentTeams[0], ctx.presets)
    expect(imported.ok).toBe(true)
    expect(draft.battle.formationPlans.length).toBe(1)
    expect(draft.battle.formationPlans[0].name).toBe('快照在线一队')
    expect(draft.battle.formationPlans[0].formation.petUid).toBe('pet_inst_77')

    // 填满至 10 套后再次导入应被拦截
    while (draft.battle.formationPlans.length < 10) {
      draft.battle.formationPlans.push(
        createDefaultFormationPlan(draft.battle.formationPlans, ctx.presets, ctx.heroOptions)
      )
    }
    const overLimit = importCurrentTeamToDraft(draft, ctx.currentTeams[0], ctx.presets)
    expect(overLimit.ok).toBe(false)
    expect(draft.battle.formationPlans.length).toBe(10)
  })

  it('删除阵型方案时级联清理主线闯关（删空回退 "all"）与世界 BOSS（清空并关闭 useFormationPlan）跨页签引用', () => {
    const draft = cloneDefaultDesiredConfig()
    draft.battle.formationPlans = [
      {
        id: 'plan-1',
        name: '方案一',
        formation: {
          presetId: 1,
          petUid: '0',
          heroPositions: [{ heroId: '北境大帝', pos: { x: 4, y: 4 } }],
        },
      },
      {
        id: 'plan-2',
        name: '方案二',
        formation: {
          presetId: 2,
          petUid: '0',
          heroPositions: [{ heroId: '蜜雪', pos: { x: 4, y: 6 } }],
        },
      },
    ]
    draft.battle.stage.useFormationPlans = true
    draft.battle.stage.formationPlanIds = ['plan-1', 'plan-2']
    draft.world.worldBoss.useFormationPlan = true
    draft.world.worldBoss.formationPlanId = 'plan-1'

    // 第一次删除 plan-1：主线保留 ['plan-2']，世界 BOSS 引用被清空并自动关闭 useFormationPlan
    deleteFormationPlanWithCascade(draft, 'plan-1')
    expect(draft.battle.formationPlans.map((p: any) => p.id)).toEqual(['plan-2'])
    expect(draft.battle.stage.formationPlanIds).toEqual(['plan-2'])
    expect(draft.world.worldBoss.formationPlanId).toBe('')
    expect(draft.world.worldBoss.useFormationPlan).toBe(false)

    // 第二次删除 plan-2：主线引用数组删空后自动回退为字符串 'all'
    deleteFormationPlanWithCascade(draft, 'plan-2')
    expect(draft.battle.formationPlans).toEqual([])
    expect(draft.battle.stage.formationPlanIds).toBe('all')
  })
})
