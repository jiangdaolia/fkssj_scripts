import { describe, expect, it } from 'vitest'
import { DEFAULT_SEED_CATALOG } from '../engine/schemaEngine'
import {
  buildUltraTrialDifficultyView,
  ensureUltraTrialDifficulties,
  moveUltraTrialGroupOrder,
  resetUltraTrialDifficultyStars,
  resolveUltraTrialStageContext,
  selectUltraTrialGroupStar,
} from '../engine/subEditors/ultraTrialDomain'

describe('子编辑器 5：极限试炼三档难度 31 组词条互斥选星、保留组序重置与在线锁关/离线 13 关预览算分 (ultraTrialDomain)', () => {
  it('兼容旧扁平 difficulty/affixIds 迁移至三档结构，完整输出全部 31 组词条，且重置仅清星级保留组优先级顺序', () => {
    // 1. 旧扁平配置（difficulty: 1, affixIds: [3]）自动迁移进 difficulties['1']，其余两档为空
    const migrated = ensureUltraTrialDifficulties({
      difficulty: 1,
      affixIds: [3],
      maxAttempts: 20,
    })
    expect(migrated['0'].affixIds).toEqual([])
    expect(migrated['1'].affixIds).toEqual([3])
    expect(migrated['2'].affixIds).toEqual([])

    // 2. 完整输出全部 31 组词条（零切片截断），支持组优先级前移
    const stageCtx = resolveUltraTrialStageContext(DEFAULT_SEED_CATALOG, null, 0)
    expect(stageCtx.stages.length).toBe(13)
    const viewBefore = buildUltraTrialDifficultyView(
      migrated['1'],
      '1',
      DEFAULT_SEED_CATALOG,
      stageCtx
    )
    expect(viewBefore.orderedGroups.length).toBe(31)

    // 将第 3 组（index 2）上移到第 2 位（index 1）
    const targetGroupId = viewBefore.orderedGroups[2].group.id
    let plan1 = moveUltraTrialGroupOrder(migrated['1'], DEFAULT_SEED_CATALOG, targetGroupId, -1)
    expect(plan1.affixPriority[1]).toBe(targetGroupId)
    const savedPriorityOrder = [...plan1.affixPriority]

    // 3. 同一词条组内 0~5 星互斥单选：组 1 先选 3 星 (id=3) 再改选 5 星 (id=5)，旧 id=3 自动被替换
    const group1 = DEFAULT_SEED_CATALOG.dynamicSubCatalogs.ultraTrial.groups.find(
      (g: any) => g.id === 1
    )
    plan1 = selectUltraTrialGroupStar(plan1, group1, 5)
    expect(plan1.affixIds).toEqual([5])

    // 4. 重置当前难度：仅清零 affixIds 星级，100% 保留 affixPriority 组优先级顺序与 incremental
    plan1.incremental = true
    const afterReset = resetUltraTrialDifficultyStars(plan1)
    expect(afterReset.affixIds).toEqual([])
    expect(afterReset.affixPriority).toEqual(savedPriorityOrder)
    expect(afterReset.incremental).toBe(true)
  })

  it('在线按快照 raidId 强制锁关算分，离线提供非持久化 13 关预览，且非当关已选词条仅标记不计分而无损保留存档', () => {
    const groups: any[] = DEFAULT_SEED_CATALOG.dynamicSubCatalogs.ultraTrial.groups
    const baseScore = Number(DEFAULT_SEED_CATALOG.dynamicSubCatalogs.ultraTrial.baseScore)
    // raidId = 1001 在简单难度 "0" 下仅允许 groupIds 1..15（组 20 不在 1001 简单难度中）
    const group1Lv2 = groups.find((g) => g.id === 1).levels[1] // 组1 的 2星 (in stage 1001 diff 0)
    const group20Lv3 = groups.find((g) => g.id === 20).levels[2] // 组20 的 3星 (NOT in stage 1001 diff 0)

    const diff0Plan = {
      affixIds: [group1Lv2.id, group20Lv3.id],
      incremental: false,
      affixPriority: [],
    }
    const snapshotBefore = JSON.stringify(diff0Plan)

    // 1. 离线全词条总览（previewRaidId = 0）：两组均计入预览分
    const offlineAllCtx = resolveUltraTrialStageContext(DEFAULT_SEED_CATALOG, null, 0)
    expect(offlineAllCtx.isLockedBySnapshot).toBe(false)
    const offlineAllView = buildUltraTrialDifficultyView(
      diff0Plan,
      '0',
      DEFAULT_SEED_CATALOG,
      offlineAllCtx
    )
    expect(offlineAllView.totalScore).toBe(baseScore + group1Lv2.score + group20Lv3.score)
    expect(offlineAllView.inactiveSelectedCount).toBe(0)

    // 2. 在线快照携带 raidId = 1001 时：自动锁关（忽略离线 previewRaidId = 0），组 20 不计分但原样保留在 affixIds 中
    const onlineLockedCtx = resolveUltraTrialStageContext(DEFAULT_SEED_CATALOG, 1001, 0)
    expect(onlineLockedCtx.isLockedBySnapshot).toBe(true)
    expect(onlineLockedCtx.effectiveRaidId).toBe(1001)

    const lockedView = buildUltraTrialDifficultyView(
      diff0Plan,
      '0',
      DEFAULT_SEED_CATALOG,
      onlineLockedCtx
    )
    expect(lockedView.totalScore).toBe(baseScore + group1Lv2.score)
    expect(lockedView.inactiveSelectedCount).toBe(1)

    const row20 = lockedView.orderedGroups.find((r) => r.group.id === 20)!
    expect(row20.allowedInCurrentStage).toBe(false)
    expect(row20.selectedLevelId).toBe(group20Lv3.id)

    // 存档数据 diff0Plan 丝毫未被污染或静默删改
    expect(JSON.stringify(diff0Plan)).toBe(snapshotBefore)
  })
})
