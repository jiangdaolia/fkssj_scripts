import type { CatalogPayload } from '../../types/desiredConfig'

export type UltraTrialDifficultyKey = '0' | '1' | '2'

export const ULTRA_TRIAL_DIFFICULTIES: Array<{
  key: UltraTrialDifficultyKey
  label: string
}> = [
  { key: '0', label: '简单难度' },
  { key: '1', label: '普通难度' },
  { key: '2', label: '困难难度' },
]

export interface UltraTrialDifficultyPlan {
  affixIds: number[]
  incremental: boolean
  affixPriority: number[]
}

export interface UltraTrialAffixLevel {
  id: number
  stars: number
  score: number
  effect: string
}

export interface UltraTrialAffixGroup {
  id: number
  name: string
  type: string
  levels: UltraTrialAffixLevel[]
}

export interface UltraTrialStageDef {
  raidId: number
  name: string
  difficulties: Array<{
    id: number
    groupIds: number[]
  }>
}

export interface UltraTrialStageContext {
  isLockedBySnapshot: boolean
  effectiveRaidId: number // 0 表示全词条总览，>0 表示具体关卡 raidId
  stages: UltraTrialStageDef[]
  baseScore: number
}

export interface UltraTrialGroupRowView {
  group: UltraTrialAffixGroup
  selectedLevelId: number // 0 表示 0 星未选
  selectedScore: number
  allowedInCurrentStage: boolean
  hasConflictMultipleInGroup: boolean
}

export interface UltraTrialDifficultyView {
  orderedGroups: UltraTrialGroupRowView[]
  baseScore: number
  totalScore: number | null
  inactiveSelectedCount: number
  unknownAffixIds: number[]
}

function cloneJson<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T
}

function dedupPositiveInts(raw: unknown): number[] {
  if (!Array.isArray(raw)) return []
  const seen = new Set<number>()
  const out: number[] = []
  for (const x of raw) {
    const n = Math.trunc(Number(x))
    if (Number.isFinite(n) && n > 0 && !seen.has(n)) {
      seen.add(n)
      out.push(n)
    }
  }
  return out
}

export function createEmptyDifficultyPlan(): UltraTrialDifficultyPlan {
  return {
    affixIds: [],
    incremental: false,
    affixPriority: [],
  }
}

export function ensureUltraTrialDifficulties(
  manualObj: Record<string, any> | null | undefined
): Record<UltraTrialDifficultyKey, UltraTrialDifficultyPlan> {
  const src = manualObj && typeof manualObj === 'object' ? manualObj : {}
  const rawDiffs =
    src.difficulties && typeof src.difficulties === 'object' ? src.difficulties : null

  const legacyTargetKey: UltraTrialDifficultyKey =
    String(src.difficulty) === '1' ? '1' : String(src.difficulty) === '2' ? '2' : '0'
  const legacyAffixIds = dedupPositiveInts(src.affixIds)

  const out: Record<UltraTrialDifficultyKey, UltraTrialDifficultyPlan> = {
    '0': createEmptyDifficultyPlan(),
    '1': createEmptyDifficultyPlan(),
    '2': createEmptyDifficultyPlan(),
  }

  if (rawDiffs) {
    for (const k of ['0', '1', '2'] as const) {
      const item = rawDiffs[k]
      if (item && typeof item === 'object') {
        out[k] = {
          affixIds: dedupPositiveInts(item.affixIds),
          incremental: item.incremental === true,
          affixPriority: dedupPositiveInts(item.affixPriority),
        }
      }
    }
  } else if (legacyAffixIds.length > 0) {
    out[legacyTargetKey].affixIds = [...legacyAffixIds]
  }

  return out
}

export function resolveUltraTrialCatalogGroups(catalog: CatalogPayload): UltraTrialAffixGroup[] {
  const rawGroups: any[] = catalog.dynamicSubCatalogs?.ultraTrial?.groups || []
  return rawGroups.map((g, gIdx) => ({
    id: Number(g?.id ?? gIdx + 1),
    name: String(g?.name || `词条组 #${g?.id ?? gIdx + 1}`),
    type: String(g?.type || ''),
    levels: Array.isArray(g?.levels)
      ? g.levels.map((lv: any, lIdx: number) => ({
          id: Number(lv?.id ?? 0),
          stars: Number(lv?.stars ?? lv?.star ?? lIdx + 1),
          score: Number(lv?.score ?? 0),
          effect: String(lv?.effect || ''),
        }))
      : [],
  }))
}

export function resolveUltraTrialStageContext(
  catalog: CatalogPayload,
  onlineRaidId: number | null | undefined,
  offlinePreviewRaidId: number
): UltraTrialStageContext {
  const ut = catalog.dynamicSubCatalogs?.ultraTrial || {}
  const baseScore = Number.isFinite(Number(ut.baseScore)) ? Number(ut.baseScore) : 1
  const rawStages: any[] = Array.isArray(ut.stages) ? ut.stages : []

  const stages: UltraTrialStageDef[] = rawStages.map((s, idx) => ({
    raidId: Number(s?.raidId ?? idx + 1),
    name: String(s?.name || `试炼关卡 #${s?.raidId ?? idx + 1}`),
    difficulties: Array.isArray(s?.difficulties)
      ? s.difficulties.map((d: any) => ({
          id: Number(d?.id ?? 0),
          groupIds: dedupPositiveInts(d?.groupIds),
        }))
      : [],
  }))

  const hasValidOnlineRaid =
    typeof onlineRaidId === 'number' && Number.isFinite(onlineRaidId) && onlineRaidId > 0

  return {
    isLockedBySnapshot: hasValidOnlineRaid,
    effectiveRaidId: hasValidOnlineRaid
      ? Math.trunc(onlineRaidId!)
      : Math.max(0, Math.trunc(Number(offlinePreviewRaidId || 0))),
    stages,
    baseScore,
  }
}

export function resolveOrderedGroupIds(
  plan: UltraTrialDifficultyPlan,
  catalog: CatalogPayload
): number[] {
  const groups = resolveUltraTrialCatalogGroups(catalog)
  const catalogGroupIds = groups.map((g) => g.id)
  const catalogSet = new Set<number>(catalogGroupIds)

  const seen = new Set<number>()
  const ordered: number[] = []
  for (const gid of plan.affixPriority || []) {
    if (catalogSet.has(gid) && !seen.has(gid)) {
      seen.add(gid)
      ordered.push(gid)
    }
  }
  for (const gid of catalogGroupIds) {
    if (!seen.has(gid)) {
      seen.add(gid)
      ordered.push(gid)
    }
  }
  return ordered
}

export function moveUltraTrialGroupOrder(
  plan: UltraTrialDifficultyPlan,
  catalog: CatalogPayload,
  groupId: number,
  delta: -1 | 1
): UltraTrialDifficultyPlan {
  const next = cloneJson(plan)
  const fullOrder = resolveOrderedGroupIds(next, catalog)
  const idx = fullOrder.indexOf(groupId)
  const target = idx + delta
  if (idx < 0 || target < 0 || target >= fullOrder.length) {
    next.affixPriority = fullOrder
    return next
  }
  const [moved] = fullOrder.splice(idx, 1)
  fullOrder.splice(target, 0, moved)
  next.affixPriority = fullOrder
  return next
}

export function selectUltraTrialGroupStar(
  plan: UltraTrialDifficultyPlan,
  group: UltraTrialAffixGroup,
  levelIdOrZero: number
): UltraTrialDifficultyPlan {
  const next = cloneJson(plan)
  const groupLevelSet = new Set<number>(group.levels.map((l) => l.id))
  const remaining = (next.affixIds || []).filter((id) => !groupLevelSet.has(Number(id)))
  if (levelIdOrZero > 0 && groupLevelSet.has(levelIdOrZero)) {
    remaining.push(levelIdOrZero)
  }
  next.affixIds = dedupPositiveInts(remaining)
  return next
}

export function resetUltraTrialDifficultyStars(
  plan: UltraTrialDifficultyPlan
): UltraTrialDifficultyPlan {
  const next = cloneJson(plan)
  // 严格仅清零已选词条星级，100% 保留词条组优先级顺序 affixPriority 与 incremental
  next.affixIds = []
  return next
}

export function buildUltraTrialDifficultyView(
  plan: UltraTrialDifficultyPlan,
  difficultyKey: UltraTrialDifficultyKey,
  catalog: CatalogPayload,
  stageCtx: UltraTrialStageContext
): UltraTrialDifficultyView {
  const groups = resolveUltraTrialCatalogGroups(catalog)
  const groupById = new Map<number, UltraTrialAffixGroup>(groups.map((g) => [g.id, g]))
  const orderedIds = resolveOrderedGroupIds(plan, catalog)

  let allowedGroupSet: Set<number> | null = null
  if (stageCtx.effectiveRaidId > 0) {
    const stage = stageCtx.stages.find((s) => s.raidId === stageCtx.effectiveRaidId)
    const diffDef = stage?.difficulties.find((d) => String(d.id) === difficultyKey)
    if (diffDef) {
      allowedGroupSet = new Set<number>(diffDef.groupIds)
    }
  }

  const allKnownLevelIds = new Set<number>()
  for (const g of groups) {
    for (const lv of g.levels) allKnownLevelIds.add(lv.id)
  }

  const selectedSet = new Set<number>(plan.affixIds || [])
  const unknownAffixIds = (plan.affixIds || []).filter((id) => !allKnownLevelIds.has(id))

  let bonusScore = 0
  let inactiveSelectedCount = 0
  let hasInvalidConflict = false

  const orderedGroups: UltraTrialGroupRowView[] = orderedIds
    .map((gid) => groupById.get(gid))
    .filter((g): g is UltraTrialAffixGroup => Boolean(g))
    .map((group) => {
      const matchedLevels = group.levels.filter((lv) => selectedSet.has(lv.id))
      if (matchedLevels.length > 1) {
        hasInvalidConflict = true
      }
      const chosen = matchedLevels[0]
      const allowedInCurrentStage = allowedGroupSet ? allowedGroupSet.has(group.id) : true

      if (chosen) {
        if (allowedInCurrentStage) {
          bonusScore += chosen.score
        } else {
          inactiveSelectedCount += 1
        }
      }

      return {
        group,
        selectedLevelId: chosen ? chosen.id : 0,
        selectedScore: chosen ? chosen.score : 0,
        allowedInCurrentStage,
        hasConflictMultipleInGroup: matchedLevels.length > 1,
      }
    })

  return {
    orderedGroups,
    baseScore: stageCtx.baseScore,
    totalScore: hasInvalidConflict ? null : stageCtx.baseScore + bonusScore,
    inactiveSelectedCount,
    unknownAffixIds,
  }
}
