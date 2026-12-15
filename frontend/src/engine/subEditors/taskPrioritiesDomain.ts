import rawEditors from '@assets/editors.json'

export type PriorityTierKey = 'P0' | 'P1' | 'P2' | 'P3'

export const TASK_PRIORITY_TIERS: readonly PriorityTierKey[] = ['P0', 'P1', 'P2', 'P3'] as const

const TIER_RANK: Record<PriorityTierKey, number> = {
  P0: 0,
  P1: 1,
  P2: 2,
  P3: 3,
}

export interface TaskPriorityGroupMeta {
  id: string
  label: string
  defaultTier: PriorityTierKey
  defaultOrder: number
  demandSource?: string
  collapsedTaskIds?: string[]
  description?: string
}

export type TaskPrioritiesMap = Partial<Record<PriorityTierKey, string[]>>

export interface ResolvedTaskPriorityItem {
  id: string
  label: string
  tier: PriorityTierKey
  defaultTier: PriorityTierKey
  isCustomTier: boolean
  isAutoFilled: boolean
  demandSource?: string
  description?: string
  removedFromDemandPriority: boolean
}

export interface EffectiveTaskPriorityView {
  isDefault: boolean
  tiers: Record<PriorityTierKey, ResolvedTaskPriorityItem[]>
}

interface EditorsAssetEntry {
  path?: string
  defaultGroups?: Array<{
    id?: string
    label?: string
    defaultTier?: string
    defaultOrder?: number
    demandSource?: string
    collapsedTaskIds?: string[]
    description?: string
  }>
  bootstrapTaskIds?: string[]
  collapsedTaskAliases?: Record<string, string>
}

const rawEditorList = ((rawEditors as any)?.editors || []) as EditorsAssetEntry[]
const tpEditorSpec = rawEditorList.find((e) => e?.path === 'basic.taskPriorities')

function isTierKey(val: string): val is PriorityTierKey {
  return val === 'P0' || val === 'P1' || val === 'P2' || val === 'P3'
}

export const DEFAULT_TASK_PRIORITY_GROUPS: readonly TaskPriorityGroupMeta[] = (
  tpEditorSpec?.defaultGroups || []
)
  .filter((g) => Boolean(g?.id) && isTierKey(String(g?.defaultTier || '')))
  .map((g) => ({
    id: String(g.id),
    label: String(g.label || g.id),
    defaultTier: g.defaultTier as PriorityTierKey,
    defaultOrder: Number(g.defaultOrder ?? 100),
    demandSource: g.demandSource ? String(g.demandSource) : undefined,
    collapsedTaskIds: Array.isArray(g.collapsedTaskIds) ? g.collapsedTaskIds.map(String) : undefined,
    description: g.description ? String(g.description) : undefined,
  }))
  .sort(
    (a, b) =>
      TIER_RANK[a.defaultTier] - TIER_RANK[b.defaultTier] ||
      a.defaultOrder - b.defaultOrder ||
      a.id.localeCompare(b.id)
  )

export const BOOTSTRAP_TASK_IDS: ReadonlySet<string> = new Set(
  (tpEditorSpec?.bootstrapTaskIds || []).map(String)
)

const COLLAPSED_TASK_ALIASES: Record<string, string> = {
  ...(tpEditorSpec?.collapsedTaskAliases || {}),
}

export const SHARED_DEMAND_SOURCE_TO_GROUP: Record<string, string> = {}
export const SHARED_GROUP_TO_DEMAND_SOURCE: Record<string, string> = {}
export const DEFAULT_SHARED_DEMAND_SOURCES: string[] = []

for (const g of DEFAULT_TASK_PRIORITY_GROUPS) {
  if (g.demandSource) {
    SHARED_DEMAND_SOURCE_TO_GROUP[g.demandSource] = g.id
    SHARED_GROUP_TO_DEMAND_SOURCE[g.id] = g.demandSource
    DEFAULT_SHARED_DEMAND_SOURCES.push(g.demandSource)
  }
}

function buildMergedGroupList(extraGroups: readonly TaskPriorityGroupMeta[] = []): TaskPriorityGroupMeta[] {
  const byId = new Map<string, TaskPriorityGroupMeta>()
  for (const g of DEFAULT_TASK_PRIORITY_GROUPS) {
    byId.set(g.id, g)
  }
  for (const g of extraGroups) {
    if (!g?.id || BOOTSTRAP_TASK_IDS.has(g.id) || !isTierKey(g.defaultTier)) continue
    if (!byId.has(g.id)) {
      byId.set(g.id, g)
    }
  }
  return Array.from(byId.values()).sort(
    (a, b) =>
      TIER_RANK[a.defaultTier] - TIER_RANK[b.defaultTier] ||
      a.defaultOrder - b.defaultOrder ||
      a.id.localeCompare(b.id)
  )
}

export function isDefaultTaskPriorities(raw: unknown): boolean {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return true
  const rec = raw as Record<string, unknown>
  for (const tier of TASK_PRIORITY_TIERS) {
    const arr = rec[tier]
    if (Array.isArray(arr) && arr.length > 0) return false
  }
  return true
}

export function normalizeTaskPrioritiesObject(raw: unknown): TaskPrioritiesMap {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return {}
  const rec = raw as Record<string, unknown>
  const seen = new Set<string>()
  const out: Record<PriorityTierKey, string[]> = { P0: [], P1: [], P2: [], P3: [] }
  let total = 0

  for (const tier of TASK_PRIORITY_TIERS) {
    const entries = rec[tier]
    if (!Array.isArray(entries)) continue
    for (const item of entries) {
      if (typeof item !== 'string') continue
      let cleaned = item.trim()
      if (!cleaned) continue
      if (cleaned in COLLAPSED_TASK_ALIASES) {
        cleaned = COLLAPSED_TASK_ALIASES[cleaned]
      }
      if (BOOTSTRAP_TASK_IDS.has(cleaned)) continue
      if (seen.has(cleaned)) continue
      seen.add(cleaned)
      out[tier].push(cleaned)
      total += 1
    }
  }
  return total === 0 ? {} : out
}

export function resolveEffectiveTaskPriorityTiers(
  raw: unknown,
  extraGroups: readonly TaskPriorityGroupMeta[] = []
): Record<PriorityTierKey, string[]> {
  const canon = normalizeTaskPrioritiesObject(raw)
  const tiers: Record<PriorityTierKey, string[]> = {
    P0: [...(canon.P0 || [])],
    P1: [...(canon.P1 || [])],
    P2: [...(canon.P2 || [])],
    P3: [...(canon.P3 || [])],
  }
  const present = new Set<string>([...tiers.P0, ...tiers.P1, ...tiers.P2, ...tiers.P3])
  for (const meta of buildMergedGroupList(extraGroups)) {
    if (!present.has(meta.id)) {
      tiers[meta.defaultTier].push(meta.id)
      present.add(meta.id)
    }
  }
  return tiers
}

export function resolveEffectiveTaskPriorityView(
  raw: unknown,
  extraGroups: readonly TaskPriorityGroupMeta[] = [],
  activeDemandPriority?: readonly string[]
): EffectiveTaskPriorityView {
  const canon = normalizeTaskPrioritiesObject(raw)
  const isDefault = Object.keys(canon).length === 0
  const explicitSet = new Set<string>([
    ...(canon.P0 || []),
    ...(canon.P1 || []),
    ...(canon.P2 || []),
    ...(canon.P3 || []),
  ])
  const allGroups = buildMergedGroupList(extraGroups)
  const metaById = new Map<string, TaskPriorityGroupMeta>(allGroups.map((g) => [g.id, g]))
  const effTiers = resolveEffectiveTaskPriorityTiers(canon, extraGroups)
  const activeDpSet = Array.isArray(activeDemandPriority)
    ? new Set(activeDemandPriority.map(String))
    : null

  const tiers: Record<PriorityTierKey, ResolvedTaskPriorityItem[]> = {
    P0: [],
    P1: [],
    P2: [],
    P3: [],
  }

  for (const tier of TASK_PRIORITY_TIERS) {
    tiers[tier] = effTiers[tier].map((id) => {
      const meta = metaById.get(id)
      const defaultTier = meta?.defaultTier ?? tier
      const demandSource = meta?.demandSource
      return {
        id,
        label: meta?.label || id,
        tier,
        defaultTier,
        isCustomTier: !isDefault && tier !== defaultTier,
        isAutoFilled: !isDefault && !explicitSet.has(id),
        demandSource,
        description: meta?.description,
        removedFromDemandPriority: Boolean(
          demandSource && activeDpSet !== null && !activeDpSet.has(demandSource)
        ),
      }
    })
  }

  return { isDefault, tiers }
}

export function resetTaskPrioritiesToDefault(): TaskPrioritiesMap {
  return {}
}

export function moveTaskPriorityItem(
  raw: unknown,
  taskGroupId: string,
  targetTier: PriorityTierKey,
  targetIndex?: number,
  extraGroups: readonly TaskPriorityGroupMeta[] = []
): Record<PriorityTierKey, string[]> {
  const tiers = resolveEffectiveTaskPriorityTiers(raw, extraGroups)
  for (const tier of TASK_PRIORITY_TIERS) {
    const idx = tiers[tier].indexOf(taskGroupId)
    if (idx !== -1) {
      tiers[tier].splice(idx, 1)
    }
  }
  const dest = tiers[targetTier]
  if (typeof targetIndex === 'number' && Number.isFinite(targetIndex)) {
    const clamped = Math.max(0, Math.min(dest.length, Math.trunc(targetIndex)))
    dest.splice(clamped, 0, taskGroupId)
  } else {
    dest.push(taskGroupId)
  }
  return tiers
}

export function moveTaskPriorityItemByDelta(
  raw: unknown,
  taskGroupId: string,
  delta: -1 | 1,
  extraGroups: readonly TaskPriorityGroupMeta[] = []
): Record<PriorityTierKey, string[]> {
  const tiers = resolveEffectiveTaskPriorityTiers(raw, extraGroups)
  for (const tier of TASK_PRIORITY_TIERS) {
    const idx = tiers[tier].indexOf(taskGroupId)
    if (idx !== -1) {
      const targetIdx = idx + delta
      if (targetIdx < 0 || targetIdx >= tiers[tier].length) return tiers
      const [moved] = tiers[tier].splice(idx, 1)
      tiers[tier].splice(targetIdx, 0, moved)
      return tiers
    }
  }
  return tiers
}

function getSharedSourcesOrderFromTaskPriorities(
  taskPriorities: unknown,
  extraGroups: readonly TaskPriorityGroupMeta[] = []
): string[] {
  const eff = resolveEffectiveTaskPriorityTiers(taskPriorities, extraGroups)
  const ordered: string[] = []
  for (const tier of TASK_PRIORITY_TIERS) {
    for (const gid of eff[tier]) {
      const src = SHARED_GROUP_TO_DEMAND_SOURCE[gid]
      if (src && !ordered.includes(src)) {
        ordered.push(src)
      }
    }
  }
  return ordered
}

export function syncDemandPriorityFromTaskPriorities(
  currentDemandPriority: readonly string[],
  taskPriorities: unknown,
  extraGroups: readonly TaskPriorityGroupMeta[] = []
): string[] {
  const result = currentDemandPriority.map(String)
  const tpOrder = getSharedSourcesOrderFromTaskPriorities(taskPriorities, extraGroups)
  const dpSet = new Set(result)
  const desiredCommon = tpOrder.filter((s) => dpSet.has(s))
  if (desiredCommon.length <= 1) return result

  const commonSet = new Set(desiredCommon)
  const slots: number[] = []
  for (let i = 0; i < result.length; i++) {
    if (commonSet.has(result[i])) slots.push(i)
  }
  for (let i = 0; i < slots.length; i++) {
    result[slots[i]] = desiredCommon[i]
  }
  return result
}

function locateGroup(
  tiers: Record<PriorityTierKey, string[]>,
  groupId: string
): { tier: PriorityTierKey; index: number } | null {
  for (const tier of TASK_PRIORITY_TIERS) {
    const idx = tiers[tier].indexOf(groupId)
    if (idx !== -1) return { tier, index: idx }
  }
  return null
}

export function syncTaskPrioritiesFromDemandPriority(
  currentTaskPriorities: unknown,
  nextDemandPriority: readonly string[],
  previousDemandPriority?: readonly string[] | null,
  extraGroups: readonly TaskPriorityGroupMeta[] = []
): TaskPrioritiesMap {
  const canonCur = normalizeTaskPrioritiesObject(currentTaskPriorities)
  const nextShared = nextDemandPriority
    .map(String)
    .filter((s) => s in SHARED_DEMAND_SOURCE_TO_GROUP)
  const nextSharedSet = new Set(nextShared)
  const missingShared = DEFAULT_SHARED_DEMAND_SOURCES.filter((s) => !nextSharedSet.has(s))

  const isDefaultSharedOrder =
    missingShared.length === 0 &&
    nextShared.length === DEFAULT_SHARED_DEMAND_SOURCES.length &&
    nextShared.every((s, idx) => s === DEFAULT_SHARED_DEMAND_SOURCES[idx])

  if (Object.keys(canonCur).length === 0 && isDefaultSharedOrder) {
    return {}
  }

  const allGroups = buildMergedGroupList(extraGroups)
  const metaById = new Map(allGroups.map((g) => [g.id, g]))

  const working: Record<PriorityTierKey, string[]> =
    Object.keys(canonCur).length === 0
      ? resolveEffectiveTaskPriorityTiers({}, extraGroups)
      : {
          P0: [...(canonCur.P0 || [])],
          P1: [...(canonCur.P1 || [])],
          P2: [...(canonCur.P2 || [])],
          P3: [...(canonCur.P3 || [])],
        }

  const present = new Set<string>([...working.P0, ...working.P1, ...working.P2, ...working.P3])
  for (const src of nextShared) {
    const gid = SHARED_DEMAND_SOURCE_TO_GROUP[src]
    if (!present.has(gid)) {
      const defTier = metaById.get(gid)?.defaultTier ?? 'P1'
      working[defTier].push(gid)
      present.add(gid)
    }
  }

  const prevSharedSet = new Set(
    Array.isArray(previousDemandPriority)
      ? previousDemandPriority.map(String).filter((s) => s in SHARED_DEMAND_SOURCE_TO_GROUP)
      : DEFAULT_SHARED_DEMAND_SOURCES
  )

  if (missingShared.length > 0) {
    for (const meta of allGroups) {
      if (meta.defaultTier === 'P2' && !present.has(meta.id)) {
        working.P2.push(meta.id)
        present.add(meta.id)
      }
    }
    for (const src of missingShared) {
      const gid = SHARED_DEMAND_SOURCE_TO_GROUP[src]
      const loc = locateGroup(working, gid)
      if (loc) working[loc.tier].splice(loc.index, 1)
      working.P2.push(gid)
    }
  }

  if (nextShared.length > 0) {
    const retainedSources = nextShared.filter((s) => prevSharedSet.has(s))
    const readdedSources = nextShared.filter((s) => !prevSharedSet.has(s))

    for (const src of readdedSources) {
      const gid = SHARED_DEMAND_SOURCE_TO_GROUP[src]
      const loc = locateGroup(working, gid)
      if (loc) working[loc.tier].splice(loc.index, 1)
    }

    const retainedGroups = retainedSources.map((s) => SHARED_DEMAND_SOURCE_TO_GROUP[s])
    const slots: Array<{ tier: PriorityTierKey; index: number }> = []
    for (const gid of retainedGroups) {
      const loc = locateGroup(working, gid)
      if (loc) slots.push(loc)
    }
    slots.sort((a, b) => TIER_RANK[a.tier] - TIER_RANK[b.tier] || a.index - b.index)
    for (let i = 0; i < slots.length; i++) {
      working[slots[i].tier][slots[i].index] = retainedGroups[i]
    }

    for (let posIdx = 0; posIdx < nextShared.length; posIdx++) {
      const src = nextShared[posIdx]
      if (!readdedSources.includes(src)) continue
      const gid = SHARED_DEMAND_SOURCE_TO_GROUP[src]
      let inserted = false
      for (let j = posIdx + 1; j < nextShared.length; j++) {
        const afterLoc = locateGroup(working, SHARED_DEMAND_SOURCE_TO_GROUP[nextShared[j]])
        if (afterLoc) {
          working[afterLoc.tier].splice(afterLoc.index, 0, gid)
          inserted = true
          break
        }
      }
      if (!inserted) {
        for (let j = posIdx - 1; j >= 0; j--) {
          const beforeLoc = locateGroup(working, SHARED_DEMAND_SOURCE_TO_GROUP[nextShared[j]])
          if (beforeLoc) {
            working[beforeLoc.tier].splice(beforeLoc.index + 1, 0, gid)
            inserted = true
            break
          }
        }
      }
      if (!inserted) {
        const defTier = metaById.get(gid)?.defaultTier ?? 'P1'
        working[defTier].push(gid)
      }
    }
  }

  return normalizeTaskPrioritiesObject(working)
}
