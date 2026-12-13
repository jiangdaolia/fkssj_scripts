import type { CatalogPayload } from '../../types/desiredConfig'
import { getByPath, setByPath } from '../schemaEngine'

export const FORMATION_BOARD_WIDTH = 6 // x ∈ [0..5]
export const FORMATION_BOARD_HEIGHT = 7 // y ∈ [0..6]
export const MAX_FORMATION_PLANS = 10
export const DEFAULT_MAX_HEROES = 5

export interface BoardCoord {
  x: number
  y: number
}

export interface FormationSlotDef {
  index: number // 1..5
  pos: BoardCoord
}

export interface FormationPresetDef {
  id: number
  name: string
  slots: FormationSlotDef[]
}

export interface FormationHeroPosition {
  heroId: string
  pos: BoardCoord
}

export interface FormationPlanItem {
  id: string
  name: string
  formation: {
    presetId: number
    petUid: string
    heroPositions: FormationHeroPosition[]
  }
}

export interface FormationHeroOption {
  heroId: string
  name: string
  fromSnapshot?: boolean
}

export interface FormationPetOption {
  uid: string
  name: string
  kind: 'none' | 'instance' | 'species'
}

export interface RuntimeCurrentTeamItem {
  id?: string
  name: string
  presetId: number
  petUid: string
  heroPositions: FormationHeroPosition[]
}

export interface FormationCatalogContext {
  maxHeroes: number
  presets: FormationPresetDef[]
  heroOptions: FormationHeroOption[]
  petOptions: FormationPetOption[]
  currentTeams: RuntimeCurrentTeamItem[]
  hasRuntimeSnapshot: boolean
}

function cloneJson<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T
}

function sameCoord(a: BoardCoord, b: BoardCoord): boolean {
  return Number(a.x) === Number(b.x) && Number(a.y) === Number(b.y)
}

export function resolveFormationCatalogContext(
  catalog: CatalogPayload,
  roleEntities: Record<string, any> | null | undefined
): FormationCatalogContext {
  const sub = catalog.dynamicSubCatalogs?.formationAndEntities || {}
  const maxHeroes = Math.min(
    5,
    Math.max(1, Number(roleEntities?.maxHeroes ?? sub.maxHeroes ?? DEFAULT_MAX_HEROES))
  )

  const rawPresets: any[] =
    Array.isArray(roleEntities?.presets) && roleEntities.presets.length > 0
      ? roleEntities.presets
      : Array.isArray(sub.presets)
        ? sub.presets
        : []

  const presets: FormationPresetDef[] = rawPresets.map((p, pIdx) => ({
    id: Number(p?.id ?? pIdx + 1),
    name: String(p?.name || `预设阵型 #${pIdx + 1}`),
    slots: Array.isArray(p?.slots)
      ? p.slots
          .map((s: any, sIdx: number) => ({
            index: Number(s?.index ?? sIdx + 1),
            pos: {
              x: Number(s?.pos?.x ?? s?.x ?? sIdx),
              y: Number(s?.pos?.y ?? s?.y ?? 0),
            },
          }))
          .sort((a: FormationSlotDef, b: FormationSlotDef) => a.index - b.index)
      : [],
  }))

  // 合并英雄选项：优先快照已拥有英雄，再补齐离线候选词典 44 名英雄
  const heroMap = new Map<string, FormationHeroOption>()
  if (Array.isArray(roleEntities?.heroes)) {
    for (const h of roleEntities.heroes) {
      const hid = String(h?.heroId ?? h?.value ?? '').trim()
      if (hid && !heroMap.has(hid)) {
        heroMap.set(hid, {
          heroId: hid,
          name: String(h?.name || h?.label || hid),
          fromSnapshot: true,
        })
      }
    }
  }
  for (const h of catalog.options.heroes || []) {
    const hid = String(h.value).trim()
    if (hid && !heroMap.has(hid)) {
      heroMap.set(hid, {
        heroId: hid,
        name: String(h.label || hid),
      })
    }
  }
  for (const h of sub.heroes || []) {
    const hid = String(h?.heroId ?? '').trim()
    if (hid && !heroMap.has(hid)) {
      heroMap.set(hid, {
        heroId: hid,
        name: String(h?.name || hid),
      })
    }
  }

  // 海兽选项："0" 不上阵 + 快照实例 uid + 离线 species:<海兽名>
  const petOptions: FormationPetOption[] = [{ uid: '0', name: '不上阵海兽', kind: 'none' }]
  const seenPetUids = new Set<string>(['0'])
  if (Array.isArray(roleEntities?.pets)) {
    for (const pt of roleEntities.pets) {
      const uid = String(pt?.uid ?? '').trim()
      if (uid && !seenPetUids.has(uid)) {
        seenPetUids.add(uid)
        petOptions.push({
          uid,
          name: `实例 · ${pt?.name || uid}`,
          kind: 'instance',
        })
      }
    }
  }
  for (const sp of catalog.options.petSpecies || []) {
    const uid = `species:${sp.value}`
    if (!seenPetUids.has(uid)) {
      seenPetUids.add(uid)
      petOptions.push({
        uid,
        name: `离线品种 · ${sp.label || sp.value}`,
        kind: 'species',
      })
    }
  }

  // 当前队伍（来自运行快照 roleEntities.currentTeams）
  const rawTeams: any[] = Array.isArray(roleEntities?.currentTeams)
    ? roleEntities.currentTeams
    : []
  const currentTeams: RuntimeCurrentTeamItem[] = rawTeams
    .map((t, idx) => {
      const fm = t?.formation && typeof t.formation === 'object' ? t.formation : t
      const hps = Array.isArray(fm?.heroPositions)
        ? fm.heroPositions
            .map((hp: any) => ({
              heroId: String(hp?.heroId ?? '').trim(),
              pos: {
                x: Number(hp?.pos?.x ?? hp?.x ?? 0),
                y: Number(hp?.pos?.y ?? hp?.y ?? 0),
              },
            }))
            .filter((hp: FormationHeroPosition) => Boolean(hp.heroId))
        : []
      return {
        id: t?.id ? String(t.id) : `current_${idx + 1}`,
        name: String(t?.name || `当前队伍 #${idx + 1}`),
        presetId: Number(fm?.presetId || presets[0]?.id || 1),
        petUid: String(fm?.petUid || '0') || '0',
        heroPositions: hps,
      }
    })
    .filter((t) => t.heroPositions.length > 0)

  return {
    maxHeroes,
    presets,
    heroOptions: Array.from(heroMap.values()),
    petOptions,
    currentTeams,
    hasRuntimeSnapshot: Boolean(roleEntities && typeof roleEntities === 'object'),
  }
}

export function allocateUniquePlanId(existingPlans: FormationPlanItem[], prefix = 'plan'): string {
  const taken = new Set(existingPlans.map((p) => String(p.id)))
  let seq = existingPlans.length + 1
  let candidate = `${prefix}-${seq}`
  while (taken.has(candidate)) {
    seq += 1
    candidate = `${prefix}-${seq}`
  }
  return candidate
}

export function createDefaultFormationPlan(
  existingPlans: FormationPlanItem[],
  presets: FormationPresetDef[],
  heroOptions: FormationHeroOption[]
): FormationPlanItem {
  const preset = presets[0] || {
    id: 1,
    name: '默认阵型',
    slots: [
      { index: 1, pos: { x: 4, y: 4 } },
      { index: 2, pos: { x: 1, y: 3 } },
      { index: 3, pos: { x: 1, y: 5 } },
      { index: 4, pos: { x: 1, y: 1 } },
      { index: 5, pos: { x: 4, y: 2 } },
    ],
  }
  const firstSlot = preset.slots[0]?.pos || { x: 4, y: 4 }
  const firstHero = heroOptions[0]?.heroId || '北境大帝'
  const id = allocateUniquePlanId(existingPlans)
  return {
    id,
    name: `阵容方案 #${existingPlans.length + 1}`,
    formation: {
      presetId: preset.id,
      petUid: '0',
      heroPositions: [{ heroId: firstHero, pos: { ...firstSlot } }],
    },
  }
}

export function switchPresetPreservingSlotOrder(
  plan: FormationPlanItem,
  fromPreset: FormationPresetDef | undefined,
  toPreset: FormationPresetDef
): FormationPlanItem {
  const next = cloneJson(plan)
  const targetByIndex = new Map<number, BoardCoord>()
  for (const s of toPreset.slots) {
    targetByIndex.set(s.index, { ...s.pos })
  }

  const usedTargetSlots = new Set<number>()
  const remapped: FormationHeroPosition[] = []

  next.formation.heroPositions.forEach((hp, fallbackIdx) => {
    let slotIndex: number | undefined
    if (fromPreset) {
      const matched = fromPreset.slots.find((s) => sameCoord(s.pos, hp.pos))
      if (matched && targetByIndex.has(matched.index) && !usedTargetSlots.has(matched.index)) {
        slotIndex = matched.index
      }
    }
    if (slotIndex === undefined) {
      const fallbackCandidate = fallbackIdx + 1
      if (targetByIndex.has(fallbackCandidate) && !usedTargetSlots.has(fallbackCandidate)) {
        slotIndex = fallbackCandidate
      } else {
        const freeSlot = toPreset.slots.find((s) => !usedTargetSlots.has(s.index))
        slotIndex = freeSlot?.index ?? 1
      }
    }
    usedTargetSlots.add(slotIndex)
    const nextCoord = targetByIndex.get(slotIndex) || hp.pos
    remapped.push({
      heroId: hp.heroId,
      pos: { x: nextCoord.x, y: nextCoord.y },
    })
  })

  next.formation.presetId = toPreset.id
  next.formation.heroPositions = remapped
  return next
}

export function assignOrSwapHeroAtSlot(
  plan: FormationPlanItem,
  slotPos: BoardCoord,
  targetHeroId: string,
  maxHeroes = DEFAULT_MAX_HEROES
): FormationPlanItem {
  const cleanHeroId = String(targetHeroId ?? '').trim()
  if (!cleanHeroId) return cloneJson(plan)

  const next = cloneJson(plan)
  const hps = next.formation.heroPositions
  const targetSlotIdx = hps.findIndex((hp) => sameCoord(hp.pos, slotPos))
  const existingHeroIdx = hps.findIndex((hp) => String(hp.heroId) === cleanHeroId)

  if (targetSlotIdx >= 0 && existingHeroIdx >= 0) {
    // 同一槽位点选同一英雄：不变；不同槽位点选同方案已上阵英雄：自动互换槽位上的英雄！
    if (targetSlotIdx !== existingHeroIdx) {
      const prevHeroAtTarget = hps[targetSlotIdx].heroId
      hps[targetSlotIdx].heroId = cleanHeroId
      hps[existingHeroIdx].heroId = prevHeroAtTarget
    }
    return next
  }

  if (targetSlotIdx < 0 && existingHeroIdx >= 0) {
    // 目标为空槽位，且所选英雄已在另一槽位上阵：直接将该英雄移到目标空槽位
    hps[existingHeroIdx].pos = { x: slotPos.x, y: slotPos.y }
    return next
  }

  if (targetSlotIdx >= 0) {
    // 目标槽位已有英雄，替换为未上阵的新英雄
    hps[targetSlotIdx].heroId = cleanHeroId
    return next
  }

  // 目标为空槽位，且英雄未上阵：只要未超过 maxHeroes 即上阵
  if (hps.length < maxHeroes) {
    hps.push({
      heroId: cleanHeroId,
      pos: { x: slotPos.x, y: slotPos.y },
    })
  }
  return next
}

export function removeHeroAtSlot(
  plan: FormationPlanItem,
  slotPos: BoardCoord
): { ok: boolean; plan: FormationPlanItem; error?: string } {
  const next = cloneJson(plan)
  const idx = next.formation.heroPositions.findIndex((hp) => sameCoord(hp.pos, slotPos))
  if (idx < 0) return { ok: true, plan: next }
  if (next.formation.heroPositions.length <= 1) {
    return {
      ok: false,
      plan: next,
      error: '每套阵型方案至少需保留 1 名上阵英雄',
    }
  }
  next.formation.heroPositions.splice(idx, 1)
  return { ok: true, plan: next }
}

export function setFormationPetUid(plan: FormationPlanItem, petUid: string): FormationPlanItem {
  const next = cloneJson(plan)
  const trimmed = String(petUid ?? '').trim()
  next.formation.petUid = trimmed || '0'
  return next
}

export function importCurrentTeamToDraft(
  draftConfig: Record<string, any>,
  team: RuntimeCurrentTeamItem,
  presets: FormationPresetDef[],
  customName?: string
): { ok: boolean; plan?: FormationPlanItem; error?: string } {
  const existing: FormationPlanItem[] = Array.isArray(getByPath(draftConfig, 'battle.formationPlans'))
    ? cloneJson(getByPath(draftConfig, 'battle.formationPlans'))
    : []
  if (existing.length >= MAX_FORMATION_PLANS) {
    return { ok: false, error: '队伍阵型最多只能保存 10 套方案' }
  }
  if (!Array.isArray(team.heroPositions) || team.heroPositions.length === 0) {
    return { ok: false, error: '当前快照队伍不包含有效上阵英雄' }
  }

  const id = allocateUniquePlanId(existing)
  const baseName = (customName ?? team.name ?? '导入队伍').trim().slice(0, 80) || `阵容方案 #${existing.length + 1}`
  const validPresetId =
    Number.isInteger(team.presetId) && team.presetId > 0
      ? team.presetId
      : presets[0]?.id || 1

  const newPlan: FormationPlanItem = {
    id,
    name: baseName,
    formation: {
      presetId: validPresetId,
      petUid: String(team.petUid || '0').trim() || '0',
      heroPositions: team.heroPositions.slice(0, 5).map((hp) => ({
        heroId: String(hp.heroId),
        pos: {
          x: Math.min(5, Math.max(0, Math.trunc(Number(hp.pos.x || 0)))),
          y: Math.min(6, Math.max(0, Math.trunc(Number(hp.pos.y || 0)))),
        },
      })),
    },
  }
  existing.push(newPlan)
  setByPath(draftConfig, 'battle.formationPlans', existing)
  return { ok: true, plan: newPlan }
}

export function deleteFormationPlanWithCascade(
  draftConfig: Record<string, any>,
  planId: string
): void {
  const existing: FormationPlanItem[] = Array.isArray(getByPath(draftConfig, 'battle.formationPlans'))
    ? cloneJson(getByPath(draftConfig, 'battle.formationPlans'))
    : []
  const nextPlans = existing.filter((p) => String(p.id) !== String(planId))
  setByPath(draftConfig, 'battle.formationPlans', nextPlans)

  // 1. 主线闯关跨页签引用清理：剔除被删 planId，若删空则自动回退为字符串 "all"
  const stagePlanIds = getByPath(draftConfig, 'battle.stage.formationPlanIds')
  if (Array.isArray(stagePlanIds)) {
    const remainingStageIds = stagePlanIds.filter((id) => String(id) !== String(planId))
    setByPath(
      draftConfig,
      'battle.stage.formationPlanIds',
      remainingStageIds.length > 0 ? remainingStageIds : 'all'
    )
  }

  // 2. 世界 BOSS 跨页签引用清理：命中被删方案时清空并自动关闭 useFormationPlan
  const bossPlanId = getByPath(draftConfig, 'world.worldBoss.formationPlanId')
  if (String(bossPlanId || '') === String(planId)) {
    setByPath(draftConfig, 'world.worldBoss.formationPlanId', '')
    setByPath(draftConfig, 'world.worldBoss.useFormationPlan', false)
  }
}
