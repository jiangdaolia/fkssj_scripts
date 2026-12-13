import type { CatalogPayload } from '../../types/desiredConfig'
import { getDerivedValue } from '../schemaEngine'

export const SUPPLY_THRESHOLD_MIN = 0
export const SUPPLY_THRESHOLD_MAX = 100000

export interface HeroSupplyPuzzleItem {
  heroId: string
  attributes: number[]
  thresholds: Record<string, number>
}

export interface SupplyAttributeDef {
  id: number
  name: string
}

export interface SupplyRetainedState {
  retainedAttributeIds: number[] | null
  retainedItems: SupplyAttributeDef[]
  isExpandAllWarning: boolean
  warningMessage: string
}

function cloneJson<T>(val: T): T {
  return JSON.parse(JSON.stringify(val)) as T
}

export function resolveSupplyAttributeDefs(catalog: CatalogPayload): SupplyAttributeDef[] {
  return (catalog.options.supplyAttributes || []).map((o) => ({
    id: Number(o.value),
    name: String(o.label || o.value),
  }))
}

export function resolveHeroDisplayName(
  heroId: string,
  catalog: CatalogPayload,
  roleEntities?: Record<string, any> | null
): string | null {
  const target = String(heroId).trim()
  if (Array.isArray(roleEntities?.heroes)) {
    const snapHit = roleEntities.heroes.find(
      (h: any) => String(h?.heroId ?? h?.value ?? '').trim() === target
    )
    if (snapHit) return String(snapHit.name || snapHit.label || target)
  }
  for (const opt of catalog.options.heroes || []) {
    if (String(opt.value) === target || (opt.id !== undefined && String(opt.id) === target)) {
      return String(opt.label || opt.value)
    }
  }
  for (const h of catalog.dynamicSubCatalogs?.formationAndEntities?.heroes || []) {
    if (String(h?.heroId ?? '') === target) {
      return String(h?.name || target)
    }
  }
  return null
}

export function moveSupplyHeroOrder(
  heroes: HeroSupplyPuzzleItem[],
  fromIdx: number,
  delta: -1 | 1
): HeroSupplyPuzzleItem[] {
  const next = cloneJson(heroes)
  const targetIdx = fromIdx + delta
  if (fromIdx < 0 || fromIdx >= next.length || targetIdx < 0 || targetIdx >= next.length) {
    return next
  }
  const [moved] = next.splice(fromIdx, 1)
  next.splice(targetIdx, 0, moved)
  return next
}

export function moveHeroAttributeOrder(
  hero: HeroSupplyPuzzleItem,
  fromIdx: number,
  delta: -1 | 1
): HeroSupplyPuzzleItem {
  const next = cloneJson(hero)
  const attrs = Array.isArray(next.attributes) ? next.attributes : []
  const targetIdx = fromIdx + delta
  if (fromIdx < 0 || fromIdx >= attrs.length || targetIdx < 0 || targetIdx >= attrs.length) {
    return next
  }
  const [moved] = attrs.splice(fromIdx, 1)
  attrs.splice(targetIdx, 0, moved)
  next.attributes = attrs
  return next
}

export function toggleHeroSupplyAttr(
  hero: HeroSupplyPuzzleItem,
  attrId: number
): HeroSupplyPuzzleItem {
  const next = cloneJson(hero)
  next.attributes = Array.isArray(next.attributes) ? next.attributes : []
  next.thresholds =
    next.thresholds && typeof next.thresholds === 'object' ? next.thresholds : {}

  const idx = next.attributes.indexOf(attrId)
  if (idx >= 0) {
    next.attributes.splice(idx, 1)
    // 取消属性时必须同步清理对应阈值键
    delete next.thresholds[String(attrId)]
  } else {
    next.attributes.push(attrId)
  }
  return next
}

export function setHeroSupplyThreshold(
  hero: HeroSupplyPuzzleItem,
  attrId: number,
  rawValue: number | null | undefined
): HeroSupplyPuzzleItem {
  const next = cloneJson(hero)
  next.attributes = Array.isArray(next.attributes) ? next.attributes : []
  next.thresholds =
    next.thresholds && typeof next.thresholds === 'object' ? next.thresholds : {}

  if (!next.attributes.includes(attrId)) {
    delete next.thresholds[String(attrId)]
    return next
  }

  if (rawValue === null || rawValue === undefined || !Number.isFinite(Number(rawValue))) {
    delete next.thresholds[String(attrId)]
    return next
  }

  const clamped = Math.min(
    SUPPLY_THRESHOLD_MAX,
    Math.max(SUPPLY_THRESHOLD_MIN, Math.round(Number(rawValue)))
  )
  if (clamped <= 0) {
    delete next.thresholds[String(attrId)]
  } else {
    next.thresholds[String(attrId)] = clamped
  }
  return next
}

export function loadSupplyHeroesIncremental(
  currentHeroes: HeroSupplyPuzzleItem[],
  catalog: CatalogPayload,
  roleEntities?: Record<string, any> | null
): {
  heroes: HeroSupplyPuzzleItem[]
  addedCount: number
  source: 'snapshot' | 'catalog'
} {
  const next = cloneJson(currentHeroes || [])
  const existingIds = new Set<string>(next.map((h) => String(h.heroId).trim()))

  // 建立词典 value <-> id 别名等价集，避免同一名英雄因旧别名与主值不同被重复追加
  for (const opt of catalog.options.heroes || []) {
    const v = String(opt.value).trim()
    const alt = opt.id !== undefined ? String(opt.id).trim() : ''
    if (existingIds.has(v) && alt) existingIds.add(alt)
    if (alt && existingIds.has(alt)) existingIds.add(v)
  }

  const snapHeroes: any[] =
    Array.isArray(roleEntities?.heroes) && roleEntities.heroes.length > 0
      ? roleEntities.heroes
      : []

  let addedCount = 0
  if (snapHeroes.length > 0) {
    for (const sh of snapHeroes) {
      const hid = String(sh?.heroId ?? sh?.value ?? '').trim()
      if (!hid || existingIds.has(hid)) continue
      existingIds.add(hid)
      next.push({
        heroId: hid,
        attributes: [],
        thresholds: {},
      })
      addedCount += 1
    }
    return { heroes: next, addedCount, source: 'snapshot' }
  }

  for (const ch of catalog.options.heroes || []) {
    const hid = String(ch.value).trim()
    const alt = ch.id !== undefined ? String(ch.id).trim() : ''
    if (!hid || existingIds.has(hid) || (alt && existingIds.has(alt))) continue
    existingIds.add(hid)
    if (alt) existingIds.add(alt)
    next.push({
      heroId: hid,
      attributes: [],
      thresholds: {},
    })
    addedCount += 1
  }

  return { heroes: next, addedCount, source: 'catalog' }
}

export function computeSupplyRetainedState(
  heroes: HeroSupplyPuzzleItem[],
  catalog: CatalogPayload
): SupplyRetainedState {
  const derived = getDerivedValue(
    { hero: { supply: { puzzle: { heroes } } } },
    '@supplyRetained'
  ) as number[] | null

  const attrDefs = resolveSupplyAttributeDefs(catalog)
  const byId = new Map<number, string>(attrDefs.map((a) => [a.id, a.name]))

  if (derived === null) {
    return {
      retainedAttributeIds: null,
      retainedItems: [],
      isExpandAllWarning: true,
      warningMessage:
        '自动合成将保留全部属性（当前英雄名单为空，或存在未限定任何属性偏好的英雄，可能保留非目标垃圾属性）',
    }
  }

  return {
    retainedAttributeIds: derived,
    retainedItems: derived.map((id) => ({
      id,
      name: byId.get(id) || `未收录 (${id})`,
    })),
    isExpandAllWarning: false,
    warningMessage: '',
  }
}

export function validateSupplyRetainLevelRange(
  retainMinLevel: number,
  retainMaxLevel: number
): { valid: boolean; error?: string } {
  const minVal = Number(retainMinLevel)
  const maxVal = Number(retainMaxLevel)
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    return { valid: false, error: '保留等级上下限必须为有效数字' }
  }
  if (minVal > maxVal) {
    return {
      valid: false,
      error: '英雄补给保留等级下限不能大于保留等级上限',
    }
  }
  return { valid: true }
}
