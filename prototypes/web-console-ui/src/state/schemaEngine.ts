import rawSchema from '../data/schema.json'
import rawSeedCatalog from '../data/merged-offline-seed-catalog.json'
import type { SchemaField, SchemaTab } from '../types/console'

export const SCHEMA_TABS: SchemaTab[] = (rawSchema as any).tabs as SchemaTab[]
export const SCHEMA_DEFAULTS: Record<string, any> = (rawSchema as any).defaults
export const SEED_OPTIONS: Record<string, Array<{ value: any; label: string; description?: string; color?: string }>> =
  (rawSeedCatalog as any).options || {}
export const DYNAMIC_SUB_CATALOGS: Record<string, any> =
  (rawSeedCatalog as any).dynamicSubCatalogs || {}

export const ALL_SCHEMA_FIELDS: SchemaField[] = []
export const FIELD_BY_PATH = new Map<string, SchemaField>()

for (const tab of SCHEMA_TABS) {
  for (const group of tab.groups) {
    for (const field of group.fields) {
      ALL_SCHEMA_FIELDS.push(field)
      FIELD_BY_PATH.set(field.path, field)
    }
  }
}

export function cloneDefaultConfig(): Record<string, any> {
  return JSON.parse(JSON.stringify(SCHEMA_DEFAULTS))
}

export function getByPath(root: Record<string, any>, path: string): any {
  if (!path) return undefined
  if (path.startsWith('@')) {
    return getDerivedValue(root, path)
  }
  const parts = path.split('.')
  let cur: any = root
  for (const p of parts) {
    if (cur == null) return undefined
    cur = cur[p]
  }
  return cur
}

export function setByPath(root: Record<string, any>, path: string, value: any): void {
  if (!path) return
  if (path.startsWith('@')) {
    setDerivedValue(root, path, value)
    return
  }
  const parts = path.split('.')
  let cur: any = root
  for (let i = 0; i < parts.length - 1; i++) {
    const key = parts[i]
    const nextKey = parts[i + 1]
    if (cur[key] == null || typeof cur[key] !== 'object') {
      cur[key] = /^\d+$/.test(nextKey) ? [] : {}
    }
    cur = cur[key]
  }
  const lastKey = parts[parts.length - 1]
  cur[lastKey] = value

  // Shared demand priority sync between factory and farm (per schema rules)
  if (path === 'island.factory.demandPriority') {
    setByPathDirect(root, 'island.farm.demandPriority', JSON.parse(JSON.stringify(value)))
  } else if (path === 'island.farm.demandPriority') {
    setByPathDirect(root, 'island.factory.demandPriority', JSON.parse(JSON.stringify(value)))
  }
}

function setByPathDirect(root: Record<string, any>, path: string, value: any): void {
  const parts = path.split('.')
  let cur: any = root
  for (let i = 0; i < parts.length - 1; i++) {
    const key = parts[i]
    if (cur[key] == null) cur[key] = {}
    cur = cur[key]
  }
  cur[parts[parts.length - 1]] = value
}

export function getDerivedValue(root: Record<string, any>, key: string): any {
  switch (key) {
    case '@recruit':
      return Boolean(getByPath(root, 'hero.fragRecruit') || getByPath(root, 'hero.recruit.enabled'))
    case '@guildAid':
      return Boolean(getByPath(root, 'guild.help') || getByPath(root, 'guild.ask'))
    case '@guildHelpActive':
      return Boolean(
        getDerivedValue(root, '@guildAid') &&
          (getByPath(root, 'guild.help') || getByPath(root, 'guild.continueHelp'))
      )
    case '@supplyRetained': {
      const heroes = getByPath(root, 'hero.supply.puzzle.heroes')
      if (!Array.isArray(heroes) || heroes.length === 0) return null
      const union = new Set<number>()
      for (const h of heroes) {
        if (!Array.isArray(h?.attributes) || h.attributes.length === 0) {
          return null
        }
        for (const attrId of h.attributes) union.add(Number(attrId))
      }
      return Array.from(union)
    }
    case '@cargoAvoid0':
    case '@cargoAvoid1':
    case '@cargoAvoid2': {
      const idx = key.slice(-1)
      const fleet = getByPath(root, `world.treasureLoot.fleets.${idx}`)
      if (!fleet) return false
      return Number(fleet.avoidGuild) > 0 || Boolean(String(fleet.avoidPlayers || '').trim())
    }
    default:
      return false
  }
}

export function setDerivedValue(root: Record<string, any>, key: string, value: any): void {
  const truthy = Boolean(value)
  if (key === '@recruit') {
    setByPathDirect(root, 'hero.fragRecruit', truthy)
    setByPathDirect(root, 'hero.recruit.enabled', truthy)
  } else if (key === '@guildAid') {
    setByPathDirect(root, 'guild.help', truthy)
    setByPathDirect(root, 'guild.ask', truthy)
  }
}

export function evaluateWhenClause(clause: string, config: Record<string, any>): boolean {
  let expr = clause.trim()
  if (!expr) return true
  let invert = false
  if (expr.startsWith('!')) {
    invert = true
    expr = expr.slice(1)
  }

  const colonIdx = expr.indexOf(':')
  let matched = false
  if (colonIdx === -1) {
    const val = getByPath(config, expr)
    matched = Array.isArray(val) ? val.length > 0 : Boolean(val)
  } else {
    const path = expr.slice(0, colonIdx)
    const allowed = expr.slice(colonIdx + 1).split('|')
    const val = getByPath(config, path)
    if (Array.isArray(val)) {
      matched = val.some((item) => allowed.includes(String(item)))
    } else {
      matched = allowed.includes(String(val))
    }
  }
  return invert ? !matched : matched
}

export function isFieldVisible(field: SchemaField, config: Record<string, any>): boolean {
  if (field.hidden) return false
  if (!field.when || field.when.length === 0) return true
  return field.when.every((clause) => evaluateWhenClause(clause, config))
}

export interface UnmetPrerequisite {
  clause: string
  path: string
  label: string
  expectedValues?: string[]
  invert: boolean
}

export function getUnmetPrerequisites(
  field: SchemaField,
  config: Record<string, any>
): UnmetPrerequisite[] {
  if (!field.when || field.when.length === 0) return []
  const unmet: UnmetPrerequisite[] = []
  for (const clause of field.when) {
    if (!evaluateWhenClause(clause, config)) {
      let raw = clause.trim()
      const invert = raw.startsWith('!')
      if (invert) raw = raw.slice(1)
      const colonIdx = raw.indexOf(':')
      const path = colonIdx === -1 ? raw : raw.slice(0, colonIdx)
      const expectedValues = colonIdx === -1 ? undefined : raw.slice(colonIdx + 1).split('|')
      const targetField = FIELD_BY_PATH.get(path)
      unmet.push({
        clause,
        path,
        label: targetField ? `${targetField.section} › ${targetField.label}` : path,
        expectedValues,
        invert,
      })
    }
  }
  return unmet
}

export function satisfyPrerequisites(field: SchemaField, config: Record<string, any>): void {
  const unmet = getUnmetPrerequisites(field, config)
  for (const item of unmet) {
    if (item.expectedValues && item.expectedValues.length > 0) {
      if (!item.invert) {
        const target = FIELD_BY_PATH.get(item.path)
        const rawCandidate = item.expectedValues[0]
        const cur = getByPath(config, item.path)
        if (Array.isArray(cur)) {
          cur.push(rawCandidate)
        } else if (target?.kind === 'number' || typeof target?.default === 'number') {
          setByPath(config, item.path, Number(rawCandidate))
        } else {
          setByPath(config, item.path, rawCandidate)
        }
      }
    } else {
      setByPath(config, item.path, !item.invert)
    }
  }
}

export interface SearchHit {
  field: SchemaField
  tabLabel: string
  breadcrumb: string
  visibleNow: boolean
  unmet: UnmetPrerequisite[]
  titleMatched: boolean
}

const TAB_LABEL_MAP = new Map<string, string>(SCHEMA_TABS.map((t) => [t.key, t.label]))

function normalizeQuery(text: string): string {
  return text.normalize('NFKC').toLowerCase().replace(/\s+/g, ' ').trim()
}

export function searchSchemaFields(query: string, config: Record<string, any>): SearchHit[] {
  const norm = normalizeQuery(query)
  if (!norm) return []
  const tokens = norm.split(' ').filter(Boolean)

  const hits: SearchHit[] = []
  for (const field of ALL_SCHEMA_FIELDS) {
    if (field.hidden) continue
    const titleNorm = normalizeQuery(
      `${field.label} ${field.companionLabel || ''} ${
        field.path === 'guild.meritNickname' ? '帮助谁' : ''
      }`
    )
    const optionText = field.options
      ? (SEED_OPTIONS[field.options] || [])
          .slice(0, 60)
          .map((o) => o.label)
          .join(' ')
      : ''
    const hay = normalizeQuery(
      `${field.search?.text || ''} ${field.label} ${field.section} ${field.collapseGroup || ''} ${
        field.path
      } ${field.hint || ''} ${field.tooltip || ''} ${optionText}`
    )

    if (tokens.every((tk) => hay.includes(tk))) {
      const titleMatched = tokens.every((tk) => titleNorm.includes(tk))
      const visibleNow = isFieldVisible(field, config)
      hits.push({
        field,
        tabLabel: TAB_LABEL_MAP.get(field.tab) || field.tab,
        breadcrumb:
          field.search?.breadcrumb ||
          `${TAB_LABEL_MAP.get(field.tab) || field.tab} › ${field.section}${
            field.collapseGroup ? ` · ${field.collapseGroup}` : ''
          }`,
        visibleNow,
        unmet: visibleNow ? [] : getUnmetPrerequisites(field, config),
        titleMatched,
      })
    }
  }

  hits.sort((a, b) => {
    if (a.titleMatched !== b.titleMatched) return a.titleMatched ? -1 : 1
    return a.field.ordinal - b.field.ordinal
  })

  return hits
}

/**
 * 页签归属映射（遵循 Issue #13 dxt 最长路径前缀规则）
 */
const TAB_ROOT_PREFIXES: Record<string, string[]> = {
  island: ['basic', 'island', 'gather'],
  hero: ['hero'],
  antique: ['antique'],
  battle: ['battle'],
  world: ['world'],
  guild: ['guild'],
  activity: ['activity', 'world.trade', 'world.weekOrder'],
  welfare: ['welfare', 'shop'],
  cityWar: ['world.cityWar'],
}

export function resolveOwnerTab(dotPath: string): string {
  let bestTab = 'island'
  let bestLen = -1
  for (const [tab, prefixes] of Object.entries(TAB_ROOT_PREFIXES)) {
    for (const prefix of prefixes) {
      if (dotPath === prefix || dotPath.startsWith(`${prefix}.`)) {
        if (prefix.length > bestLen) {
          bestLen = prefix.length
          bestTab = tab
        }
      }
    }
  }
  return bestTab
}

function computeSparseDelta(
  current: any,
  defaults: any,
  selectedTabs: Set<string>,
  prefix = ''
): any {
  if (prefix === 'proxy') return undefined
  if (Array.isArray(current) || typeof current !== 'object' || current === null) {
    const owner = resolveOwnerTab(prefix)
    if (!selectedTabs.has(owner)) return undefined
    if (JSON.stringify(current) === JSON.stringify(defaults)) return undefined
    return current
  }
  const out: Record<string, any> = {}
  const keys = new Set([...Object.keys(current || {}), ...Object.keys(defaults || {})])
  for (const k of keys) {
    if (k === 'proxy') continue
    const nextPath = prefix ? `${prefix}.${k}` : k
    const child = computeSparseDelta(current?.[k], defaults?.[k], selectedTabs, nextPath)
    if (child !== undefined) {
      out[k] = child
    }
  }
  return Object.keys(out).length > 0 ? out : undefined
}

function toBase64Url(str: string): string {
  const bytes = new TextEncoder().encode(str)
  let bin = ''
  for (const b of bytes) bin += String.fromCharCode(b)
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

function fromBase64Url(b64url: string): string {
  const padded = b64url.replace(/-/g, '+').replace(/_/g, '/')
  const bin = atob(padded)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return new TextDecoder().decode(bytes)
}

export function buildOfflineShareCode(config: Record<string, any>, tabs: string[]): string {
  const selected = new Set(tabs)
  const delta = computeSparseDelta(config, SCHEMA_DEFAULTS, selected) || {}
  const payload = {
    v: 1,
    project: 'fkssj',
    schemaVersion: 1,
    tabs,
    delta,
  }
  return `fkssj1.${toBase64Url(JSON.stringify(payload))}`
}

export function buildReadableShareJson(config: Record<string, any>, tabs: string[]): string {
  const selected = new Set(tabs)
  const cloned = JSON.parse(JSON.stringify(config))
  delete cloned.proxy
  const filtered: Record<string, any> = {}
  for (const field of ALL_SCHEMA_FIELDS) {
    if (field.path.startsWith('@') || field.path.startsWith('proxy.')) continue
    if (!selected.has(resolveOwnerTab(field.path))) continue
    const val = getByPath(cloned, field.path)
    if (val !== undefined) setByPathDirect(filtered, field.path, val)
  }
  return JSON.stringify(
    {
      format: 1,
      project: 'fkssj',
      schemaVersion: 1,
      tabs,
      config: filtered,
    },
    null,
    2
  )
}

export interface ShareDiffItem {
  path: string
  tab: string
  label: string
  oldValue: any
  newValue: any
}

export function previewShareImport(
  rawText: string,
  targetConfig: Record<string, any>
): { tabs: string[]; mergedConfig: Record<string, any>; diffs: ShareDiffItem[] } {
  const trimmed = rawText.trim()
  const tokenMatch = trimmed.match(/fkssj1\.([A-Za-z0-9_-]+)/)
  const merged = JSON.parse(JSON.stringify(targetConfig))
  let tabs: string[] = SCHEMA_TABS.map((t) => t.key)

  if (tokenMatch) {
    const parsed = JSON.parse(fromBase64Url(tokenMatch[1]))
    tabs = Array.isArray(parsed.tabs) && parsed.tabs.length > 0 ? parsed.tabs : tabs
    const selected = new Set(tabs)
    // First reset selected tabs to defaults, then overlay sparse delta (ADR-0004)
    for (const field of ALL_SCHEMA_FIELDS) {
      if (field.path.startsWith('@') || field.path.startsWith('proxy.')) continue
      if (selected.has(resolveOwnerTab(field.path))) {
        const defVal = getByPath(SCHEMA_DEFAULTS, field.path)
        if (defVal !== undefined) {
          setByPathDirect(merged, field.path, JSON.parse(JSON.stringify(defVal)))
        }
      }
    }
    applyObjectPatch(merged, parsed.delta || {}, '')
  } else {
    const parsed = JSON.parse(trimmed)
    if (parsed.project && parsed.project !== 'fkssj') {
      throw new Error('非疯狂水世界配置载荷')
    }
    tabs = Array.isArray(parsed.tabs) && parsed.tabs.length > 0 ? parsed.tabs : tabs
    applyObjectPatch(merged, parsed.config || parsed.delta || {}, '')
  }

  delete merged.proxy
  const diffs: ShareDiffItem[] = []
  for (const field of ALL_SCHEMA_FIELDS) {
    if (field.path.startsWith('@') || field.path.startsWith('proxy.')) continue
    const oldVal = getByPath(targetConfig, field.path)
    const newVal = getByPath(merged, field.path)
    if (JSON.stringify(oldVal) !== JSON.stringify(newVal)) {
      diffs.push({
        path: field.path,
        tab: TAB_LABEL_MAP.get(field.tab) || field.tab,
        label: `${field.section} › ${field.label}`,
        oldValue: oldVal,
        newValue: newVal,
      })
    }
  }
  return { tabs, mergedConfig: merged, diffs }
}

function applyObjectPatch(target: any, patch: any, prefix: string): void {
  if (!patch || typeof patch !== 'object') return
  for (const [k, v] of Object.entries(patch)) {
    if (k === 'proxy') continue
    const path = prefix ? `${prefix}.${k}` : k
    if (v !== null && typeof v === 'object' && !Array.isArray(v)) {
      if (!target[k] || typeof target[k] !== 'object') target[k] = {}
      applyObjectPatch(target[k], v, path)
    } else {
      target[k] = JSON.parse(JSON.stringify(v))
    }
  }
}

export function countNonDefaultFields(config: Record<string, any>): number {
  let count = 0
  for (const field of ALL_SCHEMA_FIELDS) {
    if (field.path.startsWith('@') || field.path.startsWith('proxy.')) continue
    const cur = getByPath(config, field.path)
    const def = getByPath(SCHEMA_DEFAULTS, field.path)
    if (def !== undefined && JSON.stringify(cur) !== JSON.stringify(def)) {
      count++
    }
  }
  return count
}
