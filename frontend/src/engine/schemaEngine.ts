import rawMigrations from '@assets/migrations.json'
import rawSeedCatalog from '@assets/merged-offline-seed-catalog.json'
import rawSchema from '@assets/schema.json'
import {
  normalizeTaskPrioritiesObject,
  syncDemandPriorityFromTaskPriorities,
  syncTaskPrioritiesFromDemandPriority,
} from './subEditors/taskPrioritiesDomain'
import type {
  CatalogOptionItem,
  CatalogPayload,
  HourCellTriState,
  SchemaField,
  SchemaTab,
  SearchHit,
  UnmetPrerequisite,
} from '../types/desiredConfig'
import { deepClone } from '../utils/shared'

export const SCHEMA_TABS: SchemaTab[] = ((rawSchema as any).tabs || []) as SchemaTab[]
export const SCHEMA_DEFAULTS: Record<string, any> = ((rawSchema as any).defaults || {}) as Record<
  string,
  any
>
export const DEFAULT_SEED_CATALOG: CatalogPayload = {
  catalogVersion: Number((rawSeedCatalog as any).catalogVersion || 1),
  options: ((rawSeedCatalog as any).options || {}) as Record<string, CatalogOptionItem[]>,
  dynamicSubCatalogs: ((rawSeedCatalog as any).dynamicSubCatalogs || {}) as Record<string, any>,
  worldMapScenarios: ((rawSeedCatalog as any).worldMapScenarios || {}) as Record<string, any>,
}

export const ALL_SCHEMA_FIELDS: SchemaField[] = []
export const VISIBLE_SCHEMA_FIELDS: SchemaField[] = []
export const HIDDEN_SCHEMA_FIELDS: SchemaField[] = []
export const FIELD_BY_PATH = new Map<string, SchemaField>()
const TAB_LABEL_BY_KEY = new Map<string, string>()

for (const tab of SCHEMA_TABS) {
  TAB_LABEL_BY_KEY.set(tab.key, tab.label)
  for (const group of tab.groups) {
    for (const field of group.fields) {
      ALL_SCHEMA_FIELDS.push(field)
      FIELD_BY_PATH.set(field.path, field)
      if (field.hidden) {
        HIDDEN_SCHEMA_FIELDS.push(field)
      } else {
        VISIBLE_SCHEMA_FIELDS.push(field)
      }
    }
  }
}

export const SCHEMA_FIELD_COUNT: number = ALL_SCHEMA_FIELDS.length
export const VISIBLE_SCHEMA_FIELD_COUNT: number = VISIBLE_SCHEMA_FIELDS.length
export const HIDDEN_SCHEMA_FIELD_COUNT: number = HIDDEN_SCHEMA_FIELDS.length

export function cloneDefaultDesiredConfig(): Record<string, any> {
  return deepClone(SCHEMA_DEFAULTS)
}

function setByPathDirect(root: Record<string, any>, path: string, value: any): void {
  const parts = path.split('.')
  let cur: any = root
  for (let i = 0; i < parts.length - 1; i++) {
    const key = parts[i]
    const nextKey = parts[i + 1]
    if (Array.isArray(cur) && /^\d+$/.test(key)) {
      const idx = Number(key)
      while (cur.length <= idx) {
        cur.push(/^\d+$/.test(nextKey) ? [] : {})
      }
      if (cur[idx] == null || typeof cur[idx] !== 'object') {
        cur[idx] = /^\d+$/.test(nextKey) ? [] : {}
      }
      cur = cur[idx]
    } else {
      if (cur[key] == null || typeof cur[key] !== 'object') {
        cur[key] = /^\d+$/.test(nextKey) ? [] : {}
      }
      cur = cur[key]
    }
  }
  const lastKey = parts[parts.length - 1]
  if (Array.isArray(cur) && /^\d+$/.test(lastKey)) {
    const idx = Number(lastKey)
    while (cur.length <= idx) cur.push(undefined)
    cur[idx] = value
  } else {
    cur[lastKey] = value
  }
}

function getByPathDirect(root: Record<string, any>, path: string): any {
  const parts = path.split('.')
  let cur: any = root
  for (const part of parts) {
    if (cur == null) return undefined
    if (Array.isArray(cur) && /^\d+$/.test(part)) {
      cur = cur[Number(part)]
    } else {
      cur = cur[part]
    }
  }
  return cur
}

function normalizeKeywordString(raw: unknown): string {
  if (typeof raw !== 'string') return ''
  return raw
    .split(/[,\n]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .join(',')
}

export function getDerivedValue(root: Record<string, any>, key: string): any {
  switch (key) {
    case '@recruit':
      return Boolean(
        getByPathDirect(root, 'hero.fragRecruit') || getByPathDirect(root, 'hero.recruit.enabled')
      )
    case '@guildAid':
      return Boolean(getByPathDirect(root, 'guild.help') || getByPathDirect(root, 'guild.ask'))
    case '@guildHelpActive':
      return Boolean(
        getDerivedValue(root, '@guildAid') &&
          (getByPathDirect(root, 'guild.help') || getByPathDirect(root, 'guild.continueHelp'))
      )
    case '@supplyRetained': {
      const heroes = getByPathDirect(root, 'hero.supply.puzzle.heroes')
      if (!Array.isArray(heroes) || heroes.length === 0) return null
      const seen = new Set<number>()
      const out: number[] = []
      for (const h of heroes) {
        if (!Array.isArray(h?.attributes) || h.attributes.length === 0) {
          return null
        }
        for (const rawAttr of h.attributes) {
          const num = Number(rawAttr)
          if (Number.isFinite(num) && !seen.has(num)) {
            seen.add(num)
            out.push(num)
          }
        }
      }
      return out
    }
    case '@cargoAvoid0':
    case '@cargoAvoid1':
    case '@cargoAvoid2': {
      const idx = key.slice(-1)
      const fleet = getByPathDirect(root, `world.treasureLoot.fleets.${idx}`)
      if (!fleet || typeof fleet !== 'object') return false
      return (
        Number(fleet.avoidGuild) > 0 || Boolean(normalizeKeywordString(fleet.avoidPlayers))
      )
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

function pruneDemandSpeedUpCompanions(root: Record<string, any>, priorityList: string[]): void {
  const allowed = new Set(priorityList.map(String))
  for (const branch of ['factory', 'farm'] as const) {
    const path = `island.${branch}.demandSpeedUpSources`
    const cur = getByPathDirect(root, path)
    if (Array.isArray(cur)) {
      setByPathDirect(
        root,
        path,
        cur.filter((item) => allowed.has(String(item)))
      )
    }
  }
}

export function getByPath(root: Record<string, any>, path: string): any {
  if (!path) return undefined
  if (path.startsWith('@')) {
    return getDerivedValue(root, path)
  }
  return getByPathDirect(root, path)
}

export function setByPath(root: Record<string, any>, path: string, value: any): void {
  if (!path) return
  if (path.startsWith('@')) {
    setDerivedValue(root, path, value)
    return
  }

  // 上层 basic.taskPriorities 变更 -> 规范化并原地置换 demandPriority 共有消费源槽位
  if (path === 'basic.taskPriorities') {
    const normalizedTp = normalizeTaskPrioritiesObject(value)
    setByPathDirect(root, 'basic.taskPriorities', normalizedTp)
    const curDp = getByPathDirect(root, 'island.factory.demandPriority')
    if (Array.isArray(curDp)) {
      const nextDp = syncDemandPriorityFromTaskPriorities(curDp, normalizedTp)
      setByPathDirect(root, 'island.factory.demandPriority', [...nextDp])
      setByPathDirect(root, 'island.farm.demandPriority', [...nextDp])
      pruneDemandSpeedUpCompanions(root, nextDp)
    }
    return
  }

  const prevDp =
    path === 'island.factory.demandPriority' || path === 'island.farm.demandPriority'
      ? getByPathDirect(root, 'island.factory.demandPriority')
      : undefined

  setByPathDirect(root, path, value)

  // 基地「农田」自动收割（island.farm.harvest）与开启种植（island.farm.plantingEnabled）已绑定为单次进出独立循环，
  // 控制台保留两个开关并保持严格双向联动：开启或关闭任一项同步切换另一项。
  if (path === 'island.farm.harvest' || path === 'island.farm.plantingEnabled') {
    const linked = Boolean(value)
    setByPathDirect(root, 'island.farm.harvest', linked)
    setByPathDirect(root, 'island.farm.plantingEnabled', linked)
    return
  }

  // 基地「工厂」与「农田」12 类需求优先级顺序双向同步，并同步上层 basic.taskPriorities（含跨档换序与移出落 P2 末尾）
  if (path === 'island.factory.demandPriority' || path === 'island.farm.demandPriority') {
    const list = Array.isArray(value) ? Array.from(new Set(value.map(String))) : []
    setByPathDirect(root, 'island.factory.demandPriority', [...list])
    setByPathDirect(root, 'island.farm.demandPriority', [...list])
    pruneDemandSpeedUpCompanions(root, list)
    const curTp = getByPathDirect(root, 'basic.taskPriorities')
    const nextTp = syncTaskPrioritiesFromDemandPriority(
      curTp,
      list,
      Array.isArray(prevDp) ? prevDp.map(String) : null
    )
    setByPathDirect(root, 'basic.taskPriorities', nextTp)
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
    const targetPath = expr.slice(0, colonIdx)
    const allowed = expr.slice(colonIdx + 1).split('|')
    const val = getByPath(config, targetPath)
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

function describeFieldPath(path: string): string {
  if (path === '@guildHelpActive') {
    return '联盟 › 联盟互助 + 帮助他人/接力帮助'
  }
  if (path.startsWith('@cargoAvoid')) {
    const fleetNo = Number(path.slice(-1)) + 1
    return `搁浅的货轮 · 舰队${fleetNo} › 避战联盟 / 避战玩家名单`
  }
  const f = FIELD_BY_PATH.get(path)
  return f ? `${f.section} › ${f.label}` : path
}

export function getUnmetPrerequisites(
  field: SchemaField,
  config: Record<string, any>
): UnmetPrerequisite[] {
  if (!field.when || field.when.length === 0) return []
  const unmet: UnmetPrerequisite[] = []

  for (const clause of field.when) {
    if (evaluateWhenClause(clause, config)) continue
    let raw = clause.trim()
    const invert = raw.startsWith('!')
    if (invert) raw = raw.slice(1)

    if (raw === '@guildHelpActive') {
      // 按 schema.json searchRules.navigation 展开为可编辑前置字段
      if (!getDerivedValue(config, '@guildAid')) {
        unmet.push({
          clause,
          path: '@guildAid',
          label: describeFieldPath('@guildAid'),
          invert: false,
        })
      }
      if (!getByPath(config, 'guild.help') && !getByPath(config, 'guild.continueHelp')) {
        unmet.push({
          clause,
          path: 'guild.help',
          label: `${describeFieldPath('guild.help')} / ${describeFieldPath('guild.continueHelp')}`,
          invert: false,
        })
      }
      continue
    }

    const colonIdx = raw.indexOf(':')
    const path = colonIdx === -1 ? raw : raw.slice(0, colonIdx)
    const expectedValues = colonIdx === -1 ? undefined : raw.slice(colonIdx + 1).split('|')
    unmet.push({
      clause,
      path,
      label: describeFieldPath(path),
      expectedValues,
      invert,
    })
  }
  return unmet
}

function coerceExpectedCandidate(
  targetField: SchemaField | undefined,
  rawCandidate: string,
  catalogOptions: Record<string, CatalogOptionItem[]>
): string | number {
  if (targetField?.options && catalogOptions[targetField.options]) {
    const matched = catalogOptions[targetField.options].find(
      (opt) => String(opt.value) === rawCandidate
    )
    if (matched) return matched.value
  }
  if (
    (targetField?.kind === 'number' || typeof targetField?.default === 'number') &&
    rawCandidate.trim() !== '' &&
    Number.isFinite(Number(rawCandidate))
  ) {
    return Number(rawCandidate)
  }
  return rawCandidate
}

export function satisfyPrerequisites(
  field: SchemaField,
  config: Record<string, any>,
  catalogOptions: Record<string, CatalogOptionItem[]> = DEFAULT_SEED_CATALOG.options,
  visited = new Set<string>()
): void {
  if (!field.when || field.when.length === 0) return
  if (visited.has(field.path)) return
  visited.add(field.path)

  // 先满足具体字段路径条件，再补齐仍未满足的 @ 派生条件（保证最小前置解锁，不多开无关兄弟开关）
  const orderedClauses = [...field.when].sort((a, b) => {
    const aDerived = a.replace(/^!/, '').startsWith('@') ? 1 : 0
    const bDerived = b.replace(/^!/, '').startsWith('@') ? 1 : 0
    return aDerived - bDerived
  })

  for (const clause of orderedClauses) {
    if (evaluateWhenClause(clause, config)) continue

    let raw = clause.trim()
    const invert = raw.startsWith('!')
    if (invert) raw = raw.slice(1)

    const colonIdx = raw.indexOf(':')
    const path = colonIdx === -1 ? raw : raw.slice(0, colonIdx)
    const expectedValues = colonIdx === -1 ? undefined : raw.slice(colonIdx + 1).split('|')

    if (path.startsWith('@')) {
      if (path === '@recruit') {
        // 若目标自身就是 fragRecruit 则只开 fragRecruit，否则优先开 hero.recruit.enabled
        if (field.path === 'hero.fragRecruit') {
          setByPath(config, 'hero.fragRecruit', true)
        } else {
          setByPath(config, 'hero.recruit.enabled', true)
        }
      } else if (path === '@guildAid' || path === '@guildHelpActive') {
        const aidField = FIELD_BY_PATH.get('@guildAid')
        if (aidField) satisfyPrerequisites(aidField, config, catalogOptions, visited)
        if (field.path.startsWith('guild.ask')) {
          setByPath(config, 'guild.ask', true)
        } else {
          setByPath(config, 'guild.help', true)
        }
      } else if (
        path === '@cargoAvoid0' ||
        path === '@cargoAvoid1' ||
        path === '@cargoAvoid2'
      ) {
        const idx = path.slice(-1)
        setByPath(config, `world.treasureLoot.fleets.${idx}.avoidGuild`, 1)
      }
      continue
    }

    const prereqField = FIELD_BY_PATH.get(path)
    if (prereqField) {
      satisfyPrerequisites(prereqField, config, catalogOptions, visited)
    }

    if (expectedValues && expectedValues.length > 0) {
      if (!invert) {
        const candidate = coerceExpectedCandidate(prereqField, expectedValues[0], catalogOptions)
        const cur = getByPath(config, path)
        if (Array.isArray(cur) || Array.isArray(prereqField?.default)) {
          const arr = Array.isArray(cur) ? [...cur] : []
          if (!arr.some((x) => String(x) === String(candidate))) {
            arr.push(candidate)
          }
          setByPath(config, path, arr)
        } else {
          setByPath(config, path, candidate)
        }
      } else {
        const cur = getByPath(config, path)
        if (Array.isArray(cur)) {
          setByPath(
            config,
            path,
            cur.filter((x) => !expectedValues.includes(String(x)))
          )
        }
      }
    } else if (invert) {
      const cur = getByPath(config, path)
      setByPath(config, path, Array.isArray(cur) ? [] : false)
    } else {
      const cur = getByPath(config, path)
      if (Array.isArray(cur) || Array.isArray(prereqField?.default)) {
        const optList = prereqField?.options ? catalogOptions[prereqField.options] || [] : []
        const firstVal = optList[0]?.value ?? '1'
        setByPath(config, path, [firstVal])
      } else {
        setByPath(config, path, true)
      }
    }
  }
}

function normalizeSearchText(raw: string): string {
  return raw
    .normalize('NFKC')
    .toLocaleLowerCase()
    .replace(/\s+/g, ' ')
    .trim()
}

export function normalizeSearchQuery(raw: string): string {
  return normalizeSearchText(raw.slice(0, 100))
}

export function searchSchemaFields(
  query: string,
  config: Record<string, any>,
  catalogOptions: Record<string, CatalogOptionItem[]> = DEFAULT_SEED_CATALOG.options
): SearchHit[] {
  const normalized = normalizeSearchQuery(query)
  if (!normalized) return []
  const tokens = normalized.split(' ').filter(Boolean)
  if (tokens.length === 0) return []

  const hits: SearchHit[] = []
  for (const field of VISIBLE_SCHEMA_FIELDS) {
    const aliasText = field.path === 'guild.meritNickname' ? '帮助谁' : ''
    const titleHay = normalizeSearchText(
      `${field.label} ${field.companionLabel || ''} ${aliasText}`
    )
    const dynamicOptsText =
      Array.isArray(field.staticOptions) && field.staticOptions.length > 0
        ? field.staticOptions.map((o) => o.label).join(' ')
        : field.options && catalogOptions[field.options]
          ? catalogOptions[field.options].map((o) => o.label).join(' ')
          : ''
    const fullHay = normalizeSearchText(
      `${field.search?.text || ''} ${titleHay} ${field.tab} ${
        TAB_LABEL_BY_KEY.get(field.tab) || ''
      } ${field.section} ${field.collapseGroup || ''} ${field.tooltip || ''} ${
        field.hint || ''
      } ${field.path} ${dynamicOptsText}`
    )

    if (!tokens.every((tok) => fullHay.includes(tok))) {
      continue
    }

    const titleMatched = tokens.every((tok) => titleHay.includes(tok))
    const visibleNow = isFieldVisible(field, config)
    const unmet = visibleNow ? [] : getUnmetPrerequisites(field, config)
    const tabLabel = TAB_LABEL_BY_KEY.get(field.tab) || field.tab
    const breadcrumb = field.search?.breadcrumb || `${tabLabel} › ${field.section}`

    hits.push({
      field,
      tabKey: field.tab,
      tabLabel,
      sectionLabel: field.section,
      breadcrumb,
      visibleNow,
      unmet,
      titleMatched,
    })
  }

  hits.sort((a, b) => {
    if (a.titleMatched !== b.titleMatched) {
      return a.titleMatched ? -1 : 1
    }
    return a.field.ordinal - b.field.ordinal
  })

  return hits
}

/* --- 52 条旧键通配符迁移与前端草稿形态归一化 --- */

const SIMPLE_RENAME_OP = '优先保留当前字段，缺失时迁移旧值'
const HERO_ATTR_MAP: Record<string, number> = {
  intimidation: 42,
  suppression: 43,
  attack: 5,
  skillPower: 6,
  hp: 4,
  attackSpeed: 10,
  armorPenetration: 16,
  resistancePenetration: 18,
  arenaDamageUp: 31,
  arenaDamageDown: 32,
  fixedDamageUp: 33,
  fixedDamageDown: 34,
  highDamageDefense: 35,
  lowDamageBoost: 36,
  attackBreak: 37,
  skillPowerBreak: 38,
  armorBoost: 40,
  resistanceBoost: 41,
}
const HERO_LEVEL_MAP: Record<string, number> = {
  BLUE_5: 1,
  PURPLE_4: 2,
  PURPLE_5: 3,
  ORANGE_3: 4,
  ORANGE_4: 5,
  ORANGE_5: 6,
  RED_1: 7,
  RED_2: 8,
  RED_3: 9,
  RED_4: 10,
}
const HERO_BAG_MAP: Record<string, string> = {
  WHITE: '普通补给材料',
  GREEN: '优秀补给材料',
  BLUE: '稀有补给材料',
  PURPLE: '史诗补给材料',
  ORANGE: '传说补给材料',
}
const GUILD_NAME_MAP: Record<string, number> = {
  太阳岛: 1,
  雄水城: 1,
  铁锈湾: 2,
  峰水城: 2,
  水之都: 3,
  望水城: 3,
  风栖港: 4,
  沧水城: 4,
  阔水城: 5,
  浪水城: 6,
  凌水城: 7,
  天水城: 8,
}

function hasExactParts(root: any, parts: string[]): boolean {
  let cur = root
  for (const p of parts) {
    if (cur != null && typeof cur === 'object' && p in cur) {
      cur = cur[p]
    } else {
      return false
    }
  }
  return cur !== undefined
}

function expandWildcardMatches(
  root: any,
  patternParts: string[]
): Array<{ concrete: string[]; value: any }> {
  const out: Array<{ concrete: string[]; value: any }> = []
  function walk(node: any, idx: number, concrete: string[]) {
    if (idx === patternParts.length) {
      out.push({ concrete, value: node })
      return
    }
    const tok = patternParts[idx]
    if (tok === '*') {
      if (Array.isArray(node)) {
        for (let i = 0; i < node.length; i++) {
          walk(node[i], idx + 1, [...concrete, String(i)])
        }
      }
    } else if (node != null && typeof node === 'object' && tok in node) {
      walk(node[tok], idx + 1, [...concrete, tok])
    }
  }
  walk(root, 0, [])
  return out
}

const MIGRATION_MAPPINGS = ((rawMigrations as any).mappings || []) as Array<Record<string, any>>
const DEPRECATED_PATHS_TO_DELETE: readonly string[] = MIGRATION_MAPPINGS.filter(
  (m) => Array.isArray(m.from) && Array.isArray(m.to) && m.to.length === 0
).flatMap((m) => (m.from as unknown[]).map((p) => String(p)))

function deleteWildcardParts(root: any, parts: string[]): void {
  if (parts.length === 0 || root == null || typeof root !== 'object') return
  const [head, ...tail] = parts
  if (head === '*') {
    if (Array.isArray(root)) {
      for (const elem of root) deleteWildcardParts(elem, tail)
    }
    return
  }
  if (tail.length === 0) {
    if (!Array.isArray(root)) delete root[head]
    return
  }
  if (Array.isArray(root) && /^\d+$/.test(head)) {
    const idx = Number(head)
    if (idx < root.length) deleteWildcardParts(root[idx], tail)
    return
  }
  if (head in root) deleteWildcardParts(root[head], tail)
}

function mergeWithDefaults(defNode: any, userNode: any): any {
  if (userNode === undefined) return deepClone(defNode)
  if (userNode === null) return null
  if (defNode != null && typeof defNode === 'object' && !Array.isArray(defNode)) {
    if (typeof userNode !== 'object' || Array.isArray(userNode)) return deepClone(defNode)
    const out: Record<string, any> = {}
    for (const [k, dv] of Object.entries(defNode)) {
      out[k] = k in userNode ? mergeWithDefaults(dv, userNode[k]) : deepClone(dv)
    }
    for (const [ek, ev] of Object.entries(userNode)) {
      if (!(ek in out)) out[ek] = deepClone(ev)
    }
    return out
  }
  if (
    Array.isArray(defNode) &&
    defNode.length === 3 &&
    typeof defNode[0] === 'object' &&
    defNode[0] !== null &&
    !('itemId' in defNode[0])
  ) {
    if (!Array.isArray(userNode)) return deepClone(defNode)
    return defNode.map((defElem, idx) =>
      idx < userNode.length && typeof userNode[idx] === 'object' && userNode[idx] !== null
        ? mergeWithDefaults(defElem, userNode[idx])
        : deepClone(defElem)
    )
  }
  return deepClone(userNode)
}

export function migrateAndNormalizeDraftConfig(
  rawInput: Record<string, any>,
  catalog: CatalogPayload = DEFAULT_SEED_CATALOG
): Record<string, any> {
  const data = deepClone(rawInput || {})
  delete data.engine_binding
  delete data.engineBinding

  for (const modPath of [
    'battle.stage',
    'battle.arena',
    'world.chipMine',
    'world.radar',
    'world.resField',
    'world.worldBoss',
    'world.cityWar',
  ]) {
    const val = getByPathDirect(data, modPath)
    if (typeof val === 'boolean') {
      setByPathDirect(
        data,
        modPath,
        modPath === 'battle.arena' ? { enabled: val, challenge: val } : { enabled: val }
      )
    }
  }

  if (data.guild && typeof data.guild.continueHelp === 'object' && data.guild.continueHelp !== null) {
    const legacy = data.guild.continueHelp
    const methodMap: Record<string, string> = {
      levelDesc: 'level',
      requestOrder: 'list',
      stockDesc: 'stock',
    }
    data.guild.continueHelp = Boolean(legacy.enabled)
    const m = legacy.method || legacy.mode
    if (data.guild.continueHelpMode === undefined && typeof m === 'string') {
      data.guild.continueHelpMode = methodMap[m] || m
    }
    const pairs: Array<[string, string]> = [
      ['items', 'continueHelpItems'],
      ['blockedItems', 'continueHelpBlockedItems'],
      ['skipCrops', 'continueHelpSkipCrops'],
      ['skipMetal', 'continueHelpSkipMetal'],
      ['time', 'continueHelpTime'],
      ['nicknameKeywords', 'continueHelpNicknameKeywords'],
      ['minStock', 'continueHelpMinStock'],
    ]
    for (const [ok, nk] of pairs) {
      if (data.guild[nk] === undefined && ok in legacy) {
        data.guild[nk] = deepClone(legacy[ok])
      }
    }
  }

  for (const m of MIGRATION_MAPPINGS) {
    if (m.operation !== SIMPLE_RENAME_OP) continue
    if (!Array.isArray(m.from) || !Array.isArray(m.to) || m.from.length !== 1 || m.to.length !== 1)
      continue
    const srcParts = String(m.from[0]).split('.')
    const dstParts = String(m.to[0]).split('.')
    for (const hit of expandWildcardMatches(data, srcParts)) {
      const wildVals = srcParts
        .map((tok, i) => (tok === '*' ? hit.concrete[i] : null))
        .filter((v): v is string => v !== null)
      let wIdx = 0
      const dstConcrete = dstParts.map((tok) => (tok === '*' ? wildVals[wIdx++] ?? '0' : tok))
      if (!hasExactParts(data, dstConcrete)) {
        setByPathDirect(data, dstConcrete.join('.'), deepClone(hit.value))
      }
    }
    deleteWildcardParts(data, srcParts)
  }

  if (data.guild?.aidMode === 'triple') data.guild.aidMode = 'three'
  if (data.guild?.merchant && 'fallbackJoin' in data.guild.merchant) {
    const fb = data.guild.merchant.fallbackJoin
    delete data.guild.merchant.fallbackJoin
    if (data.guild.merchant.boardingMode === undefined) {
      data.guild.merchant.boardingMode =
        fb === true || fb === 1 || fb === 'true' ? 'fallback' : 'red_first'
    }
  }

  if (data.welfare && typeof data.welfare.luckyFlip === 'object' && data.welfare.luckyFlip !== null) {
    const lf = data.welfare.luckyFlip
    delete data.welfare.luckyFlip
    if (!data.welfare.uniqueLottery || typeof data.welfare.uniqueLottery !== 'object') {
      data.welfare.uniqueLottery = {}
    }
    const ul = data.welfare.uniqueLottery
    for (const k of ['enabled', 'buyTickets', 'keepTickets']) {
      if (ul[k] === undefined && k in lf) ul[k] = lf[k]
    }
    if (ul.prize === undefined && 'draw' in lf) ul.prize = lf.draw
    if (ul.reward === undefined && 'prize' in lf) ul.reward = lf.prize
  }

  if (data.island?.pet && data.island.pet.levelUpTargets === undefined && typeof data.island.pet.levelUpTargetLevel === 'number') {
    const lv = Math.trunc(data.island.pet.levelUpTargetLevel)
    data.island.pet.levelUpTargets = [lv, lv, lv]
  }

  if (data.island?.farm) {
    const ap = data.island.farm.autoPlant
    const mp = data.island.farm.plant
    delete data.island.farm.autoPlant
    delete data.island.farm.plant
    delete data.island.farm.speedUp
    delete data.island.farm.speedUpThreshold
    if (data.island.farm.plantingEnabled === undefined && (ap === true || mp === true)) {
      data.island.farm.plantingEnabled = true
      if (data.island.farm.harvest === undefined) {
        data.island.farm.harvest = true
      }
    }
    if (data.island.farm.plantMode === undefined) {
      if (ap === true) data.island.farm.plantMode = 'automatic'
      else if (mp === true) data.island.farm.plantMode = 'custom'
    }
  }

  if (data.world?.treasureLoot && Array.isArray(data.world.treasureLoot.hours)) {
    const topHours = data.world.treasureLoot.hours
    delete data.world.treasureLoot.hours
    if (!Array.isArray(data.world.treasureLoot.fleets)) {
      data.world.treasureLoot.fleets = [{}, {}, {}]
    }
    for (let i = 0; i < 3; i++) {
      data.world.treasureLoot.fleets[i] = data.world.treasureLoot.fleets[i] || {}
      if (data.world.treasureLoot.fleets[i].hours === undefined) {
        data.world.treasureLoot.fleets[i].hours = deepClone(topHours)
      }
    }
  }

  if (data.world?.fleet) {
    const kw = data.world.fleet.chaseKeywords
    const cg = data.world.fleet.chaseGuilds
    delete data.world.fleet.chaseKeywords
    delete data.world.fleet.chaseGuilds
    const mappedGuilds = Array.isArray(cg)
      ? Array.from(
          new Set(
            cg
              .map((g: any) => (typeof g === 'string' && g in GUILD_NAME_MAP ? GUILD_NAME_MAP[g] : Number(g)))
              .filter((n: number) => Number.isFinite(n))
          )
        )
      : undefined
    for (const target of [
      'battle.arena',
      'world.chipMine.fleets.0',
      'world.chipMine.fleets.1',
      'world.chipMine.fleets.2',
    ]) {
      if (kw !== undefined && getByPathDirect(data, `${target}.chaseKeywords`) === undefined) {
        setByPathDirect(data, `${target}.chaseKeywords`, kw)
      }
      if (mappedGuilds !== undefined && getByPathDirect(data, `${target}.chaseGuilds`) === undefined) {
        setByPathDirect(data, `${target}.chaseGuilds`, [...mappedGuilds])
      }
    }
  }

  if (data.activity) {
    const ext = data.activity.extremeTrial
    delete data.activity.extremeTrial
    if (ext || data.activity.ultraTrial?.autoClaim !== undefined) {
      data.activity.ultraTrial = data.activity.ultraTrial || {}
      const ut = data.activity.ultraTrial
      if (ext && typeof ext === 'object') {
        for (const k of ['enabled', 'autoChallenge', 'retryCount']) {
          if (ut[k] === undefined && k in ext) ut[k] = ext[k]
        }
      }
      const utClaim = ut.autoClaim
      delete ut.autoClaim
      if (ut.autoReward === undefined) {
        if (utClaim !== undefined) ut.autoReward = Boolean(utClaim)
        else if (ext?.autoClaim !== undefined) ut.autoReward = Boolean(ext.autoClaim)
      }
    }
    const utManual = data.activity.ultraTrial?.manual
    if (
      utManual &&
      typeof utManual === 'object' &&
      utManual.difficulties === undefined &&
      Array.isArray(utManual.affixIds) &&
      utManual.affixIds.length > 0
    ) {
      const rawDiff = String(utManual.difficulty ?? 0)
      const diffKey = rawDiff === '0' || rawDiff === '1' || rawDiff === '2' ? rawDiff : '0'
      utManual.difficulties = {
        '0': {
          affixIds: diffKey === '0' ? deepClone(utManual.affixIds) : [],
          incremental: false,
          affixPriority: [],
        },
        '1': {
          affixIds: diffKey === '1' ? deepClone(utManual.affixIds) : [],
          incremental: false,
          affixPriority: [],
        },
        '2': {
          affixIds: diffKey === '2' ? deepClone(utManual.affixIds) : [],
          incremental: false,
          affixPriority: [],
        },
      }
    }
  }

  if (Array.isArray(data.island?.resident?.blockedMaterials)) {
    data.island.resident.blockedMaterials = Array.from(
      new Set(
        data.island.resident.blockedMaterials.map((x: any) =>
          x === '养颜胶囊' ? '藻泥胶原面膜' : x
        )
      )
    )
  }

  if (Array.isArray(data.hero?.appointPriority)) {
    const ap = [...data.hero.appointPriority]
    const legacySix = new Set(['production', 'training', 'trade', 'farming', 'pet', 'equipment'])
    if (
      !ap.includes('building') &&
      ap.length === 6 &&
      ap.every((item) => legacySix.has(String(item))) &&
      new Set(ap.map(String)).size === 6
    ) {
      ap.splice(3, 0, 'building')
      data.hero.appointPriority = ap
    }
  }

  if (Array.isArray(data.island?.factory?.disabledFactories)) {
    const labelToVal = new Map<string, string>()
    for (const opt of catalog.options.factoryTypes || []) {
      labelToVal.set(String(opt.label), String(opt.value))
    }
    data.island.factory.disabledFactories = Array.from(
      new Set(
        data.island.factory.disabledFactories.map((item: any) => {
          const s = String(item)
          if (s === '选种厂' || s.startsWith('选种厂（')) return '种子厂'
          return labelToVal.get(s) || s
        })
      )
    )
  }

  if (Array.isArray(data.island?.building?.disabledBuildings)) {
    const bAliasMap = new Map<string, string>()
    for (const opt of (catalog.options.buildingTypes || []) as Array<
      CatalogOptionItem & { buildTypes?: unknown[] }
    >) {
      const valStr = String(opt.value)
      bAliasMap.set(valStr, valStr)
      if (opt.label !== undefined) bAliasMap.set(String(opt.label), valStr)
      for (const bt of opt.buildTypes || []) {
        bAliasMap.set(String(bt), valStr)
      }
    }
    data.island.building.disabledBuildings = Array.from(
      new Set(data.island.building.disabledBuildings.map((x: any) => bAliasMap.get(String(x)) || String(x)))
    )
  }

  if (data.hero?.supply) {
    const sup = data.hero.supply
    if (Array.isArray(sup.production?.bags)) {
      sup.production.bags = Array.from(
        new Set(sup.production.bags.map((b: any) => HERO_BAG_MAP[String(b)] || b))
      )
    }
    if (sup.production?.reserves && typeof sup.production.reserves === 'object' && !Array.isArray(sup.production.reserves)) {
      const mappedRes: Record<string, any> = {}
      for (const [rk, rv] of Object.entries(sup.production.reserves)) {
        mappedRes[HERO_BAG_MAP[String(rk)] || String(rk)] = rv
      }
      sup.production.reserves = mappedRes
    }
    if (sup.puzzle) {
      for (const lk of ['minLevel', 'minimumLevel', 'targetLevel', 'retainMinLevel', 'retainMaxLevel']) {
        if (typeof sup.puzzle[lk] === 'string' && sup.puzzle[lk] in HERO_LEVEL_MAP) {
          sup.puzzle[lk] = HERO_LEVEL_MAP[sup.puzzle[lk]]
        }
      }
      if (Array.isArray(sup.puzzle.excludedAttributes)) {
        sup.puzzle.excludedAttributes = Array.from(
          new Set(
            sup.puzzle.excludedAttributes.map((a: any) =>
              typeof a === 'string' && a in HERO_ATTR_MAP ? HERO_ATTR_MAP[a] : a
            )
          )
        )
      }
      if (Array.isArray(sup.puzzle.heroes)) {
        const normHeroes: Array<Record<string, any>> = []
        const seenHeroIds = new Set<string>()
        for (const h of sup.puzzle.heroes) {
          if (!h || typeof h !== 'object') continue
          const hid = String(h.heroId ?? '').trim()
          if (!hid || seenHeroIds.has(hid)) continue
          seenHeroIds.add(hid)
          const mappedAttrs: number[] = []
          const seenAttr = new Set<number>()
          for (const a of Array.isArray(h.attributes) ? h.attributes : []) {
            let num: number | null = null
            if (typeof a === 'string' && a in HERO_ATTR_MAP) {
              num = HERO_ATTR_MAP[a]
            } else if (typeof a === 'number' && Number.isFinite(a)) {
              num = Math.trunc(a)
            } else if (typeof a === 'string' && /^\d+$/.test(a)) {
              num = Number(a)
            }
            if (num !== null && !seenAttr.has(num)) {
              seenAttr.add(num)
              mappedAttrs.push(num)
            }
          }
          const attrStrSet = new Set(mappedAttrs.map(String))
          const rawThresh = h.thresholds && typeof h.thresholds === 'object' ? h.thresholds : {}
          const mappedThresh: Record<string, any> = {}
          for (const [tk, tv] of Object.entries(rawThresh)) {
            const normTk = tk in HERO_ATTR_MAP ? String(HERO_ATTR_MAP[tk]) : String(tk)
            if (attrStrSet.has(normTk)) {
              mappedThresh[normTk] = tv
            }
          }
          normHeroes.push({
            heroId: hid,
            attributes: mappedAttrs,
            thresholds: mappedThresh,
          })
        }
        sup.puzzle.heroes = normHeroes
      }
    }
  }

  for (const guildListPattern of [
    'battle.arena.chaseGuilds',
    'world.chipMine.fleets.*.chaseGuilds',
    'world.pirate.targetGuilds',
  ]) {
    for (const hit of expandWildcardMatches(data, guildListPattern.split('.'))) {
      if (Array.isArray(hit.value)) {
        setByPathDirect(
          data,
          hit.concrete.join('.'),
          Array.from(
            new Set(
              hit.value.map((x: any) =>
                typeof x === 'string' && x in GUILD_NAME_MAP ? GUILD_NAME_MAP[x] : x
              )
            )
          )
        )
      }
    }
  }
  for (const hit of expandWildcardMatches(data, 'world.treasureLoot.fleets.*.avoidGuild'.split('.'))) {
    if (typeof hit.value === 'string' && hit.value in GUILD_NAME_MAP) {
      setByPathDirect(data, hit.concrete.join('.'), GUILD_NAME_MAP[hit.value])
    }
  }

  for (const field of ALL_SCHEMA_FIELDS) {
    if (field.kind !== 'timeRange') continue
    const fParts = field.path.split('.')
    if (!hasExactParts(data, fParts)) continue
    const trVal = getByPathDirect(data, field.path)
    if (Array.isArray(trVal) && trVal.length === 2) {
      setByPathDirect(data, field.path, { start: String(trVal[0]), end: String(trVal[1]) })
    } else if (trVal && typeof trVal === 'object' && ('startTime' in trVal || 'endTime' in trVal)) {
      setByPathDirect(data, field.path, {
        start: String(trVal.start ?? trVal.startTime ?? '00:00'),
        end: String(trVal.end ?? trVal.endTime ?? '00:00'),
      })
    }
  }

  for (const depPattern of DEPRECATED_PATHS_TO_DELETE) {
    deleteWildcardParts(data, depPattern.split('.'))
  }

  const mergedRaw = mergeWithDefaults(SCHEMA_DEFAULTS, data) as Record<string, any>
  // 仅保留默认树已知的顶层命名空间，剔除根级未知残留键（与后端 normalizer.py 一致）
  const merged: Record<string, any> = {}
  for (const key of Object.keys(SCHEMA_DEFAULTS)) {
    if (key in mergedRaw) merged[key] = mergedRaw[key]
  }

  // 规则 3：英雄委任优先级仅保留已知项、保序去重并补齐剩余默认项（与后端 sync.py 一致）
  const defaultAppointPriority: unknown[] = Array.isArray(SCHEMA_DEFAULTS.hero?.appointPriority)
    ? SCHEMA_DEFAULTS.hero.appointPriority
    : []
  if (defaultAppointPriority.length > 0 && Array.isArray(merged.hero?.appointPriority)) {
    const validSet = new Set(defaultAppointPriority)
    const validAp: unknown[] = []
    for (const item of merged.hero.appointPriority) {
      if (validSet.has(item) && !validAp.includes(item)) {
        validAp.push(item)
      }
    }
    for (const item of defaultAppointPriority) {
      if (!validAp.includes(item)) {
        validAp.push(item)
      }
    }
    merged.hero.appointPriority = validAp
  }

  // 规则 4：城战舰队指令结构存在时，将 null 城市列表与跟随玩家名归一为空容器/空串（与后端 sync.py 一致）
  const cwFleets = merged.world?.cityWar?.fleets
  if (Array.isArray(cwFleets)) {
    for (const fleet of cwFleets) {
      if (fleet && typeof fleet === 'object' && Array.isArray(fleet.orders)) {
        for (const order of fleet.orders) {
          if (order && typeof order === 'object') {
            if (order.cityIds == null) order.cityIds = []
            if (order.excludeCityIds == null) order.excludeCityIds = []
            if (order.followPlayer == null) order.followPlayer = ''
          }
        }
      }
    }
  }

  // 声明式锁定字段强兜底（如原子工厂闭环下永久锁定开启的 gain / produce）
  for (const field of ALL_SCHEMA_FIELDS) {
    if (field.locked && field.lockedValue !== undefined && !field.path.startsWith('@')) {
      setByPathDirect(merged, field.path, field.lockedValue)
    }
  }

  // 基地「农田」自动收割与开启种植已绑定为原子独立循环，草稿归一化时保持双开关严格联动：
  // 仅提供其一时以提供项为准；双边同时提供且不一致时取两者逻辑与（兼容历史 harvest=true, plantingEnabled=false 默认未开种植的配置）。
  if (merged.island?.farm) {
    const rawFarm = data.island?.farm
    const hasHarvest = rawFarm !== undefined && rawFarm !== null && 'harvest' in rawFarm
    const hasPlanting = rawFarm !== undefined && rawFarm !== null && 'plantingEnabled' in rawFarm
    let linkedFarmSwitch: boolean
    if (hasHarvest && !hasPlanting) {
      linkedFarmSwitch = Boolean(rawFarm.harvest)
    } else if (hasPlanting && !hasHarvest) {
      linkedFarmSwitch = Boolean(rawFarm.plantingEnabled)
    } else if (hasHarvest && hasPlanting) {
      linkedFarmSwitch = Boolean(rawFarm.harvest) && Boolean(rawFarm.plantingEnabled)
    } else {
      linkedFarmSwitch =
        Boolean(merged.island.farm.harvest) && Boolean(merged.island.farm.plantingEnabled)
    }
    merged.island.farm.harvest = linkedFarmSwitch
    merged.island.farm.plantingEnabled = linkedFarmSwitch
  }

  // 同步工厂与农田需求优先级（空数组 [] 显式保留，不回填默认 12 项）
  const hasFac = Array.isArray(data.island?.factory?.demandPriority)
  const hasFarm = Array.isArray(data.island?.farm?.demandPriority)
  const chosenPriority: string[] = hasFac
    ? data.island.factory.demandPriority
    : hasFarm
      ? data.island.farm.demandPriority
      : merged.island.factory.demandPriority
  const knownSources = new Set(
    (catalog.options.demandSources || []).map((o) => String(o.value))
  )
  const cleanPriority = Array.from(
    new Set(chosenPriority.map(String).filter((s) => knownSources.has(s)))
  )
  merged.island.factory.demandPriority = [...cleanPriority]
  merged.island.farm.demandPriority = [...cleanPriority]
  pruneDemandSpeedUpCompanions(merged, cleanPriority)

  // 上层 basic.taskPriorities 规范化与双边冲突静默对齐（上层非空时以上层为准，缺省/空对象时若改了 demandPriority 则同步上层）
  const normalizedTp = normalizeTaskPrioritiesObject(data.basic?.taskPriorities)
  if (Object.keys(normalizedTp).length > 0) {
    const alignedDp = syncDemandPriorityFromTaskPriorities(cleanPriority, normalizedTp)
    merged.basic.taskPriorities = normalizedTp
    merged.island.factory.demandPriority = [...alignedDp]
    merged.island.farm.demandPriority = [...alignedDp]
    pruneDemandSpeedUpCompanions(merged, alignedDp)
  } else if (hasFac || hasFarm) {
    merged.basic.taskPriorities = syncTaskPrioritiesFromDemandPriority({}, cleanPriority, null)
  } else {
    merged.basic.taskPriorities = {}
  }

  return merged
}

/* --- 1440 位分钟级托管时间窗掩码编解码（支持三态小时格且不破坏相邻小时分钟边界） --- */

const HOSTING_SEG_RE = /^(\d{2}):(\d{2})-(\d{2}):(\d{2})$/

export function parseHostingTimeMask(raw: string): { valid: boolean; mask: boolean[]; error?: string } {
  if (raw === '') {
    return { valid: true, mask: Array(1440).fill(true) }
  }
  const trimmed = String(raw ?? '').trim()
  if (!trimmed) {
    return { valid: false, mask: Array(1440).fill(false), error: '时间段格式无效' }
  }
  const segs = trimmed.split(',').map((s) => s.trim())
  const mask = Array<boolean>(1440).fill(false)

  for (const seg of segs) {
    const m = seg.match(HOSTING_SEG_RE)
    if (!m) {
      return { valid: false, mask, error: `时间段格式须为 HH:mm-HH:mm：${seg}` }
    }
    const sh = Number(m[1])
    const sm = Number(m[2])
    const eh = Number(m[3])
    const em = Number(m[4])
    if (sh < 0 || sh > 23 || sm < 0 || sm > 59) {
      return { valid: false, mask, error: `开始时刻越界：${seg}` }
    }
    if (!((eh >= 0 && eh <= 23 && em >= 0 && em <= 59) || (eh === 24 && em === 0))) {
      return { valid: false, mask, error: `结束时刻越界：${seg}` }
    }
    const sMin = sh * 60 + sm
    const eMin = eh * 60 + em
    if (sMin === eMin) {
      return { valid: false, mask, error: `开始与结束时刻不可相等：${seg}` }
    }
    if (sMin < eMin) {
      for (let i = sMin; i < eMin; i++) mask[i] = true
    } else {
      for (let i = sMin; i < 1440; i++) mask[i] = true
      for (let i = 0; i < eMin; i++) mask[i] = true
    }
  }

  if (!mask.some(Boolean)) {
    return { valid: false, mask, error: '至少需保留 1 分钟托管时段，不可全空' }
  }
  return { valid: true, mask }
}

export function getHourCellTriState(mask: boolean[], hour: number): HourCellTriState {
  const start = hour * 60
  let active = 0
  for (let i = start; i < start + 60; i++) {
    if (mask[i]) active++
  }
  if (active === 60) return 'full'
  if (active === 0) return 'empty'
  return 'partial'
}

export function toggleHourInMask(mask: boolean[], hour: number): boolean[] {
  const next = [...mask]
  const state = getHourCellTriState(next, hour)
  const fill = state !== 'full'
  const start = hour * 60
  for (let i = start; i < start + 60; i++) {
    next[i] = fill
  }
  return next
}

export function serializeHostingTimeMask(mask: boolean[]): string | null {
  const activeCount = mask.reduce((acc, b) => acc + (b ? 1 : 0), 0)
  if (activeCount <= 0) return null
  if (activeCount >= 1440) return ''

  const ranges: Array<[number, number]> = []
  let i = 0
  while (i < 1440) {
    if (!mask[i]) {
      i++
      continue
    }
    const start = i
    while (i < 1440 && mask[i]) i++
    ranges.push([start, i])
  }

  if (ranges.length >= 2 && ranges[0][0] === 0 && ranges[ranges.length - 1][1] === 1440) {
    const head = ranges.shift()!
    ranges[ranges.length - 1][1] = head[1]
  }

  const fmt = (total: number) =>
    `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`
  return ranges.map(([s, e]) => `${fmt(s)}-${fmt(e)}`).join(',')
}
