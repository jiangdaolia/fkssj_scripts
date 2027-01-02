import rawCapabilities from '@assets/capabilities.json'
import type { CapabilityStatus, EngineType } from '../types/console'
import type {
  AccountCapabilitiesPayload,
  SchemaGroup,
  SchemaTab,
  SectionCapabilityProgress,
  TabCapabilityAggregateStatus,
  TabCapabilitySummary,
} from '../types/desiredConfig'
import type { WorldSectionDefinition } from '../types/logDrawer'
import { readLocalStorageItem, writeLocalStorageItem } from '../utils/shared'
import { SCHEMA_TABS } from './schemaEngine'

interface ZeroDiamondRedlineSpec {
  exactPaths: readonly string[]
  suffixes: readonly string[]
  substrings: readonly string[]
  caseInsensitiveSubstrings: readonly string[]
}

interface CapabilitiesAssetSchema {
  schemaVersion: number
  sections: Record<string, string>
  demandSources: Record<string, string>
  logCards: Record<string, string>
  cardAliases: Record<string, readonly string[]>
  aliasToCanonical: Record<string, string>
  compositeSections: Record<string, readonly string[]>
  compositeLogCards: Record<string, readonly string[]>
  defaultLogCardOrder: readonly string[]
  cardShortLabels: Record<string, string>
  logCardDisplayAliases: Record<string, string>
  excludedLegacyCardNames: readonly string[]
  worldSections: readonly WorldSectionDefinition[]
  demandSourceLabels: Record<string, string>
  taskToLogCard: Record<string, string>
  taskPrefixToLogCard: Record<string, string>
  zeroDiamondRedline: ZeroDiamondRedlineSpec
}

const CAPABILITIES_ASSET = rawCapabilities as CapabilitiesAssetSchema
const SECTION_TO_MODULE: Record<string, string> = CAPABILITIES_ASSET.sections
const DEMAND_TO_MODULE: Record<string, string> = CAPABILITIES_ASSET.demandSources
const LOG_CARD_TO_MODULE: Record<string, string> = CAPABILITIES_ASSET.logCards
const CARD_ALIASES: Record<string, readonly string[]> = CAPABILITIES_ASSET.cardAliases
const ALIAS_TO_CANONICAL: Record<string, string> = CAPABILITIES_ASSET.aliasToCanonical
const COMPOSITE_SECTION_MODULES: Record<string, readonly string[]> =
  CAPABILITIES_ASSET.compositeSections
const COMPOSITE_LOG_CARD_MODULES: Record<string, readonly string[]> =
  CAPABILITIES_ASSET.compositeLogCards

export const DEFAULT_LOG_CARD_MODULES: readonly string[] = CAPABILITIES_ASSET.defaultLogCardOrder
export const CAPSULE_SHORT_LABELS: Readonly<Record<string, string>> =
  CAPABILITIES_ASSET.cardShortLabels
export const LOG_CARD_DISPLAY_ALIASES: Readonly<Record<string, string>> =
  CAPABILITIES_ASSET.logCardDisplayAliases
export const EXCLUDED_LEGACY_CARD_NAMES: ReadonlySet<string> = new Set(
  CAPABILITIES_ASSET.excludedLegacyCardNames
)
export const WORLD_SECTION_DEFINITIONS: readonly WorldSectionDefinition[] =
  CAPABILITIES_ASSET.worldSections
export const DEMAND_SOURCE_LABELS: Readonly<Record<string, string>> =
  CAPABILITIES_ASSET.demandSourceLabels
export const TASK_TO_LOG_CARD: Readonly<Record<string, string>> = CAPABILITIES_ASSET.taskToLogCard
export const TASK_PREFIX_TO_LOG_CARD: ReadonlyArray<readonly [string, string]> = Object.entries(
  CAPABILITIES_ASSET.taskPrefixToLogCard
).sort((a, b) => b[0].length - a[0].length || a[0].localeCompare(b[0]))

const ZERO_DIAMOND_REDLINE_EXACT_PATHS = new Set<string>(
  CAPABILITIES_ASSET.zeroDiamondRedline.exactPaths
)
const ZERO_DIAMOND_REDLINE_SUFFIXES: readonly string[] =
  CAPABILITIES_ASSET.zeroDiamondRedline.suffixes
const ZERO_DIAMOND_REDLINE_SUBSTRINGS: readonly string[] =
  CAPABILITIES_ASSET.zeroDiamondRedline.substrings
const ZERO_DIAMOND_REDLINE_CI_SUBSTRINGS: readonly string[] =
  CAPABILITIES_ASSET.zeroDiamondRedline.caseInsensitiveSubstrings.map((s) => s.toLowerCase())

const ALL_MODULE_IDS: readonly string[] = Array.from(
  new Set<string>([
    ...Object.values(SECTION_TO_MODULE),
    ...Object.values(DEMAND_TO_MODULE),
    ...Object.values(LOG_CARD_TO_MODULE),
    ...Object.values(COMPOSITE_SECTION_MODULES).flat(),
    ...Object.values(COMPOSITE_LOG_CARD_MODULES).flat(),
  ])
).sort()

const SCHEMA_GROUP_BY_SEC_KEY = new Map<string, SchemaGroup>()
for (const tab of SCHEMA_TABS) {
  for (const grp of tab.groups) {
    SCHEMA_GROUP_BY_SEC_KEY.set(`${tab.key}:${grp.label}`, grp)
  }
}

const MODULE_TO_SECTIONS = new Map<string, string[]>()
for (const [secKey, modId] of Object.entries(SECTION_TO_MODULE)) {
  const bucket = MODULE_TO_SECTIONS.get(modId) ?? []
  if (!bucket.includes(secKey)) bucket.push(secKey)
  MODULE_TO_SECTIONS.set(modId, bucket)
}
for (const [secKey, mods] of Object.entries(COMPOSITE_SECTION_MODULES)) {
  for (const modId of mods) {
    const bucket = MODULE_TO_SECTIONS.get(modId) ?? []
    if (!bucket.includes(secKey)) bucket.push(secKey)
    MODULE_TO_SECTIONS.set(modId, bucket)
  }
}

export const ONLY_IMPLEMENTED_STORAGE_KEY = 'fkssj.config.onlyImplemented'

export function resolveTaskLogCard(taskId: string): string | null {
  const cleanId = String(taskId || '').trim()
  if (!cleanId) return null
  const exact = TASK_TO_LOG_CARD[cleanId]
  if (exact) return exact
  for (const [prefix, cardName] of TASK_PREFIX_TO_LOG_CARD) {
    if (cleanId.startsWith(prefix)) return cardName
  }
  return null
}

function normalizeRealDeclaredStatus(rawVal: string | undefined): CapabilityStatus {
  if (rawVal === 'connected') return 'connected'
  if (rawVal === 'partial') return 'partial'
  return 'unimplemented'
}

function aggregateCompositeStatus(statuses: readonly CapabilityStatus[]): CapabilityStatus {
  if (statuses.length === 0) return 'unimplemented'
  if (statuses.every((s) => s === 'mock')) return 'mock'
  const allConnected = statuses.every((s) => s === 'connected')
  if (allConnected) return 'connected'
  const hasConnectedOrPartial = statuses.some((s) => s === 'connected' || s === 'partial')
  if (hasConnectedOrPartial) return 'partial'
  return 'unimplemented'
}

function whenMatchesVirtualPath(whenClause: string, virtualPath: string): boolean {
  const raw = String(whenClause || '').trim()
  return raw === virtualPath || raw.startsWith(`${virtualPath}:`)
}

export function formatCapabilityBadgeText(status: CapabilityStatus): string {
  if (status === 'connected') return '已实现'
  if (status === 'partial') return '部分实现'
  if (status === 'mock') return '尚未实现（当前为模拟数据）'
  return '尚未实现'
}

export function isFieldImplementedOrPartial(
  status: CapabilityStatus | TabCapabilityAggregateStatus
): boolean {
  return status === 'connected' || status === 'partial'
}

export function isZeroDiamondRedlineField(fieldPath: string): boolean {
  const cleanPath = String(fieldPath || '').trim()
  if (!cleanPath) return false
  if (ZERO_DIAMOND_REDLINE_EXACT_PATHS.has(cleanPath)) return true
  if (ZERO_DIAMOND_REDLINE_SUFFIXES.some((suffix) => cleanPath.endsWith(suffix))) return true
  if (ZERO_DIAMOND_REDLINE_SUBSTRINGS.some((sub) => cleanPath.includes(sub))) return true
  const lowered = cleanPath.toLowerCase()
  return ZERO_DIAMOND_REDLINE_CI_SUBSTRINGS.some((sub) => lowered.includes(sub))
}

export function getFieldCapabilityTooltip(fieldPath: string, status: CapabilityStatus): string {
  if (status === 'connected') {
    return '真实执行引擎已接入该配置项'
  }
  if (status === 'partial') {
    return '包含已实现与尚未实现的子开关，请展开查看每项状态'
  }
  const base = '真实执行引擎尚未接入该配置项，可提前配置并保存，暂不生效'
  if (isZeroDiamondRedlineField(fieldPath)) {
    return `${base}。本项目严守零钻石/零付费红线，暂不提供自动消费钻石或付费道具`
  }
  return base
}

export function loadOnlyImplementedFilter(
  storage?: Pick<Storage, 'getItem'> | null
): boolean {
  return readLocalStorageItem(ONLY_IMPLEMENTED_STORAGE_KEY, storage) === '1'
}

export function saveOnlyImplementedFilter(
  enabled: boolean,
  storage?: Pick<Storage, 'setItem'> | null
): void {
  writeLocalStorageItem(ONLY_IMPLEMENTED_STORAGE_KEY, enabled ? '1' : '0', storage)
}

export function deriveAccountCapabilitiesFromModules(
  engineType: EngineType,
  declaredModules?: Record<string, CapabilityStatus> | null,
  implementedConfigPaths?: Iterable<string> | null
): AccountCapabilitiesPayload {
  const rawDeclared = declaredModules ?? {}
  const normalizedDeclared: Record<string, CapabilityStatus> = {}

  for (const [key, rawVal] of Object.entries(rawDeclared)) {
    if (key === 'default') continue
    const st = normalizeRealDeclaredStatus(rawVal)
    const canonical = ALIAS_TO_CANONICAL[key] ?? key
    normalizedDeclared[canonical] = st
    if (key !== canonical) {
      normalizedDeclared[key] = st
    }
  }

  const defaultRealStatus: CapabilityStatus =
    rawDeclared.default === 'connected' ? 'connected' : 'unimplemented'

  const realModules: Record<string, CapabilityStatus> = {}
  const modules: Record<string, CapabilityStatus> = {}
  for (const modId of ALL_MODULE_IDS) {
    realModules[modId] = normalizedDeclared[modId] ?? defaultRealStatus
    modules[modId] = engineType === 'mock' ? 'mock' : realModules[modId]
  }
  if (engineType !== 'mock') {
    for (const [key, st] of Object.entries(normalizedDeclared)) {
      if (!(key in modules)) {
        realModules[key] = st
        modules[key] = st
      }
    }
  }

  const explicitPathSet =
    implementedConfigPaths != null
      ? new Set(Array.from(implementedConfigPaths, (p) => String(p).trim()).filter(Boolean))
      : null

  // 1. 收集所有非 hidden 字段与虚拟父开关的子字段映射（口径与后端 capabilities.py 完全一致）
  const visibleVirtualPaths: string[] = []
  const virtualChildren: Record<string, string[]> = {}
  const groupEntries: Array<{
    tabKey: string
    secKey: string
    secModStatus: CapabilityStatus
    visFields: SchemaGroup['fields']
  }> = []

  for (const tab of SCHEMA_TABS) {
    for (const grp of tab.groups) {
      const secKey = `${tab.key}:${grp.label}`
      const compositeMods = COMPOSITE_SECTION_MODULES[secKey]
      const secModStatus = compositeMods
        ? aggregateCompositeStatus(compositeMods.map((m) => realModules[m] ?? 'unimplemented'))
        : realModules[SECTION_TO_MODULE[secKey] || ''] ?? 'unimplemented'
      const visFields = grp.fields.filter((f) => !f.hidden)
      groupEntries.push({ tabKey: tab.key, secKey, secModStatus, visFields })
      for (const f of visFields) {
        if (f.path.startsWith('@')) {
          visibleVirtualPaths.push(f.path)
          if (!virtualChildren[f.path]) virtualChildren[f.path] = []
        }
      }
    }
  }

  for (const entry of groupEntries) {
    for (const f of entry.visFields) {
      if (f.path.startsWith('@')) continue
      const whenList = f.when ?? []
      for (const vpath of visibleVirtualPaths) {
        if (whenList.some((w) => whenMatchesVirtualPath(w, vpath))) {
          if (!virtualChildren[vpath].includes(f.path)) {
            virtualChildren[vpath].push(f.path)
          }
        }
      }
    }
  }

  // 2. 派生每个可见字段状态（绝不覆盖为 'mock'）
  const fields: Record<string, CapabilityStatus> = {}
  for (const entry of groupEntries) {
    for (const f of entry.visFields) {
      if (f.path.startsWith('@')) {
        fields[f.path] = 'unimplemented'
      } else if (explicitPathSet !== null) {
        fields[f.path] = explicitPathSet.has(f.path) ? 'connected' : 'unimplemented'
      } else {
        fields[f.path] = entry.secModStatus === 'connected' ? 'connected' : 'unimplemented'
      }
    }
  }

  for (const vpath of visibleVirtualPaths) {
    const children = virtualChildren[vpath] ?? []
    if (children.length > 0) {
      fields[vpath] = aggregateCompositeStatus(children.map((c) => fields[c] ?? 'unimplemented'))
    } else if (explicitPathSet !== null) {
      fields[vpath] = explicitPathSet.has(vpath) ? 'connected' : 'unimplemented'
    } else {
      fields[vpath] = 'unimplemented'
    }
  }

  // 3. 自底向上统计各分组 sectionProgress 与 sections（绝不因 mock 角色覆盖为 'mock'）
  const sectionProgress: Record<string, SectionCapabilityProgress> = {}
  const sections: Record<string, CapabilityStatus> = {}

  for (const entry of groupEntries) {
    const totalCount = entry.visFields.length
    if (totalCount === 0) {
      const st = entry.secModStatus === 'mock' ? 'unimplemented' : entry.secModStatus
      sectionProgress[entry.secKey] = {
        status: st,
        implementedCount: 0,
        totalCount: 0,
        label: formatCapabilityBadgeText(st),
      }
      sections[entry.secKey] = st
      continue
    }

    const implementedCount = entry.visFields.filter((f) => fields[f.path] === 'connected').length
    const hasPartial = entry.visFields.some((f) => fields[f.path] === 'partial')

    let secStatus: CapabilityStatus
    let secLabel: string
    if (implementedCount === totalCount) {
      secStatus = 'connected'
      secLabel = '已实现'
    } else if (implementedCount > 0 || hasPartial) {
      secStatus = 'partial'
      secLabel = `部分实现 ${implementedCount}/${totalCount}`
    } else if (explicitPathSet === null && entry.secModStatus === 'partial') {
      secStatus = 'partial'
      secLabel = `部分实现 0/${totalCount}`
    } else {
      secStatus = 'unimplemented'
      secLabel = '尚未实现'
    }

    sectionProgress[entry.secKey] = {
      status: secStatus,
      implementedCount,
      totalCount,
      label: secLabel,
    }
    sections[entry.secKey] = secStatus
  }

  // 4. 聚合九大页签进度摘要（与后端 resolve_account_capabilities 一致，绝不返回 'mock'）
  const tabs: Record<string, TabCapabilitySummary> = {}
  for (const tab of SCHEMA_TABS) {
    let connectedCount = 0
    let partialCount = 0
    for (const grp of tab.groups) {
      const secKey = `${tab.key}:${grp.label}`
      const st = sections[secKey] ?? 'unimplemented'
      if (st === 'connected') connectedCount++
      else if (st === 'partial') partialCount++
    }
    const totalCount = tab.groups.length
    const activeGroupCount = connectedCount + partialCount
    if (totalCount > 0 && connectedCount === totalCount && partialCount === 0) {
      tabs[tab.key] = {
        status: 'connected',
        label: '已实现',
        connectedCount,
        totalCount,
      }
    } else if (activeGroupCount > 0) {
      tabs[tab.key] = {
        status: 'partial',
        label: `部分实现 ${activeGroupCount}/${totalCount}`,
        connectedCount: activeGroupCount,
        totalCount,
      }
    } else {
      tabs[tab.key] = {
        status: 'unimplemented',
        label: '尚未实现',
        connectedCount: 0,
        totalCount,
      }
    }
  }

  // 5. 需求优先级 12 类来源状态（同样反映真实执行引擎状态，绝不覆盖为 'mock'）
  const demandSources: Record<string, CapabilityStatus> = {}
  for (const [src, modId] of Object.entries(DEMAND_TO_MODULE)) {
    demandSources[src] = realModules[modId] ?? 'unimplemented'
  }

  // 6. 日志抽屉 25 类卡片状态：mock 角色保留 'mock' 标识用于模拟数据提示；真实引擎与分组同口径
  const logCards: Record<string, CapabilityStatus> = {}
  for (const [cardName, modId] of Object.entries(LOG_CARD_TO_MODULE)) {
    if (engineType === 'mock') {
      logCards[cardName] = 'mock'
      continue
    }
    let explicitOverride = false
    let moduleStatus: CapabilityStatus
    if (Object.prototype.hasOwnProperty.call(rawDeclared, cardName)) {
      moduleStatus = normalizeRealDeclaredStatus(rawDeclared[cardName])
      explicitOverride = true
    } else {
      const compositeMods = COMPOSITE_LOG_CARD_MODULES[cardName]
      if (compositeMods) {
        const cardAliases = CARD_ALIASES[cardName] ?? []
        const otherCardPrimaries = new Set(
          Object.entries(LOG_CARD_TO_MODULE)
            .filter(([otherCard]) => otherCard !== cardName)
            .map(([, primaryMod]) => primaryMod)
        )
        const explicitGroupConnected = cardAliases.some(
          (aliasId) =>
            !compositeMods.includes(aliasId) &&
            !otherCardPrimaries.has(aliasId) &&
            rawDeclared[aliasId] === 'connected'
        )
        if (explicitGroupConnected) {
          moduleStatus = 'connected'
          explicitOverride = true
        } else {
          moduleStatus = aggregateCompositeStatus(
            compositeMods.map((m) => realModules[m] ?? 'unimplemented')
          )
        }
      } else {
        let st = realModules[modId] ?? 'unimplemented'
        if (st !== 'connected' && st !== 'partial') {
          const cardAliases = CARD_ALIASES[cardName] ?? []
          for (const aliasId of cardAliases) {
            const aliasVal = rawDeclared[aliasId]
            if (aliasVal === 'connected' || aliasVal === 'partial') {
              st = aliasVal
              break
            }
          }
        }
        moduleStatus = st === 'connected' || st === 'partial' ? st : 'unimplemented'
      }
    }

    if (explicitOverride || moduleStatus === 'unimplemented') {
      logCards[cardName] = moduleStatus
      continue
    }

    const cardMods = COMPOSITE_LOG_CARD_MODULES[cardName] ?? [modId]
    const relatedSections: string[] = []
    for (const cm of cardMods) {
      for (const secKey of MODULE_TO_SECTIONS.get(cm) ?? []) {
        if (sections[secKey] && !relatedSections.includes(secKey)) {
          relatedSections.push(secKey)
        }
      }
    }
    if (relatedSections.length > 0) {
      const secAgg = aggregateCompositeStatus(relatedSections.map((s) => sections[s]))
      logCards[cardName] =
        moduleStatus === 'connected' && secAgg !== 'connected' ? 'partial' : moduleStatus
    } else {
      logCards[cardName] = moduleStatus
    }
  }

  return {
    engineType,
    modules,
    fields,
    sectionProgress,
    sections,
    demandSources,
    logCards,
    capabilities: logCards,
    tabs,
  }
}

export function buildFallbackAccountCapabilities(
  engineType: EngineType
): AccountCapabilitiesPayload {
  return deriveAccountCapabilitiesFromModules(engineType, null)
}

export function getFieldCapability(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  fieldPath: string,
  fallbackEngineType: EngineType = 'mock'
): CapabilityStatus {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  const raw = resolved.fields?.[fieldPath]
  if (raw === 'connected' || raw === 'partial') return raw
  return 'unimplemented'
}

export function getSectionProgress(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  tabKey: string,
  sectionLabel: string,
  fallbackEngineType: EngineType = 'mock'
): SectionCapabilityProgress {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  const secKey = `${tabKey}:${sectionLabel}`
  const explicit = resolved.sectionProgress?.[secKey]
  if (explicit) {
    const status: CapabilityStatus =
      explicit.status === 'connected' || explicit.status === 'partial'
        ? explicit.status
        : 'unimplemented'
    const label =
      explicit.status === 'mock' ? '尚未实现' : explicit.label || formatCapabilityBadgeText(status)
    return {
      status,
      implementedCount: Number(explicit.implementedCount) || 0,
      totalCount: Number(explicit.totalCount) || 0,
      label,
    }
  }

  const group = SCHEMA_GROUP_BY_SEC_KEY.get(secKey)
  const visFields = group ? group.fields.filter((f) => !f.hidden) : []
  const totalCount = visFields.length

  if (resolved.fields && Object.keys(resolved.fields).length > 0 && totalCount > 0) {
    const implementedCount = visFields.filter((f) => resolved.fields?.[f.path] === 'connected').length
    const hasPartial = visFields.some((f) => resolved.fields?.[f.path] === 'partial')
    if (implementedCount === totalCount) {
      return { status: 'connected', implementedCount, totalCount, label: '已实现' }
    }
    if (implementedCount > 0 || hasPartial) {
      return {
        status: 'partial',
        implementedCount,
        totalCount,
        label: `部分实现 ${implementedCount}/${totalCount}`,
      }
    }
    return { status: 'unimplemented', implementedCount: 0, totalCount, label: '尚未实现' }
  }

  const rawSec = resolved.sections[secKey]
  if (rawSec === 'connected') {
    return { status: 'connected', implementedCount: totalCount, totalCount, label: '已实现' }
  }
  if (rawSec === 'partial') {
    return {
      status: 'partial',
      implementedCount: 0,
      totalCount,
      label: totalCount > 0 ? `部分实现 0/${totalCount}` : '部分实现',
    }
  }
  return { status: 'unimplemented', implementedCount: 0, totalCount, label: '尚未实现' }
}

export function getSectionCapability(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  tabKey: string,
  sectionLabel: string,
  fallbackEngineType: EngineType = 'mock'
): CapabilityStatus {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  const secKey = `${tabKey}:${sectionLabel}`
  const prog = resolved.sectionProgress?.[secKey]
  if (prog) {
    return prog.status === 'connected' || prog.status === 'partial' ? prog.status : 'unimplemented'
  }
  const raw = resolved.sections[secKey]
  if (raw === 'connected' || raw === 'partial') return raw
  return 'unimplemented'
}

export function getDemandSourceCapability(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  sourceKey: string,
  fallbackEngineType: EngineType = 'mock'
): CapabilityStatus {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  const raw = resolved.demandSources[sourceKey]
  if (raw === 'connected' || raw === 'partial') return raw
  return 'unimplemented'
}

export function getTabCapabilitySummary(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  tab: SchemaTab,
  fallbackEngineType: EngineType = 'mock'
): TabCapabilitySummary {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  const summary = resolved.tabs[tab.key]
  if (summary && summary.status !== 'mock') return summary
  return {
    status: 'unimplemented',
    label: '尚未实现',
    connectedCount: 0,
    totalCount: tab.groups.length,
  }
}
