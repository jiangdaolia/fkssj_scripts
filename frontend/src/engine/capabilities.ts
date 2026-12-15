import rawCapabilities from '@assets/capabilities.json'
import type { CapabilityStatus, EngineType } from '../types/console'
import type {
  AccountCapabilitiesPayload,
  SchemaTab,
  TabCapabilitySummary,
} from '../types/desiredConfig'
import { SCHEMA_TABS } from './schemaEngine'

interface CapabilitiesAssetSchema {
  schemaVersion: number
  sections: Record<string, string>
  demandSources: Record<string, string>
  logCards: Record<string, string>
  cardAliases: Record<string, readonly string[]>
  aliasToCanonical: Record<string, string>
  compositeSections: Record<string, readonly string[]>
  compositeLogCards: Record<string, readonly string[]>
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

const ALL_MODULE_IDS: readonly string[] = Array.from(
  new Set<string>([
    ...Object.values(SECTION_TO_MODULE),
    ...Object.values(DEMAND_TO_MODULE),
    ...Object.values(LOG_CARD_TO_MODULE),
    ...Object.values(COMPOSITE_SECTION_MODULES).flat(),
    ...Object.values(COMPOSITE_LOG_CARD_MODULES).flat(),
  ])
).sort()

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

export function formatCapabilityBadgeText(status: CapabilityStatus): string {
  if (status === 'connected') return '已实现'
  if (status === 'partial') return '部分实现'
  if (status === 'mock') return '尚未实现（当前为模拟数据）'
  return '尚未实现'
}

export function deriveAccountCapabilitiesFromModules(
  engineType: EngineType,
  declaredModules?: Record<string, CapabilityStatus> | null
): AccountCapabilitiesPayload {
  const rawDeclared = declaredModules ?? {}
  const fallback: CapabilityStatus = engineType === 'mock' ? 'mock' : 'unimplemented'
  const normalizedDeclared: Record<string, CapabilityStatus> = {}

  if (engineType !== 'mock') {
    for (const [key, rawVal] of Object.entries(rawDeclared)) {
      if (key === 'default') continue
      const st = normalizeRealDeclaredStatus(rawVal)
      const canonical = ALIAS_TO_CANONICAL[key] ?? key
      normalizedDeclared[canonical] = st
      if (key !== canonical) {
        normalizedDeclared[key] = st
      }
    }
  }

  const modules: Record<string, CapabilityStatus> = {}
  const defaultRealStatus: CapabilityStatus =
    rawDeclared.default === 'connected' ? 'connected' : 'unimplemented'
  for (const modId of ALL_MODULE_IDS) {
    if (engineType === 'mock') {
      modules[modId] = 'mock'
    } else {
      modules[modId] = normalizedDeclared[modId] ?? defaultRealStatus
    }
  }

  const sections: Record<string, CapabilityStatus> = {}
  const tabs: Record<string, TabCapabilitySummary> = {}

  for (const tab of SCHEMA_TABS) {
    let connectedCount = 0
    let partialCount = 0
    let allMock = true
    for (const grp of tab.groups) {
      const secKey = `${tab.key}:${grp.label}`
      const compositeMods = COMPOSITE_SECTION_MODULES[secKey]
      let st: CapabilityStatus
      if (engineType !== 'mock' && compositeMods) {
        st = aggregateCompositeStatus(compositeMods.map((m) => modules[m] || fallback))
      } else {
        const modId = SECTION_TO_MODULE[secKey] || ''
        st = modules[modId] || fallback
      }
      sections[secKey] = st
      if (st === 'connected') connectedCount++
      else if (st === 'partial') partialCount++
      if (st !== 'mock') allMock = false
    }
    const totalCount = tab.groups.length
    const activeGroupCount = connectedCount + partialCount
    if (engineType === 'mock' && allMock) {
      tabs[tab.key] = {
        status: 'mock',
        label: '尚未实现（当前为模拟数据）',
        connectedCount: 0,
        totalCount,
      }
    } else if (totalCount > 0 && connectedCount === totalCount && partialCount === 0) {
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

  const demandSources: Record<string, CapabilityStatus> = {}
  for (const [src, modId] of Object.entries(DEMAND_TO_MODULE)) {
    demandSources[src] = modules[modId] || fallback
  }

  const logCards: Record<string, CapabilityStatus> = {}
  for (const [cardName, modId] of Object.entries(LOG_CARD_TO_MODULE)) {
    if (engineType === 'mock') {
      logCards[cardName] = 'mock'
      continue
    }
    if (Object.prototype.hasOwnProperty.call(rawDeclared, cardName)) {
      logCards[cardName] = normalizeRealDeclaredStatus(rawDeclared[cardName])
      continue
    }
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
      logCards[cardName] = explicitGroupConnected
        ? 'connected'
        : aggregateCompositeStatus(compositeMods.map((m) => modules[m] || fallback))
      continue
    }
    let st = modules[modId] || fallback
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
    logCards[cardName] = st === 'connected' || st === 'partial' ? st : 'unimplemented'
  }

  return {
    engineType,
    modules,
    sections,
    demandSources,
    logCards,
    tabs,
  }
}

export function buildFallbackAccountCapabilities(
  engineType: EngineType
): AccountCapabilitiesPayload {
  return deriveAccountCapabilitiesFromModules(engineType, null)
}

export function getSectionCapability(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  tabKey: string,
  sectionLabel: string,
  fallbackEngineType: EngineType = 'mock'
): CapabilityStatus {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  const secKey = `${tabKey}:${sectionLabel}`
  if (resolved.sections[secKey]) return resolved.sections[secKey]
  return resolved.engineType === 'mock' ? 'mock' : 'unimplemented'
}

export function getDemandSourceCapability(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  sourceKey: string,
  fallbackEngineType: EngineType = 'mock'
): CapabilityStatus {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  if (resolved.demandSources[sourceKey]) return resolved.demandSources[sourceKey]
  return resolved.engineType === 'mock' ? 'mock' : 'unimplemented'
}

export function getTabCapabilitySummary(
  capabilities: AccountCapabilitiesPayload | null | undefined,
  tab: SchemaTab,
  fallbackEngineType: EngineType = 'mock'
): TabCapabilitySummary {
  const resolved = capabilities || buildFallbackAccountCapabilities(fallbackEngineType)
  if (resolved.tabs[tab.key]) return resolved.tabs[tab.key]
  return {
    status: resolved.engineType === 'mock' ? 'mock' : 'unimplemented',
    label: resolved.engineType === 'mock' ? '尚未实现（当前为模拟数据）' : '尚未实现',
    connectedCount: 0,
    totalCount: tab.groups.length,
  }
}
