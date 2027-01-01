import type { CapabilityStatus, EngineType } from './console'

export type SchemaControlKind =
  | 'interval'
  | 'hostingTime'
  | 'taskPriorities'
  | 'switch'
  | 'select'
  | 'number'
  | 'radio'
  | 'ordered'
  | 'crops'
  | 'roomTargets'
  | 'text'
  | 'supplyHeroes'
  | 'supplyRetained'
  | 'supplyLevelRange'
  | 'formations'
  | 'planSelection'
  | 'timeRange'
  | 'checkbox'
  | 'keywordTags'
  | 'fleetThresholds'
  | 'sweeps'
  | 'time'
  | 'trialAffixes'
  | 'trialPlans'

export interface SchemaFieldSearchMeta {
  label: string
  breadcrumb: string
  text: string
}

export interface SchemaField {
  path: string
  label: string
  tab: string
  section: string
  sectionNote?: string
  collapseGroup?: string
  separatorBefore?: boolean
  kind: SchemaControlKind
  ordinal: number
  storage?: string
  default?: unknown
  hidden?: boolean
  locked?: boolean
  lockedValue?: boolean
  when?: string[]
  options?: string
  staticOptions?: CatalogOptionItem[]
  mode?: 'multiple' | 'tags'
  fixedItems?: boolean
  companionPath?: string
  companionLabel?: string
  maxItemsPath?: string
  endOfDay?: boolean
  nullable?: boolean
  min?: number
  max?: number
  step?: number
  precision?: number
  maxLength?: number
  addonAfter?: string
  placeholder?: string
  tooltip?: string
  hint?: string
  notice?: string
  checkedLabel?: string
  uncheckedLabel?: string
  referenceLine?: number
  search?: SchemaFieldSearchMeta
}

export interface SchemaGroup {
  label: string
  fields: SchemaField[]
}

export interface SchemaTab {
  key: string
  label: string
  groups: SchemaGroup[]
  fieldCount: number
  hiddenCount: number
}

export interface CatalogOptionItem {
  value: string | number
  label: string
  description?: string
  color?: string
  id?: number | string
  quality?: number | string
  group?: string
  buildTypes?: Array<string | number>
}

export interface CatalogPayload {
  catalogVersion: number
  options: Record<string, CatalogOptionItem[]>
  dynamicSubCatalogs: Record<string, any>
  worldMapScenarios?: Record<string, any>
}

export type TabCapabilityAggregateStatus = 'mock' | 'connected' | 'partial' | 'unimplemented'

export interface TabCapabilitySummary {
  status: TabCapabilityAggregateStatus
  label: string
  connectedCount: number
  totalCount: number
}

export interface SectionCapabilityProgress {
  status: CapabilityStatus
  implementedCount: number
  totalCount: number
  label: string
}

export interface AccountCapabilitiesPayload {
  accountId?: number
  engineType: EngineType
  modules: Record<string, CapabilityStatus>
  fields?: Record<string, CapabilityStatus>
  sectionProgress?: Record<string, SectionCapabilityProgress>
  sections: Record<string, CapabilityStatus>
  demandSources: Record<string, CapabilityStatus>
  logCards: Record<string, CapabilityStatus>
  capabilities?: Record<string, CapabilityStatus>
  tabs: Record<string, TabCapabilitySummary>
}

export interface UnknownCatalogRef {
  path: string
  catalogKey: string
  value: string | number
}

export interface AccountConfigResponse {
  accountId: number
  configRevision: number
  desiredConfig: Record<string, any>
  updatedAt: number
  rolledBackFrom?: number
  unknownCatalogRefs?: UnknownCatalogRef[]
}

export interface ConfigRevisionEntry {
  revision: number
  source: string
  note: string
  createdAt: number
}

export interface ConfigRevisionsListResponse {
  accountId: number
  currentRevision: number
  revisions: ConfigRevisionEntry[]
}

export interface ConfigRevisionDetailResponse extends ConfigRevisionEntry {
  accountId: number
  desiredConfig: Record<string, any>
}

export interface UnmetPrerequisite {
  clause: string
  path: string
  label: string
  expectedValues?: string[]
  invert: boolean
}

export interface SearchHit {
  field: SchemaField
  tabKey: string
  tabLabel: string
  sectionLabel: string
  breadcrumb: string
  visibleNow: boolean
  unmet: UnmetPrerequisite[]
  titleMatched: boolean
}

export type HourCellTriState = 'full' | 'partial' | 'empty'

/**
 * 为 #24 五大专用可视化子编辑器预留的可插拔组件槽位契约。
 */
export interface DedicatedSubEditorSlotProps {
  field?: SchemaField
  config: Record<string, any>
  catalog: CatalogPayload
  fleetIndex?: number
  unknownCatalogRefs?: UnknownCatalogRef[]
}
