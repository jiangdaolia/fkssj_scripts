export type VariantKey = 'A' | 'B' | 'C'

export type EngineType = 'mock' | 'wechat_vision'

export type CapabilityStatus = 'mock' | 'connected' | 'unimplemented'

export type TabAggregateStatus = 'mock' | 'connected' | 'partial' | 'unimplemented'

export interface TabCapabilitySummary {
  status: TabAggregateStatus
  label: string
  connectedCount: number
  totalCount: number
}

export type RoleRunStatus = 'running' | 'resting' | 'stopped' | 'starting' | 'stopping'

export interface EngineBinding {
  engineType: EngineType
  windowTitle?: string
  note?: string
}

export interface RoleCardSummary {
  level: number
  powerText: string
  diamondText: string
  goldText: string
  guildName: string
  arenaRank: number | string
  leagueRankText: string
  leagueScoreText: string
  leagueDanText: string
  cargoRemainingText: string
  worldBossText: string
  guildAidTimes: number
  guildOrderTimes: number
  season: string
  seasonRemainingText: string
  chipMineText: string
  updatedAtText: string
}

export interface ConfigRevisionEntry {
  revision: number
  source: 'manual_save' | 'share_import' | 'copy_from'
  savedAt: string
  note: string
  snapshot: Record<string, any>
}

export interface RoleProfile {
  id: number
  nickname: string
  accountCode: string
  channel: '微信小游戏' | '抖音小游戏' | '本地自定义窗口'
  serverName: string
  sortOrder: number
  isStarted: boolean
  runStatus: RoleRunStatus
  isOnline: boolean
  syncHint?: string
  engineBinding: EngineBinding
  roleCard: RoleCardSummary
  desiredConfig: Record<string, any>
  configRevision: number
  revisions: ConfigRevisionEntry[]
  lastOfflineAt?: string
}

export type BatchActionType = 'start' | 'stop' | 'restart'

export type BatchItemStatus = 'pending' | 'running' | 'success' | 'skipped' | 'failed' | 'cancelled'

export interface BatchQueueItem {
  id: number
  label: string
  status: BatchItemStatus
  reason: string
}

export interface BatchQueueState {
  visible: boolean
  running: boolean
  action: BatchActionType
  cancelRequested: boolean
  doneCount: number
  totalCount: number
  currentLabel: string
  items: BatchQueueItem[]
}

export interface RedeemCodeEntry {
  code: string
  note: string
  status: 'active' | 'expired'
  createdAt: string
  ledger: Record<number, 'pending' | 'redeemed' | 'skipped_expired' | 'failed'>
}

export interface SchemaField {
  path: string
  label: string
  tab: string
  section: string
  sectionNote?: string
  collapseGroup?: string
  kind: string
  tooltip?: string
  hint?: string
  notice?: string
  when?: string[]
  hidden?: boolean
  default?: any
  options?: string
  mode?: string
  min?: number
  max?: number
  step?: number
  precision?: number
  addonAfter?: string
  placeholder?: string
  companionPath?: string
  companionLabel?: string
  checkedLabel?: string
  uncheckedLabel?: string
  ordinal: number
  search?: {
    label: string
    breadcrumb: string
    text: string
  }
}

export interface SchemaGroup {
  label: string
  fields: SchemaField[]
}

export interface SchemaTab {
  key: string
  label: string
  fieldCount: number
  hiddenCount: number
  groups: SchemaGroup[]
}

export interface EvtHistoryItem {
  id: string
  ts: number
  module: string
  title: string
  status: 'success' | 'info' | 'warning' | 'waiting' | 'failed' | 'running' | string
  desc?: string
  waitReason?: string
  errorReason?: string
  kv?: Array<{ label: string; value: string | number }>
  gains?: Array<{ name: string; count: number | string }>
  meta?: Record<string, any>
}

export interface CardPrefs {
  version: 1
  order: string[]
  hidden: string[]
}
