export type EngineType = 'mock' | 'wechat_vision'

export type CapabilityStatus = 'mock' | 'connected' | 'partial' | 'unimplemented'

export type RoleRunStatus =
  | 'running'
  | 'cooling'
  | 'yielding'
  | 'paused'
  | 'resting'
  | 'stopped'
  | 'starting'
  | 'stopping'
  | 'offline'
  | 'error'

export interface EngineBinding {
  engineType: EngineType
  windowTitle?: string
  windowId?: string | number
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

export type SchedulerQueueState = 'draining' | 'quiescent' | 'idle'

export type SchedulerNextWakeKind = 'regular' | 'p0_schedule' | (string & {}) | null

export interface SchedulerSummaryPayload {
  queueState: SchedulerQueueState | string
  runningTaskId: string | null
  runningDisplayName: string | null
  nextWakeAtMs: number | null
  nextWakeKind: SchedulerNextWakeKind
  pausedCount: number
  degradedCount: number
}

export interface RoleRuntimeFields {
  startupReadyAtMs?: number | null
  startupGraceWaiting?: boolean
  serverNowMs?: number
  yieldReason?: string | null
  yieldSource?: string | null
  yieldForegroundApp?: string | null
}

export interface RoleProfile extends RoleRuntimeFields {
  id: number
  nickname: string
  accountCode: string
  channel: string
  serverName: string
  serverNo: string
  sortOrder: number
  isStarted: boolean
  runStatus: RoleRunStatus
  isOnline: boolean
  epoch?: string | null
  engineBinding: EngineBinding
  configRevision: number
  roleCard: RoleCardSummary
  schedulerSummary?: SchedulerSummaryPayload | null
  createdAt?: number
  updatedAt?: number
}

export interface RoleFormDraft {
  id?: number
  nickname: string
  channel: string
  serverName: string
  serverNo: string
  accountCode: string
  sortOrder?: number | null
  engineType: EngineType
  windowTitle: string
  note: string
}

export interface RoleMutationPayload {
  nickname: string
  channel: string
  serverName: string
  serverNo: string
  accountCode: string
  sortOrder?: number
  engineBinding: EngineBinding
}

export interface DeleteGuardState {
  roleId: number
  requiresCountdown: boolean
  remainingSeconds: number
  canConfirm: boolean
}

export interface PlayerRecordItem {
  id: number
  isStarted: boolean
  isOnline: boolean
  status: string
  runtime: RoleRuntimeFields & {
    status: string
    syncing?: boolean
    epoch?: string | null
    revision?: number
    updatedAt?: number | null
    schedulerSummary?: SchedulerSummaryPayload | null
  }
  record: {
    isOnline: boolean
    player?: {
      nickname?: string
      nickName?: string
    }
    roleCard: RoleCardSummary
    roleEntities: Record<string, unknown> | null
  }
}

export type BatchActionType = 'start' | 'stop' | 'restart'

export type BatchQueueItemStatus =
  | 'pending'
  | 'running'
  | 'success'
  | 'skipped'
  | 'failed'
  | 'cancelled'

export interface BatchQueueItem {
  id: number
  label: string
  status: BatchQueueItemStatus
  reason: string
}

export interface BatchQueueCounts {
  total: number
  done: number
  pending: number
  running: number
  success: number
  skipped: number
  failed: number
  cancelled: number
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

export type RedeemLedgerStatus =
  | 'pending'
  | 'redeemed'
  | 'skipped_expired'
  | 'skipped_claimed'
  | 'failed'

export interface RedeemLedgerRow {
  accountId: number
  nickname: string
  serverName: string
  domain?: 'mock' | 'real'
  autoRedeemEnabled: boolean
  status: RedeemLedgerStatus
  message: string
  updatedAt: number
}

export interface RedeemCodeSummaryCounts {
  pending: number
  redeemed: number
  skipped_expired: number
  skipped_claimed: number
  failed: number
}

export interface RedeemCodeEntry {
  id: number
  code: string
  note: string
  enabled: boolean
  globalStatus: 'active' | 'expired'
  realStatus?: 'active' | 'expired'
  mockStatus?: 'active' | 'expired'
  createdAt: number
  updatedAt: number
  ledger: RedeemLedgerRow[]
  summary: RedeemCodeSummaryCounts
}

export interface IneligibleRedeemAccount {
  accountId: number
  nickname: string
  serverName: string
}

export interface RedeemCodePoolResponse {
  items: RedeemCodeEntry[]
  ineligibleAccounts: IneligibleRedeemAccount[]
}

export interface BatchRegisterRedeemResult {
  created: RedeemCodeEntry[]
  duplicates: string[]
  createdCount: number
  duplicateCount: number
}
