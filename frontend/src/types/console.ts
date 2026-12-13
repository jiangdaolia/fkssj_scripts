export type EngineType = 'mock' | 'wechat_vision'

export type CapabilityStatus = 'mock' | 'connected' | 'unimplemented'

export type RoleRunStatus = 'running' | 'resting' | 'stopped' | 'starting' | 'stopping'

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

export interface RoleProfile {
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
  engineBinding: EngineBinding
  configRevision: number
  roleCard: RoleCardSummary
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
