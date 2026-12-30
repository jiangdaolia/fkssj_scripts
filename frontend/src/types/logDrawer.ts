import type {
  CapabilityStatus,
  EngineType,
  RoleCardSummary,
  RoleRuntimeFields,
  SchedulerNextWakeKind,
  SchedulerQueueState,
} from './console'

export type SchedulerTaskState = 'ready' | 'running' | 'waiting' | 'suspended' | 'finished'

export type SchedulerPriorityTier = 'P0' | 'P1' | 'P2' | 'P3'

export interface SchedulerDemandTableRowPayload {
  sourceId: string
  demandSource: string
  moduleId: string
  priorityRank: number
  demands: Record<string, number>
}

export interface SchedulerBootstrapTaskPayload {
  taskId: string
  displayName: string
  state: SchedulerTaskState | string
  reason?: string
  waitSummary?: string
  canPause?: boolean
  canClearDegraded?: boolean
  canTrigger?: boolean
  manualTriggered?: boolean
}

export interface SchedulerTaskPayload {
  taskId: string
  groupId?: string
  displayName: string
  state: SchedulerTaskState | string
  reason?: string
  configuredTier?: SchedulerPriorityTier | string | null
  effectiveTier?: SchedulerPriorityTier | string | null
  waitSummary?: string
  wakeAtMs?: number | null
  canPause?: boolean
  canClearDegraded?: boolean
  canTrigger?: boolean
  manualTriggered?: boolean
}

export interface SchedulerSnapshotPayload {
  queueState: SchedulerQueueState | string
  runningTaskId?: string | null
  runningDisplayName?: string | null
  nextWakeAtMs?: number | null
  nextWakeKind?: SchedulerNextWakeKind
  moduleDemandTable?: SchedulerDemandTableRowPayload[]
  tasks?: SchedulerTaskPayload[]
  bootstrapTasks?: SchedulerBootstrapTaskPayload[]
}

export interface SetTaskPausedResponse {
  accountId: number
  targetId: string
  paused: boolean
  affectedTaskIds: string[]
  pausedTasks: string[]
  scheduler: SchedulerSnapshotPayload | null
  revision: number
}

export interface ClearTaskDegradationResponse {
  accountId: number
  targetId: string
  cleared: boolean
  clearedTaskIds: string[]
  message?: string
  scheduler: SchedulerSnapshotPayload | null
  revision: number
}

export interface TriggerTaskResponse {
  accountId: number
  taskId: string
  displayName: string
  triggered: boolean
  clearedDegraded: boolean
  queued: boolean
  message?: string
  runStatus?: string
  startupReadyAtMs?: number | null
  serverNowMs?: number
  scheduler: SchedulerSnapshotPayload | null
  revision: number
}

export interface CardPreferences {
  version: number
  order: string[]
  hidden: string[]
}

export type ChatChannel = 'world' | 'system' | 'private' | 'guild'

export interface ChatSender {
  playerId?: string
  nickname: string
}

export interface ChatPeer {
  id: string
  nickname: string
}

export interface ChatMessageItem {
  id: string
  channel: ChatChannel
  peerId?: string
  text: string
  richText?: string
  timestamp: number
  sender: ChatSender
  msgSeq?: number
}

export interface RawChatDeltaPayload {
  cursor?: string | null
  unchanged?: boolean
  reset?: boolean
  messages?: ChatMessageItem[]
  upsert?: ChatMessageItem[]
  order?: string[]
  peers?: ChatPeer[]
  loaded?: Partial<Record<ChatChannel, boolean>>
}

export interface ChatStateProjection {
  cursor: string | null
  messages: ChatMessageItem[]
  peers: ChatPeer[]
  loaded: Record<ChatChannel, boolean>
}

export interface HeaderStatChip {
  label: string
  value: string | number
  color?: string
}

export interface KvItem {
  label: string
  value: string | number
}

export interface GainItem {
  icon?: string
  name: string
  count: number | string
}

export interface ProgressPayload {
  current: number
  total: number
  label?: string
  color?: string
  warn?: boolean
  danger?: boolean
}

export interface GridItemPayload {
  id?: string
  label: string
  icon?: string
  value?: string | number
  sub?: string
  subtitle?: string
  status?: string
  color?: string
  badge?: string
  badgeColor?: string
  countdown?: number | string
  arrivalAt?: number | null
  progress?: ProgressPayload
  multiProgress?: ProgressPayload[]
}

export interface TableColumnDef {
  key: string
  label: string
  colorKey?: string
}

export interface TablePayload {
  id?: string
  label?: string
  kind?: string
  defaultOpen?: boolean
  columns?: TableColumnDef[]
  rows?: Array<Record<string, any>>
}

export interface RankItemPayload {
  id?: string | number
  rank: number
  name: string
  value?: string | number
  score?: string | number
  badge?: string
  badgeColor?: string
  highlight?: boolean
  details?: KvItem[]
}

export interface ModuleLatestEvent {
  ts?: number
  status?: string
  title?: string
  desc?: string
  gains?: GainItem[]
  meta?: Record<string, any>
}

export interface ModuleLayoutPayload {
  schemaVersion?: number
  subtitle?: string
  timeline?: boolean
  alert?: { type?: string; message?: string } | null
  headerStats?: HeaderStatChip[]
  tags?: Array<{ label: string; value?: string | number; color?: string }>
  kvList?: KvItem[]
  metrics?: KvItem[]
  meta?: Record<string, any>
  grid?: {
    columns?: number
    items?: GridItemPayload[]
  }
  statGridLabel?: string
  statGrid?: KvItem[]
  rankListLabel?: string
  rankList?: RankItemPayload[]
  table?: TablePayload
  tables?: TablePayload[]
  overview?: Record<string, any>
  chat?: RawChatDeltaPayload
  projection?: Record<string, any>
}

export interface RawModuleState {
  updatedAt?: number
  latest?: ModuleLatestEvent
  layout?: ModuleLayoutPayload
}

export interface EvtStatePayload extends RoleRuntimeFields {
  success: boolean
  protocol: number
  revision: number
  epoch: string
  online: boolean
  limited: boolean
  stale: boolean
  runStatus?: string
  updatedAt: number
  unchanged: boolean
  engineType?: EngineType
  capabilities?: Record<string, CapabilityStatus>
  cardPrefs?: CardPreferences
  roleCard?: RoleCardSummary
  roleEntities?: Record<string, any> | null
  scheduler?: SchedulerSnapshotPayload | null
  modules: Record<string, RawModuleState>
}

export type EvtHistoryDirection = 'older' | 'newer'

export interface EvtHistoryItem {
  id: string
  seq?: number
  epoch?: string
  ts: number
  module: string
  status: string
  title: string
  desc: string
  waitReason?: string
  errorReason?: string
  kv?: KvItem[]
  gains?: GainItem[]
  meta?: Record<string, any>
}

export interface ModuleEventCount {
  module: string
  count: number
}

export interface EvtHistoryResponse {
  success: boolean
  protocol: number
  epoch: string
  events: EvtHistoryItem[]
  nextCursor: string | null
  liveCursor: string | null
  hasMore: boolean
  availableFrom: number | null
  retainedFrom?: number | null
  retainedTo?: number | null
  modules: ModuleEventCount[]
}

export type WorldSectionKey =
  | 'fleet'
  | 'reports'
  | 'cargo'
  | 'chipMine'
  | 'boss'
  | 'pirate'
  | 'radar'
  | 'resField'
  | 'cityWar'

export interface WorldSectionDefinition {
  key: WorldSectionKey
  name: string
}

/** 情报等级升级进度（海图顶栏 `28/50` 实测值）。 */
export interface WorldRadarLevelProgress {
  current: number | null
  max: number | null
}

/** 联盟情报海图图钉条目（未查看字段诚实留空）。 */
export interface WorldRadarItem {
  id: string
  title?: string | null
  quality?: string | number | null
  state?: string | number | null
  stateName?: string | null
  endsAt?: number | null
  requiredPower?: number | null
  requiredItems?: Array<Record<string, unknown>> | null
  rewards?: unknown
}

/** `projection.world.radar.data`：联盟情报运行快照投影。 */
export interface WorldRadarData {
  level?: number | null
  levelProgress?: WorldRadarLevelProgress | null
  nextRefreshAt?: number | null
  claimableCount?: number | null
  items?: WorldRadarItem[] | null
}

/** `projection.world.fleet.data.current[]`：单支舰队实测状态（耐久未采集时留空）。 */
export interface WorldFleetEntry {
  id: string | number
  name?: string | null
  power?: number | null
  powerText?: string | null
  durability?: number | null
  maxDurability?: number | null
  state?: string | null
  movement?: string | null
}

export interface RuntimeProjectionState extends RoleRuntimeFields {
  epoch: string | null
  revision: number | null
  online: boolean
  limited: boolean
  stale: boolean
  runStatus: string
  updatedAt: number
  engineType: EngineType
  capabilities: Record<string, CapabilityStatus>
  roleCard: RoleCardSummary | null
  roleEntities: Record<string, any> | null
  scheduler: SchedulerSnapshotPayload | null
  modules: Record<string, RawModuleState>
  chat: ChatStateProjection
}

export interface ProjectedModuleCard {
  module: string
  shortLabel: string
  capability: CapabilityStatus
  badgeText: string
  isStaticUnimplemented: boolean
  userHidden: boolean
  standaloneActive: boolean
  standaloneNote: string
  updatedAt: number
  latest: ModuleLatestEvent | null
  layout: ModuleLayoutPayload | null
  world: Record<string, any> | null
  chat: ChatStateProjection | null
}

export interface EventStreamState {
  activeModule: string | null
  epoch: string | null
  events: EvtHistoryItem[]
  bufferedEvents: EvtHistoryItem[]
  nextOlderCursor: string | null
  liveCursor: string | null
  hasMore: boolean
  availableFrom: number | null
  moduleCounts: Record<string, number>
}

export type WaveWakeKind =
  | 'cold_start'
  | 'regular'
  | 'p0_schedule'
  | 'guard_recovery'
  | 'manual_trigger'
  | 'incident'
  | string

export type WaveStatus =
  | 'running'
  | 'completed'
  | 'completed_with_issues'
  | 'restarted_completed'
  | 'interrupted_stopped'
  | 'circuit_breaker'
  | string

export type WaveTaskKind = 'action' | 'noop' | 'issue'

export interface WaveTaskDetailItem {
  name: string
  count: number
}

export interface WaveTaskDetailGroup {
  label: string
  items: WaveTaskDetailItem[]
}

export interface WaveTaskItem {
  taskId: string
  displayName: string
  module: string
  roundIndex: number
  startedAt: number
  endedAt: number
  durationMs: number
  outcomeStatus: string
  kind: WaveTaskKind
  title: string
  summary: string
  detailGroups?: WaveTaskDetailGroup[]
  waitSummary?: string
  errorReason?: string
  gains?: GainItem[]
  kv?: KvItem[]
  snapshotPath?: string | null
  bundledPeer?: boolean
}

export interface WaveIssueItem {
  ts: number
  severity: 'warning' | 'error'
  category: string
  module: string
  taskId?: string
  title: string
  detail: string
  faultCode?: string
  snapshotPath?: string | null
  roundIndex?: number
}

export interface WaveInterruptItem {
  ts: number
  kind: string
  stage: string
  reason: string
  waitDurationMs?: number
  roundIndex?: number
  interruptedTaskName?: string
}

export interface WaveLogItem {
  waveId: string
  seq: number
  epoch: string
  dayKey?: string
  waveNo: number
  wakeKind: WaveWakeKind
  status: WaveStatus
  startedAt: number
  endedAt: number | null
  updatedAt: number
  activeDurationMs: number
  totalDurationMs: number
  waitDurationMs: number
  hudGateDurationMs: number
  roundsStarted: number
  yieldCount: number
  pauseCount: number
  reconnectCount: number
  hudGateRuns: number
  actionCount: number
  noopCount: number
  issueCount: number
  modules: string[]
  tasks: WaveTaskItem[]
  issues: WaveIssueItem[]
  interrupts: WaveInterruptItem[]
  nextState?: string
  nextWakeAt?: number | null
  nextWakeKind?: string | null
}

export interface WaveLogSummaryStats {
  totalWaves: number
  issueWaves: number
  runningWaves: number
  avgActiveDurationMs: number
}

export interface WaveLogsResponse {
  success: boolean
  protocol: number
  epoch: string
  waves: WaveLogItem[]
  nextCursor: string | null
  liveCursor: string | null
  hasMore: boolean
  availableFrom: number | null
  summary: WaveLogSummaryStats
  modules: ModuleEventCount[]
}

export interface WaveStreamState {
  activeModule: string | null
  issuesOnly: boolean
  epoch: string | null
  waves: WaveLogItem[]
  bufferedWaves: WaveLogItem[]
  nextOlderCursor: string | null
  liveCursor: string | null
  hasMore: boolean
  availableFrom: number | null
  summary: WaveLogSummaryStats
  moduleCounts: Record<string, number>
}
