import type {
  SchedulerNextWakeKind,
  SchedulerQueueState,
  SchedulerSummaryPayload,
} from '../types/console'
import type {
  SchedulerDemandTableRowPayload,
  SchedulerPriorityTier,
  SchedulerSnapshotPayload,
  SchedulerTaskState,
  RuntimeProjectionState,
} from '../types/logDrawer'
import { formatCountdownOrFrozen } from './logDrawerDomain'

export interface NormalizedDemandTableItem {
  item: string
  quantity: number
}

export interface NormalizedDemandTableRow {
  sourceId: string
  demandSource: string
  moduleId: string
  priorityRank: number
  displayName: string
  sourceLabel: string
  items: NormalizedDemandTableItem[]
  demands: Record<string, number>
}

export interface NormalizedBootstrapTask {
  taskId: string
  displayName: string
  state: SchedulerTaskState
  reason: string
  waitSummary: string
  canPause: false
  canClearDegraded: boolean
}

export interface NormalizedSchedulerTask {
  taskId: string
  groupId: string
  displayName: string
  state: SchedulerTaskState
  reason: string
  configuredTier: SchedulerPriorityTier | null
  effectiveTier: SchedulerPriorityTier | null
  waitSummary: string
  wakeAtMs: number | null
  canPause: boolean
  canClearDegraded: boolean
  canTrigger: boolean
  manualTriggered: boolean
}

export interface NormalizedSchedulerSnapshot {
  queueState: SchedulerQueueState
  runningTaskId: string | null
  runningDisplayName: string | null
  nextWakeAtMs: number | null
  nextWakeKind: SchedulerNextWakeKind
  moduleDemandTable: NormalizedDemandTableRow[]
  tasks: NormalizedSchedulerTask[]
  bootstrapTasks: NormalizedBootstrapTask[]
}

const VALID_QUEUE_STATES = new Set<SchedulerQueueState>(['draining', 'quiescent', 'idle'])
const VALID_TASK_STATES = new Set<SchedulerTaskState>([
  'ready',
  'running',
  'waiting',
  'suspended',
  'finished',
])
const VALID_TIERS = new Set<SchedulerPriorityTier>(['P0', 'P1', 'P2', 'P3'])

function toQueueState(raw: unknown): SchedulerQueueState {
  const s = typeof raw === 'string' ? raw.trim() : ''
  return VALID_QUEUE_STATES.has(s as SchedulerQueueState) ? (s as SchedulerQueueState) : 'idle'
}

function toTaskState(raw: unknown): SchedulerTaskState | null {
  const s = typeof raw === 'string' ? raw.trim() : ''
  if (s === 'disabled') return null
  return VALID_TASK_STATES.has(s as SchedulerTaskState) ? (s as SchedulerTaskState) : 'ready'
}

function toTier(raw: unknown): SchedulerPriorityTier | null {
  const s = typeof raw === 'string' ? raw.trim().toUpperCase() : ''
  return VALID_TIERS.has(s as SchedulerPriorityTier) ? (s as SchedulerPriorityTier) : null
}

function toPositiveMsOrNull(raw: unknown): number | null {
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw <= 0) return null
  return Math.trunc(raw)
}

function toCleanString(raw: unknown): string {
  return typeof raw === 'string' ? raw.trim() : ''
}

function toCleanStringOrNull(raw: unknown): string | null {
  const s = toCleanString(raw)
  return s ? s : null
}

const DEMAND_SOURCE_LABELS: Record<string, string> = {
  trade: '贸易订单',
  guild: '联盟募兵',
  resident: '居民订单',
  farm: '农田补种',
  factory: '生产建筑',
  museum: '博物馆探宝',
  guildShip: '联盟商船',
  heroRaid: '红卡订单',
  weekOrder: '不差钱商人',
  building: '建筑建造/升级',
  refugee: '救援难民',
  petAdvance: '海兽进阶',
  petFeed: '海兽喂养',
}

function toNonNegativeInt(raw: unknown, fallback: number): number {
  if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0) return fallback
  return Math.trunc(raw)
}

function resolveDemandRowDisplayName(
  sourceId: string,
  demandSource: string,
  taskNameLookup: Map<string, string>
): string {
  const fromTask = taskNameLookup.get(sourceId)
  if (fromTask) return fromTask

  const berthMatch = /^island\.cargo:berth_(\d+)$/.exec(sourceId)
  if (berthMatch) {
    return `贸易订单 · ${berthMatch[1]}号泊位`
  }
  if (sourceId === 'island.farm:replant' || sourceId === 'farm' || sourceId === 'island.farm') {
    return '农田补种'
  }
  if (sourceId === 'guild.order:recruit' || sourceId === 'guild.order') {
    return '联盟募兵'
  }
  if (sourceId === 'island.resident:deliver' || sourceId === 'island.resident') {
    return '居民订单'
  }
  if (sourceId === 'activity.weekOrder:deliver' || sourceId === 'activity.weekOrder') {
    return '不差钱商人'
  }
  if (sourceId === 'island.factory:produce' || sourceId === 'island.factory') {
    return '生产建筑排产'
  }
  return DEMAND_SOURCE_LABELS[demandSource] || sourceId
}

export function formatDemandSourceLabel(demandSource: string): string {
  const clean = toCleanString(demandSource)
  if (!clean) return ''
  return DEMAND_SOURCE_LABELS[clean] || clean
}

export function formatDemandItemText(item: string, quantity: number): string {
  const cleanItem = toCleanString(item)
  const qty = Math.max(0, Math.trunc(Number(quantity) || 0))
  return `${cleanItem} ×${qty}`
}

function normalizeDemandTableRows(
  rawRows: unknown,
  taskNameLookup: Map<string, string>
): NormalizedDemandTableRow[] {
  if (!Array.isArray(rawRows)) return []
  const indexed: Array<{ order: number; row: NormalizedDemandTableRow }> = []

  for (let i = 0; i < rawRows.length; i++) {
    const raw = rawRows[i] as Partial<SchedulerDemandTableRowPayload> | null | undefined
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue
    const sourceId = toCleanString(raw.sourceId)
    if (!sourceId) continue

    const rawDemands = raw.demands
    if (!rawDemands || typeof rawDemands !== 'object' || Array.isArray(rawDemands)) continue

    const items: NormalizedDemandTableItem[] = []
    const demands: Record<string, number> = {}
    for (const [rawKey, rawQty] of Object.entries(rawDemands)) {
      const item = toCleanString(rawKey)
      if (!item) continue
      if (typeof rawQty !== 'number' || !Number.isFinite(rawQty)) continue
      const quantity = Math.trunc(rawQty)
      if (quantity <= 0) continue
      demands[item] = quantity
      items.push({ item, quantity })
    }
    if (items.length === 0) continue

    const demandSource = toCleanString(raw.demandSource) || sourceId
    const moduleId = toCleanString(raw.moduleId) || sourceId.split(':')[0] || sourceId
    const priorityRank = toNonNegativeInt(raw.priorityRank, Number.MAX_SAFE_INTEGER)
    const displayName = resolveDemandRowDisplayName(sourceId, demandSource, taskNameLookup)
    const sourceLabel = formatDemandSourceLabel(demandSource)

    indexed.push({
      order: i,
      row: {
        sourceId,
        demandSource,
        moduleId,
        priorityRank,
        displayName,
        sourceLabel,
        items,
        demands,
      },
    })
  }

  indexed.sort((a, b) => a.row.priorityRank - b.row.priorityRank || a.order - b.order)
  return indexed.map((entry) => entry.row)
}

export function normalizeSchedulerSnapshot(raw: unknown): NormalizedSchedulerSnapshot | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return null
  }
  const obj = raw as SchedulerSnapshotPayload & Record<string, unknown>
  const rawTasks = Array.isArray(obj.tasks) ? obj.tasks : []
  const rawBootstraps = Array.isArray(obj.bootstrapTasks) ? obj.bootstrapTasks : []

  const taskNameLookup = new Map<string, string>()

  const tasks: NormalizedSchedulerTask[] = []
  for (const item of rawTasks) {
    if (!item || typeof item !== 'object') continue
    const taskId = toCleanString(item.taskId)
    if (!taskId) continue
    const state = toTaskState(item.state)
    if (state === null) continue
    const groupId = toCleanString(item.groupId) || taskId
    const displayName = toCleanString(item.displayName) || taskId
    const configuredTier = toTier(item.configuredTier)
    const effectiveTier = toTier(item.effectiveTier) ?? configuredTier
    taskNameLookup.set(taskId, displayName)
    tasks.push({
      taskId,
      groupId,
      displayName,
      state,
      reason: toCleanString(item.reason),
      configuredTier,
      effectiveTier,
      waitSummary: toCleanString(item.waitSummary),
      wakeAtMs: toPositiveMsOrNull(item.wakeAtMs),
      canPause: item.canPause !== false,
      canClearDegraded: item.canClearDegraded === true,
      canTrigger: item.canTrigger !== false,
      manualTriggered: item.manualTriggered === true,
    })
  }

  const bootstrapTasks: NormalizedBootstrapTask[] = []
  for (const item of rawBootstraps) {
    if (!item || typeof item !== 'object') continue
    const taskId = toCleanString(item.taskId)
    if (!taskId) continue
    const state = toTaskState(item.state)
    if (state === null) continue
    const displayName = toCleanString(item.displayName) || taskId
    taskNameLookup.set(taskId, displayName)
    bootstrapTasks.push({
      taskId,
      displayName,
      state,
      reason: toCleanString(item.reason),
      waitSummary: toCleanString(item.waitSummary),
      canPause: false,
      canClearDegraded: item.canClearDegraded === true,
    })
  }

  const moduleDemandTable = normalizeDemandTableRows(obj.moduleDemandTable, taskNameLookup)

  return {
    queueState: toQueueState(obj.queueState),
    runningTaskId: toCleanStringOrNull(obj.runningTaskId),
    runningDisplayName: toCleanStringOrNull(obj.runningDisplayName),
    nextWakeAtMs: toPositiveMsOrNull(obj.nextWakeAtMs),
    nextWakeKind: toCleanStringOrNull(obj.nextWakeKind),
    moduleDemandTable,
    tasks,
    bootstrapTasks,
  }
}

export interface BadgeDisplay {
  label: string
  color: string
}

export function formatQueueStateBadge(queueState: SchedulerQueueState | string): BadgeDisplay {
  switch (queueState) {
    case 'draining':
      return { label: '排空执行中', color: 'processing' }
    case 'quiescent':
      return { label: '队列静止', color: 'cyan' }
    case 'idle':
    default:
      return { label: '空闲待机', color: 'default' }
  }
}

export function formatTaskStateBadge(
  state: SchedulerTaskState | string,
  reason = ''
): BadgeDisplay {
  switch (state) {
    case 'running':
      return { label: '运行中', color: 'processing' }
    case 'ready':
      return { label: '就绪', color: 'blue' }
    case 'waiting':
      if (reason === 'waiting_schedule') {
        return { label: '定时等待', color: 'cyan' }
      }
      if (reason === 'waiting_fact') {
        return { label: '等待前置事实', color: 'gold' }
      }
      return { label: '阻塞等待', color: 'default' }
    case 'suspended':
      if (reason === 'manual_paused') {
        return { label: '任务暂停', color: 'orange' }
      }
      if (reason === 'degraded') {
        return { label: '任务降级', color: 'error' }
      }
      return { label: '挂起冻结', color: 'warning' }
    case 'finished':
      if (reason === 'daily') {
        return { label: '今日已完结', color: 'success' }
      }
      if (reason === 'cycle') {
        return { label: '本轮已完成', color: 'default' }
      }
      return { label: '已结束', color: 'default' }
    default:
      return { label: '未知状态', color: 'default' }
  }
}

export interface TaskWaitDisplay {
  summary: string
  countdownText: string | null
  frozen: boolean
}

export function formatTaskWaitDisplay(input: {
  waitSummary?: string | null
  wakeAtMs?: number | null
  nowMs: number
  snapshotUpdatedAtMs: number
  online: boolean
  runStatus: string
}): TaskWaitDisplay {
  const summary = toCleanString(input.waitSummary)
  if (!input.wakeAtMs || !Number.isFinite(input.wakeAtMs) || input.wakeAtMs <= 0) {
    return { summary, countdownText: null, frozen: false }
  }
  const cd = formatCountdownOrFrozen({
    targetMs: input.wakeAtMs,
    nowMs: input.nowMs,
    snapshotUpdatedAtMs: input.snapshotUpdatedAtMs,
    online: input.online,
    runStatus: input.runStatus,
  })
  return {
    summary,
    countdownText: cd.text === '--' ? null : cd.text,
    frozen: cd.frozen,
  }
}

export interface NextWakeDisplay {
  visible: boolean
  kindLabel: string
  countdownText: string
  fullText: string
  frozen: boolean
}

export function formatNextWakeDisplay(input: {
  nextWakeAtMs?: number | null
  nextWakeKind?: SchedulerNextWakeKind
  nowMs: number
  snapshotUpdatedAtMs: number
  online: boolean
  runStatus: string
}): NextWakeDisplay {
  if (!input.nextWakeAtMs || !Number.isFinite(input.nextWakeAtMs) || input.nextWakeAtMs <= 0) {
    return {
      visible: false,
      kindLabel: '',
      countdownText: '--',
      fullText: '',
      frozen: false,
    }
  }
  const kindLabel =
    input.nextWakeKind === 'p0_schedule' ? 'P0 定时唤醒' : '常规休眠唤醒'
  const cd = formatCountdownOrFrozen({
    targetMs: input.nextWakeAtMs,
    nowMs: input.nowMs,
    snapshotUpdatedAtMs: input.snapshotUpdatedAtMs,
    online: input.online,
    runStatus: input.runStatus,
  })
  return {
    visible: true,
    kindLabel,
    countdownText: cd.text,
    fullText: `${kindLabel} · ${cd.text}`,
    frozen: cd.frozen,
  }
}

export interface TaskControlContext {
  isStarted: boolean
  online: boolean
  runStatus: string
}

export interface TaskPauseControlState {
  visible: boolean
  targetId: string
  nextPaused: boolean
  buttonLabel: string
  isGroupControl: boolean
  preserveSleepHint: boolean
  hintText: string
}

export interface TaskClearDegradedControlState {
  visible: boolean
  taskId: string
  buttonLabel: string
}

export interface TaskTriggerControlState {
  visible: boolean
  disabled: boolean
  taskId: string
  buttonLabel: string
  hintText: string
}

export function shouldShowPreserveSleepHint(ctx: TaskControlContext): boolean {
  if (!ctx.isStarted || !ctx.online) return true
  return (
    ctx.runStatus === 'cooling' ||
    ctx.runStatus === 'resting' ||
    ctx.runStatus === 'paused' ||
    ctx.runStatus === 'stopped' ||
    ctx.runStatus === 'offline' ||
    ctx.runStatus === 'error'
  )
}

export function resolveTaskPauseControl(
  task: Pick<NormalizedSchedulerTask, 'taskId' | 'state' | 'reason' | 'canPause'> & {
    groupId?: string
  },
  ctx: TaskControlContext
): TaskPauseControlState {
  if (!task.canPause) {
    return {
      visible: false,
      targetId: task.taskId,
      nextPaused: false,
      buttonLabel: '',
      isGroupControl: false,
      preserveSleepHint: false,
      hintText: '前置建账任务不支持暂停',
    }
  }

  const isCargoGroup =
    task.groupId === 'island.cargo' || task.taskId.startsWith('island.cargo:')
  const targetId = isCargoGroup ? 'island.cargo' : task.groupId || task.taskId
  const isGroupControl = isCargoGroup || (Boolean(task.groupId) && task.groupId !== task.taskId)
  const isCurrentlyPaused = task.state === 'suspended' && task.reason === 'manual_paused'
  const nextPaused = !isCurrentlyPaused
  const buttonLabel = isGroupControl
    ? nextPaused
      ? '暂停整组'
      : '恢复整组'
    : nextPaused
      ? '暂停'
      : '恢复'

  const preserveSleepHint = shouldShowPreserveSleepHint(ctx)
  const baseHint = isGroupControl
    ? '贸易订单按整组联动暂停/恢复，不改动期望配置'
    : '仅调整当前任务暂停态，不改动期望配置'
  const hintText = preserveSleepHint
    ? `${baseHint}；当前休眠/休息/停机态预设不打破当前休眠`
    : baseHint

  return {
    visible: true,
    targetId,
    nextPaused,
    buttonLabel,
    isGroupControl,
    preserveSleepHint,
    hintText,
  }
}

export function resolveTaskClearDegradedControl(
  task: Pick<NormalizedBootstrapTask, 'taskId' | 'canClearDegraded'>
): TaskClearDegradedControlState {
  return {
    visible: task.canClearDegraded === true,
    taskId: task.taskId,
    buttonLabel: '解除降级',
  }
}

export function resolveTaskTriggerControl(
  task: Pick<
    NormalizedSchedulerTask,
    'taskId' | 'state' | 'reason' | 'canTrigger' | 'manualTriggered'
  >,
  ctx: TaskControlContext
): TaskTriggerControlState {
  if (!task.canTrigger) {
    return {
      visible: false,
      disabled: true,
      taskId: task.taskId,
      buttonLabel: '',
      hintText: '前置建账任务不支持单独直接启动',
    }
  }

  if (
    !ctx.isStarted ||
    !ctx.online ||
    ctx.runStatus === 'stopped' ||
    ctx.runStatus === 'stopping' ||
    ctx.runStatus === 'error' ||
    ctx.runStatus === 'offline'
  ) {
    return {
      visible: true,
      disabled: true,
      taskId: task.taskId,
      buttonLabel: '立即启动',
      hintText: '请先启动角色托管后再直接启动单任务',
    }
  }

  if (ctx.runStatus === 'starting') {
    return {
      visible: true,
      disabled: true,
      taskId: task.taskId,
      buttonLabel: '立即启动',
      hintText: '角色正在启动同步中，请稍后再直接启动单任务',
    }
  }

  if (ctx.runStatus === 'paused') {
    return {
      visible: true,
      disabled: true,
      taskId: task.taskId,
      buttonLabel: '立即启动',
      hintText: '角色处于手动暂停状态，请先继续运行后再直接启动单任务',
    }
  }

  if (task.state === 'suspended' && task.reason === 'manual_paused') {
    return {
      visible: true,
      disabled: true,
      taskId: task.taskId,
      buttonLabel: '立即启动',
      hintText: '该任务处于任务暂停状态，请先恢复后再直接启动',
    }
  }

  if (task.state === 'running') {
    return {
      visible: true,
      disabled: true,
      taskId: task.taskId,
      buttonLabel: '运行中',
      hintText: '该任务当前正在运行中',
    }
  }

  if (task.manualTriggered) {
    return {
      visible: true,
      disabled: true,
      taskId: task.taskId,
      buttonLabel: '待直启',
      hintText: '已加入直启队列，即将立即执行',
    }
  }

  const isDegraded = task.state === 'suspended' && task.reason === 'degraded'
  return {
    visible: true,
    disabled: false,
    taskId: task.taskId,
    buttonLabel: '立即启动',
    hintText: isDegraded
      ? '解除本会话降级并立即单独执行该任务，倒计时按本次结果重算，不修改期望配置'
      : '立即单独执行该任务及必要前置建账，倒计时按本次执行结果重算，不顺带唤醒其他任务',
  }
}

const TASK_PREFIX_TO_MODULE_CARD: ReadonlyArray<readonly [string, string]> = [
  ['island.basic:', '登录与连接'],
  ['island.building:', '建筑'],
  ['island.farm:', '农田'],
  ['island.factory:', '工厂'],
  ['island.cargo:', '贸易港口'],
  ['guild.order:', '联盟'],
  ['island.resident:', '居民需求'],
  ['battle.trial:', '试炼副本'],
  ['welfare.daily:', '福利'],
  ['island.floater:', '资源'],
  ['island.gather.', '资源'],
]

export function mapTaskIdToModuleCard(taskId: string): string | null {
  for (const [prefix, cardName] of TASK_PREFIX_TO_MODULE_CARD) {
    if (taskId.startsWith(prefix)) return cardName
  }
  return null
}

export interface DegradedCardTaskRef {
  taskId: string
  displayName: string
  waitSummary: string
}

export function findDegradedTasksForModuleCard(
  scheduler: NormalizedSchedulerSnapshot | null,
  moduleCardName: string
): DegradedCardTaskRef[] {
  if (!scheduler || !moduleCardName) return []
  const allTasks = [...scheduler.bootstrapTasks, ...scheduler.tasks]
  const out: DegradedCardTaskRef[] = []
  for (const task of allTasks) {
    if (!task.canClearDegraded) continue
    if (mapTaskIdToModuleCard(task.taskId) === moduleCardName) {
      out.push({
        taskId: task.taskId,
        displayName: task.displayName,
        waitSummary: task.waitSummary,
      })
    }
  }
  return out
}

export function deriveSchedulerSummaryFromSnapshot(
  raw: SchedulerSnapshotPayload | null | undefined
): SchedulerSummaryPayload | null {
  const norm = normalizeSchedulerSnapshot(raw)
  if (!norm) return null
  const pausedCount = norm.tasks.filter(
    (t) => t.state === 'suspended' && t.reason === 'manual_paused'
  ).length
  const degradedCount = [...norm.tasks, ...norm.bootstrapTasks].filter(
    (t) => t.state === 'suspended' && t.reason === 'degraded'
  ).length
  return {
    queueState: norm.queueState,
    runningTaskId: norm.runningTaskId,
    runningDisplayName: norm.runningDisplayName,
    nextWakeAtMs: norm.nextWakeAtMs,
    nextWakeKind: norm.nextWakeKind,
    pausedCount,
    degradedCount,
  }
}

export interface HomeSchedulerBrief {
  visible: boolean
  text: string
  tone: 'active' | 'cooling' | 'paused' | 'degraded' | 'muted'
  isLastKnown: boolean
}

function formatApproxWakePhrase(
  nextWakeAtMs: number | null | undefined,
  nextWakeKind: SchedulerNextWakeKind | undefined,
  nowMs: number
): string | null {
  if (!nextWakeAtMs || !Number.isFinite(nextWakeAtMs) || nextWakeAtMs <= 0) {
    return null
  }
  const suffix = nextWakeKind === 'p0_schedule' ? ' P0 唤醒' : '唤醒'
  const diffSec = Math.max(0, Math.ceil((nextWakeAtMs - nowMs) / 1000))
  if (diffSec <= 0) {
    return `即将${suffix}`
  }
  if (diffSec < 60) {
    return `约 ${diffSec} 秒后${suffix}`
  }
  const mins = Math.max(1, Math.round(diffSec / 60))
  return `约 ${mins} 分钟后${suffix}`
}

export function formatHomeSchedulerBrief(
  role: {
    isStarted: boolean
    isOnline: boolean
    runStatus: string
    schedulerSummary?: SchedulerSummaryPayload | null
  },
  nowMs: number
): HomeSchedulerBrief {
  const summary = role.schedulerSummary
  if (!summary || typeof summary !== 'object') {
    return { visible: false, text: '', tone: 'muted', isLastKnown: false }
  }

  const pausedCount = Math.max(0, Number(summary.pausedCount) || 0)
  const degradedCount = Math.max(0, Number(summary.degradedCount) || 0)
  const runningName = toCleanString(summary.runningDisplayName)
  const extraParts: string[] = []
  if (degradedCount > 0) extraParts.push(`${degradedCount} 项降级`)
  if (pausedCount > 0) extraParts.push(`${pausedCount} 项暂停`)

  const isOfflineOrStopped =
    !role.isStarted ||
    !role.isOnline ||
    role.runStatus === 'stopped' ||
    role.runStatus === 'offline' ||
    role.runStatus === 'error'

  if (isOfflineOrStopped) {
    const queueHint =
      runningName ||
      (summary.queueState === 'quiescent'
        ? '队列静止'
        : summary.queueState === 'draining'
          ? '排空执行中'
          : '空闲待机')
    const parts = ['上次调度', queueHint, ...extraParts]
    return {
      visible: true,
      text: parts.join(' · '),
      tone: degradedCount > 0 ? 'degraded' : 'muted',
      isLastKnown: true,
    }
  }

  if (role.runStatus === 'cooling') {
    const wakePhrase =
      formatApproxWakePhrase(summary.nextWakeAtMs, summary.nextWakeKind, nowMs) || '等待下次唤醒'
    const parts = ['轮间冷却', wakePhrase, ...extraParts]
    return {
      visible: true,
      text: parts.join(' · '),
      tone: degradedCount > 0 ? 'degraded' : 'cooling',
      isLastKnown: false,
    }
  }

  if (role.runStatus === 'resting') {
    const parts = ['托管休息', '时间窗外待命', ...extraParts]
    return {
      visible: true,
      text: parts.join(' · '),
      tone: degradedCount > 0 ? 'degraded' : 'muted',
      isLastKnown: false,
    }
  }

  if (role.runStatus === 'paused') {
    const parts = ['手动暂停', runningName ? `停于 ${runningName}` : '会话已保留', ...extraParts]
    return {
      visible: true,
      text: parts.join(' · '),
      tone: degradedCount > 0 ? 'degraded' : 'paused',
      isLastKnown: false,
    }
  }

  if (role.runStatus === 'yielding') {
    const parts = ['人工退让', runningName ? `让出 ${runningName}` : '等待本机空闲', ...extraParts]
    return {
      visible: true,
      text: parts.join(' · '),
      tone: degradedCount > 0 ? 'degraded' : 'paused',
      isLastKnown: false,
    }
  }

  const activeHeadline = runningName
    ? ['运行中', runningName]
    : summary.queueState === 'quiescent'
      ? [
          '队列静止',
          formatApproxWakePhrase(summary.nextWakeAtMs, summary.nextWakeKind, nowMs) || '待命',
        ]
      : ['运行中', summary.queueState === 'draining' ? '队列排空中' : '待命']

  return {
    visible: true,
    text: [...activeHeadline, ...extraParts].join(' · '),
    tone: degradedCount > 0 ? 'degraded' : 'active',
    isLastKnown: false,
  }
}

export const LOG_POLL_FAST_INTERVAL_MS = 4_000
export const LOG_POLL_SLOW_INTERVAL_MS = 45_000

export interface AdaptiveLogPollContext {
  drawerOpen: boolean
  isStarted: boolean
  online: boolean
  runStatus: string
  queueState?: string | null
  startupActive?: boolean
  hasManualTriggerPending?: boolean
}

export function resolveAdaptiveLogPollIntervalMs(ctx: AdaptiveLogPollContext): number {
  if (!ctx.drawerOpen) {
    return LOG_POLL_SLOW_INTERVAL_MS
  }
  if (
    ctx.startupActive ||
    ctx.hasManualTriggerPending ||
    ctx.runStatus === 'starting' ||
    ctx.runStatus === 'stopping'
  ) {
    return LOG_POLL_FAST_INTERVAL_MS
  }
  if (!ctx.isStarted || !ctx.online) {
    return LOG_POLL_SLOW_INTERVAL_MS
  }
  if (ctx.runStatus !== 'running') {
    return LOG_POLL_SLOW_INTERVAL_MS
  }
  if (ctx.queueState === 'quiescent' || ctx.queueState === 'idle') {
    return LOG_POLL_SLOW_INTERVAL_MS
  }
  return LOG_POLL_FAST_INTERVAL_MS
}

export function formatAdaptivePollCaption(intervalMs: number): string {
  const sec = Math.max(1, Math.round(intervalMs / 1000))
  const modeLabel = intervalMs <= 5_000 ? '活跃排空' : '低频待机'
  return `自适应刷新 · ${sec}秒（${modeLabel}，后台暂停）`
}

export function applySchedulerControlResult(
  prev: RuntimeProjectionState,
  result: {
    scheduler?: SchedulerSnapshotPayload | null
    revision?: number
    runStatus?: string
    startupReadyAtMs?: number | null
    serverNowMs?: number
  }
): RuntimeProjectionState {
  const nextRevision =
    typeof result.revision === 'number' && Number.isFinite(result.revision) && result.revision > 0
      ? Math.max(prev.revision ?? 0, result.revision)
      : prev.revision
  const nextScheduler =
    result.scheduler !== undefined ? result.scheduler : prev.scheduler
  const nextRunStatus =
    typeof result.runStatus === 'string' && result.runStatus.trim()
      ? result.runStatus.trim()
      : prev.runStatus
  const nextStartupReadyAtMs =
    result.startupReadyAtMs !== undefined ? result.startupReadyAtMs : prev.startupReadyAtMs
  const nextServerNowMs =
    typeof result.serverNowMs === 'number' && Number.isFinite(result.serverNowMs)
      ? result.serverNowMs
      : prev.serverNowMs
  return {
    ...prev,
    revision: nextRevision,
    runStatus: nextRunStatus,
    startupReadyAtMs: nextStartupReadyAtMs,
    serverNowMs: nextServerNowMs,
    scheduler: nextScheduler,
  }
}
