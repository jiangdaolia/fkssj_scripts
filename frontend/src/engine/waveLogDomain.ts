import { normalizeModuleCategory } from './logDrawerDomain'
import type {
  WaveInterruptItem,
  WaveIssueItem,
  WaveLogItem,
  WaveLogsResponse,
  WaveLogSummaryStats,
  WaveStatus,
  WaveStreamState,
  WaveTaskDetailGroup,
  WaveTaskItem,
  WaveWakeKind,
} from '../types/logDrawer'

export const DETAIL_GROUP_INLINE_LIMIT = 5

export function createEmptyWaveSummary(): WaveLogSummaryStats {
  return {
    totalWaves: 0,
    issueWaves: 0,
    runningWaves: 0,
    avgActiveDurationMs: 0,
  }
}

export function createInitialWaveStreamState(): WaveStreamState {
  return {
    activeModule: null,
    issuesOnly: false,
    epoch: null,
    waves: [],
    bufferedWaves: [],
    nextOlderCursor: null,
    liveCursor: null,
    hasMore: false,
    availableFrom: null,
    summary: createEmptyWaveSummary(),
    moduleCounts: {},
  }
}

function buildWaveModuleCountsMap(resp: WaveLogsResponse): Record<string, number> {
  const counts: Record<string, number> = {}
  for (const item of resp.modules ?? []) {
    if (!item?.module) continue
    const cat = normalizeModuleCategory(item.module)
    counts[cat] = (counts[cat] ?? 0) + (Number(item.count) || 0)
  }
  return counts
}

function deduplicateWavesDesc(items: ReadonlyArray<WaveLogItem>): WaveLogItem[] {
  const byId = new Map<string, WaveLogItem>()
  const orderedIds: string[] = []
  for (const w of items) {
    if (!w || typeof w.waveId !== 'string' || !Number.isFinite(w.startedAt)) {
      continue
    }
    if (!byId.has(w.waveId)) {
      orderedIds.push(w.waveId)
      byId.set(w.waveId, w)
    } else {
      const prev = byId.get(w.waveId)!
      if ((w.updatedAt ?? 0) >= (prev.updatedAt ?? 0)) {
        byId.set(w.waveId, w)
      }
    }
  }
  return orderedIds
    .map((id) => byId.get(id)!)
    .sort((a, b) => b.startedAt - a.startedAt || (b.seq ?? 0) - (a.seq ?? 0))
}

function normalizeSummary(raw: WaveLogsResponse['summary'] | undefined): WaveLogSummaryStats {
  if (!raw || typeof raw !== 'object') return createEmptyWaveSummary()
  return {
    totalWaves: Math.max(0, Number(raw.totalWaves) || 0),
    issueWaves: Math.max(0, Number(raw.issueWaves) || 0),
    runningWaves: Math.max(0, Number(raw.runningWaves) || 0),
    avgActiveDurationMs: Math.max(0, Number(raw.avgActiveDurationMs) || 0),
  }
}

export function applyInitialOrResetWavePage(
  prev: WaveStreamState,
  resp: WaveLogsResponse,
  activeModule: string | null,
  issuesOnly: boolean
): WaveStreamState {
  return {
    activeModule,
    issuesOnly,
    epoch: resp.epoch || prev.epoch,
    waves: deduplicateWavesDesc(resp.waves ?? []),
    bufferedWaves: [],
    nextOlderCursor: resp.nextCursor ?? null,
    liveCursor: resp.liveCursor ?? resp.nextCursor ?? null,
    hasMore: Boolean(resp.hasMore),
    availableFrom: Number(resp.availableFrom) || prev.availableFrom,
    summary: normalizeSummary(resp.summary),
    moduleCounts: buildWaveModuleCountsMap(resp),
  }
}

export function applyOlderWavePage(
  prev: WaveStreamState,
  resp: WaveLogsResponse
): WaveStreamState {
  return {
    ...prev,
    epoch: resp.epoch || prev.epoch,
    waves: deduplicateWavesDesc([...prev.waves, ...(resp.waves ?? [])]),
    nextOlderCursor: resp.nextCursor ?? prev.nextOlderCursor,
    liveCursor: prev.liveCursor ?? resp.liveCursor ?? null,
    hasMore: Boolean(resp.hasMore),
    availableFrom: Number(resp.availableFrom) || prev.availableFrom,
    summary: resp.summary ? normalizeSummary(resp.summary) : prev.summary,
    moduleCounts:
      resp.modules && resp.modules.length > 0 ? buildWaveModuleCountsMap(resp) : prev.moduleCounts,
  }
}

/**
 * 合并头页波次刷新：
 * - 已展示在列表中的波次（如正在执行的 `running` 波次）原地更新最新任务与耗时；
 * - 尚未展示的全新波次：若在顶端则直接插入顶部，若用户正在下翻旧波次则暂存到待读缓冲区。
 */
export function applyRefreshedWaveHeadPage(
  prev: WaveStreamState,
  resp: WaveLogsResponse,
  isAtTop: boolean
): WaveStreamState {
  const incoming = deduplicateWavesDesc(resp.waves ?? [])
  const nextLive = resp.liveCursor ?? resp.nextCursor ?? prev.liveCursor
  const nextSummary = resp.summary ? normalizeSummary(resp.summary) : prev.summary
  const nextCounts =
    resp.modules && resp.modules.length > 0 ? buildWaveModuleCountsMap(resp) : prev.moduleCounts

  if (incoming.length === 0) {
    return {
      ...prev,
      epoch: resp.epoch || prev.epoch,
      liveCursor: nextLive,
      summary: nextSummary,
      moduleCounts: nextCounts,
    }
  }

  const incomingById = new Map<string, WaveLogItem>(incoming.map((w) => [w.waveId, w]))
  const existingIds = new Set<string>(prev.waves.map((w) => w.waveId))
  const updatedExisting = prev.waves.map((w) => incomingById.get(w.waveId) ?? w)
  const brandNew = incoming.filter((w) => !existingIds.has(w.waveId))

  if (isAtTop) {
    return {
      ...prev,
      epoch: resp.epoch || prev.epoch,
      waves: deduplicateWavesDesc([...brandNew, ...updatedExisting]),
      bufferedWaves: [],
      nextOlderCursor: prev.nextOlderCursor ?? resp.nextCursor ?? null,
      liveCursor: nextLive,
      hasMore: prev.hasMore || Boolean(resp.hasMore),
      availableFrom: Number(resp.availableFrom) || prev.availableFrom,
      summary: nextSummary,
      moduleCounts: nextCounts,
    }
  }

  const bufferedById = new Map<string, WaveLogItem>(prev.bufferedWaves.map((w) => [w.waveId, w]))
  for (const w of brandNew) {
    bufferedById.set(w.waveId, w)
  }

  return {
    ...prev,
    epoch: resp.epoch || prev.epoch,
    waves: deduplicateWavesDesc(updatedExisting),
    bufferedWaves: deduplicateWavesDesc(Array.from(bufferedById.values())),
    liveCursor: nextLive,
    availableFrom: Number(resp.availableFrom) || prev.availableFrom,
    summary: nextSummary,
    moduleCounts: nextCounts,
  }
}

export function flushBufferedWavesToTop(prev: WaveStreamState): WaveStreamState {
  if (prev.bufferedWaves.length === 0) return prev
  return {
    ...prev,
    waves: deduplicateWavesDesc([...prev.bufferedWaves, ...prev.waves]),
    bufferedWaves: [],
  }
}

export function formatBufferedWavesBannerText(bufferedCount: number): string {
  if (bufferedCount <= 0) return ''
  return `有 ${bufferedCount} 波新记录，点击查看`
}

export function formatDurationMs(rawMs: number | null | undefined): string {
  const ms = Math.max(0, Number(rawMs) || 0)
  if (ms === 0) return '0秒'
  if (ms < 100) return '<0.1秒'
  if (ms < 10_000) {
    return `${(ms / 1000).toFixed(1)}秒`
  }
  if (ms < 60_000) {
    const secs = ms / 1000
    return Number.isInteger(Math.round(secs * 10) / 10)
      ? `${Math.round(secs)}秒`
      : `${secs.toFixed(1)}秒`
  }
  const totalSec = Math.round(ms / 1000)
  const hours = Math.floor(totalSec / 3600)
  const mins = Math.floor((totalSec % 3600) / 60)
  const secs = totalSec % 60
  if (hours > 0) {
    return mins > 0 ? `${hours}小时${mins}分` : `${hours}小时`
  }
  return secs > 0 ? `${mins}分${secs}秒` : `${mins}分`
}

export interface WaveStatusBadge {
  label: string
  tone: 'running' | 'success' | 'info' | 'warning' | 'error' | 'muted'
}

export function formatWaveStatusBadge(status: WaveStatus): WaveStatusBadge {
  switch (status) {
    case 'running':
      return { label: '执行中', tone: 'running' }
    case 'completed':
      return { label: '正常完成', tone: 'success' }
    case 'completed_with_issues':
      return { label: '完成（有异常）', tone: 'warning' }
    case 'restarted_completed':
      return { label: '重开完成', tone: 'info' }
    case 'interrupted_stopped':
      return { label: '中途停止', tone: 'muted' }
    case 'circuit_breaker':
      return { label: '安全熔断', tone: 'error' }
    default:
      return { label: status || '已完成', tone: 'muted' }
  }
}

export function formatWakeKindLabel(wakeKind: WaveWakeKind): string {
  switch (wakeKind) {
    case 'cold_start':
      return '首次启动'
    case 'regular':
      return '定时唤醒'
    case 'p0_schedule':
      return 'P0 提前'
    case 'guard_recovery':
      return '恢复巡检'
    case 'manual_trigger':
      return '手动直启'
    case 'incident':
      return '突发异常'
    default:
      return ''
  }
}

export function formatIssueCategoryLabel(category: string): string {
  switch (category) {
    case 'task_degraded':
      return '任务降级'
    case 'building_degraded':
      return '建筑定位失败'
    case 'module_degraded':
      return '模块降级'
    case 'preempt_timeout':
      return '撤回超时'
    case 'no_progress':
      return '无进展告警'
    case 'hud_gate':
      return '主界面门禁'
    case 'circuit_breaker':
      return '安全熔断'
    case 'interrupt_limit':
      return '重开超限'
    default:
      return '异常告警'
  }
}

export function formatInterruptEntryText(item: WaveInterruptItem): string {
  const kindLabel =
    item.kind === 'yield'
      ? '人工退让'
      : item.kind === 'pause'
        ? '手动暂停'
        : item.kind === 'reconnect'
          ? '断线重连'
          : item.kind === 'hosting_window_ended'
            ? '托管窗结束'
            : item.kind === 'stopped'
              ? '停止托管'
              : '中断'
  const parts: string[] = [kindLabel]
  if (item.interruptedTaskName) {
    parts.push(`中断「${item.interruptedTaskName}」`)
  }
  if (item.reason && item.reason !== kindLabel) {
    parts.push(item.reason)
  }
  if (item.waitDurationMs && item.waitDurationMs > 0) {
    parts.push(`等待 ${formatDurationMs(item.waitDurationMs)} 后重开`)
  }
  return parts.join(' · ')
}

export interface PartitionedWaveTasks {
  actionTasks: WaveTaskItem[]
  issueTasks: WaveTaskItem[]
  noopTasks: WaveTaskItem[]
  noopTotalDurationMs: number
  taskDurationById: Record<string, number>
}

function bucketWaveTasks(tasks: ReadonlyArray<WaveTaskItem>): PartitionedWaveTasks {
  const actionTasks: WaveTaskItem[] = []
  const issueTasks: WaveTaskItem[] = []
  const noopTasks: WaveTaskItem[] = []
  const taskDurationById: Record<string, number> = {}
  let noopTotalDurationMs = 0

  for (const t of tasks) {
    const dur = Math.max(0, Number(t.durationMs) || 0)
    if (t.taskId) {
      taskDurationById[t.taskId] = (taskDurationById[t.taskId] ?? 0) + dur
    }
    if (t.kind === 'action') {
      actionTasks.push(t)
    } else if (t.kind === 'issue') {
      issueTasks.push(t)
    } else {
      noopTasks.push(t)
      noopTotalDurationMs += dur
    }
  }

  return {
    actionTasks,
    issueTasks,
    noopTasks,
    noopTotalDurationMs,
    taskDurationById,
  }
}

export function partitionWaveTasks(wave: WaveLogItem): PartitionedWaveTasks {
  return bucketWaveTasks(wave.tasks ?? [])
}

export function resolveWaveDisplayDurations(
  wave: WaveLogItem,
  nowMs: number
): {
  activeMs: number
  totalMs: number
  waitMs: number
  showWaitSpan: boolean
} {
  if (wave.status === 'running' && wave.endedAt === null) {
    const liveTotal = Math.max(wave.totalDurationMs || 0, Math.max(0, nowMs - wave.startedAt))
    const waitMs = Math.max(0, wave.waitDurationMs || 0)
    const activeMs =
      waitMs > 0
        ? Math.max(wave.activeDurationMs || 0, Math.max(0, liveTotal - waitMs))
        : liveTotal
    return {
      activeMs,
      totalMs: liveTotal,
      waitMs,
      showWaitSpan: waitMs >= 1000 || wave.yieldCount > 0 || wave.pauseCount > 0,
    }
  }
  const activeMs = Math.max(0, wave.activeDurationMs || 0)
  const totalMs = Math.max(activeMs, wave.totalDurationMs || 0)
  const waitMs = Math.max(0, wave.waitDurationMs || Math.max(0, totalMs - activeMs))
  const showWaitSpan =
    (waitMs >= 1000 && totalMs - activeMs >= 1000) ||
    wave.yieldCount > 0 ||
    wave.pauseCount > 0
  return {
    activeMs,
    totalMs,
    waitMs,
    showWaitSpan,
  }
}

export function formatWaveNextStateHint(wave: WaveLogItem): string {
  if (wave.status === 'running') return ''
  const wakeTime =
    wave.nextWakeAt && Number.isFinite(wave.nextWakeAt) && wave.nextWakeAt > 0
      ? new Date(wave.nextWakeAt).toLocaleTimeString('zh-CN', { hour12: false })
      : ''
  if (wave.nextState === 'cooling') {
    const wakeTag = wave.nextWakeKind === 'p0_schedule' ? '下次 P0 唤醒' : '下次唤醒'
    return wakeTime ? `进入轮间冷却 · ${wakeTag} ${wakeTime}` : '进入轮间冷却'
  }
  if (wave.nextState === 'resting') {
    return wakeTime ? `进入托管休息 · 预计复工 ${wakeTime}` : '进入托管休息'
  }
  if (wave.nextState === 'error' || wave.status === 'circuit_breaker') {
    return '已触发安全熔断并停机'
  }
  if (wave.nextState === 'stopped' || wave.status === 'interrupted_stopped') {
    return '已停止托管'
  }
  return ''
}

export interface FormattedDetailGroup {
  label: string
  text: string
  totalItems: number
  truncated: boolean
}

export function formatDetailGroupInline(
  group: WaveTaskDetailGroup,
  expanded: boolean,
  limit: number = DETAIL_GROUP_INLINE_LIMIT
): FormattedDetailGroup {
  const items = Array.isArray(group.items) ? group.items : []
  const maxItems = Math.max(1, limit)
  const truncated = !expanded && items.length > maxItems
  const visible = truncated ? items.slice(0, maxItems) : items
  const body = visible.map((it) => `${it.name}×${it.count}`).join('、')
  const suffix = truncated ? ` 等共 ${items.length} 项` : ''
  return {
    label: group.label,
    text: `${group.label} ${body}${suffix}`,
    totalItems: items.length,
    truncated,
  }
}

export interface WaveRoundSegment {
  roundIndex: number
  statusLabel: string
  actionTasks: WaveTaskItem[]
  issueTasks: WaveTaskItem[]
  issues: WaveIssueItem[]
  noopTasks: WaveTaskItem[]
  noopTotalDurationMs: number
  roundDurationMs: number
  trailingInterrupts: WaveInterruptItem[]
}

export interface GroupedWaveRounds {
  isMultiRound: boolean
  preRoundInterrupts: WaveInterruptItem[]
  unassignedIssues: WaveIssueItem[]
  rounds: WaveRoundSegment[]
  taskDurationById: Record<string, number>
}

export function groupWaveByRounds(wave: WaveLogItem): GroupedWaveRounds {
  const taskDurationById: Record<string, number> = {}
  const maxTaskRound = (wave.tasks ?? []).reduce(
    (acc, t) => Math.max(acc, Number(t.roundIndex) || 1),
    0
  )
  const maxRound = Math.max(Number(wave.roundsStarted) || 0, maxTaskRound)
  const isMultiRound = maxRound > 1

  const preRoundInterrupts: WaveInterruptItem[] = []
  const interruptsByRound = new Map<number, WaveInterruptItem[]>()
  for (const intr of wave.interrupts ?? []) {
    const rIdx = Number(intr.roundIndex) || 0
    if (rIdx <= 0) {
      preRoundInterrupts.push(intr)
    } else {
      const list = interruptsByRound.get(rIdx) ?? []
      list.push(intr)
      interruptsByRound.set(rIdx, list)
    }
  }

  const unassignedIssues: WaveIssueItem[] = []
  const issuesByRound = new Map<number, WaveIssueItem[]>()
  for (const iss of wave.issues ?? []) {
    const rIdx = Number(iss.roundIndex) || 0
    if (rIdx <= 0 || !isMultiRound) {
      unassignedIssues.push(iss)
    } else {
      const list = issuesByRound.get(rIdx) ?? []
      list.push(iss)
      issuesByRound.set(rIdx, list)
    }
  }

  const rounds: WaveRoundSegment[] = []
  const roundCount = Math.max(1, maxRound)
  for (let r = 1; r <= roundCount; r += 1) {
    const roundTasks = (wave.tasks ?? []).filter((t) => (Number(t.roundIndex) || 1) === r)
    const bucketed = bucketWaveTasks(roundTasks)
    let roundDurationMs = 0
    for (const t of roundTasks) {
      roundDurationMs += Math.max(0, Number(t.durationMs) || 0)
    }
    for (const [tid, dur] of Object.entries(bucketed.taskDurationById)) {
      taskDurationById[tid] = (taskDurationById[tid] ?? 0) + dur
    }

    const trailingInterrupts = interruptsByRound.get(r) ?? []
    const roundIssues = isMultiRound ? issuesByRound.get(r) ?? [] : []
    const isLastRound = r === roundCount
    let statusLabel = '完成'
    if (trailingInterrupts.length > 0) {
      const firstKind = trailingInterrupts[0].kind
      statusLabel =
        firstKind === 'yield'
          ? '退让中断'
          : firstKind === 'pause'
            ? '暂停中断'
            : '中途中断'
    } else if (isLastRound && wave.status === 'running') {
      statusLabel = '执行中'
    } else if (roundIssues.length > 0 || (isLastRound && wave.status === 'circuit_breaker')) {
      statusLabel = '有异常'
    } else if (r > 1) {
      statusLabel = '重开完成'
    }

    rounds.push({
      roundIndex: r,
      statusLabel,
      actionTasks: bucketed.actionTasks,
      issueTasks: bucketed.issueTasks,
      issues: roundIssues,
      noopTasks: bucketed.noopTasks,
      noopTotalDurationMs: bucketed.noopTotalDurationMs,
      roundDurationMs,
      trailingInterrupts,
    })
  }

  return {
    isMultiRound,
    preRoundInterrupts,
    unassignedIssues,
    rounds,
    taskDurationById,
  }
}

export function formatWaveDiagnosticText(wave: WaveLogItem): string {
  const lines: string[] = []
  const statusBadge = formatWaveStatusBadge(wave.status)
  const wakeLabel = formatWakeKindLabel(wave.wakeKind)
  const startedStr =
    wave.startedAt > 0
      ? new Date(wave.startedAt).toLocaleString('zh-CN', { hour12: false })
      : '--'
  const waveTitle = wave.wakeKind === 'incident' ? '突发异常' : `第 ${wave.waveNo} 波`
  lines.push(
    `【${waveTitle}】${startedStr} | ${statusBadge.label}${wakeLabel ? ` | ${wakeLabel}` : ''} | 会话 ${wave.epoch}`
  )

  const dur = resolveWaveDisplayDurations(wave, wave.endedAt ?? wave.updatedAt ?? Date.now())
  const durParts = [`实际执行 ${formatDurationMs(dur.activeMs)}`]
  if (dur.showWaitSpan) {
    durParts.push(`含等待总跨度 ${formatDurationMs(dur.totalMs)}`)
    durParts.push(`等待 ${formatDurationMs(dur.waitMs)}`)
  }
  if (wave.hudGateDurationMs > 0) {
    durParts.push(`门禁 ${formatDurationMs(wave.hudGateDurationMs)}（${wave.hudGateRuns || 1}次）`)
  }
  lines.push(`耗时：${durParts.join(' · ')}`)

  if ((wave.issues ?? []).length > 0) {
    lines.push(`异常问题（${wave.issues.length}）：`)
    for (const iss of wave.issues) {
      const cat = formatIssueCategoryLabel(iss.category)
      const snap = iss.snapshotPath ? ` [截图: ${iss.snapshotPath}]` : ''
      const fc = iss.faultCode ? ` (${iss.faultCode})` : ''
      lines.push(`- [${cat}][${iss.module}] ${iss.title}${fc}${iss.detail ? `：${iss.detail}` : ''}${snap}`)
    }
  } else {
    lines.push('异常问题：无')
  }

  if ((wave.interrupts ?? []).length > 0) {
    lines.push(`中断与重开（${wave.interrupts.length}）：`)
    for (const intr of wave.interrupts) {
      lines.push(`- ${formatInterruptEntryText(intr)}`)
    }
  }

  const grouped = groupWaveByRounds(wave)
  const formatTaskLine = (t: WaveTaskItem): string => {
    const detailTexts = (t.detailGroups ?? []).map((g) => formatDetailGroupInline(g, true).text)
    const gainTexts = (t.gains ?? []).map((g) => `+${g.name}×${g.count}`)
    const kvTexts = (t.kv ?? []).map((kv) => `${kv.label}:${kv.value}`)
    const extras = [
      ...detailTexts,
      ...(gainTexts.length > 0 ? [`产出 ${gainTexts.join('、')}`] : []),
      ...(kvTexts.length > 0 ? [kvTexts.join(' · ')] : []),
    ]
    const bodyParts = [t.summary || t.title, ...extras].filter(Boolean)
    return `- [${t.module}] ${t.displayName} (${formatDurationMs(t.durationMs)})：${bodyParts.join('；')}`
  }

  if (grouped.isMultiRound) {
    for (const r of grouped.rounds) {
      lines.push(`第 ${r.roundIndex} 轮（${r.statusLabel} · ${formatDurationMs(r.roundDurationMs)}）：`)
      for (const t of [...r.actionTasks, ...r.issueTasks, ...r.noopTasks]) {
        lines.push(`  ${formatTaskLine(t)}`)
      }
    }
  } else {
    const part = partitionWaveTasks(wave)
    if (part.actionTasks.length > 0) {
      lines.push(`实质动作（${part.actionTasks.length}）：`)
      for (const t of part.actionTasks) {
        lines.push(formatTaskLine(t))
      }
    }
    if (part.issueTasks.length > 0) {
      lines.push(`异常任务（${part.issueTasks.length}）：`)
      for (const t of part.issueTasks) {
        lines.push(formatTaskLine(t))
      }
    }
    if (part.noopTasks.length > 0) {
      lines.push(
        `无事检视（${part.noopTasks.length} 项，共 ${formatDurationMs(part.noopTotalDurationMs)}）：`
      )
      for (const t of part.noopTasks) {
        lines.push(formatTaskLine(t))
      }
    }
  }

  const nextHint = formatWaveNextStateHint(wave)
  if (nextHint) {
    lines.push(`后续状态：${nextHint}`)
  }
  return lines.join('\n')
}
