import type {
  PlayerRecordItem,
  RedeemLedgerStatus,
  RoleProfile,
  RoleRunStatus,
} from '../types/console'
import { getStartupRemainingSeconds, isStartupGraceWaiting } from './roleProfileDomain'

export const FAST_POLL_INTERVAL_MS = 1000
export const FAST_POLL_WINDOW_MS = 8000
export const REGULAR_POLL_INTERVAL_MS = 10_000

const BATCH_SPLIT_RE = /[\r\n,;，；]+/

const CLEARED_RUNTIME_FIELDS = {
  startupReadyAtMs: null,
  startupGraceWaiting: false,
  yieldReason: null,
  yieldSource: null,
  yieldForegroundApp: null,
}

export function getServerClockOffsetMs(serverNowMs: number | undefined, clientNowMs: number): number {
  return typeof serverNowMs === 'number' && Number.isFinite(serverNowMs)
    ? serverNowMs - clientNowMs
    : 0
}

export function applyOptimisticStartTransition(role: RoleProfile): RoleProfile {
  return {
    ...role,
    isStarted: true,
    runStatus: 'starting',
  }
}

export function applyOptimisticStopTransition(role: RoleProfile): RoleProfile {
  return {
    ...role,
    ...CLEARED_RUNTIME_FIELDS,
    isStarted: false,
    runStatus: 'stopping',
  }
}

export function applyOptimisticPauseTransition(role: RoleProfile): RoleProfile {
  return { ...role, ...CLEARED_RUNTIME_FIELDS, runStatus: 'paused' }
}

const ACTIVE_ONLINE_SUBSTATES: ReadonlySet<RoleRunStatus> = new Set([
  'running',
  'cooling',
  'yielding',
  'paused',
  'resting',
])

function mapRecordToRunStatus(rec: PlayerRecordItem, currentStatus: RoleRunStatus): RoleRunStatus {
  const rtStatus = rec.runtime?.status || rec.status
  if (rtStatus === 'error' || rec.status === 'error') {
    return 'error'
  }
  if (!rec.isStarted) {
    if (rtStatus === 'stopping' || rec.runtime?.syncing) {
      return 'stopping'
    }
    return 'stopped'
  }
  if (rec.isOnline) {
    if (ACTIVE_ONLINE_SUBSTATES.has(rtStatus as RoleRunStatus)) {
      return rtStatus as RoleRunStatus
    }
    return 'running'
  }
  if (rtStatus === 'starting' || currentStatus === 'starting' || rec.runtime?.syncing) {
    return rtStatus === 'offline' ? 'offline' : 'starting'
  }
  return 'offline'
}

export function reconcileRolesWithPlayerRecords(
  roles: ReadonlyArray<RoleProfile>,
  records: ReadonlyArray<PlayerRecordItem>
): RoleProfile[] {
  if (records.length === 0) {
    return [...roles]
  }
  const recById = new Map<number, PlayerRecordItem>()
  for (const rec of records) {
    recById.set(rec.id, rec)
  }

  return roles.map((role) => {
    const rec = recById.get(role.id)
    if (!rec) return role

    const nextRunStatus = mapRecordToRunStatus(rec, role.runStatus)
    return {
      ...role,
      isStarted: rec.isStarted,
      isOnline: rec.isOnline,
      runStatus: nextRunStatus,
      epoch: rec.runtime?.epoch ?? role.epoch ?? null,
      startupReadyAtMs: rec.runtime?.startupReadyAtMs ?? null,
      startupGraceWaiting: Boolean(rec.runtime?.startupGraceWaiting),
      serverNowMs: rec.runtime?.serverNowMs,
      yieldReason: rec.runtime?.yieldReason ?? null,
      yieldSource: rec.runtime?.yieldSource ?? null,
      yieldForegroundApp: rec.runtime?.yieldForegroundApp ?? null,
      roleCard: rec.record?.roleCard ? { ...role.roleCard, ...rec.record.roleCard } : role.roleCard,
      schedulerSummary:
        rec.runtime?.schedulerSummary ?? role.schedulerSummary ?? null,
    }
  })
}

export function resolveNextHomePollDelayMs(
  roles: ReadonlyArray<
    Pick<RoleProfile, 'runStatus'> &
      Partial<Pick<RoleProfile, 'isStarted' | 'startupReadyAtMs' | 'startupGraceWaiting'>>
  >,
  nowMs: number,
  fastPollUntilMs: number,
  serverClockOffsetMs = 0
): number {
  if (nowMs < fastPollUntilMs) {
    return FAST_POLL_INTERVAL_MS
  }
  const needsFastPolling = roles.some(
    ({ isStarted = false, runStatus, startupReadyAtMs, startupGraceWaiting }) =>
      runStatus === 'starting' || runStatus === 'stopping' ||
      getStartupRemainingSeconds(
        { isStarted, runStatus, startupReadyAtMs }, nowMs + serverClockOffsetMs
      ) !== null ||
      isStartupGraceWaiting({ isStarted, runStatus, startupGraceWaiting })
  )
  return needsFastPolling ? FAST_POLL_INTERVAL_MS : REGULAR_POLL_INTERVAL_MS
}

export function previewBatchRedeemCodeInput(
  rawText: string,
  existingCodes: ReadonlyArray<string>
): {
  uniqueNewCodes: string[]
  inBatchDuplicates: string[]
  alreadyRegisteredDuplicates: string[]
} {
  const existingNormSet = new Set(existingCodes.map((c) => c.trim().toUpperCase()).filter(Boolean))
  const seenInBatch = new Set<string>()
  const uniqueNewCodes: string[] = []
  const inBatchDuplicates: string[] = []
  const alreadyRegisteredDuplicates: string[] = []

  for (const part of rawText.split(BATCH_SPLIT_RE)) {
    const trimmed = part.trim()
    if (!trimmed) continue
    const norm = trimmed.toUpperCase()
    if (existingNormSet.has(norm)) {
      alreadyRegisteredDuplicates.push(trimmed)
      continue
    }
    if (seenInBatch.has(norm)) {
      inBatchDuplicates.push(trimmed)
      continue
    }
    seenInBatch.add(norm)
    uniqueNewCodes.push(trimmed)
  }

  return {
    uniqueNewCodes,
    inBatchDuplicates,
    alreadyRegisteredDuplicates,
  }
}

export function deriveRedeemLedgerBadge(status: RedeemLedgerStatus): {
  label: string
  color: string
  bgColor: string
  canRetry: boolean
} {
  switch (status) {
    case 'redeemed':
      return {
        label: '已兑换',
        color: '#166534',
        bgColor: '#dcfce7',
        canRetry: false,
      }
    case 'skipped_expired':
      return {
        label: '过期熔断跳过',
        color: '#991b1b',
        bgColor: '#fee2e2',
        canRetry: false,
      }
    case 'skipped_claimed':
      return {
        label: '已领过跳过',
        color: '#475569',
        bgColor: '#e2e8f0',
        canRetry: false,
      }
    case 'failed':
      return {
        label: '兑换失败',
        color: '#b45309',
        bgColor: '#fef3c7',
        canRetry: true,
      }
    case 'pending':
    default:
      return {
        label: '待领取',
        color: '#0369a1',
        bgColor: '#e0f2fe',
        canRetry: false,
      }
  }
}
