import { reactive } from 'vue'
import { gameAccountsApi } from '../api/gameAccountsApi'
import {
  FAST_POLL_WINDOW_MS,
  getServerClockOffsetMs,
  reconcileRolesWithPlayerRecords,
  resolveNextHomePollDelayMs,
} from '../engine/roleLifecycleDomain'
import { deriveSchedulerSummaryFromSnapshot } from '../engine/schedulerOverviewDomain'
import type { RoleProfile, RoleRuntimeFields, SchedulerSummaryPayload } from '../types/console'
import type { SchedulerSnapshotPayload } from '../types/logDrawer'

const STARTUP_TRANSITION_FAST_POLL_MS = 3500

export const rolePollingStore = reactive({
  roles: [] as RoleProfile[],
  busyRoleIds: [] as number[],
  fastPollUntilMs: 0,
  serverClockOffsetMs: 0,
})

let pollTimerId: ReturnType<typeof setTimeout> | null = null
let pollingActive = false
let pollInFlight: Promise<void> | null = null
let pollAfterCurrent: Promise<void> | null = null
let visibilityListenerAttached = false

export function setRoleBusy(id: number, busy: boolean): void {
  if (busy) {
    if (!rolePollingStore.busyRoleIds.includes(id)) {
      rolePollingStore.busyRoleIds.push(id)
    }
  } else {
    rolePollingStore.busyRoleIds = rolePollingStore.busyRoleIds.filter((x) => x !== id)
  }
}

function clearPollTimer(): void {
  if (pollTimerId !== null) {
    clearTimeout(pollTimerId)
    pollTimerId = null
  }
}

export function updateServerClock(samples: ReadonlyArray<RoleRuntimeFields | undefined>): void {
  const serverNowMs = samples.find((sample) => Number.isFinite(sample?.serverNowMs))?.serverNowMs
  rolePollingStore.serverClockOffsetMs = getServerClockOffsetMs(serverNowMs, Date.now())
}

export function applyRoleResponse(updated: RoleProfile): void {
  updateServerClock([updated])
  const index = rolePollingStore.roles.findIndex((role) => role.id === updated.id)
  if (index >= 0) rolePollingStore.roles[index] = updated
}

function isSameSchedulerSummary(
  prev: SchedulerSummaryPayload | null | undefined,
  next: SchedulerSummaryPayload
): boolean {
  if (!prev) return false
  return (
    prev.queueState === next.queueState &&
    prev.runningTaskId === next.runningTaskId &&
    prev.runningDisplayName === next.runningDisplayName &&
    prev.nextWakeAtMs === next.nextWakeAtMs &&
    prev.nextWakeKind === next.nextWakeKind &&
    prev.pausedCount === next.pausedCount &&
    prev.degradedCount === next.degradedCount
  )
}

export function syncRoleSchedulerSummary(
  accountId: number,
  scheduler: SchedulerSnapshotPayload | null | undefined
): void {
  const summary = deriveSchedulerSummaryFromSnapshot(scheduler)
  if (!summary) return
  const index = rolePollingStore.roles.findIndex((role) => role.id === accountId)
  if (index < 0) return
  if (isSameSchedulerSummary(rolePollingStore.roles[index].schedulerSummary, summary)) {
    return
  }
  rolePollingStore.roles[index] = {
    ...rolePollingStore.roles[index],
    schedulerSummary: summary,
  }
}

function scheduleNextHomePoll(): void {
  clearPollTimer()
  if (!pollingActive) return
  const delayMs = resolveNextHomePollDelayMs(
    rolePollingStore.roles,
    Date.now(),
    rolePollingStore.fastPollUntilMs,
    rolePollingStore.serverClockOffsetMs
  )
  pollTimerId = setTimeout(() => {
    void runHomePollTick()
  }, delayMs)
}

async function runHomePollTick(): Promise<void> {
  if (!pollingActive) return
  if (typeof document !== 'undefined' && document.hidden) {
    scheduleNextHomePoll()
    return
  }
  await pollPlayerRecordsOnce()
}

async function reconcilePlayerRecords(): Promise<void> {
  const requestedRoles = new Map(rolePollingStore.roles.map((role) => [role.id, role]))
  try {
    const records = await gameAccountsApi.getPlayerRecords([...requestedRoles.keys()])
    // 操作期间或角色已被操作响应替换时，忽略此前的运行态快照。
    const unchangedRoleIds = new Set(
      rolePollingStore.roles
        .filter(
          (role) =>
            requestedRoles.get(role.id) === role && !rolePollingStore.busyRoleIds.includes(role.id)
        )
        .map((role) => role.id)
    )
    const currentRecords = records.filter((record) => unchangedRoleIds.has(record.id))
    if (currentRecords.length > 0) {
      updateServerClock(currentRecords.map((record) => record.runtime))
      const nextRoles = reconcileRolesWithPlayerRecords(rolePollingStore.roles, currentRecords)
      const enteredStartupTransitionGap = nextRoles.some((nextRole) => {
        const prevRole = requestedRoles.get(nextRole.id)
        return Boolean(
          prevRole &&
            prevRole.startupReadyAtMs != null &&
            nextRole.startupReadyAtMs == null &&
            !nextRole.startupGraceWaiting &&
            nextRole.isStarted &&
            (nextRole.runStatus === 'running' || nextRole.runStatus === 'starting')
        )
      })
      rolePollingStore.roles = nextRoles
      if (enteredStartupTransitionGap) {
        rolePollingStore.fastPollUntilMs = Math.max(
          rolePollingStore.fastPollUntilMs,
          Date.now() + STARTUP_TRANSITION_FAST_POLL_MS
        )
      }
    }
  } catch {
    // 静默容忍瞬时网络抖动，下一轮轮询继续对账
  } finally {
    pollInFlight = null
    scheduleNextHomePoll()
  }
}

export function pollPlayerRecordsOnce(afterCurrent = false): Promise<void> {
  if (pollInFlight) {
    if (!afterCurrent) return pollInFlight
    pollAfterCurrent ??= pollInFlight.then(() => {
      pollAfterCurrent = null
      return pollPlayerRecordsOnce()
    })
    return pollAfterCurrent
  }
  if (rolePollingStore.roles.length === 0) {
    scheduleNextHomePoll()
    return Promise.resolve()
  }
  pollInFlight = reconcilePlayerRecords()
  return pollInFlight
}

export function extendFastPollWindow(durationMs = STARTUP_TRANSITION_FAST_POLL_MS): void {
  const nextUntilMs = Date.now() + Math.max(0, durationMs)
  if (nextUntilMs > rolePollingStore.fastPollUntilMs) {
    rolePollingStore.fastPollUntilMs = nextUntilMs
  }
  if (pollingActive) {
    scheduleNextHomePoll()
  }
}

export function triggerFastPollingBurst(): void {
  extendFastPollWindow(FAST_POLL_WINDOW_MS)
  if (pollingActive) {
    void pollPlayerRecordsOnce()
  }
}

function handleVisibilityChange(): void {
  if (!pollingActive || typeof document === 'undefined') return
  if (!document.hidden) {
    void pollPlayerRecordsOnce()
    scheduleNextHomePoll()
  }
}

export function startHomePollingLoop(): void {
  pollingActive = true
  if (!visibilityListenerAttached && typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', handleVisibilityChange)
    visibilityListenerAttached = true
  }
  scheduleNextHomePoll()
}

export function stopHomePollingLoop(): void {
  pollingActive = false
  clearPollTimer()
  if (visibilityListenerAttached && typeof document !== 'undefined') {
    document.removeEventListener('visibilitychange', handleVisibilityChange)
    visibilityListenerAttached = false
  }
}
