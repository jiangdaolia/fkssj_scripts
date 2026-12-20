import { reactive } from 'vue'
import { message } from 'ant-design-vue'
import { gameAccountsApi } from '../api/gameAccountsApi'
import { getBackendRuntimeHealth, type BackendRuntimeHealth } from '../api/backendHealthApi'
import {
  redeemCodesApi,
  type BatchRegisterRedeemPayload,
  type UpdateRedeemCodePayload,
} from '../api/redeemCodesApi'
import {
  createBatchCancellationToken,
  createIdleBatchQueueState,
  executeSerialBatchQueue,
  type BatchCancellationToken,
} from '../engine/batchQueueDomain'
import {
  FAST_POLL_WINDOW_MS,
  applyOptimisticPauseTransition,
  applyOptimisticStartTransition,
  applyOptimisticStopTransition,
  getServerClockOffsetMs,
  reconcileRolesWithPlayerRecords,
  resolveNextHomePollDelayMs,
} from '../engine/roleLifecycleDomain'
import { buildRoleMutationPayload, computeMovedRoleIds } from '../engine/roleProfileDomain'
import { deriveSchedulerSummaryFromSnapshot } from '../engine/schedulerOverviewDomain'
import type { SchedulerSnapshotPayload } from '../types/logDrawer'
import type {
  BatchActionType,
  BatchQueueState,
  BatchRegisterRedeemResult,
  IneligibleRedeemAccount,
  RedeemCodeEntry,
  RoleFormDraft,
  RoleProfile,
  RoleRuntimeFields,
  SchedulerSummaryPayload,
} from '../types/console'

export const consoleStore = reactive({
  roles: [] as RoleProfile[],
  backendRuntimeHealth: null as BackendRuntimeHealth | null,
  loading: false,
  busyRoleIds: [] as number[],
  selectedRoleIds: [] as number[],
  batchQueue: createIdleBatchQueueState() as BatchQueueState,
  fastPollUntilMs: 0,
  serverClockOffsetMs: 0,
  redeemCodes: [] as RedeemCodeEntry[],
  ineligibleRedeemAccounts: [] as IneligibleRedeemAccount[],
  redeemLoading: false,
  redeemDrawerOpen: false,
})

const HEALTH_CHECK_THROTTLE_MS = 2000
const HEALTH_POLL_INTERVAL_MS = 15_000
const STARTUP_TRANSITION_FAST_POLL_MS = 3500

let activeBatchToken: BatchCancellationToken | null = null
let pollTimerId: ReturnType<typeof setTimeout> | null = null
let pollingActive = false
let pollInFlight: Promise<void> | null = null
let pollAfterCurrent: Promise<void> | null = null
let visibilityListenerAttached = false
let healthTimer: ReturnType<typeof setInterval> | null = null
let healthListenersAttached = false
let lastHealthCheckAtMs = 0

export async function checkBackendHealthOnce(force = false): Promise<void> {
  const now = Date.now()
  if (!force && lastHealthCheckAtMs > 0 && now - lastHealthCheckAtMs < HEALTH_CHECK_THROTTLE_MS) {
    return
  }
  lastHealthCheckAtMs = now
  try {
    consoleStore.backendRuntimeHealth = await getBackendRuntimeHealth()
  } catch {
    // 瞬时网络抖动或后端重启窗口内静默降级，不阻断页面交互
  }
}

function handleBackendHealthFocus(): void {
  void checkBackendHealthOnce()
}

function handleBackendHealthVisibilityChange(): void {
  if (typeof document !== 'undefined' && !document.hidden) {
    void checkBackendHealthOnce()
  }
}

export function startBackendHealthChecks(): void {
  void checkBackendHealthOnce(true)
  if (healthTimer === null) {
    healthTimer = setInterval(() => {
      void checkBackendHealthOnce(true)
    }, HEALTH_POLL_INTERVAL_MS)
  }
  if (!healthListenersAttached) {
    if (typeof window !== 'undefined') {
      window.addEventListener('focus', handleBackendHealthFocus)
    }
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleBackendHealthVisibilityChange)
    }
    healthListenersAttached = true
  }
}

export function stopBackendHealthChecks(): void {
  if (healthTimer !== null) {
    clearInterval(healthTimer)
    healthTimer = null
  }
  if (healthListenersAttached) {
    if (typeof window !== 'undefined') {
      window.removeEventListener('focus', handleBackendHealthFocus)
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', handleBackendHealthVisibilityChange)
    }
    healthListenersAttached = false
  }
  lastHealthCheckAtMs = 0
}

function setRoleBusy(id: number, busy: boolean) {
  if (busy) {
    if (!consoleStore.busyRoleIds.includes(id)) {
      consoleStore.busyRoleIds.push(id)
    }
  } else {
    consoleStore.busyRoleIds = consoleStore.busyRoleIds.filter((x) => x !== id)
  }
}

function clearPollTimer() {
  if (pollTimerId !== null) {
    clearTimeout(pollTimerId)
    pollTimerId = null
  }
}

function updateServerClock(samples: ReadonlyArray<RoleRuntimeFields | undefined>) {
  const serverNowMs = samples.find((sample) => Number.isFinite(sample?.serverNowMs))?.serverNowMs
  consoleStore.serverClockOffsetMs = getServerClockOffsetMs(serverNowMs, Date.now())
}

function applyRoleResponse(updated: RoleProfile) {
  updateServerClock([updated])
  const index = consoleStore.roles.findIndex((role) => role.id === updated.id)
  if (index >= 0) consoleStore.roles[index] = updated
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
  const index = consoleStore.roles.findIndex((role) => role.id === accountId)
  if (index < 0) return
  if (isSameSchedulerSummary(consoleStore.roles[index].schedulerSummary, summary)) {
    return
  }
  consoleStore.roles[index] = {
    ...consoleStore.roles[index],
    schedulerSummary: summary,
  }
}

function scheduleNextHomePoll() {
  clearPollTimer()
  if (!pollingActive) return
  const delayMs = resolveNextHomePollDelayMs(
    consoleStore.roles,
    Date.now(),
    consoleStore.fastPollUntilMs,
    consoleStore.serverClockOffsetMs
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
  const requestedRoles = new Map(consoleStore.roles.map((role) => [role.id, role]))
  try {
    const records = await gameAccountsApi.getPlayerRecords([...requestedRoles.keys()])
    // 操作期间或角色已被操作响应替换时，忽略此前的运行态快照。
    const unchangedRoleIds = new Set(
      consoleStore.roles
        .filter((role) =>
          requestedRoles.get(role.id) === role && !consoleStore.busyRoleIds.includes(role.id)
        )
        .map((role) => role.id)
    )
    const currentRecords = records.filter((record) => unchangedRoleIds.has(record.id))
    if (currentRecords.length > 0) {
      updateServerClock(currentRecords.map((record) => record.runtime))
      const nextRoles = reconcileRolesWithPlayerRecords(consoleStore.roles, currentRecords)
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
      consoleStore.roles = nextRoles
      if (enteredStartupTransitionGap) {
        consoleStore.fastPollUntilMs = Math.max(
          consoleStore.fastPollUntilMs,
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
  if (consoleStore.roles.length === 0) {
    scheduleNextHomePoll()
    return Promise.resolve()
  }
  pollInFlight = reconcilePlayerRecords()
  return pollInFlight
}

export function extendFastPollWindow(durationMs = STARTUP_TRANSITION_FAST_POLL_MS): void {
  const nextUntilMs = Date.now() + Math.max(0, durationMs)
  if (nextUntilMs > consoleStore.fastPollUntilMs) {
    consoleStore.fastPollUntilMs = nextUntilMs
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

function handleVisibilityChange() {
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

export async function loadRoles(): Promise<void> {
  consoleStore.loading = true
  try {
    consoleStore.roles = await gameAccountsApi.listAccounts()
    updateServerClock(consoleStore.roles)
    const validIdSet = new Set(consoleStore.roles.map((r) => r.id))
    consoleStore.selectedRoleIds = consoleStore.selectedRoleIds.filter((id) => validIdSet.has(id))
    await pollPlayerRecordsOnce(true)
  } catch (err) {
    const msg = err instanceof Error ? err.message : '读取角色档案失败'
    message.error(msg)
  } finally {
    consoleStore.loading = false
  }
}

export function toggleRoleSelection(roleId: number, checked: boolean): void {
  if (checked) {
    if (!consoleStore.selectedRoleIds.includes(roleId)) {
      consoleStore.selectedRoleIds.push(roleId)
    }
  } else {
    consoleStore.selectedRoleIds = consoleStore.selectedRoleIds.filter((id) => id !== roleId)
  }
}

export function toggleSelectAllRoles(checked: boolean): void {
  consoleStore.selectedRoleIds = checked ? consoleStore.roles.map((r) => r.id) : []
}

export async function saveRoleFromDraft(draft: RoleFormDraft): Promise<RoleProfile> {
  const payload = buildRoleMutationPayload(draft)
  if (typeof draft.id === 'number') {
    const updated = await gameAccountsApi.updateAccount(draft.id, payload)
    await loadRoles()
    message.success(`已保存角色档案「${updated.nickname}」`)
    return updated
  }
  const created = await gameAccountsApi.createAccount(payload)
  await loadRoles()
  message.success(`已新建本地角色档案「${created.nickname}」（默认配置修订 #v${created.configRevision}）`)
  return created
}

export async function moveRoleOrder(id: number, delta: -1 | 1): Promise<void> {
  const nextIds = computeMovedRoleIds(consoleStore.roles, id, delta)
  if (!nextIds) return
  consoleStore.roles = await gameAccountsApi.reorderAccounts(nextIds)
  updateServerClock(consoleStore.roles)
  message.success('角色档案排序已保存')
}

async function performStartRole(id: number): Promise<RoleProfile> {
  const idx = consoleStore.roles.findIndex((r) => r.id === id)
  const snapshotBefore = idx >= 0 ? { ...consoleStore.roles[idx] } : null
  if (idx >= 0) {
    consoleStore.roles[idx] = applyOptimisticStartTransition(consoleStore.roles[idx])
  }
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.startAccount(id)
    applyRoleResponse(updated)
    triggerFastPollingBurst()
    return updated
  } catch (err) {
    const curIdx = consoleStore.roles.findIndex((r) => r.id === id)
    if (curIdx >= 0 && snapshotBefore) {
      consoleStore.roles[curIdx] = snapshotBefore
    }
    throw err
  } finally {
    setRoleBusy(id, false)
  }
}

async function performStopRole(id: number): Promise<RoleProfile> {
  const idx = consoleStore.roles.findIndex((r) => r.id === id)
  const snapshotBefore = idx >= 0 ? { ...consoleStore.roles[idx] } : null
  if (idx >= 0) {
    consoleStore.roles[idx] = applyOptimisticStopTransition(consoleStore.roles[idx])
  }
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.stopAccount(id)
    applyRoleResponse(updated)
    triggerFastPollingBurst()
    return updated
  } catch (err) {
    const curIdx = consoleStore.roles.findIndex((r) => r.id === id)
    if (curIdx >= 0 && snapshotBefore) {
      consoleStore.roles[curIdx] = snapshotBefore
    }
    throw err
  } finally {
    setRoleBusy(id, false)
  }
}

export async function startSingleRole(id: number): Promise<void> {
  try {
    const updated = await performStartRole(id)
    message.success(`已受理启动「${updated.nickname}」，正在高频同步运行状态`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '启动角色失败')
  }
}

export async function stopSingleRole(id: number): Promise<void> {
  try {
    const updated = await performStopRole(id)
    message.info(`已停止角色「${updated.nickname}」（最后运行快照已保留）`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '停止角色失败')
  }
}

export async function pauseSingleRole(id: number): Promise<boolean> {
  const index = consoleStore.roles.findIndex((role) => role.id === id)
  const snapshotBefore = consoleStore.roles[index]
  if (snapshotBefore) {
    consoleStore.roles[index] = applyOptimisticPauseTransition(snapshotBefore)
  }
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.pauseAccount(id)
    applyRoleResponse(updated)
    triggerFastPollingBurst()
    message.info(`已手动暂停「${updated.nickname}」（当前会话已保留，需手动继续）`)
    return true
  } catch (err) {
    const currentIndex = consoleStore.roles.findIndex((role) => role.id === id)
    if (currentIndex >= 0 && snapshotBefore) {
      consoleStore.roles[currentIndex] = snapshotBefore
    }
    message.error(err instanceof Error ? err.message : '暂停角色失败')
    return false
  } finally {
    setRoleBusy(id, false)
  }
}

export async function resumeSingleRole(id: number): Promise<boolean> {
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.resumeAccount(id)
    applyRoleResponse(updated)
    triggerFastPollingBurst()
    message.success(`已恢复「${updated.nickname}」托管运行`)
    return true
  } catch (err) {
    message.error(err instanceof Error ? err.message : '继续角色失败')
    return false
  } finally {
    setRoleBusy(id, false)
  }
}

export async function runBatchRoleAction(
  action: BatchActionType,
  useSelectionOnly: boolean
): Promise<void> {
  if (consoleStore.batchQueue.running) {
    message.warning('当前已有批量操作队列正在串行执行中')
    return
  }
  if (consoleStore.roles.length === 0) {
    message.info('当前暂无角色档案可执行批量操作')
    return
  }
  if (useSelectionOnly && consoleStore.selectedRoleIds.length === 0) {
    message.warning('请先勾选至少一个角色档案，或直接对全部角色执行')
    return
  }

  const token = createBatchCancellationToken()
  activeBatchToken = token

  try {
    await executeSerialBatchQueue({
      action,
      roles: consoleStore.roles,
      selectedIds: useSelectionOnly ? consoleStore.selectedRoleIds : undefined,
      cancellationToken: token,
      onStateChange: (snapshot) => {
        consoleStore.batchQueue = snapshot
      },
      executor: {
        getLatestRole: (id) => consoleStore.roles.find((r) => r.id === id),
        startRole: async (id) => {
          await performStartRole(id)
        },
        stopRole: async (id) => {
          await performStopRole(id)
        },
      },
    })
    await pollPlayerRecordsOnce()
  } finally {
    if (activeBatchToken === token) {
      activeBatchToken = null
    }
  }
}

export function cancelBatchQueueRemaining(): void {
  activeBatchToken?.cancel()
}

export function dismissBatchQueueSummary(): void {
  if (!consoleStore.batchQueue.running) {
    consoleStore.batchQueue.visible = false
  }
}

export async function removeRoleProfile(id: number): Promise<void> {
  setRoleBusy(id, true)
  try {
    await gameAccountsApi.deleteAccount(id)
    consoleStore.roles = consoleStore.roles.filter((r) => r.id !== id)
    consoleStore.selectedRoleIds = consoleStore.selectedRoleIds.filter((x) => x !== id)
    message.success('角色档案及关联状态记录已级联清理')
  } finally {
    setRoleBusy(id, false)
  }
}

export async function loadRedeemCodes(): Promise<void> {
  consoleStore.redeemLoading = true
  try {
    const pool = await redeemCodesApi.listRedeemCodes()
    consoleStore.redeemCodes = pool.items
    consoleStore.ineligibleRedeemAccounts = pool.ineligibleAccounts
  } catch (err) {
    message.error(err instanceof Error ? err.message : '读取全局游戏兑换码池失败')
  } finally {
    consoleStore.redeemLoading = false
  }
}

export async function registerBatchRedeemCodes(
  payload: BatchRegisterRedeemPayload
): Promise<BatchRegisterRedeemResult> {
  const result = await redeemCodesApi.batchRegisterRedeemCodes(payload)
  await loadRedeemCodes()
  triggerFastPollingBurst()
  return result
}

export async function patchRedeemCodeItem(
  codeId: number,
  payload: UpdateRedeemCodePayload
): Promise<RedeemCodeEntry> {
  const updated = await redeemCodesApi.updateRedeemCode(codeId, payload)
  await loadRedeemCodes()
  triggerFastPollingBurst()
  return updated
}

export async function retrySingleRoleRedeem(
  codeId: number,
  accountId: number
): Promise<RedeemCodeEntry> {
  const updated = await redeemCodesApi.retryAccountRedeemCode(codeId, accountId)
  await loadRedeemCodes()
  triggerFastPollingBurst()
  return updated
}

export async function removeRedeemCodeItem(codeId: number): Promise<void> {
  await redeemCodesApi.deleteRedeemCode(codeId)
  await loadRedeemCodes()
}
