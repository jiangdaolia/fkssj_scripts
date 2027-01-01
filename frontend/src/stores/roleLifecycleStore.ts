import { reactive } from 'vue'
import { message } from 'ant-design-vue'
import { gameAccountsApi } from '../api/gameAccountsApi'
import {
  createBatchCancellationToken,
  createIdleBatchQueueState,
  executeSerialBatchQueue,
  type BatchCancellationToken,
} from '../engine/batchQueueDomain'
import {
  applyOptimisticPauseTransition,
  applyOptimisticStartTransition,
  applyOptimisticStopTransition,
} from '../engine/roleLifecycleDomain'
import { buildRoleMutationPayload, computeMovedRoleIds } from '../engine/roleProfileDomain'
import type {
  BatchActionType,
  BatchQueueState,
  RoleFormDraft,
  RoleProfile,
} from '../types/console'
import {
  applyRoleResponse,
  pollPlayerRecordsOnce,
  rolePollingStore,
  setRoleBusy,
  triggerFastPollingBurst,
  updateServerClock,
} from './rolePollingStore'

export const roleLifecycleStore = reactive({
  loading: false,
  selectedRoleIds: [] as number[],
  batchQueue: createIdleBatchQueueState() as BatchQueueState,
})

let activeBatchToken: BatchCancellationToken | null = null

export async function loadRoles(): Promise<void> {
  roleLifecycleStore.loading = true
  try {
    rolePollingStore.roles = await gameAccountsApi.listAccounts()
    updateServerClock(rolePollingStore.roles)
    const validIdSet = new Set(rolePollingStore.roles.map((r) => r.id))
    roleLifecycleStore.selectedRoleIds = roleLifecycleStore.selectedRoleIds.filter((id) =>
      validIdSet.has(id)
    )
    await pollPlayerRecordsOnce(true)
  } catch (err) {
    const msg = err instanceof Error ? err.message : '读取角色档案失败'
    message.error(msg)
  } finally {
    roleLifecycleStore.loading = false
  }
}

export function toggleRoleSelection(roleId: number, checked: boolean): void {
  if (checked) {
    if (!roleLifecycleStore.selectedRoleIds.includes(roleId)) {
      roleLifecycleStore.selectedRoleIds.push(roleId)
    }
  } else {
    roleLifecycleStore.selectedRoleIds = roleLifecycleStore.selectedRoleIds.filter(
      (id) => id !== roleId
    )
  }
}

export function toggleSelectAllRoles(checked: boolean): void {
  roleLifecycleStore.selectedRoleIds = checked ? rolePollingStore.roles.map((r) => r.id) : []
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
  const nextIds = computeMovedRoleIds(rolePollingStore.roles, id, delta)
  if (!nextIds) return
  rolePollingStore.roles = await gameAccountsApi.reorderAccounts(nextIds)
  updateServerClock(rolePollingStore.roles)
  message.success('角色档案排序已保存')
}

async function performStartRole(id: number): Promise<RoleProfile> {
  const idx = rolePollingStore.roles.findIndex((r) => r.id === id)
  const snapshotBefore = idx >= 0 ? { ...rolePollingStore.roles[idx] } : null
  if (idx >= 0) {
    rolePollingStore.roles[idx] = applyOptimisticStartTransition(rolePollingStore.roles[idx])
  }
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.startAccount(id)
    applyRoleResponse(updated)
    triggerFastPollingBurst()
    return updated
  } catch (err) {
    const curIdx = rolePollingStore.roles.findIndex((r) => r.id === id)
    if (curIdx >= 0 && snapshotBefore) {
      rolePollingStore.roles[curIdx] = snapshotBefore
    }
    throw err
  } finally {
    setRoleBusy(id, false)
  }
}

async function performStopRole(id: number): Promise<RoleProfile> {
  const idx = rolePollingStore.roles.findIndex((r) => r.id === id)
  const snapshotBefore = idx >= 0 ? { ...rolePollingStore.roles[idx] } : null
  if (idx >= 0) {
    rolePollingStore.roles[idx] = applyOptimisticStopTransition(rolePollingStore.roles[idx])
  }
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.stopAccount(id)
    applyRoleResponse(updated)
    triggerFastPollingBurst()
    return updated
  } catch (err) {
    const curIdx = rolePollingStore.roles.findIndex((r) => r.id === id)
    if (curIdx >= 0 && snapshotBefore) {
      rolePollingStore.roles[curIdx] = snapshotBefore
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
  const index = rolePollingStore.roles.findIndex((role) => role.id === id)
  const snapshotBefore = rolePollingStore.roles[index]
  if (snapshotBefore) {
    rolePollingStore.roles[index] = applyOptimisticPauseTransition(snapshotBefore)
  }
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.pauseAccount(id)
    applyRoleResponse(updated)
    triggerFastPollingBurst()
    message.info(`已手动暂停「${updated.nickname}」（当前会话已保留，需手动继续）`)
    return true
  } catch (err) {
    const currentIndex = rolePollingStore.roles.findIndex((role) => role.id === id)
    if (currentIndex >= 0 && snapshotBefore) {
      rolePollingStore.roles[currentIndex] = snapshotBefore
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
  if (roleLifecycleStore.batchQueue.running) {
    message.warning('当前已有批量操作队列正在串行执行中')
    return
  }
  if (rolePollingStore.roles.length === 0) {
    message.info('当前暂无角色档案可执行批量操作')
    return
  }
  if (useSelectionOnly && roleLifecycleStore.selectedRoleIds.length === 0) {
    message.warning('请先勾选至少一个角色档案，或直接对全部角色执行')
    return
  }

  const token = createBatchCancellationToken()
  activeBatchToken = token

  try {
    await executeSerialBatchQueue({
      action,
      roles: rolePollingStore.roles,
      selectedIds: useSelectionOnly ? roleLifecycleStore.selectedRoleIds : undefined,
      cancellationToken: token,
      onStateChange: (snapshot) => {
        roleLifecycleStore.batchQueue = snapshot
      },
      executor: {
        getLatestRole: (id) => rolePollingStore.roles.find((r) => r.id === id),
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
  if (!roleLifecycleStore.batchQueue.running) {
    roleLifecycleStore.batchQueue.visible = false
  }
}

export async function removeRoleProfile(id: number): Promise<void> {
  setRoleBusy(id, true)
  try {
    await gameAccountsApi.deleteAccount(id)
    rolePollingStore.roles = rolePollingStore.roles.filter((r) => r.id !== id)
    roleLifecycleStore.selectedRoleIds = roleLifecycleStore.selectedRoleIds.filter((x) => x !== id)
    message.success('角色档案及关联状态记录已级联清理')
  } finally {
    setRoleBusy(id, false)
  }
}
