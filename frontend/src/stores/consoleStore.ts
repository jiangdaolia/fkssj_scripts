import { reactive } from 'vue'
import { message } from 'ant-design-vue'
import { gameAccountsApi } from '../api/gameAccountsApi'
import { buildRoleMutationPayload, computeMovedRoleIds } from '../engine/roleProfileDomain'
import type { RoleFormDraft, RoleProfile } from '../types/console'

export const consoleStore = reactive({
  roles: [] as RoleProfile[],
  loading: false,
  busyRoleIds: [] as number[],
})

function setRoleBusy(id: number, busy: boolean) {
  if (busy) {
    if (!consoleStore.busyRoleIds.includes(id)) {
      consoleStore.busyRoleIds.push(id)
    }
  } else {
    consoleStore.busyRoleIds = consoleStore.busyRoleIds.filter((x) => x !== id)
  }
}

export async function loadRoles(): Promise<void> {
  consoleStore.loading = true
  try {
    consoleStore.roles = await gameAccountsApi.listAccounts()
  } catch (err) {
    const msg = err instanceof Error ? err.message : '读取角色档案失败'
    message.error(msg)
  } finally {
    consoleStore.loading = false
  }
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
  message.success('角色档案排序已保存')
}

export async function startSingleRole(id: number): Promise<void> {
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.startAccount(id)
    const idx = consoleStore.roles.findIndex((r) => r.id === id)
    if (idx >= 0) consoleStore.roles[idx] = updated
    message.success(`已启动角色「${updated.nickname}」`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '启动角色失败')
  } finally {
    setRoleBusy(id, false)
  }
}

export async function stopSingleRole(id: number): Promise<void> {
  setRoleBusy(id, true)
  try {
    const updated = await gameAccountsApi.stopAccount(id)
    const idx = consoleStore.roles.findIndex((r) => r.id === id)
    if (idx >= 0) consoleStore.roles[idx] = updated
    message.info(`已停止角色「${updated.nickname}」`)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '停止角色失败')
  } finally {
    setRoleBusy(id, false)
  }
}

export async function removeRoleProfile(id: number): Promise<void> {
  setRoleBusy(id, true)
  try {
    await gameAccountsApi.deleteAccount(id)
    consoleStore.roles = consoleStore.roles.filter((r) => r.id !== id)
    message.success('角色档案及关联状态记录已级联清理')
  } finally {
    setRoleBusy(id, false)
  }
}
