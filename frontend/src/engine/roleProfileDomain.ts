import rawSchema from '@assets/schema.json'
import rawSeaSalt from '@assets/sea-salt.json'
import type {
  DeleteGuardState,
  EngineBinding,
  RoleFormDraft,
  RoleMutationPayload,
  RoleProfile,
} from '../types/console'
import { deepClone } from '../utils/shared'

export const RUNNING_ROLE_DELETE_COUNTDOWN_SECONDS = 20

interface RawSchemaGroup {
  label: string
  fields: Array<{ path: string; hidden?: boolean }>
}

interface RawSchemaTab {
  key: string
  label: string
  groups: RawSchemaGroup[]
}

const schemaTabs = (rawSchema as unknown as { tabs: RawSchemaTab[] }).tabs
const schemaDefaults = (rawSchema as unknown as { defaults: Record<string, any> }).defaults
const schemaVersion = (rawSchema as unknown as { version: number }).version
const seaSaltSkinAttribute = (rawSeaSalt as unknown as { skinAttribute: string }).skinAttribute

export function getStaticSchemaOverview() {
  let groupCount = 0
  let fieldCount = 0
  let visibleFieldCount = 0
  let hiddenFieldCount = 0

  for (const tab of schemaTabs) {
    groupCount += tab.groups.length
    for (const group of tab.groups) {
      for (const field of group.fields) {
        fieldCount += 1
        if (field.hidden) {
          hiddenFieldCount += 1
        } else {
          visibleFieldCount += 1
        }
      }
    }
  }

  return {
    version: schemaVersion,
    tabCount: schemaTabs.length,
    groupCount,
    fieldCount,
    visibleFieldCount,
    hiddenFieldCount,
    skinAttribute: seaSaltSkinAttribute,
  }
}

export function cloneDefaultDesiredConfig(): Record<string, any> {
  return deepClone(schemaDefaults)
}

export function isRoleActivelyRunning(role: Pick<RoleProfile, 'isStarted' | 'runStatus'>): boolean {
  return (
    role.isStarted ||
    role.runStatus === 'running' ||
    role.runStatus === 'cooling' ||
    role.runStatus === 'yielding' ||
    role.runStatus === 'paused' ||
    role.runStatus === 'resting' ||
    role.runStatus === 'starting'
  )
}

type StartupRole = Pick<RoleProfile, 'isStarted' | 'runStatus' | 'startupReadyAtMs' | 'startupGraceWaiting'>

const NON_STARTUP_STATUSES = new Set<RoleProfile['runStatus']>([
  'paused', 'stopping', 'error', 'offline', 'resting', 'yielding',
])

export function getStartupRemainingSeconds(role: StartupRole, effectiveNowMs: number): number | null {
  if (!role.isStarted || NON_STARTUP_STATUSES.has(role.runStatus) || role.startupReadyAtMs == null) {
    return null
  }
  const remainingSeconds = Math.ceil((role.startupReadyAtMs - effectiveNowMs) / 1000)
  return remainingSeconds > 0 ? remainingSeconds : null
}

export function isStartupGraceWaiting(
  role: Pick<RoleProfile, 'isStarted' | 'runStatus' | 'startupGraceWaiting'>
): boolean {
  return (
    role.isStarted &&
    (role.runStatus === 'running' || role.runStatus === 'starting') &&
    role.startupGraceWaiting === true
  )
}

export function canPauseRole(role: StartupRole, effectiveNowMs = Date.now()): boolean {
  return (
    role.isStarted &&
    (role.runStatus === 'running' ||
      role.runStatus === 'cooling' ||
      role.runStatus === 'yielding' ||
      role.runStatus === 'resting' ||
      getStartupRemainingSeconds(role, effectiveNowMs) !== null ||
      isStartupGraceWaiting(role))
  )
}

export function canResumeRole(role: Pick<RoleProfile, 'isStarted' | 'runStatus'>): boolean {
  return role.isStarted && role.runStatus === 'paused'
}

export function createDeleteGuardState(role: RoleProfile): DeleteGuardState {
  const requiresCountdown = isRoleActivelyRunning(role)
  return {
    roleId: role.id,
    requiresCountdown,
    remainingSeconds: requiresCountdown ? RUNNING_ROLE_DELETE_COUNTDOWN_SECONDS : 0,
    canConfirm: !requiresCountdown,
  }
}

export function tickDeleteGuardState(state: DeleteGuardState): DeleteGuardState {
  if (!state.requiresCountdown || state.remainingSeconds <= 0) {
    return {
      ...state,
      remainingSeconds: 0,
      canConfirm: true,
    }
  }
  const nextRemaining = Math.max(0, state.remainingSeconds - 1)
  return {
    ...state,
    remainingSeconds: nextRemaining,
    canConfirm: nextRemaining === 0,
  }
}

export function formatDeleteConfirmButtonText(state: DeleteGuardState): string {
  if (state.requiresCountdown && state.remainingSeconds > 0) {
    return `确认级联删除 (${state.remainingSeconds}s)`
  }
  return '确认级联删除'
}

export function buildRoleMutationPayload(draft: RoleFormDraft): RoleMutationPayload {
  const nickname = draft.nickname.trim()
  if (!nickname) {
    throw new Error('角色展示名称不能为空')
  }

  const channel = draft.channel.trim() || '微信小游戏'
  const serverName = draft.serverName.trim()
  const serverNo = draft.serverNo.trim()
  const accountCode = draft.accountCode.trim()

  const engineBinding: EngineBinding = {
    engineType: draft.engineType,
  }
  if (draft.engineType === 'wechat_vision' && draft.windowTitle.trim()) {
    engineBinding.windowTitle = draft.windowTitle.trim()
  }
  if (draft.note.trim()) {
    engineBinding.note = draft.note.trim()
  }

  const payload: RoleMutationPayload = {
    nickname,
    channel,
    serverName,
    serverNo,
    accountCode,
    engineBinding,
  }

  if (typeof draft.sortOrder === 'number' && Number.isFinite(draft.sortOrder)) {
    payload.sortOrder = Math.trunc(draft.sortOrder)
  }

  return payload
}

export function computeMovedRoleIds(
  roles: ReadonlyArray<Pick<RoleProfile, 'id'>>,
  targetId: number,
  delta: -1 | 1
): number[] | null {
  const idx = roles.findIndex((r) => r.id === targetId)
  if (idx < 0) return null
  const nextIdx = idx + delta
  if (nextIdx < 0 || nextIdx >= roles.length) return null

  const ids = roles.map((r) => r.id)
  const [moved] = ids.splice(idx, 1)
  ids.splice(nextIdx, 0, moved)
  return ids
}

export type RoleStatusDotClass =
  | 'running'
  | 'cooling'
  | 'yielding'
  | 'paused'
  | 'resting'
  | 'stopped'
  | 'syncing'
  | 'offline'
  | 'error'

export function deriveRoleStatusPresentation(role: RoleProfile, effectiveNowMs = Date.now()): {
  dotClass: RoleStatusDotClass
  statusText: string
  statusColor: string
  engineBadgeText: string
  engineCapabilityNote: string
} {
  let dotClass: RoleStatusDotClass = 'stopped'
  let statusText = '已停止 · 离线快照保留'
  let statusColor = '#64748b'

  const startupSeconds = getStartupRemainingSeconds(role, effectiveNowMs)
  if (startupSeconds !== null) {
    dotClass = 'syncing'
    statusText = `启动缓冲中 (${startupSeconds}s)`
    statusColor = '#0284c7'
  } else if (isStartupGraceWaiting(role)) {
    dotClass = 'syncing'
    statusText = '启动缓冲 · 等待撤手（请松开键鼠）'
    statusColor = '#0284c7'
  } else if (role.runStatus === 'starting') {
    dotClass = 'syncing'
    statusText = '待同步 · 启动同步中...'
    statusColor = '#0284c7'
  } else if (role.runStatus === 'stopping') {
    dotClass = 'syncing'
    statusText = '待同步 · 停止收尾中...'
    statusColor = '#0284c7'
  } else if (role.runStatus === 'error') {
    dotClass = 'error'
    statusText = '安全熔断 · 已保护性停机'
    statusColor = '#dc2626'
  } else if (role.runStatus === 'offline') {
    dotClass = 'offline'
    statusText = '离线 · 等待引擎重连'
    statusColor = '#dc2626'
  } else if (role.runStatus === 'paused') {
    dotClass = 'paused'
    statusText = '手动暂停中'
    statusColor = '#c2410c'
  } else if (role.runStatus === 'yielding') {
    dotClass = 'yielding'
    statusText = formatHumanYieldStatus(role.yieldReason)
    statusColor = '#7c3aed'
  } else if (role.runStatus === 'cooling') {
    dotClass = 'cooling'
    statusText = '轮间冷却中'
    statusColor = '#0f766e'
  } else if (role.runStatus === 'resting') {
    dotClass = 'resting'
    statusText = '托管休息中'
    statusColor = '#b45309'
  } else if (role.isStarted || role.runStatus === 'running') {
    dotClass = 'running'
    statusText = '托管运行中'
    statusColor = '#15803d'
  }

  const isRealEngine = role.engineBinding.engineType === 'wechat_vision'
  return {
    dotClass,
    statusText,
    statusColor,
    engineBadgeText: isRealEngine ? '真实执行引擎' : '内置模拟运行',
    engineCapabilityNote: isRealEngine
      ? '尚未实现模块展示静态空态'
      : '尚未实现（当前为模拟数据）',
  }
}

export function formatHumanYieldStatus(reason?: string | null): string {
  const trimmed = reason?.trim()
  return trimmed ? `人工退让中 · ${trimmed}` : '人工退让中'
}
