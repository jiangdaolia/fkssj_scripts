import type {
  BatchActionType,
  BatchQueueCounts,
  BatchQueueItem,
  BatchQueueState,
  RoleProfile,
} from '../types/console'

export interface BatchCancellationToken {
  readonly isCancelled: boolean
  cancel(): void
  onCancel(listener: () => void): void
}

export interface BatchRoleExecutor {
  getLatestRole(id: number): Pick<RoleProfile, 'id' | 'isStarted' | 'runStatus'> | undefined
  startRole(id: number): Promise<unknown>
  stopRole(id: number): Promise<unknown>
}

export interface ExecuteSerialBatchParams {
  action: BatchActionType
  roles: ReadonlyArray<RoleProfile>
  selectedIds?: ReadonlyArray<number>
  executor: BatchRoleExecutor
  cancellationToken?: BatchCancellationToken
  onStateChange?: (snapshot: BatchQueueState) => void
}

export function createIdleBatchQueueState(): BatchQueueState {
  return {
    visible: false,
    running: false,
    action: 'start',
    cancelRequested: false,
    doneCount: 0,
    totalCount: 0,
    currentLabel: '',
    items: [],
  }
}

export function createBatchCancellationToken(): BatchCancellationToken {
  let cancelled = false
  const listeners: Array<() => void> = []
  return {
    get isCancelled() {
      return cancelled
    },
    cancel() {
      if (cancelled) return
      cancelled = true
      for (const fn of listeners) {
        fn()
      }
    },
    onCancel(listener: () => void) {
      if (cancelled) {
        listener()
      } else {
        listeners.push(listener)
      }
    },
  }
}

export function resolveBatchTargetRoles(
  roles: ReadonlyArray<RoleProfile>,
  selectedIds?: ReadonlyArray<number>
): RoleProfile[] {
  if (!selectedIds || selectedIds.length === 0) {
    return [...roles]
  }
  const selectedSet = new Set(selectedIds)
  return roles.filter((role) => selectedSet.has(role.id))
}

export function summarizeBatchQueueCounts(
  items: ReadonlyArray<BatchQueueItem>
): BatchQueueCounts {
  let pending = 0
  let running = 0
  let success = 0
  let skipped = 0
  let failed = 0
  let cancelled = 0

  for (const item of items) {
    switch (item.status) {
      case 'pending':
        pending += 1
        break
      case 'running':
        running += 1
        break
      case 'success':
        success += 1
        break
      case 'skipped':
        skipped += 1
        break
      case 'failed':
        failed += 1
        break
      case 'cancelled':
        cancelled += 1
        break
    }
  }

  return {
    total: items.length,
    done: success + skipped + failed + cancelled,
    pending,
    running,
    success,
    skipped,
    failed,
    cancelled,
  }
}

function cloneQueueState(state: BatchQueueState): BatchQueueState {
  return {
    ...state,
    items: state.items.map((item) => ({ ...item })),
  }
}

function formatRoleQueueLabel(role: Pick<RoleProfile, 'nickname' | 'serverName'>): string {
  return role.serverName ? `${role.nickname} (${role.serverName})` : role.nickname
}

export async function executeSerialBatchQueue(
  params: ExecuteSerialBatchParams
): Promise<BatchQueueState> {
  const targets = resolveBatchTargetRoles(params.roles, params.selectedIds)
  if (targets.length === 0) {
    return createIdleBatchQueueState()
  }

  const token = params.cancellationToken ?? createBatchCancellationToken()
  const state: BatchQueueState = {
    visible: true,
    running: true,
    action: params.action,
    cancelRequested: token.isCancelled,
    doneCount: 0,
    totalCount: targets.length,
    currentLabel: formatRoleQueueLabel(targets[0]),
    items: targets.map((role) => ({
      id: role.id,
      label: formatRoleQueueLabel(role),
      status: 'pending',
      reason: '排队等待',
    })),
  }

  const emit = () => {
    params.onStateChange?.(cloneQueueState(state))
  }

  token.onCancel(() => {
    if (!state.cancelRequested) {
      state.cancelRequested = true
      if (state.running) {
        emit()
      }
    }
  })

  emit()

  for (let i = 0; i < state.items.length; i++) {
    const item = state.items[i]

    if (token.isCancelled) {
      state.cancelRequested = true
      item.status = 'cancelled'
      item.reason = '已取消（未提交执行）'
      state.doneCount += 1
      emit()
      continue
    }

    const latestRole = params.executor.getLatestRole(item.id)
    if (!latestRole) {
      item.status = 'skipped'
      item.reason = '角色档案已不存在，跳过'
      state.doneCount += 1
      emit()
      continue
    }

    state.currentLabel = item.label
    item.status = 'running'
    item.reason = '正在下发指令...'
    emit()

    try {
      if (params.action === 'start') {
        if (latestRole.isStarted) {
          item.status = 'skipped'
          item.reason = '已处于启用状态，跳过'
        } else {
          await params.executor.startRole(item.id)
          item.status = 'success'
          item.reason = '已下发启动'
        }
      } else if (params.action === 'stop') {
        if (!latestRole.isStarted) {
          item.status = 'skipped'
          item.reason = '原本已停止，跳过'
        } else {
          await params.executor.stopRole(item.id)
          item.status = 'success'
          item.reason = '已安全停止'
        }
      } else {
        if (latestRole.isStarted) {
          item.reason = '正在停止旧会话...'
          emit()
          await params.executor.stopRole(item.id)
        }
        item.reason = '正在重新启动...'
        emit()
        await params.executor.startRole(item.id)
        item.status = 'success'
        item.reason = '重启完成'
      }
    } catch (err) {
      item.status = 'failed'
      item.reason = err instanceof Error ? err.message : '操作执行失败'
    }

    state.doneCount += 1
    emit()
  }

  state.running = false
  state.currentLabel = ''
  emit()
  return cloneQueueState(state)
}
