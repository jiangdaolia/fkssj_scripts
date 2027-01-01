import { onScopeDispose, ref, watch, type ComputedRef, type Ref } from 'vue'
import { message } from 'ant-design-vue'
import { gameAccountsApi } from '../../api/gameAccountsApi'
import {
  applySchedulerControlResult,
  shouldShowPreserveSleepHint,
} from '../../engine/schedulerOverviewDomain'
import { pauseSingleRole, resumeSingleRole } from '../../stores/roleLifecycleStore'
import { syncRoleSchedulerSummary } from '../../stores/rolePollingStore'
import type { RoleProfile } from '../../types/console'
import type { RuntimeProjectionState } from '../../types/logDrawer'

export interface UseLogDrawerTaskControlsOptions {
  activeRole: ComputedRef<RoleProfile | null>
  projectionState: Ref<RuntimeProjectionState>
  effectiveOnline: ComputedRef<boolean>
  effectiveRunStatus: ComputedRef<string>
  onReschedulePoller: () => void
  onIncrementalPoll: () => Promise<void>
  onSyncServerClock: (serverNowMs: number, receivedAtMs: number) => void
}

export function useLogDrawerTaskControls(options: UseLogDrawerTaskControlsOptions) {
  const busyTaskTargetId = ref<string | null>(null)
  const pendingTimers = new Set<ReturnType<typeof setTimeout>>()

  function clearPendingTimers(): void {
    for (const timer of pendingTimers) {
      clearTimeout(timer)
    }
    pendingTimers.clear()
  }

  function resetBusyTaskTarget(): void {
    busyTaskTargetId.value = null
  }

  async function handleTaskPauseToggle(payload: {
    targetId: string
    paused: boolean
    displayName: string
  }): Promise<void> {
    const role = options.activeRole.value
    if (!role || busyTaskTargetId.value) return
    busyTaskTargetId.value = payload.targetId
    try {
      const result = await gameAccountsApi.setTaskPaused(role.id, payload.targetId, payload.paused)
      options.projectionState.value = applySchedulerControlResult(
        options.projectionState.value,
        result
      )
      syncRoleSchedulerSummary(role.id, options.projectionState.value.scheduler)
      const preserveSleep = shouldShowPreserveSleepHint({
        isStarted: Boolean(role.isStarted),
        online: options.effectiveOnline.value,
        runStatus: options.effectiveRunStatus.value,
      })
      const actionWord = payload.paused ? '暂停' : '恢复'
      message.success(
        preserveSleep
          ? `已预设${actionWord}「${payload.displayName}」（不打破当前休眠，未修改期望配置）`
          : `已${actionWord}「${payload.displayName}」（未修改期望配置）`
      )
      options.onReschedulePoller()
    } catch (err) {
      message.error(err instanceof Error ? err.message : '更新单任务暂停状态失败')
    } finally {
      busyTaskTargetId.value = null
    }
  }

  async function handleClearTaskDegradation(payload: {
    taskId: string
    displayName: string
  }): Promise<void> {
    const role = options.activeRole.value
    if (!role || busyTaskTargetId.value) return
    busyTaskTargetId.value = payload.taskId
    try {
      const result = await gameAccountsApi.clearTaskDegradation(role.id, payload.taskId)
      options.projectionState.value = applySchedulerControlResult(
        options.projectionState.value,
        result
      )
      syncRoleSchedulerSummary(role.id, options.projectionState.value.scheduler)
      if (result.cleared) {
        message.success(result.message || `已解除「${payload.displayName}」的任务降级`)
      } else {
        message.info(result.message || `「${payload.displayName}」当前无会话内降级状态可解除`)
      }
      options.onReschedulePoller()
    } catch (err) {
      message.error(err instanceof Error ? err.message : '解除任务降级失败')
    } finally {
      busyTaskTargetId.value = null
    }
  }

  async function handleTriggerTaskNow(payload: {
    taskId: string
    displayName: string
  }): Promise<void> {
    const role = options.activeRole.value
    if (!role || busyTaskTargetId.value) return
    busyTaskTargetId.value = payload.taskId
    try {
      const result = await gameAccountsApi.triggerTaskNow(role.id, payload.taskId)
      if (typeof result.serverNowMs === 'number' && Number.isFinite(result.serverNowMs)) {
        options.onSyncServerClock(result.serverNowMs, Date.now())
      }
      options.projectionState.value = applySchedulerControlResult(
        options.projectionState.value,
        result
      )
      syncRoleSchedulerSummary(role.id, options.projectionState.value.scheduler)
      message.success(result.message || `已触发「${payload.displayName}」立即执行`)
      options.onReschedulePoller()
      const timer = setTimeout(() => {
        pendingTimers.delete(timer)
        void options.onIncrementalPoll()
      }, 800)
      pendingTimers.add(timer)
    } catch (err) {
      message.error(err instanceof Error ? err.message : '直接启动任务失败')
    } finally {
      busyTaskTargetId.value = null
    }
  }

  async function handleDrawerPauseOrResume(action: 'pause' | 'resume'): Promise<void> {
    if (!options.activeRole.value) return
    const ok =
      action === 'pause'
        ? await pauseSingleRole(options.activeRole.value.id)
        : await resumeSingleRole(options.activeRole.value.id)
    if (ok) {
      await options.onIncrementalPoll()
    }
  }

  watch(
    () => options.activeRole.value?.id,
    () => {
      busyTaskTargetId.value = null
    }
  )

  onScopeDispose(() => {
    clearPendingTimers()
  })

  return {
    busyTaskTargetId,
    resetBusyTaskTarget,
    handleTaskPauseToggle,
    handleClearTaskDegradation,
    handleTriggerTaskNow,
    handleDrawerPauseOrResume,
  }
}
