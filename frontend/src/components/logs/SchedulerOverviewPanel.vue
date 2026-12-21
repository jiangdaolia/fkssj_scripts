<script setup lang="ts">
import { computed, ref } from 'vue'
import {
  formatDemandItemText,
  formatNextWakeDisplay,
  formatQueueStateBadge,
  formatTaskStateBadge,
  formatTaskWaitDisplay,
  normalizeSchedulerSnapshot,
  resolveTaskClearDegradedControl,
  resolveTaskPauseControl,
  resolveTaskTriggerControl,
  shouldShowPreserveSleepHint,
  type NormalizedBootstrapTask,
  type NormalizedDemandTableRow,
  type NormalizedSchedulerTask,
} from '../../engine/schedulerOverviewDomain'
import type { SchedulerSnapshotPayload } from '../../types/logDrawer'

const props = withDefaults(
  defineProps<{
    scheduler: SchedulerSnapshotPayload | null
    nowMs: number
    snapshotUpdatedAtMs: number
    isStarted: boolean
    online: boolean
    runStatus: string
    busyTargetId?: string | null
  }>(),
  {
    busyTargetId: null,
  }
)

const emit = defineEmits<{
  (e: 'pause-task', payload: { targetId: string; paused: boolean; displayName: string }): void
  (e: 'clear-degraded', payload: { taskId: string; displayName: string }): void
  (e: 'trigger-task', payload: { taskId: string; displayName: string }): void
}>()

const expanded = ref(true)

const normalized = computed(() => normalizeSchedulerSnapshot(props.scheduler))

const controlContext = computed(() => ({
  isStarted: props.isStarted,
  online: props.online,
  runStatus: props.runStatus,
}))

const queueBadge = computed(() =>
  formatQueueStateBadge(normalized.value?.queueState ?? 'idle')
)

const demandTableRows = computed<NormalizedDemandTableRow[]>(
  () => normalized.value?.moduleDemandTable ?? []
)

const nextWake = computed(() =>
  formatNextWakeDisplay({
    nextWakeAtMs: normalized.value?.nextWakeAtMs ?? null,
    nextWakeKind: normalized.value?.nextWakeKind ?? null,
    nowMs: props.nowMs,
    snapshotUpdatedAtMs: props.snapshotUpdatedAtMs,
    online: props.online,
    runStatus: props.runStatus,
  })
)

const showPreserveSleepHint = computed(() =>
  shouldShowPreserveSleepHint(controlContext.value)
)

const pausedCount = computed(() =>
  (normalized.value?.tasks ?? []).filter(
    (t) => t.state === 'suspended' && t.reason === 'manual_paused'
  ).length
)

const degradedCount = computed(() => {
  if (!normalized.value) return 0
  return [...normalized.value.tasks, ...normalized.value.bootstrapTasks].filter(
    (t) => t.state === 'suspended' && t.reason === 'degraded'
  ).length
})

const taskRows = computed(() =>
  (normalized.value?.tasks ?? []).map((task: NormalizedSchedulerTask, index: number) => {
    const stateBadge = formatTaskStateBadge(task.state, task.reason)
    const wait = formatTaskWaitDisplay({
      waitSummary: task.waitSummary,
      wakeAtMs: task.wakeAtMs,
      nowMs: props.nowMs,
      snapshotUpdatedAtMs: props.snapshotUpdatedAtMs,
      online: props.online,
      runStatus: props.runStatus,
    })
    const pauseCtrl = resolveTaskPauseControl(task, controlContext.value)
    const clearCtrl = resolveTaskClearDegradedControl(task)
    const triggerCtrl = resolveTaskTriggerControl(task, controlContext.value)
    const displayTier = task.configuredTier || task.effectiveTier

    return {
      index: index + 1,
      task,
      stateBadge,
      displayTier,
      wait,
      pauseCtrl,
      clearCtrl,
      triggerCtrl,
    }
  })
)

const bootstrapRows = computed(() =>
  (normalized.value?.bootstrapTasks ?? []).map((task: NormalizedBootstrapTask) => ({
    task,
    stateBadge: formatTaskStateBadge(task.state, task.reason),
    clearCtrl: resolveTaskClearDegradedControl(task),
  }))
)

function isTargetBusy(targetId: string): boolean {
  return Boolean(props.busyTargetId && props.busyTargetId === targetId)
}
</script>

<template>
  <section class="sched-panel" aria-label="任务调度总览">
    <header class="sched-head">
      <div class="sched-head-left">
        <strong class="sched-title">任务调度</strong>
        <a-tag :color="queueBadge.color">{{ queueBadge.label }}</a-tag>

        <span v-if="normalized?.runningDisplayName" class="sched-running-pill">
          运行中：<b>{{ normalized.runningDisplayName }}</b>
        </span>
        <span v-else-if="normalized" class="sched-muted-pill">当前无运行中任务</span>

        <span v-if="nextWake.visible" class="sched-wake-pill">
          {{ nextWake.kindLabel }}：<b>{{ nextWake.countdownText }}</b>
        </span>

        <span v-if="demandTableRows.length > 0" class="sched-demand-pill">
          模块需求 {{ demandTableRows.length }} 项
        </span>

        <span v-if="degradedCount > 0" class="sched-warn-pill is-degraded">
          {{ degradedCount }} 项任务降级
        </span>
        <span v-if="pausedCount > 0" class="sched-warn-pill is-paused">
          {{ pausedCount }} 项任务暂停
        </span>
      </div>

      <div class="sched-head-right">
        <span v-if="normalized" class="sched-count-meta">
          活跃任务 {{ taskRows.length }} 项
        </span>
        <button
          type="button"
          class="sched-collapse-btn"
          @click="expanded = !expanded"
        >
          {{ expanded ? '收起总览 ▲' : '展开总览 ▼' }}
        </button>
      </div>
    </header>

    <div v-if="expanded" class="sched-body">
      <div v-if="!normalized" class="sched-empty">
        当前运行快照暂未包含扁平任务调度数据（历史快照或等待执行引擎首次推盘）。
      </div>

      <template v-else>
        <div v-if="showPreserveSleepHint" class="sched-hint-bar">
          当前处于休眠 / 休息 / 停机态：可直接预设单任务暂停或恢复，操作不打破当前休眠，且绝不改动期望配置。
        </div>

        <!-- 独立精简前置建账 (bootstrap) 状态区：不提供暂停按钮，仅降级时提供解除降级 -->
        <div v-if="bootstrapRows.length > 0" class="sched-bootstrap-section">
          <div class="sched-sub-label">前置建账（按需执行 · 不参与暂停与优先级排档）</div>
          <div class="sched-bootstrap-pills">
            <div
              v-for="row in bootstrapRows"
              :key="row.task.taskId"
              class="sched-boot-chip"
              :class="{ 'is-degraded': row.clearCtrl.visible }"
            >
              <span class="sched-boot-name">{{ row.task.displayName }}</span>
              <a-tag :color="row.stateBadge.color">{{ row.stateBadge.label }}</a-tag>
              <span v-if="row.task.waitSummary" class="sched-boot-reason">
                {{ row.task.waitSummary }}
              </span>
              <button
                v-if="row.clearCtrl.visible"
                type="button"
                class="sched-action-btn is-danger"
                :disabled="isTargetBusy(row.clearCtrl.taskId)"
                @click="
                  emit('clear-degraded', {
                    taskId: row.clearCtrl.taskId,
                    displayName: row.task.displayName,
                  })
                "
              >
                {{ row.clearCtrl.buttonLabel }}
              </button>
            </div>
          </div>
        </div>

        <!-- 模块需求表（只读快照）：按优先级顺序列出当前活跃模块/任务及其物资总需量 -->
        <div class="sched-demand-section" aria-label="模块需求表">
          <div class="sched-sub-label">
            模块需求表（按优先级顺位只读快照 · 生产建筑与农田按表排产，低优模块主动礼让）
          </div>

          <div v-if="demandTableRows.length === 0" class="sched-demand-empty">
            当前无挂起模块需求
          </div>

          <div v-else class="sched-demand-list">
            <div
              v-for="(dRow, dIdx) in demandTableRows"
              :key="dRow.sourceId"
              class="sched-demand-row"
            >
              <div class="sched-demand-source-meta">
                <span class="sched-rank">#{{ dIdx + 1 }}</span>
                <strong class="sched-demand-name">{{ dRow.displayName }}</strong>
                <span
                  v-if="dRow.sourceLabel && dRow.sourceLabel !== dRow.displayName"
                  class="sched-demand-source-tag"
                >
                  {{ dRow.sourceLabel }}
                </span>
              </div>
              <div class="sched-demand-items">
                <span
                  v-for="entry in dRow.items"
                  :key="`${dRow.sourceId}:${entry.item}`"
                  class="sched-demand-chip"
                >
                  {{ formatDemandItemText(entry.item, entry.quantity) }}
                </span>
              </div>
            </div>
          </div>
        </div>

        <!-- 按当前调度顺位排列的活跃任务列表（绝不展示已关闭玩法） -->
        <div class="sched-list-section">
          <div class="sched-sub-label">
            活跃调度队列（按当前配置顺位排列 · 各模块独立循环，仅展示已开启玩法，单任务控制不修改期望配置）
          </div>

          <div v-if="taskRows.length === 0" class="sched-empty">
            当前暂无已启用的可排档调度任务。
          </div>

          <div v-else class="sched-task-list">
            <div
              v-for="row in taskRows"
              :key="row.task.taskId"
              class="sched-task-row"
              :class="{
                'is-running': row.task.state === 'running',
                'is-degraded': row.task.state === 'suspended' && row.task.reason === 'degraded',
                'is-paused': row.task.state === 'suspended' && row.task.reason === 'manual_paused',
              }"
            >
              <div class="sched-task-main">
                <span class="sched-rank">#{{ row.index }}</span>
                <strong class="sched-task-name">{{ row.task.displayName }}</strong>

                <a-tag :color="row.stateBadge.color">{{ row.stateBadge.label }}</a-tag>

                <span
                  v-if="row.displayTier"
                  class="sched-tier-pill"
                  :title="`调度档位 ${row.displayTier}`"
                >
                  {{ row.displayTier }}
                </span>

                <span v-if="row.wait.summary" class="sched-wait-summary">
                  {{ row.wait.summary }}
                </span>

                <span v-if="row.wait.countdownText" class="sched-wait-cd">
                  独立唤醒：<b>{{ row.wait.countdownText }}</b>
                </span>
              </div>

              <div class="sched-task-actions">
                <button
                  v-if="row.triggerCtrl.visible"
                  type="button"
                  class="sched-action-btn is-trigger"
                  :class="{ 'is-queued': row.task.manualTriggered }"
                  :disabled="row.triggerCtrl.disabled || isTargetBusy(row.triggerCtrl.taskId)"
                  :title="row.triggerCtrl.hintText"
                  @click="
                    emit('trigger-task', {
                      taskId: row.triggerCtrl.taskId,
                      displayName: row.task.displayName,
                    })
                  "
                >
                  {{ row.triggerCtrl.buttonLabel }}
                </button>

                <button
                  v-if="row.clearCtrl.visible"
                  type="button"
                  class="sched-action-btn is-danger"
                  :disabled="isTargetBusy(row.clearCtrl.taskId)"
                  title="仅解除当前会话内该子任务的局部降级，不改动期望配置"
                  @click="
                    emit('clear-degraded', {
                      taskId: row.clearCtrl.taskId,
                      displayName: row.task.displayName,
                    })
                  "
                >
                  {{ row.clearCtrl.buttonLabel }}
                </button>

                <button
                  v-if="row.pauseCtrl.visible"
                  type="button"
                  class="sched-action-btn"
                  :class="{ 'is-resume': !row.pauseCtrl.nextPaused }"
                  :disabled="isTargetBusy(row.pauseCtrl.targetId)"
                  :title="row.pauseCtrl.hintText"
                  @click="
                    emit('pause-task', {
                      targetId: row.pauseCtrl.targetId,
                      paused: row.pauseCtrl.nextPaused,
                      displayName: row.pauseCtrl.isGroupControl
                        ? '贸易订单（整组）'
                        : row.task.displayName,
                    })
                  "
                >
                  {{ row.pauseCtrl.buttonLabel }}
                </button>
              </div>
            </div>
          </div>
        </div>
      </template>
    </div>
  </section>
</template>

<style scoped>
.sched-panel {
  background: var(--ss-card, #fcfeff);
  border: 1px solid var(--ss-border, #d3e3ed);
  border-radius: 14px;
  padding: 12px 16px;
  margin-bottom: 14px;
  box-shadow: 0 2px 10px rgba(35, 78, 104, 0.05);
}

.sched-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.sched-head-left,
.sched-head-right {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
}

.sched-title {
  font-size: 14.5px;
  color: #1c4e73;
}

.sched-running-pill {
  font-size: 12px;
  color: #0b5a8a;
  background: #e9f5fd;
  border: 1px solid #bfe0f5;
  border-radius: 999px;
  padding: 2px 10px;
}

.sched-muted-pill {
  font-size: 12px;
  color: #6c8190;
  background: #f3f7fa;
  border: 1px solid #dde7ee;
  border-radius: 999px;
  padding: 2px 9px;
}

.sched-wake-pill {
  font-size: 12px;
  color: #0d6a78;
  background: #ebfafc;
  border: 1px solid #bce8ee;
  border-radius: 999px;
  padding: 2px 10px;
}

.sched-demand-pill {
  font-size: 11.5px;
  color: #1f5f53;
  background: #eaf7f3;
  border: 1px solid #bce2d7;
  border-radius: 999px;
  padding: 2px 9px;
  font-weight: 500;
}

.sched-warn-pill {
  font-size: 11.5px;
  border-radius: 999px;
  padding: 2px 8px;
  font-weight: 500;
}

.sched-warn-pill.is-degraded {
  background: #fef2f2;
  border: 1px solid #fecaca;
  color: #b91c1c;
}

.sched-warn-pill.is-paused {
  background: #fff7ed;
  border: 1px solid #fed7aa;
  color: #c2410c;
}

.sched-count-meta {
  font-size: 12px;
  color: #6b8192;
}

.sched-collapse-btn {
  border: 1px solid #c9ddeb;
  background: #f4f9fd;
  color: #265f82;
  border-radius: 8px;
  padding: 3px 10px;
  font-size: 12px;
  cursor: pointer;
}

.sched-collapse-btn:hover {
  background: #e6f2fa;
}

.sched-body {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid #e4eef4;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.sched-hint-bar {
  font-size: 12px;
  color: #46667c;
  background: #f4f9fc;
  border: 1px dashed #c8deec;
  border-radius: 8px;
  padding: 6px 10px;
}

.sched-sub-label {
  font-size: 11.5px;
  color: #6b8192;
  margin-bottom: 6px;
}

.sched-bootstrap-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.sched-boot-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #f8fbfd;
  border: 1px solid #dce8f1;
  border-radius: 8px;
  padding: 4px 9px;
  font-size: 12px;
}

.sched-boot-chip.is-degraded {
  background: #fff5f5;
  border-color: #f8c4c4;
}

.sched-boot-name {
  font-weight: 500;
  color: #2c4759;
}

.sched-boot-reason {
  color: #6b8192;
  font-size: 11.5px;
}

.sched-demand-section {
  background: #f6fbfe;
  border: 1px solid #dceaf3;
  border-radius: 10px;
  padding: 8px 10px;
}

.sched-demand-empty {
  font-size: 12px;
  color: #7b909f;
  padding: 4px 2px 2px;
}

.sched-demand-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.sched-demand-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  padding: 6px 8px;
  background: #ffffff;
  border: 1px solid #e1edf5;
  border-radius: 8px;
}

.sched-demand-source-meta {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}

.sched-demand-name {
  font-size: 12.5px;
  color: #1f3c4e;
}

.sched-demand-source-tag {
  font-size: 11px;
  color: #2b6d61;
  background: #eaf6f3;
  border: 1px solid #c4e4dc;
  border-radius: 999px;
  padding: 0 7px;
}

.sched-demand-items {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
}

.sched-demand-chip {
  font-size: 12px;
  font-weight: 500;
  color: #1c4d6e;
  background: #edf6fc;
  border: 1px solid #c7e0f2;
  border-radius: 6px;
  padding: 1px 7px;
}

.sched-task-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.sched-task-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 7px 10px;
  background: #f9fcfe;
  border: 1px solid #e1ecf3;
  border-radius: 9px;
  flex-wrap: wrap;
}

.sched-task-row.is-running {
  background: #eef7fd;
  border-color: #9ecce8;
}

.sched-task-row.is-degraded {
  background: #fff6f6;
  border-color: #f4c2c2;
}

.sched-task-row.is-paused {
  background: #fffaf3;
  border-color: #f5d8b3;
}

.sched-task-main {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  min-width: 0;
  flex: 1;
}

.sched-rank {
  font-size: 11.5px;
  color: #7c93a5;
  min-width: 22px;
}

.sched-task-name {
  font-size: 13px;
  color: #213a4a;
}

.sched-tier-pill {
  font-size: 11px;
  font-weight: 600;
  color: #34566c;
  background: #edf4f9;
  border: 1px solid #cfe0ec;
  border-radius: 6px;
  padding: 1px 6px;
}

.sched-wait-summary {
  font-size: 12px;
  color: #556c7d;
}

.sched-wait-cd {
  font-size: 11.5px;
  color: #0e6977;
  background: #ecfafc;
  border-radius: 5px;
  padding: 1px 6px;
}

.sched-task-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.sched-action-btn {
  border: 1px solid #c5dbe9;
  background: #ffffff;
  color: #245777;
  border-radius: 6px;
  padding: 2px 9px;
  font-size: 12px;
  cursor: pointer;
}

.sched-action-btn:hover:not(:disabled) {
  background: #eaf4fb;
}

.sched-action-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.sched-action-btn.is-resume {
  border-color: #93d0b5;
  background: #ecfaf3;
  color: #166534;
}

.sched-action-btn.is-trigger {
  border-color: #7cc4e8;
  background: #eaf6fd;
  color: #0b5a8a;
  font-weight: 500;
}

.sched-action-btn.is-trigger:hover:not(:disabled) {
  background: #d8eefb;
  border-color: #53b1e0;
}

.sched-action-btn.is-trigger.is-queued {
  border-color: #8fd3db;
  background: #ebfafc;
  color: #0e6977;
}

.sched-action-btn.is-danger {
  border-color: #f3b5b5;
  background: #fff1f1;
  color: #b91c1c;
}

.sched-action-btn.is-danger:hover:not(:disabled) {
  background: #fee2e2;
}

.sched-empty {
  font-size: 12.5px;
  color: #7c909e;
  padding: 6px 2px;
}
</style>
