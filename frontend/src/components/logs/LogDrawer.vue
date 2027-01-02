<script setup lang="ts">
import { computed, ref, toRef } from 'vue'
import { useLogDrawerCardPrefs } from '../../composables/logs/useLogDrawerCardPrefs'
import { useLogDrawerStreams } from '../../composables/logs/useLogDrawerStreams'
import { useLogDrawerTaskControls } from '../../composables/logs/useLogDrawerTaskControls'
import { findDegradedTasksForModuleCard } from '../../engine/schedulerOverviewDomain'
import type { RoleProfile } from '../../types/console'
import { formatLocalDateTime } from '../../utils/shared'
import CardManagerModal from './CardManagerModal.vue'
import LogDrawerHeader from './LogDrawerHeader.vue'
import LogModuleCard from './LogModuleCard.vue'
import SchedulerOverviewPanel from './SchedulerOverviewPanel.vue'
import WaveLogPanel from './WaveLogPanel.vue'

const props = defineProps<{
  open: boolean
  roleId: number | null
  roles: RoleProfile[]
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'update:roleId', val: number): void
}>()

const wavePanelRef = ref<InstanceType<typeof WaveLogPanel> | null>(null)
const formatTs = formatLocalDateTime

const activeRole = computed<RoleProfile | null>(() => {
  if (props.roles.length === 0) return null
  if (props.roleId !== null) {
    const found = props.roles.find((r) => r.id === props.roleId)
    if (found) return found
  }
  return props.roles[0] ?? null
})

const cardPrefsState = useLogDrawerCardPrefs({
  activeRole,
  effectiveEngineType: () => streams.effectiveEngineType.value,
  projectionState: () => streams.projectionState.value,
  selectedCategory: () => streams.selectedCategory.value,
  onSelectedCategoryHidden: () => streams.handleSelectCategory('全部'),
})

const streams = useLogDrawerStreams({
  open: toRef(props, 'open'),
  activeRole,
  onScrollWaveToTop: () => wavePanelRef.value?.scrollToTop(),
  onHydrateInitialCardPrefs: cardPrefsState.hydrateInitialCardPrefs,
  onAuthoritativeCardPrefs: cardPrefsState.applyAuthoritativeCardPrefs,
})

const taskControls = useLogDrawerTaskControls({
  activeRole,
  projectionState: streams.projectionState,
  effectiveOnline: streams.effectiveOnline,
  effectiveRunStatus: streams.effectiveRunStatus,
  onReschedulePoller: streams.reschedulePoller,
  onIncrementalPoll: () => streams.pollDualChannelsIncremental(),
  onSyncServerClock: streams.syncSnapshotClock,
})

const {
  autoRefreshEnabled,
  selectedCategory,
  loadingInitial,
  loadingOlderWaves,
  projectionState,
  eventStream,
  waveStream,
  isWaveListAtTop,
  effectiveEngineType,
  activeRoleBusy,
  currentRuntime,
  effectiveOnline,
  effectiveRunStatus,
  effectiveNowMs,
  startupRole,
  startupSeconds,
  bannerState,
  bannerAlertType,
  activeRolePauseState,
  normalizedScheduler,
  adaptivePollCaption,
  eventsByModule,
  loadOlderWavesPage,
  handleFlushBufferedWavesClick,
  handleToggleIssuesOnly,
  handleSelectCategory,
  handleManualRefresh,
} = streams

const {
  cardPrefs,
  showHiddenPreview,
  cardManagerOpen,
  visibleNavCards,
  renderedCards,
  hiddenCardCount,
  persistCardPrefs,
  handleCardDragStart,
  handleInlineCardDrop,
} = cardPrefsState

const {
  busyTaskTargetId,
  handleTaskPauseToggle,
  handleClearTaskDegradation,
  handleTriggerTaskNow,
  handleDrawerPauseOrResume,
} = taskControls

function handleSwitchRole(nextRoleId: number): void {
  streams.resetFiltersForRoleSwitch()
  emit('update:roleId', Number(nextRoleId))
}
</script>

<template>
  <a-drawer
    :open="props.open"
    placement="right"
    width="100%"
    :closable="false"
    :body-style="{ padding: 0, background: 'var(--ss-bg, #eaf3f8)' }"
    @close="emit('update:open', false)"
  >
    <div class="logs-shell">
      <LogDrawerHeader
        :roles="props.roles"
        :active-role="activeRole"
        :effective-engine-type="effectiveEngineType"
        :epoch="projectionState.epoch"
        :revision="projectionState.revision"
        :active-role-busy="activeRoleBusy"
        :can-pause="activeRolePauseState.canPause"
        :can-resume="activeRolePauseState.canResume"
        :auto-refresh-enabled="autoRefreshEnabled"
        :adaptive-poll-caption="adaptivePollCaption"
        :hidden-card-count="hiddenCardCount"
        :show-hidden-preview="showHiddenPreview"
        :selected-category="selectedCategory"
        :visible-nav-cards="visibleNavCards"
        :module-counts="eventStream.moduleCounts"
        :on-manual-refresh="handleManualRefresh"
        :on-pause-or-resume="handleDrawerPauseOrResume"
        @close="emit('update:open', false)"
        @switch-role="handleSwitchRole"
        @update:auto-refresh-enabled="(val) => (autoRefreshEnabled = val)"
        @open-card-manager="cardManagerOpen = true"
        @select-category="handleSelectCategory"
        @toggle-hidden-preview="showHiddenPreview = !showHiddenPreview"
      />

      <!-- 主体内容区：左侧 25 类模块化运行快照卡片栈 + 右侧波次执行日志 -->
      <main class="logs-body">
        <a-alert
          v-if="bannerState.visible"
          :type="bannerAlertType"
          show-icon
          style="margin-bottom: 14px; border-radius: 10px"
          :message="bannerState.title"
          :description="bannerState.description"
        />

        <!-- 顶部可折叠「任务调度」总览区：集中展示运行任务、队列状态、下次唤醒、前置建账与活跃队列单任务控制 -->
        <SchedulerOverviewPanel
          :scheduler="projectionState.scheduler"
          :now-ms="effectiveNowMs"
          :snapshot-updated-at-ms="projectionState.updatedAt"
          :is-started="Boolean(activeRole?.isStarted)"
          :online="effectiveOnline"
          :run-status="effectiveRunStatus"
          :busy-target-id="busyTaskTargetId"
          @pause-task="handleTaskPauseToggle"
          @clear-degraded="handleClearTaskDegradation"
          @trigger-task="handleTriggerTaskNow"
        />

        <a-spin :spinning="loadingInitial">
          <div class="logs-split-grid">
            <!-- 左列：25 类模块卡片列表（支持直接拖拽调整顺序） -->
            <section class="cards-column">
              <div class="section-meta-bar">
                <span>
                  模块状态卡片：当前展示 <b>{{ renderedCards.length }}</b> / 25 类（支持直接拖拽卡片或打开「卡片管理」调序）
                </span>
                <span v-if="projectionState.updatedAt > 0">
                  最近快照：{{ formatTs(projectionState.updatedAt) }}
                </span>
              </div>

              <div class="cards-stack">
                <div
                  v-for="card in renderedCards"
                  :key="card.module"
                  draggable="true"
                  @dragstart="handleCardDragStart(card.module)"
                  @dragover.prevent
                  @drop="handleInlineCardDrop(card.module)"
                >
                  <LogModuleCard
                    :card="card"
                    :now-ms="effectiveNowMs"
                    :snapshot-updated-at-ms="projectionState.updatedAt"
                    :online="effectiveOnline"
                    :run-status="effectiveRunStatus"
                    :startup-seconds="startupSeconds"
                    :startup-grace-waiting="Boolean(startupRole?.startupGraceWaiting)"
                    :yield-reason="currentRuntime?.yieldReason"
                    :stale="projectionState.stale"
                    :account-id="activeRole?.id ?? null"
                    :module-events="eventsByModule[card.module] || []"
                    :module-event-count="
                      eventStream.moduleCounts[card.module] ||
                      (eventsByModule[card.module]?.length ?? 0)
                    "
                    :degraded-tasks="findDegradedTasksForModuleCard(normalizedScheduler, card.module)"
                    :busy-task-target-id="busyTaskTargetId"
                    @filter-module="(mod) => handleSelectCategory(mod)"
                    @clear-degraded="handleClearTaskDegradation"
                  />
                </div>
              </div>
            </section>

            <!-- 右列：按波次组织的执行日志（干了什么 / 耗时 / 异常问题） -->
            <WaveLogPanel
              ref="wavePanelRef"
              :wave-stream="waveStream"
              :selected-category="selectedCategory"
              :account-id="activeRole?.id ?? null"
              :now-ms="effectiveNowMs"
              :loading-initial="loadingInitial"
              :loading-older="loadingOlderWaves"
              @clear-category="handleSelectCategory('全部')"
              @toggle-issues-only="handleToggleIssuesOnly"
              @flush-buffered="handleFlushBufferedWavesClick"
              @load-older="loadOlderWavesPage"
              @scroll-top-change="(atTop) => (isWaveListAtTop = atTop)"
            />
          </div>
        </a-spin>
      </main>

      <CardManagerModal
        v-model:open="cardManagerOpen"
        :prefs="cardPrefs"
        :capabilities="projectionState.capabilities"
        :is-mock-engine="effectiveEngineType === 'mock'"
        @save="(next) => persistCardPrefs(next, `已保存「${activeRole?.nickname ?? ''}」卡片显示偏好`)"
      />
    </div>
  </a-drawer>
</template>

<style scoped>
.logs-shell {
  min-height: 100dvh;
  background: var(--ss-bg, #eaf3f8);
  color: var(--ss-text, #263d4b);
}

.logs-body {
  max-width: 1560px;
  margin: 0 auto;
  padding: 16px 20px 40px;
}

.logs-split-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 430px;
  gap: 16px;
  align-items: start;
}

.section-meta-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 12.5px;
  color: #5b7182;
  margin-bottom: 10px;
}

.cards-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

@media (max-width: 1080px) {
  .logs-split-grid {
    grid-template-columns: 1fr;
  }
}
</style>
