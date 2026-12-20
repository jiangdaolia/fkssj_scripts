<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { message } from 'ant-design-vue'
import { gameAccountsApi } from '../../api/gameAccountsApi'
import {
  buildRuntimeSnapshotArtifactUrl,
  fetchEvtHistoryWithGoneFallback,
  runtimeLogsApi,
} from '../../api/runtimeLogsApi'
import { getServerClockOffsetMs } from '../../engine/roleLifecycleDomain'
import {
  canPauseRole,
  canResumeRole,
  getStartupRemainingSeconds,
  isStartupGraceWaiting,
} from '../../engine/roleProfileDomain'
import {
  consoleStore,
  pauseSingleRole,
  resumeSingleRole,
  syncRoleSchedulerSummary,
} from '../../stores/consoleStore'
import {
  applyEvtStateUpdate,
  applyInitialOrResetHistoryPage,
  applyNewerHistoryPage,
  applyOlderHistoryPage,
  createEmptyRuntimeProjectionState,
  createInitialEventStreamState,
  createVisibilityAwarePoller,
  deriveOfflineBannerState,
  flushBufferedEventsToTop,
  formatBufferedEventsBannerText,
  loadCardPrefsFromLocalCache,
  normalizeModuleCategory,
  projectModuleCards,
  reorderCardPreferences,
  sanitizeCardPreferences,
  writeCardPrefsToLocalCache,
} from '../../engine/logDrawerDomain'
import {
  applySchedulerControlResult,
  findDegradedTasksForModuleCard,
  formatAdaptivePollCaption,
  normalizeSchedulerSnapshot,
  resolveAdaptiveLogPollIntervalMs,
  shouldShowPreserveSleepHint,
} from '../../engine/schedulerOverviewDomain'
import type { RoleProfile } from '../../types/console'
import type {
  CardPreferences,
  EventStreamState,
  EvtHistoryItem,
  EvtStatePayload,
  RuntimeProjectionState,
} from '../../types/logDrawer'
import CardManagerModal from './CardManagerModal.vue'
import LogModuleCard from './LogModuleCard.vue'
import SchedulerOverviewPanel from './SchedulerOverviewPanel.vue'

const props = defineProps<{
  open: boolean
  roleId: number | null
  roles: RoleProfile[]
}>()

const emit = defineEmits<{
  (e: 'update:open', val: boolean): void
  (e: 'update:roleId', val: number): void
}>()

const autoRefreshEnabled = ref(true)
const selectedCategory = ref<string>('全部')
const showHiddenPreview = ref(false)
const cardManagerOpen = ref(false)
const loadingInitial = ref(false)
const loadingOlder = ref(false)
const draggingCardModule = ref<string | null>(null)
const expandedSnapshotEventIds = ref<Record<string, boolean>>({})
const busyTaskTargetId = ref<string | null>(null)

const cardPrefs = ref<CardPreferences>(sanitizeCardPreferences(null))
const projectionState = ref<RuntimeProjectionState>(createEmptyRuntimeProjectionState())
const eventStream = ref<EventStreamState>(createInitialEventStreamState())

const isTimelineAtTop = ref(true)
const timelineContainerRef = ref<HTMLElement | null>(null)
const nowTickMs = ref(Date.now())
const snapshotClockOffsetMs = ref(0)

let uiClockInterval: ReturnType<typeof setInterval> | null = null
let activeLoadToken = 0

const activeRole = computed<RoleProfile | null>(() => {
  if (props.roles.length === 0) return null
  if (props.roleId !== null) {
    const found = props.roles.find((r) => r.id === props.roleId)
    if (found) return found
  }
  return props.roles[0] ?? null
})

const effectiveEngineType = computed(
  () => activeRole.value?.engineBinding.engineType ?? projectionState.value.engineType
)

const all25ProjectedCards = computed(() =>
  projectModuleCards({
    engineType: effectiveEngineType.value,
    capabilities: projectionState.value.capabilities,
    projectionState: projectionState.value,
    cardPrefs: cardPrefs.value,
  })
)

const visibleNavCards = computed(() =>
  showHiddenPreview.value
    ? all25ProjectedCards.value
    : all25ProjectedCards.value.filter((c) => !c.userHidden)
)

const renderedCards = computed(() => {
  if (selectedCategory.value === '全部') {
    return visibleNavCards.value
  }
  return all25ProjectedCards.value.filter((c) => c.module === selectedCategory.value)
})

const hiddenCardCount = computed(() => cardPrefs.value.hidden.length)

const activeRoleBusy = computed(() =>
  activeRole.value ? consoleStore.busyRoleIds.includes(activeRole.value.id) : false
)

const useRoleRuntime = computed(() => {
  const role = activeRole.value
  const snapshot = projectionState.value
  return Boolean(role && (
    activeRoleBusy.value || !snapshot.epoch ||
    (role.serverNowMs !== undefined && role.serverNowMs >= (snapshot.serverNowMs ?? -Infinity))
  ))
})

const currentRuntime = computed(() => useRoleRuntime.value ? activeRole.value : projectionState.value)

const effectiveOnline = computed(() => Boolean(activeRole.value?.isStarted && (
  useRoleRuntime.value ? activeRole.value.isOnline : projectionState.value.online
)))

const effectiveRunStatus = computed(() => {
  const runStatus = currentRuntime.value?.runStatus
  if (runStatus === 'error' || activeRole.value?.runStatus === 'error') return 'error'
  return activeRole.value?.isStarted ? runStatus ?? activeRole.value.runStatus : 'stopped'
})

const effectiveNowMs = computed(() => nowTickMs.value + (
  useRoleRuntime.value ? consoleStore.serverClockOffsetMs : snapshotClockOffsetMs.value
))
const startupRole = computed(() => ({
  isStarted: Boolean(activeRole.value?.isStarted),
  runStatus: effectiveRunStatus.value as RoleProfile['runStatus'],
  startupReadyAtMs: currentRuntime.value?.startupReadyAtMs,
  startupGraceWaiting: currentRuntime.value?.startupGraceWaiting,
}))
const startupSeconds = computed(() => getStartupRemainingSeconds(startupRole.value, effectiveNowMs.value))
const startupGraceWaiting = computed(() => isStartupGraceWaiting(startupRole.value))

const bannerAlertType = computed<'error' | 'warning' | 'info'>(() => {
  if (bannerState.value.kind === 'error') return 'error'
  if (bannerState.value.kind === 'offline' || bannerState.value.kind === 'paused') {
    return 'warning'
  }
  return 'info'
})

const activeRolePauseState = computed(() => ({
  canPause: canPauseRole(startupRole.value, effectiveNowMs.value),
  canResume: canResumeRole(startupRole.value),
}))

const normalizedScheduler = computed(() =>
  normalizeSchedulerSnapshot(projectionState.value.scheduler)
)

const adaptivePollIntervalMs = computed(() =>
  resolveAdaptiveLogPollIntervalMs({
    drawerOpen: props.open,
    isStarted: Boolean(activeRole.value?.isStarted),
    online: effectiveOnline.value,
    runStatus: effectiveRunStatus.value,
    queueState: normalizedScheduler.value?.queueState ?? null,
    startupActive: startupSeconds.value !== null || startupGraceWaiting.value,
  })
)

const adaptivePollCaption = computed(() =>
  formatAdaptivePollCaption(adaptivePollIntervalMs.value)
)

async function handleTaskPauseToggle(payload: {
  targetId: string
  paused: boolean
  displayName: string
}): Promise<void> {
  const role = activeRole.value
  if (!role || busyTaskTargetId.value) return
  busyTaskTargetId.value = payload.targetId
  try {
    const result = await gameAccountsApi.setTaskPaused(role.id, payload.targetId, payload.paused)
    projectionState.value = applySchedulerControlResult(projectionState.value, result)
    syncRoleSchedulerSummary(role.id, projectionState.value.scheduler)
    const preserveSleep = shouldShowPreserveSleepHint({
      isStarted: Boolean(role.isStarted),
      online: effectiveOnline.value,
      runStatus: effectiveRunStatus.value,
    })
    const actionWord = payload.paused ? '暂停' : '恢复'
    message.success(
      preserveSleep
        ? `已预设${actionWord}「${payload.displayName}」（不打破当前休眠，未修改期望配置）`
        : `已${actionWord}「${payload.displayName}」（未修改期望配置）`
    )
    poller.reschedule()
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
  const role = activeRole.value
  if (!role || busyTaskTargetId.value) return
  busyTaskTargetId.value = payload.taskId
  try {
    const result = await gameAccountsApi.clearTaskDegradation(role.id, payload.taskId)
    projectionState.value = applySchedulerControlResult(projectionState.value, result)
    syncRoleSchedulerSummary(role.id, projectionState.value.scheduler)
    if (result.cleared) {
      message.success(result.message || `已解除「${payload.displayName}」的任务降级`)
    } else {
      message.info(result.message || `「${payload.displayName}」当前无会话内降级状态可解除`)
    }
    poller.reschedule()
  } catch (err) {
    message.error(err instanceof Error ? err.message : '解除任务降级失败')
  } finally {
    busyTaskTargetId.value = null
  }
}

async function handleDrawerPauseOrResume(action: 'pause' | 'resume'): Promise<void> {
  if (!activeRole.value) return
  const ok =
    action === 'pause'
      ? await pauseSingleRole(activeRole.value.id)
      : await resumeSingleRole(activeRole.value.id)
  if (ok) {
    await pollDualChannelsIncremental()
  }
}

function resolveEventSnapshotUrl(ev: EvtHistoryItem): string | null {
  return buildRuntimeSnapshotArtifactUrl(activeRole.value?.id, ev.meta?.snapshotPath)
}

function toggleEventSnapshotPreview(eventId: string): void {
  expandedSnapshotEventIds.value = {
    ...expandedSnapshotEventIds.value,
    [eventId]: !expandedSnapshotEventIds.value[eventId],
  }
}

const bannerState = computed(() =>
  deriveOfflineBannerState({
    nickname: activeRole.value?.nickname ?? '当前角色',
    isStarted: Boolean(activeRole.value?.isStarted),
    online: effectiveOnline.value,
    runStatus: effectiveRunStatus.value,
    updatedAt: projectionState.value.updatedAt,
    startupSeconds: startupSeconds.value,
    startupGraceWaiting: startupGraceWaiting.value,
    yieldReason: currentRuntime.value?.yieldReason,
  })
)

function applySnapshot(payload: EvtStatePayload, receivedAtMs: number) {
  nowTickMs.value = Date.now()
  snapshotClockOffsetMs.value = getServerClockOffsetMs(payload.serverNowMs, receivedAtMs)
  projectionState.value = applyEvtStateUpdate(projectionState.value, payload)
  if (activeRole.value && projectionState.value.scheduler) {
    syncRoleSchedulerSummary(activeRole.value.id, projectionState.value.scheduler)
  }
}

const bufferedBannerText = computed(() =>
  formatBufferedEventsBannerText(eventStream.value.bufferedEvents.length)
)

const eventsByModule = computed<Record<string, EvtHistoryItem[]>>(() => {
  const grouped: Record<string, EvtHistoryItem[]> = {}
  for (const ev of eventStream.value.events) {
    const cat = normalizeModuleCategory(ev.module)
    if (!grouped[cat]) grouped[cat] = []
    grouped[cat].push(ev)
  }
  return grouped
})

function formatTs(ts?: number | null): string {
  if (!ts || !Number.isFinite(ts) || ts <= 0) return '--'
  return new Date(ts).toLocaleString('zh-CN', { hour12: false })
}

function resolveHistoryModuleParam(): string | null {
  return selectedCategory.value === '全部' ? null : selectedCategory.value
}

async function loadFullRoleSnapshotAndHeadHistory(accountId: number): Promise<void> {
  const token = ++activeLoadToken
  loadingInitial.value = true

  // 1. 首屏优先秒读 localStorage 本地卡片顺序与显隐缓存
  const cachedPrefs = loadCardPrefsFromLocalCache(accountId)
  const roleInlinePrefs = (activeRole.value as any)?.cardPrefs
  cardPrefs.value =
    cachedPrefs ??
    (roleInlinePrefs ? sanitizeCardPreferences(roleInlinePrefs) : sanitizeCardPreferences(null))

  projectionState.value = createEmptyRuntimeProjectionState(effectiveEngineType.value)
  eventStream.value = createInitialEventStreamState()
  expandedSnapshotEventIds.value = {}
  busyTaskTargetId.value = null
  isTimelineAtTop.value = true

  try {
    const [{ statePayload, receivedAtMs }, historyPayload, serverPrefs] = await Promise.all([
      runtimeLogsApi.getEvtState({ id: accountId }).then((statePayload) => ({
        statePayload, receivedAtMs: Date.now(),
      })),
      runtimeLogsApi.getEvtHistory({
        id: accountId,
        direction: 'older',
        limit: 200,
        module: resolveHistoryModuleParam(),
      }),
      runtimeLogsApi.getCardPrefs(accountId).catch(() => null),
    ])

    if (token !== activeLoadToken) return

    applySnapshot(statePayload, receivedAtMs)
    eventStream.value = applyInitialOrResetHistoryPage(
      eventStream.value,
      historyPayload,
      resolveHistoryModuleParam()
    )

    const authoritativePrefs = serverPrefs ?? statePayload.cardPrefs
    if (authoritativePrefs) {
      cardPrefs.value = sanitizeCardPreferences(authoritativePrefs)
      writeCardPrefsToLocalCache(accountId, cardPrefs.value)
    }
  } catch (err) {
    if (token === activeLoadToken) {
      message.error(err instanceof Error ? err.message : '加载角色运行快照与日志失败')
    }
  } finally {
    if (token === activeLoadToken) {
      loadingInitial.value = false
    }
  }
}

async function pollDualChannelsIncremental(): Promise<void> {
  const role = activeRole.value
  if (!props.open || !role) return
  const accountId = role.id
  const token = activeLoadToken

  try {
    const prevEpoch = projectionState.value.epoch
    const statePayload = await runtimeLogsApi.getEvtState({
      id: accountId,
      stateVersion: projectionState.value.revision,
      chatCursor: projectionState.value.chat.cursor,
    })
    if (token !== activeLoadToken) return

    const epochReset = Boolean(prevEpoch && statePayload.epoch && prevEpoch !== statePayload.epoch)
    applySnapshot(statePayload, Date.now())

    const modFilter = resolveHistoryModuleParam()
    if (epochReset || !eventStream.value.liveCursor) {
      const freshHist = await runtimeLogsApi.getEvtHistory({
        id: accountId,
        direction: 'older',
        limit: 200,
        module: modFilter,
      })
      if (token !== activeLoadToken) return
      eventStream.value = applyInitialOrResetHistoryPage(eventStream.value, freshHist, modFilter)
      return
    }

    const { response, resetByGone } = await fetchEvtHistoryWithGoneFallback(runtimeLogsApi, {
      id: accountId,
      direction: 'newer',
      limit: 200,
      cursor: eventStream.value.liveCursor,
      module: modFilter,
    })
    if (token !== activeLoadToken) return

    if (resetByGone) {
      eventStream.value = applyInitialOrResetHistoryPage(eventStream.value, response, modFilter)
    } else {
      eventStream.value = applyNewerHistoryPage(
        eventStream.value,
        response,
        isTimelineAtTop.value
      )
    }
  } catch {
    // 容忍后台瞬时抖动，下一轮 60s 或切回前台自动重试
  }
}

async function loadOlderEventsPage(): Promise<void> {
  const role = activeRole.value
  if (!role || loadingOlder.value || !eventStream.value.hasMore || !eventStream.value.nextOlderCursor) {
    return
  }
  loadingOlder.value = true
  const token = activeLoadToken
  const modFilter = resolveHistoryModuleParam()

  try {
    const { response, resetByGone } = await fetchEvtHistoryWithGoneFallback(runtimeLogsApi, {
      id: role.id,
      direction: 'older',
      limit: 200,
      cursor: eventStream.value.nextOlderCursor,
      module: modFilter,
    })
    if (token !== activeLoadToken) return

    if (resetByGone) {
      eventStream.value = applyInitialOrResetHistoryPage(eventStream.value, response, modFilter)
      if (timelineContainerRef.value) {
        timelineContainerRef.value.scrollTop = 0
      }
      isTimelineAtTop.value = true
      message.info('事件游标已跨会话或过期，已自动重置为最新事件页')
    } else {
      eventStream.value = applyOlderHistoryPage(eventStream.value, response)
    }
  } catch (err) {
    message.error(err instanceof Error ? err.message : '回翻历史事件失败')
  } finally {
    if (token === activeLoadToken) {
      loadingOlder.value = false
    }
  }
}

function handleTimelineScroll(e: Event) {
  const el = e.target as HTMLElement | null
  if (!el) return
  isTimelineAtTop.value = el.scrollTop <= 24
  if (isTimelineAtTop.value && eventStream.value.bufferedEvents.length > 0) {
    eventStream.value = flushBufferedEventsToTop(eventStream.value)
  }
  const distanceToBottom = el.scrollHeight - el.scrollTop - el.clientHeight
  if (distanceToBottom < 72 && eventStream.value.hasMore && !loadingOlder.value) {
    void loadOlderEventsPage()
  }
}

function handleFlushBufferedClick() {
  eventStream.value = flushBufferedEventsToTop(eventStream.value)
  if (timelineContainerRef.value) {
    timelineContainerRef.value.scrollTop = 0
  }
  isTimelineAtTop.value = true
}

async function handleSelectCategory(cat: string) {
  const nextCat = selectedCategory.value === cat && cat !== '全部' ? '全部' : cat
  if (nextCat === selectedCategory.value) return
  selectedCategory.value = nextCat

  const role = activeRole.value
  if (!role) return
  const token = activeLoadToken
  try {
    const modParam = nextCat === '全部' ? null : nextCat
    const hist = await runtimeLogsApi.getEvtHistory({
      id: role.id,
      direction: 'older',
      limit: 200,
      module: modParam,
    })
    if (token !== activeLoadToken) return
    eventStream.value = applyInitialOrResetHistoryPage(eventStream.value, hist, modParam)
    if (timelineContainerRef.value) {
      timelineContainerRef.value.scrollTop = 0
    }
    isTimelineAtTop.value = true
  } catch (err) {
    message.error(err instanceof Error ? err.message : '筛选模块事件失败')
  }
}

async function persistCardPrefs(next: CardPreferences, toastMsg?: string): Promise<void> {
  const role = activeRole.value
  if (!role) return
  const cleaned = sanitizeCardPreferences(next)
  cardPrefs.value = cleaned
  writeCardPrefsToLocalCache(role.id, cleaned)

  if (selectedCategory.value !== '全部' && cleaned.hidden.includes(selectedCategory.value)) {
    selectedCategory.value = '全部'
  }

  try {
    const saved = await runtimeLogsApi.saveCardPrefs(role.id, cleaned)
    cardPrefs.value = sanitizeCardPreferences(saved)
    writeCardPrefsToLocalCache(role.id, cardPrefs.value)
    if (toastMsg) {
      message.success(toastMsg)
    }
  } catch (err) {
    message.error(err instanceof Error ? err.message : '持久化卡片排序偏好失败')
  }
}

function handleInlineCardDrop(targetModule: string) {
  if (!draggingCardModule.value || draggingCardModule.value === targetModule) return
  const reordered = reorderCardPreferences(cardPrefs.value, draggingCardModule.value, targetModule)
  draggingCardModule.value = null
  void persistCardPrefs(reordered, '已保存模块卡片拖拽顺序')
}

function handleSwitchRole(nextRoleId: number) {
  selectedCategory.value = '全部'
  emit('update:roleId', Number(nextRoleId))
}

async function handleManualRefresh() {
  await pollDualChannelsIncremental()
  if (isTimelineAtTop.value && eventStream.value.bufferedEvents.length > 0) {
    eventStream.value = flushBufferedEventsToTop(eventStream.value)
  }
  message.success('已完成运行快照与事件历史双路刷新')
}

const poller = createVisibilityAwarePoller({
  getIntervalMs: () => adaptivePollIntervalMs.value,
  isEnabled: () => props.open && autoRefreshEnabled.value,
  onPoll: async () => {
    await pollDualChannelsIncremental()
  },
})

watch(adaptivePollIntervalMs, () => {
  if (props.open && autoRefreshEnabled.value) {
    poller.reschedule()
  }
})

function onDocVisibilityChange() {
  void poller.handleVisibilityChange()
}

function startTimersAndListeners() {
  nowTickMs.value = Date.now()
  poller.start()
  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', onDocVisibilityChange)
  }
  if (uiClockInterval === null) {
    uiClockInterval = setInterval(() => {
      nowTickMs.value = Date.now()
    }, 1000)
  }
}

function stopTimersAndListeners() {
  poller.stop()
  if (typeof document !== 'undefined') {
    document.removeEventListener('visibilitychange', onDocVisibilityChange)
  }
  if (uiClockInterval !== null) {
    clearInterval(uiClockInterval)
    uiClockInterval = null
  }
}

watch(
  () => [props.open, activeRole.value?.id] as const,
  ([isOpen, roleId]) => {
    if (!isOpen || !roleId) {
      stopTimersAndListeners()
      return
    }
    startTimersAndListeners()
    void loadFullRoleSnapshotAndHeadHistory(roleId)
  },
  { immediate: true }
)

onBeforeUnmount(() => {
  stopTimersAndListeners()
})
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
      <!-- 吸顶头部：返回按钮 + 角色档案就地切换 + 60s可见性感知自动刷新 + 25类模块胶囊栏 -->
      <header class="logs-header">
        <div class="lh-top">
          <div class="lh-left">
            <a-button size="small" @click="emit('update:open', false)">← 返回首页</a-button>

            <a-select
              v-if="activeRole"
              :value="activeRole.id"
              size="small"
              style="min-width: 220px"
              :options="
                props.roles.map((r) => ({
                  value: r.id,
                  label: `${r.nickname} · ${r.serverName || '未填区服'} (${
                    r.engineBinding.engineType === 'wechat_vision' ? '真实引擎' : '模拟运行'
                  })`,
                }))
              "
              @change="(val: any) => handleSwitchRole(Number(val))"
            />

            <span
              class="ss-engine-badge"
              :class="{ real: effectiveEngineType === 'wechat_vision' }"
            >
              {{
                effectiveEngineType === 'wechat_vision'
                  ? '真实执行引擎 · 未实现模块零假数据污染'
                  : '内置模拟运行 · 25 类模块模拟快照演示'
              }}
            </span>

            <span v-if="projectionState.epoch" class="lh-meta-text">
              会话 {{ projectionState.epoch }} · 修订 #{{ projectionState.revision ?? 0 }}
            </span>
          </div>

          <div class="lh-right">
            <a-button
              v-if="activeRole && activeRolePauseState.canResume"
              size="small"
              type="primary"
              :loading="activeRoleBusy"
              @click="handleDrawerPauseOrResume('resume')"
            >
              继续运行
            </a-button>
            <a-button
              v-else-if="activeRole && activeRolePauseState.canPause"
              size="small"
              :loading="activeRoleBusy"
              @click="handleDrawerPauseOrResume('pause')"
            >
              手动暂停
            </a-button>
            <a-checkbox v-model:checked="autoRefreshEnabled">
              <span style="font-size: 12.5px">{{ adaptivePollCaption }}</span>
            </a-checkbox>
            <a-button size="small" @click="cardManagerOpen = true">
              卡片管理 ({{ 25 - hiddenCardCount }}/25)
            </a-button>
            <a-button size="small" type="primary" @click="handleManualRefresh">立即刷新</a-button>
          </div>
        </div>

        <!-- 25 类分类胶囊筛选栏 -->
        <div class="capsule-scroll">
          <button
            type="button"
            class="module-capsule"
            :class="{ active: selectedCategory === '全部' }"
            @click="handleSelectCategory('全部')"
          >
            全部 ({{ visibleNavCards.length }})
          </button>

          <button
            v-for="card in visibleNavCards"
            :key="card.module"
            type="button"
            class="module-capsule"
            :class="{
              active: selectedCategory === card.module,
              unimpl: card.isStaticUnimplemented,
            }"
            @click="handleSelectCategory(card.module)"
          >
            <span>{{ card.shortLabel }}</span>
            <span v-if="eventStream.moduleCounts[card.module]" class="cap-count">
              {{ eventStream.moduleCounts[card.module] }}
            </span>
          </button>

          <button
            v-if="hiddenCardCount > 0"
            type="button"
            class="module-capsule hidden-toggle"
            @click="showHiddenPreview = !showHiddenPreview"
          >
            {{ showHiddenPreview ? '收起已隐藏卡片' : `临时展开已隐藏 (${hiddenCardCount})` }}
          </button>
        </div>
      </header>

      <!-- 主体内容区：左侧 25 类模块化运行快照卡片栈 + 右侧复合游标事件历史流水 -->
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
                  @dragstart="draggingCardModule = card.module"
                  @dragover.prevent
                  @drop="handleInlineCardDrop(card.module)"
                >
                  <LogModuleCard
                    :card="card"
                    :now-ms="nowTickMs"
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

            <!-- 右列：结构化事件历史流（复合游标回翻 + 离开顶端待读缓冲区 + 410 自动恢复） -->
            <aside class="timeline-column">
              <div class="tl-head">
                <div>
                  <strong>
                    事件历史流水（{{ selectedCategory === '全部' ? '全模块' : selectedCategory }}）
                  </strong>
                  <div class="tl-sub">
                    已加载 {{ eventStream.events.length }} 条
                    <span v-if="eventStream.availableFrom">
                      · 最早记录 {{ formatTs(eventStream.availableFrom) }}
                    </span>
                  </div>
                </div>
                <a-button
                  v-if="selectedCategory !== '全部'"
                  size="small"
                  type="link"
                  @click="handleSelectCategory('全部')"
                >
                  清除筛选
                </a-button>
              </div>

              <!-- 离开顶端查阅旧日志时的新事件待读缓冲提示条 -->
              <div
                v-if="bufferedBannerText"
                class="new-events-banner"
                role="button"
                tabindex="0"
                @click="handleFlushBufferedClick"
              >
                ↑ {{ bufferedBannerText }}
              </div>

              <div
                ref="timelineContainerRef"
                class="tl-scroll-list"
                @scroll="handleTimelineScroll"
              >
                <div
                  v-for="ev in eventStream.events"
                  :key="ev.id"
                  class="tl-item"
                  :class="`st-${ev.status}`"
                >
                  <div class="tl-item-top">
                    <span class="tl-mod-pill">[{{ ev.module }}]</span>
                    <span class="tl-time">{{ formatTs(ev.ts) }}</span>
                  </div>
                  <div class="tl-title">{{ ev.title }}</div>
                  <div v-if="ev.desc" class="tl-desc">{{ ev.desc }}</div>

                  <div v-if="ev.waitReason" class="tl-reason wait">
                    等待原因：{{ ev.waitReason }}
                  </div>
                  <div v-if="ev.errorReason" class="tl-reason err">
                    异常原因：{{ ev.errorReason }}
                  </div>

                  <div v-if="(ev.gains || []).length > 0" class="tl-chips">
                    <span v-for="(g, gIdx) in ev.gains" :key="gIdx" class="tl-gain">
                      +{{ g.name }}×{{ g.count }}
                    </span>
                  </div>

                  <div v-if="(ev.kv || []).length > 0" class="tl-chips">
                    <span v-for="(kv, kIdx) in ev.kv" :key="kIdx" class="tl-kv">
                      {{ kv.label }}: {{ kv.value }}
                    </span>
                  </div>

                  <div v-if="resolveEventSnapshotUrl(ev)" class="tl-snapshot-box">
                    <div class="tl-snapshot-actions">
                      <button
                        type="button"
                        class="tl-snapshot-toggle"
                        @click="toggleEventSnapshotPreview(ev.id)"
                      >
                        {{
                          expandedSnapshotEventIds[ev.id]
                            ? '收起脱敏现场截图'
                            : '查看脱敏现场截图'
                        }}
                      </button>
                      <a
                        :href="resolveEventSnapshotUrl(ev)!"
                        target="_blank"
                        rel="noopener noreferrer"
                        class="tl-snapshot-link"
                      >
                        新窗口打开
                      </a>
                    </div>
                    <img
                      v-if="expandedSnapshotEventIds[ev.id]"
                      :src="resolveEventSnapshotUrl(ev)!"
                      :alt="`${ev.title} 脱敏现场截图`"
                      class="tl-snapshot-img"
                      loading="lazy"
                    />
                  </div>
                </div>

                <div v-if="eventStream.events.length === 0 && !loadingInitial" class="tl-empty">
                  当前筛选条件下暂无事件记录
                </div>

                <div v-if="eventStream.hasMore" style="padding-top: 6px">
                  <a-button
                    size="small"
                    type="dashed"
                    block
                    :loading="loadingOlder"
                    @click="loadOlderEventsPage"
                  >
                    向下加载更早历史事件
                  </a-button>
                </div>
              </div>
            </aside>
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

.logs-header {
  position: sticky;
  top: 0;
  z-index: 30;
  background: var(--ss-card, #fcfeff);
  border-bottom: 1px solid var(--ss-border, #d3e3ed);
  box-shadow: 0 2px 10px rgba(35, 78, 104, 0.06);
  padding: 10px 20px;
}

.lh-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 8px;
}

.lh-left,
.lh-right {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.lh-meta-text {
  font-size: 12px;
  color: #6b8192;
}

.capsule-scroll {
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  padding-bottom: 3px;
}

.module-capsule {
  border: 1px solid #d2e2ed;
  background: #f2f8fc;
  color: #325066;
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 12.5px;
  white-space: nowrap;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  transition: all 0.15s ease;
}

.module-capsule:hover {
  background: #e4f1f9;
}

.module-capsule.active {
  background: var(--ss-accent, #287eae);
  border-color: var(--ss-accent, #287eae);
  color: #fff;
  font-weight: 500;
}

.module-capsule.unimpl:not(.active) {
  background: #f4f6f8;
  color: #718596;
}

.module-capsule.hidden-toggle {
  border-style: dashed;
  color: #497b96;
}

.cap-count {
  font-size: 11px;
  opacity: 0.78;
}

.logs-body {
  max-width: 1560px;
  margin: 0 auto;
  padding: 16px 20px 40px;
}

.logs-split-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 370px;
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

.timeline-column {
  position: sticky;
  top: 104px;
  background: var(--ss-card, #fcfeff);
  border: 1px solid var(--ss-border, #d3e3ed);
  border-radius: 14px;
  padding: 12px 13px;
  box-shadow: 0 2px 10px rgba(35, 78, 104, 0.05);
}

.tl-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 8px;
}

.tl-sub {
  font-size: 11.5px;
  color: #6b8192;
  margin-top: 2px;
}

.new-events-banner {
  background: #287eae;
  color: #fff;
  padding: 7px 12px;
  border-radius: 8px;
  font-size: 12.5px;
  font-weight: 500;
  margin-bottom: 8px;
  cursor: pointer;
  text-align: center;
  box-shadow: 0 4px 12px rgba(40, 126, 174, 0.24);
}

.tl-scroll-list {
  max-height: calc(100dvh - 195px);
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-right: 2px;
}

.tl-item {
  background: #f9fcfe;
  border: 1px solid #e1ecf3;
  border-left: 3px solid #7faac7;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12.5px;
}

.tl-item.st-success {
  border-left-color: #36b37e;
}

.tl-item.st-warning,
.tl-item.st-waiting {
  border-left-color: #f59e0b;
}

.tl-item.st-failed {
  border-left-color: #ef4444;
}

.tl-item-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 11.5px;
}

.tl-mod-pill {
  color: #1f567c;
  font-weight: 600;
}

.tl-time {
  color: #778d9e;
}

.tl-title {
  font-weight: 600;
  color: #263d4b;
  margin-top: 3px;
}

.tl-desc {
  color: #556c7d;
  font-size: 12px;
  margin-top: 2px;
}

.tl-reason {
  margin-top: 4px;
  font-size: 11.5px;
  padding: 2px 6px;
  border-radius: 5px;
}

.tl-reason.wait {
  background: #fff8eb;
  color: #9c6008;
}

.tl-reason.err {
  background: #fef2f2;
  color: #b91c1c;
}

.tl-chips {
  margin-top: 5px;
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
}

.tl-gain {
  font-size: 11px;
  background: #eaf8f0;
  color: #1f6f4a;
  padding: 1px 6px;
  border-radius: 5px;
}

.tl-kv {
  font-size: 11px;
  background: #eef4f8;
  color: #466075;
  padding: 1px 6px;
  border-radius: 5px;
}

.tl-snapshot-box {
  margin-top: 6px;
  padding-top: 5px;
  border-top: 1px dashed #d5e3ed;
}

.tl-snapshot-actions {
  display: flex;
  align-items: center;
  gap: 10px;
}

.tl-snapshot-toggle {
  border: 1px solid #c5dae8;
  background: #f0f7fc;
  color: #1f668c;
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 11.5px;
  cursor: pointer;
}

.tl-snapshot-toggle:hover {
  background: #e2f1fa;
}

.tl-snapshot-link {
  font-size: 11.5px;
  color: #497b96;
  text-decoration: underline;
}

.tl-snapshot-img {
  display: block;
  margin-top: 6px;
  max-width: 100%;
  max-height: 320px;
  border-radius: 6px;
  border: 1px solid #d5e3ed;
  background: #f8fbfd;
  object-fit: contain;
}

.tl-empty {
  text-align: center;
  padding: 24px 10px;
  color: #8296a6;
  font-size: 12.5px;
}

@media (max-width: 1080px) {
  .logs-split-grid {
    grid-template-columns: 1fr;
  }
  .timeline-column {
    position: static;
  }
  .tl-scroll-list {
    max-height: 460px;
  }
}
</style>
