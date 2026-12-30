<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { message } from 'ant-design-vue'
import { gameAccountsApi } from '../../api/gameAccountsApi'
import {
  fetchEvtHistoryWithGoneFallback,
  fetchWaveLogsWithGoneFallback,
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
  createEmptyRuntimeProjectionState,
  createInitialEventStreamState,
  createVisibilityAwarePoller,
  deriveOfflineBannerState,
  loadCardPrefsFromLocalCache,
  normalizeModuleCategory,
  projectModuleCards,
  reorderCardPreferences,
  sanitizeCardPreferences,
  writeCardPrefsToLocalCache,
} from '../../engine/logDrawerDomain'
import {
  applyInitialOrResetWavePage,
  applyOlderWavePage,
  applyRefreshedWaveHeadPage,
  createInitialWaveStreamState,
  flushBufferedWavesToTop,
} from '../../engine/waveLogDomain'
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
  WaveStreamState,
} from '../../types/logDrawer'
import CardManagerModal from './CardManagerModal.vue'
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

const autoRefreshEnabled = ref(true)
const selectedCategory = ref<string>('全部')
const showHiddenPreview = ref(false)
const cardManagerOpen = ref(false)
const loadingInitial = ref(false)
const loadingOlderWaves = ref(false)
const draggingCardModule = ref<string | null>(null)
const busyTaskTargetId = ref<string | null>(null)
const issuesOnlyFilter = ref(false)

const cardPrefs = ref<CardPreferences>(sanitizeCardPreferences(null))
const projectionState = ref<RuntimeProjectionState>(createEmptyRuntimeProjectionState())
const eventStream = ref<EventStreamState>(createInitialEventStreamState())
const waveStream = ref<WaveStreamState>(createInitialWaveStreamState())

const isWaveListAtTop = ref(true)
const wavePanelRef = ref<InstanceType<typeof WaveLogPanel> | null>(null)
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
    hasManualTriggerPending: Boolean(
      normalizedScheduler.value?.tasks.some((t) => t.manualTriggered)
    ),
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

async function handleTriggerTaskNow(payload: {
  taskId: string
  displayName: string
}): Promise<void> {
  const role = activeRole.value
  if (!role || busyTaskTargetId.value) return
  busyTaskTargetId.value = payload.taskId
  try {
    const result = await gameAccountsApi.triggerTaskNow(role.id, payload.taskId)
    if (typeof result.serverNowMs === 'number' && Number.isFinite(result.serverNowMs)) {
      const receivedAtMs = Date.now()
      nowTickMs.value = receivedAtMs
      snapshotClockOffsetMs.value = getServerClockOffsetMs(result.serverNowMs, receivedAtMs)
    }
    projectionState.value = applySchedulerControlResult(projectionState.value, result)
    syncRoleSchedulerSummary(role.id, projectionState.value.scheduler)
    message.success(result.message || `已触发「${payload.displayName}」立即执行`)
    poller.reschedule()
    setTimeout(() => {
      void pollDualChannelsIncremental()
    }, 800)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '直接启动任务失败')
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
  waveStream.value = createInitialWaveStreamState()
  busyTaskTargetId.value = null
  isWaveListAtTop.value = true

  try {
    const modParam = resolveHistoryModuleParam()
    const wavePromise = runtimeLogsApi
      .getWaveLogs({
        id: accountId,
        direction: 'older',
        limit: 50,
        module: modParam,
        issuesOnly: issuesOnlyFilter.value,
      })
      .then((wavePayload) => {
        if (token !== activeLoadToken) return
        waveStream.value = applyInitialOrResetWavePage(
          waveStream.value,
          wavePayload,
          modParam,
          issuesOnlyFilter.value
        )
      })
      .catch(() => null)

    const [{ statePayload, receivedAtMs }, historyPayload, serverPrefs] = await Promise.all([
      runtimeLogsApi.getEvtState({ id: accountId }).then((statePayload) => ({
        statePayload,
        receivedAtMs: Date.now(),
      })),
      runtimeLogsApi.getEvtHistory({
        id: accountId,
        direction: 'older',
        limit: 200,
        module: modParam,
      }),
      runtimeLogsApi.getCardPrefs(accountId).catch(() => null),
    ])

    if (token !== activeLoadToken) return

    applySnapshot(statePayload, receivedAtMs)
    eventStream.value = applyInitialOrResetHistoryPage(
      eventStream.value,
      historyPayload,
      modParam
    )

    const authoritativePrefs = serverPrefs ?? statePayload.cardPrefs
    if (authoritativePrefs) {
      cardPrefs.value = sanitizeCardPreferences(authoritativePrefs)
      writeCardPrefsToLocalCache(accountId, cardPrefs.value)
    }
    void wavePromise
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

async function pollDualChannelsIncremental(options?: {
  forceWaveRefresh?: boolean
}): Promise<void> {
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

    if (
      !options?.forceWaveRefresh &&
      statePayload.unchanged &&
      !epochReset &&
      Boolean(eventStream.value.liveCursor)
    ) {
      return
    }

    const modFilter = resolveHistoryModuleParam()
    const waveRefreshPromise = runtimeLogsApi
      .getWaveLogs({
        id: accountId,
        direction: 'older',
        limit: 50,
        module: modFilter,
        issuesOnly: issuesOnlyFilter.value,
      })
      .catch(() => null)

    if (epochReset || !eventStream.value.liveCursor) {
      const [freshHist, freshWaves] = await Promise.all([
        runtimeLogsApi.getEvtHistory({
          id: accountId,
          direction: 'older',
          limit: 200,
          module: modFilter,
        }),
        waveRefreshPromise,
      ])
      if (token !== activeLoadToken) return
      eventStream.value = applyInitialOrResetHistoryPage(eventStream.value, freshHist, modFilter)
      if (freshWaves) {
        waveStream.value =
          epochReset || !waveStream.value.epoch
            ? applyInitialOrResetWavePage(
                waveStream.value,
                freshWaves,
                modFilter,
                issuesOnlyFilter.value
              )
            : applyRefreshedWaveHeadPage(waveStream.value, freshWaves, isWaveListAtTop.value)
      }
      return
    }

    const [{ response, resetByGone }, freshWaves] = await Promise.all([
      fetchEvtHistoryWithGoneFallback(runtimeLogsApi, {
        id: accountId,
        direction: 'newer',
        limit: 200,
        cursor: eventStream.value.liveCursor,
        module: modFilter,
      }),
      waveRefreshPromise,
    ])
    if (token !== activeLoadToken) return

    if (resetByGone) {
      eventStream.value = applyInitialOrResetHistoryPage(eventStream.value, response, modFilter)
    } else {
      eventStream.value = applyNewerHistoryPage(eventStream.value, response, true)
    }
    if (freshWaves) {
      waveStream.value = applyRefreshedWaveHeadPage(
        waveStream.value,
        freshWaves,
        isWaveListAtTop.value
      )
    }
  } catch {
    // 容忍后台瞬时抖动，下一轮或切回前台自动重试
  }
}

async function loadOlderWavesPage(): Promise<void> {
  const role = activeRole.value
  if (
    !role ||
    loadingOlderWaves.value ||
    !waveStream.value.hasMore ||
    !waveStream.value.nextOlderCursor
  ) {
    return
  }
  loadingOlderWaves.value = true
  const token = activeLoadToken
  const modFilter = resolveHistoryModuleParam()

  try {
    const { response, resetByGone } = await fetchWaveLogsWithGoneFallback(runtimeLogsApi, {
      id: role.id,
      direction: 'older',
      limit: 50,
      cursor: waveStream.value.nextOlderCursor,
      module: modFilter,
      issuesOnly: issuesOnlyFilter.value,
    })
    if (token !== activeLoadToken) return

    if (resetByGone) {
      waveStream.value = applyInitialOrResetWavePage(
        waveStream.value,
        response,
        modFilter,
        issuesOnlyFilter.value
      )
      wavePanelRef.value?.scrollToTop()
      isWaveListAtTop.value = true
      message.info('波次游标已跨会话或过期，已自动重置为最新波次')
    } else {
      waveStream.value = applyOlderWavePage(waveStream.value, response)
    }
  } catch (err) {
    message.error(err instanceof Error ? err.message : '回翻更早波次失败')
  } finally {
    if (token === activeLoadToken) {
      loadingOlderWaves.value = false
    }
  }
}

function handleFlushBufferedWavesClick() {
  waveStream.value = flushBufferedWavesToTop(waveStream.value)
  wavePanelRef.value?.scrollToTop()
  isWaveListAtTop.value = true
}

async function reloadWaveLogsForFilter(modParam: string | null, issuesOnly: boolean) {
  const role = activeRole.value
  if (!role) return
  const token = ++activeLoadToken
  const waveResp = await runtimeLogsApi
    .getWaveLogs({
      id: role.id,
      direction: 'older',
      limit: 50,
      module: modParam,
      issuesOnly,
    })
    .catch(() => null)
  if (token !== activeLoadToken) return
  if (waveResp) {
    waveStream.value = applyInitialOrResetWavePage(waveStream.value, waveResp, modParam, issuesOnly)
    wavePanelRef.value?.scrollToTop()
    isWaveListAtTop.value = true
  }
}

async function handleToggleIssuesOnly(nextIssuesOnly: boolean) {
  if (issuesOnlyFilter.value === nextIssuesOnly) return
  issuesOnlyFilter.value = nextIssuesOnly
  try {
    await reloadWaveLogsForFilter(resolveHistoryModuleParam(), nextIssuesOnly)
  } catch (err) {
    message.error(err instanceof Error ? err.message : '切换异常波次筛选失败')
  }
}

async function handleSelectCategory(cat: string) {
  const nextCat = selectedCategory.value === cat && cat !== '全部' ? '全部' : cat
  if (nextCat === selectedCategory.value) return
  selectedCategory.value = nextCat

  const role = activeRole.value
  if (!role) return
  const token = ++activeLoadToken
  try {
    const modParam = nextCat === '全部' ? null : nextCat
    const [hist, waveResp] = await Promise.all([
      runtimeLogsApi.getEvtHistory({
        id: role.id,
        direction: 'older',
        limit: 200,
        module: modParam,
      }),
      runtimeLogsApi
        .getWaveLogs({
          id: role.id,
          direction: 'older',
          limit: 50,
          module: modParam,
          issuesOnly: issuesOnlyFilter.value,
        })
        .catch(() => null),
    ])
    if (token !== activeLoadToken) return
    eventStream.value = applyInitialOrResetHistoryPage(eventStream.value, hist, modParam)
    if (waveResp) {
      waveStream.value = applyInitialOrResetWavePage(
        waveStream.value,
        waveResp,
        modParam,
        issuesOnlyFilter.value
      )
    }
    wavePanelRef.value?.scrollToTop()
    isWaveListAtTop.value = true
  } catch (err) {
    message.error(err instanceof Error ? err.message : '筛选模块日志失败')
  }
}

async function persistCardPrefs(next: CardPreferences, toastMsg?: string): Promise<void> {
  const role = activeRole.value
  if (!role) return
  const cleaned = sanitizeCardPreferences(next)
  cardPrefs.value = cleaned
  writeCardPrefsToLocalCache(role.id, cleaned)

  if (selectedCategory.value !== '全部' && cleaned.hidden.includes(selectedCategory.value)) {
    void handleSelectCategory('全部')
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
  issuesOnlyFilter.value = false
  emit('update:roleId', Number(nextRoleId))
}

async function handleManualRefresh() {
  await pollDualChannelsIncremental({ forceWaveRefresh: true })
  if (isWaveListAtTop.value && waveStream.value.bufferedWaves.length > 0) {
    waveStream.value = flushBufferedWavesToTop(waveStream.value)
  }
  message.success('已完成运行快照与波次日志刷新')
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
  [() => props.open, () => activeRole.value?.id],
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
                  @dragstart="draggingCardModule = card.module"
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
