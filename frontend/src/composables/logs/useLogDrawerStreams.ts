import { computed, onScopeDispose, ref, watch, type ComputedRef, type Ref } from 'vue'
import { message } from 'ant-design-vue'
import {
  fetchEvtHistoryWithGoneFallback,
  fetchWaveLogsWithGoneFallback,
  runtimeLogsApi,
} from '../../api/runtimeLogsApi'
import {
  applyEvtStateUpdate,
  applyInitialOrResetHistoryPage,
  applyNewerHistoryPage,
  createEmptyRuntimeProjectionState,
  createInitialEventStreamState,
  createVisibilityAwarePoller,
  deriveOfflineBannerState,
  normalizeModuleCategory,
} from '../../engine/logDrawerDomain'
import { getServerClockOffsetMs } from '../../engine/roleLifecycleDomain'
import {
  canPauseRole,
  canResumeRole,
  getStartupRemainingSeconds,
  isStartupGraceWaiting,
} from '../../engine/roleProfileDomain'
import {
  formatAdaptivePollCaption,
  normalizeSchedulerSnapshot,
  resolveAdaptiveLogPollIntervalMs,
} from '../../engine/schedulerOverviewDomain'
import {
  applyInitialOrResetWavePage,
  applyOlderWavePage,
  applyRefreshedWaveHeadPage,
  createInitialWaveStreamState,
  flushBufferedWavesToTop,
} from '../../engine/waveLogDomain'
import { rolePollingStore, syncRoleSchedulerSummary } from '../../stores/rolePollingStore'
import type { RoleProfile } from '../../types/console'
import type {
  EventStreamState,
  EvtHistoryItem,
  EvtStatePayload,
  RuntimeProjectionState,
  WaveStreamState,
} from '../../types/logDrawer'

export interface UseLogDrawerStreamsOptions {
  open: Ref<boolean>
  activeRole: ComputedRef<RoleProfile | null>
  onScrollWaveToTop?: () => void
  onHydrateInitialCardPrefs?: (accountId: number, inlinePrefs?: unknown) => void
  onAuthoritativeCardPrefs?: (accountId: number, authoritativePrefs: unknown) => void
  onResetBeforeFullLoad?: () => void
}

export function useLogDrawerStreams(options: UseLogDrawerStreamsOptions) {
  const autoRefreshEnabled = ref(true)
  const selectedCategory = ref<string>('全部')
  const loadingInitial = ref(false)
  const loadingOlderWaves = ref(false)
  const issuesOnlyFilter = ref(false)

  const projectionState = ref<RuntimeProjectionState>(createEmptyRuntimeProjectionState())
  const eventStream = ref<EventStreamState>(createInitialEventStreamState())
  const waveStream = ref<WaveStreamState>(createInitialWaveStreamState())

  const isWaveListAtTop = ref(true)
  const nowTickMs = ref(Date.now())
  const snapshotClockOffsetMs = ref(0)

  let uiClockInterval: ReturnType<typeof setInterval> | null = null
  let activeLoadToken = 0

  const effectiveEngineType = computed(
    () => options.activeRole.value?.engineBinding.engineType ?? projectionState.value.engineType
  )

  const activeRoleBusy = computed(() =>
    options.activeRole.value ? rolePollingStore.busyRoleIds.includes(options.activeRole.value.id) : false
  )

  const useRoleRuntime = computed(() => {
    const role = options.activeRole.value
    const snapshot = projectionState.value
    return Boolean(
      role &&
        (activeRoleBusy.value ||
          !snapshot.epoch ||
          (role.serverNowMs !== undefined && role.serverNowMs >= (snapshot.serverNowMs ?? -Infinity)))
    )
  })

  const currentRuntime = computed(() =>
    useRoleRuntime.value ? options.activeRole.value : projectionState.value
  )

  const effectiveOnline = computed(() =>
    Boolean(
      options.activeRole.value?.isStarted &&
        (useRoleRuntime.value ? options.activeRole.value.isOnline : projectionState.value.online)
    )
  )

  const effectiveRunStatus = computed(() => {
    const runStatus = currentRuntime.value?.runStatus
    if (runStatus === 'error' || options.activeRole.value?.runStatus === 'error') return 'error'
    return options.activeRole.value?.isStarted
      ? runStatus ?? options.activeRole.value.runStatus
      : 'stopped'
  })

  const effectiveNowMs = computed(
    () =>
      nowTickMs.value +
      (useRoleRuntime.value ? rolePollingStore.serverClockOffsetMs : snapshotClockOffsetMs.value)
  )

  const startupRole = computed(() => ({
    isStarted: Boolean(options.activeRole.value?.isStarted),
    runStatus: effectiveRunStatus.value as RoleProfile['runStatus'],
    startupReadyAtMs: currentRuntime.value?.startupReadyAtMs,
    startupGraceWaiting: currentRuntime.value?.startupGraceWaiting,
  }))

  const startupSeconds = computed(() =>
    getStartupRemainingSeconds(startupRole.value, effectiveNowMs.value)
  )
  const startupGraceWaiting = computed(() => isStartupGraceWaiting(startupRole.value))

  const bannerState = computed(() =>
    deriveOfflineBannerState({
      nickname: options.activeRole.value?.nickname ?? '当前角色',
      isStarted: Boolean(options.activeRole.value?.isStarted),
      online: effectiveOnline.value,
      runStatus: effectiveRunStatus.value,
      updatedAt: projectionState.value.updatedAt,
      startupSeconds: startupSeconds.value,
      startupGraceWaiting: startupGraceWaiting.value,
      yieldReason: currentRuntime.value?.yieldReason,
    })
  )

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
      drawerOpen: options.open.value,
      isStarted: Boolean(options.activeRole.value?.isStarted),
      online: effectiveOnline.value,
      runStatus: effectiveRunStatus.value,
      queueState: normalizedScheduler.value?.queueState ?? null,
      startupActive: startupSeconds.value !== null || startupGraceWaiting.value,
      hasManualTriggerPending: Boolean(
        normalizedScheduler.value?.tasks.some((t) => t.manualTriggered)
      ),
    })
  )

  const adaptivePollCaption = computed(() => formatAdaptivePollCaption(adaptivePollIntervalMs.value))

  const eventsByModule = computed<Record<string, EvtHistoryItem[]>>(() => {
    const grouped: Record<string, EvtHistoryItem[]> = {}
    for (const ev of eventStream.value.events) {
      const cat = normalizeModuleCategory(ev.module)
      if (!grouped[cat]) grouped[cat] = []
      grouped[cat].push(ev)
    }
    return grouped
  })

  function syncSnapshotClock(serverNowMs: number | null | undefined, receivedAtMs: number): void {
    nowTickMs.value = receivedAtMs
    snapshotClockOffsetMs.value = getServerClockOffsetMs(serverNowMs ?? undefined, receivedAtMs)
  }

  function applySnapshot(payload: EvtStatePayload, receivedAtMs: number): void {
    nowTickMs.value = Date.now()
    snapshotClockOffsetMs.value = getServerClockOffsetMs(payload.serverNowMs, receivedAtMs)
    projectionState.value = applyEvtStateUpdate(projectionState.value, payload)
    if (options.activeRole.value && projectionState.value.scheduler) {
      syncRoleSchedulerSummary(options.activeRole.value.id, projectionState.value.scheduler)
    }
  }

  function resolveHistoryModuleParam(): string | null {
    return selectedCategory.value === '全部' ? null : selectedCategory.value
  }

  async function loadFullRoleSnapshotAndHeadHistory(accountId: number): Promise<void> {
    const token = ++activeLoadToken
    loadingInitial.value = true

    // 1. 首屏优先秒读 localStorage 本地卡片顺序与显隐缓存
    const roleInlinePrefs = (options.activeRole.value as Record<string, unknown> | null)?.cardPrefs
    options.onHydrateInitialCardPrefs?.(accountId, roleInlinePrefs)

    projectionState.value = createEmptyRuntimeProjectionState(effectiveEngineType.value)
    eventStream.value = createInitialEventStreamState()
    waveStream.value = createInitialWaveStreamState()
    options.onResetBeforeFullLoad?.()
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
        options.onAuthoritativeCardPrefs?.(accountId, authoritativePrefs)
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

  async function pollDualChannelsIncremental(pollOptions?: {
    forceWaveRefresh?: boolean
  }): Promise<void> {
    const role = options.activeRole.value
    if (!options.open.value || !role) return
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
        !pollOptions?.forceWaveRefresh &&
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
    const role = options.activeRole.value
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
        options.onScrollWaveToTop?.()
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

  function handleFlushBufferedWavesClick(): void {
    waveStream.value = flushBufferedWavesToTop(waveStream.value)
    options.onScrollWaveToTop?.()
    isWaveListAtTop.value = true
  }

  async function reloadWaveLogsForFilter(modParam: string | null, issuesOnly: boolean): Promise<void> {
    const role = options.activeRole.value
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
      options.onScrollWaveToTop?.()
      isWaveListAtTop.value = true
    }
  }

  async function handleToggleIssuesOnly(nextIssuesOnly: boolean): Promise<void> {
    if (issuesOnlyFilter.value === nextIssuesOnly) return
    issuesOnlyFilter.value = nextIssuesOnly
    try {
      await reloadWaveLogsForFilter(resolveHistoryModuleParam(), nextIssuesOnly)
    } catch (err) {
      message.error(err instanceof Error ? err.message : '切换异常波次筛选失败')
    }
  }

  async function handleSelectCategory(cat: string): Promise<void> {
    const nextCat = selectedCategory.value === cat && cat !== '全部' ? '全部' : cat
    if (nextCat === selectedCategory.value) return
    selectedCategory.value = nextCat

    const role = options.activeRole.value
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
      options.onScrollWaveToTop?.()
      isWaveListAtTop.value = true
    } catch (err) {
      message.error(err instanceof Error ? err.message : '筛选模块日志失败')
    }
  }

  function resetFiltersForRoleSwitch(): void {
    selectedCategory.value = '全部'
    issuesOnlyFilter.value = false
  }

  async function handleManualRefresh(): Promise<void> {
    await pollDualChannelsIncremental({ forceWaveRefresh: true })
    if (isWaveListAtTop.value && waveStream.value.bufferedWaves.length > 0) {
      waveStream.value = flushBufferedWavesToTop(waveStream.value)
    }
    message.success('已完成运行快照与波次日志刷新')
  }

  const poller = createVisibilityAwarePoller({
    getIntervalMs: () => adaptivePollIntervalMs.value,
    isEnabled: () => options.open.value && autoRefreshEnabled.value,
    onPoll: async () => {
      await pollDualChannelsIncremental()
    },
  })

  watch(adaptivePollIntervalMs, () => {
    if (options.open.value && autoRefreshEnabled.value) {
      poller.reschedule()
    }
  })

  function onDocVisibilityChange(): void {
    void poller.handleVisibilityChange()
  }

  function startTimersAndListeners(): void {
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

  function stopTimersAndListeners(): void {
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
    [() => options.open.value, () => options.activeRole.value?.id],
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

  onScopeDispose(() => {
    stopTimersAndListeners()
  })

  return {
    autoRefreshEnabled,
    selectedCategory,
    loadingInitial,
    loadingOlderWaves,
    issuesOnlyFilter,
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
    syncSnapshotClock,
    pollDualChannelsIncremental,
    loadOlderWavesPage,
    handleFlushBufferedWavesClick,
    handleToggleIssuesOnly,
    handleSelectCategory,
    resetFiltersForRoleSwitch,
    handleManualRefresh,
    reschedulePoller: () => poller.reschedule(),
  }
}
