import { computed, effectScope, ref } from 'vue'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { message } from 'ant-design-vue'
import { gameAccountsApi } from '../api/gameAccountsApi'
import { CursorExpiredError, runtimeLogsApi } from '../api/runtimeLogsApi'
import { useLogDrawerCardPrefs } from '../composables/logs/useLogDrawerCardPrefs'
import { useLogDrawerStreams } from '../composables/logs/useLogDrawerStreams'
import { useLogDrawerTaskControls } from '../composables/logs/useLogDrawerTaskControls'
import { createEmptyRuntimeProjectionState } from '../engine/logDrawerDomain'
import { consoleStore } from '../stores/consoleStore'
import type { RoleProfile } from '../types/console'
import type {
  EvtHistoryResponse,
  EvtStatePayload,
  WaveLogItem,
  WaveLogsResponse,
} from '../types/logDrawer'

vi.mock('ant-design-vue', () => ({
  message: {
    error: vi.fn(),
    info: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
  },
}))

function makeRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 7,
    nickname: '日志测试号',
    accountCode: 'log_07',
    channel: '微信小游戏',
    serverName: '207服',
    serverNo: '207',
    sortOrder: 0,
    isStarted: true,
    runStatus: 'running',
    isOnline: true,
    engineBinding: { engineType: 'wechat_vision' },
    configRevision: 3,
    roleCard: {
      level: 30,
      powerText: '200万',
      diamondText: '1000',
      goldText: '50万',
      guildName: '星海盟',
      arenaRank: '12',
      leagueRankText: '33',
      leagueScoreText: '1500',
      leagueDanText: '大师',
      cargoRemainingText: '2/3',
      worldBossText: '已挑战',
      guildAidTimes: 3,
      guildOrderTimes: 1,
      season: 'S2',
      seasonRemainingText: '运行中',
      chipMineText: '正常',
      updatedAtText: '12:00:00',
    },
    ...overrides,
  }
}

function makeWaveItem(overrides: Partial<WaveLogItem> = {}): WaveLogItem {
  return {
    waveId: 'wave-1',
    seq: 1,
    epoch: 'ep-7',
    waveNo: 1,
    wakeKind: 'startup',
    status: 'completed',
    startedAt: 10_000,
    endedAt: 12_000,
    updatedAt: 12_000,
    activeDurationMs: 2_000,
    totalDurationMs: 2_000,
    waitDurationMs: 0,
    hudGateDurationMs: 0,
    roundsStarted: 1,
    yieldCount: 0,
    pauseCount: 0,
    reconnectCount: 0,
    hudGateRuns: 0,
    actionCount: 1,
    noopCount: 0,
    issueCount: 0,
    modules: ['工厂'],
    tasks: [],
    issues: [],
    interrupts: [],
    ...overrides,
  }
}

function makeWaveResp(waves: WaveLogItem[], overrides: Partial<WaveLogsResponse> = {}): WaveLogsResponse {
  return {
    success: true,
    protocol: 2,
    epoch: 'ep-7',
    waves,
    nextCursor: 'v2:ep-7:10000:1',
    liveCursor: 'v2:ep-7:12000:1',
    hasMore: false,
    availableFrom: 10_000,
    summary: {
      totalWaves: waves.length,
      issueWaves: waves.filter((w) => w.issueCount > 0).length,
      runningWaves: waves.filter((w) => w.status === 'running').length,
      avgActiveDurationMs: 2_000,
    },
    modules: [{ module: '工厂', count: waves.length }],
    ...overrides,
  }
}

beforeEach(() => {
  vi.clearAllMocks()
  consoleStore.roles = []
  consoleStore.busyRoleIds = []
  consoleStore.serverClockOffsetMs = 0
})

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('LogDrawer 正交 composables 拆解 (#373)', () => {
  it('useLogDrawerCardPrefs 支持拖拽重排、持久化并隐藏当前筛选卡片时回调重置分类', async () => {
    const role = makeRole()
    const activeRole = computed(() => role)
    const effectiveEngineType = computed(() => role.engineBinding.engineType)
    const projectionState = ref(createEmptyRuntimeProjectionState('wechat_vision'))
    const selectedCategory = ref('农田')
    const onHiddenSelected = vi.fn()

    const saveSpy = vi.spyOn(runtimeLogsApi, 'saveCardPrefs').mockImplementation(async (_id, prefs) => prefs)

    const scope = effectScope()
    const prefsApi = scope.run(() =>
      useLogDrawerCardPrefs({
        activeRole,
        effectiveEngineType,
        projectionState,
        selectedCategory,
        onSelectedCategoryHidden: onHiddenSelected,
      })
    )!

    prefsApi.hydrateInitialCardPrefs(role.id, { version: 1, order: ['工厂', '农田', '贸易港口'], hidden: [] })
    expect(prefsApi.cardPrefs.value.order.slice(0, 3)).toEqual(['工厂', '农田', '贸易港口'])

    prefsApi.handleCardDragStart('贸易港口')
    await prefsApi.handleInlineCardDrop('工厂')
    expect(prefsApi.cardPrefs.value.order[0]).toBe('贸易港口')
    expect(saveSpy).toHaveBeenCalledTimes(1)

    await prefsApi.persistCardPrefs({
      version: 1,
      order: prefsApi.cardPrefs.value.order,
      hidden: ['农田'],
    })
    expect(onHiddenSelected).toHaveBeenCalledTimes(1)
    expect(prefsApi.hiddenCardCount.value).toBe(1)

    scope.stop()
  })

  it('useLogDrawerTaskControls 支持任务暂停（休眠保留提示）、清降级与直启延迟复查', async () => {
    vi.useFakeTimers()
    const role = makeRole({ runStatus: 'cooling' })
    consoleStore.roles = [role]
    const activeRole = computed(() => role)
    const projectionState = ref(createEmptyRuntimeProjectionState('wechat_vision'))
    const effectiveOnline = computed(() => true)
    const effectiveRunStatus = computed(() => 'cooling')
    const reschedule = vi.fn()
    const triggerIncrementalPoll = vi.fn().mockResolvedValue(undefined)
    const syncClock = vi.fn()

    const schedulerPayload = {
      queueState: 'quiescent' as const,
      runningTaskId: null,
      runningDisplayName: null,
      nextWakeAtMs: 50_000,
      nextWakeKind: 'regular' as const,
      tasks: [],
      bootstrapTasks: [],
      moduleDemandTable: [],
    }

    vi.spyOn(gameAccountsApi, 'setTaskPaused').mockResolvedValue({
      accountId: 7,
      targetId: 'island.factory',
      paused: true,
      affectedTaskIds: ['island.factory'],
      pausedTasks: ['island.factory'],
      scheduler: schedulerPayload,
      revision: 2,
    })
    vi.spyOn(gameAccountsApi, 'clearTaskDegradation').mockResolvedValue({
      accountId: 7,
      targetId: 'island.farm:replant',
      cleared: true,
      clearedTaskIds: ['island.farm:replant'],
      message: '已解除降级',
      scheduler: schedulerPayload,
      revision: 3,
    })
    vi.spyOn(gameAccountsApi, 'triggerTaskNow').mockResolvedValue({
      accountId: 7,
      taskId: 'island.factory:produce',
      displayName: '生产建筑排产',
      triggered: true,
      clearedDegraded: false,
      queued: true,
      message: '已直启',
      serverNowMs: 99_000,
      scheduler: schedulerPayload,
      revision: 4,
    })

    const scope = effectScope()
    const controls = scope.run(() =>
      useLogDrawerTaskControls({
        activeRole,
        projectionState,
        effectiveOnline,
        effectiveRunStatus,
        onReschedulePoller: reschedule,
        onIncrementalPoll: triggerIncrementalPoll,
        onSyncServerClock: syncClock,
      })
    )!

    await controls.handleTaskPauseToggle({
      targetId: 'island.factory',
      paused: true,
      displayName: '生产建筑',
    })
    expect(message.success).toHaveBeenCalledWith(expect.stringContaining('不打破当前休眠'))
    expect(reschedule).toHaveBeenCalledTimes(1)

    await controls.handleClearTaskDegradation({
      taskId: 'island.farm:replant',
      displayName: '农田补种',
    })
    expect(message.success).toHaveBeenCalledWith('已解除降级')

    await controls.handleTriggerTaskNow({
      taskId: 'island.factory:produce',
      displayName: '生产建筑排产',
    })
    expect(syncClock).toHaveBeenCalledWith(99_000, expect.any(Number))
    expect(triggerIncrementalPoll).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(800)
    expect(triggerIncrementalPoll).toHaveBeenCalledTimes(1)

    scope.stop()
  })

  it('useLogDrawerStreams 支持分类/异常筛选重载、波次分页与 410 Gone 自动重置', async () => {
    const role = makeRole()
    consoleStore.roles = [role]
    const open = ref(true)
    const activeRole = computed(() => role)
    const onScrollTop = vi.fn()
    const onHydratePrefs = vi.fn()
    const onAuthPrefs = vi.fn()

    const evtState: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 1,
      epoch: 'ep-7',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 12_000,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: { 工厂: 'connected' },
      scheduler: null,
      modules: {},
      serverNowMs: 12_000,
    }
    const histResp: EvtHistoryResponse = {
      success: true,
      protocol: 2,
      epoch: 'ep-7',
      events: [],
      nextCursor: 'v2:ep-7:10000:1',
      liveCursor: 'v2:ep-7:12000:1',
      hasMore: false,
      availableFrom: 10_000,
      modules: [],
    }

    vi.spyOn(runtimeLogsApi, 'getEvtState').mockResolvedValue(evtState)
    const histSpy = vi.spyOn(runtimeLogsApi, 'getEvtHistory').mockResolvedValue(histResp)
    const waveSpy = vi
      .spyOn(runtimeLogsApi, 'getWaveLogs')
      .mockResolvedValueOnce(
        makeWaveResp([makeWaveItem({ waveId: 'w2', waveNo: 2, seq: 2 })], {
          hasMore: true,
          nextCursor: 'v2:ep-7:9000:1',
        })
      )
      .mockResolvedValueOnce(
        makeWaveResp([makeWaveItem({ waveId: 'w1', waveNo: 1, seq: 1 })], {
          hasMore: true,
          nextCursor: 'v2:ep-7:8000:1',
        })
      )
      .mockRejectedValueOnce(new CursorExpiredError('cursor expired', 410))
      .mockResolvedValueOnce(
        makeWaveResp([makeWaveItem({ waveId: 'w-reset', waveNo: 5, seq: 5 })], {
          hasMore: false,
        })
      )
      .mockResolvedValueOnce(
        makeWaveResp([makeWaveItem({ waveId: 'w-err', waveNo: 3, seq: 3, issueCount: 1 })], {
          hasMore: false,
        })
      )
    vi.spyOn(runtimeLogsApi, 'getCardPrefs').mockResolvedValue({
      version: 1,
      order: ['工厂'],
      hidden: [],
    })

    const scope = effectScope()
    const streams = scope.run(() =>
      useLogDrawerStreams({
        open,
        activeRole,
        onScrollWaveToTop: onScrollTop,
        onHydrateInitialCardPrefs: onHydratePrefs,
        onAuthoritativeCardPrefs: onAuthPrefs,
      })
    )!

    await Promise.resolve()
    await new Promise((r) => setTimeout(r, 10))

    expect(onHydratePrefs).toHaveBeenCalledTimes(1)
    expect(onAuthPrefs).toHaveBeenCalledTimes(1)
    expect(streams.waveStream.value.waves.map((w) => w.waveId)).toEqual(['w2'])

    // 翻页加载更早波次
    await streams.loadOlderWavesPage()
    expect(streams.waveStream.value.waves.map((w) => w.waveId)).toEqual(['w2', 'w1'])

    // 游标过期 410 Gone 时自动重置为最新波次并提示
    await streams.loadOlderWavesPage()
    expect(streams.waveStream.value.waves.map((w) => w.waveId)).toEqual(['w-reset'])
    expect(message.info).toHaveBeenCalledWith(expect.stringContaining('已自动重置为最新波次'))

    // 切换仅看异常波次
    await streams.handleToggleIssuesOnly(true)
    expect(streams.issuesOnlyFilter.value).toBe(true)
    expect(waveSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ id: 7, issuesOnly: true })
    )
    expect(onScrollTop).toHaveBeenCalled()

    // 分类切换与二次点击取消回「全部」
    await streams.handleSelectCategory('工厂')
    expect(streams.selectedCategory.value).toBe('工厂')
    expect(histSpy).toHaveBeenLastCalledWith(expect.objectContaining({ module: '工厂' }))

    await streams.handleSelectCategory('工厂')
    expect(streams.selectedCategory.value).toBe('全部')

    open.value = false
    scope.stop()
  })
})
