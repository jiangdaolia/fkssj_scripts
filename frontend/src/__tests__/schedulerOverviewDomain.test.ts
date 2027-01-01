import { describe, expect, it } from 'vitest'
import rawCapabilities from '@assets/capabilities.json'
import { formatDemandSourceLabel as formatDisplayDemandSourceLabel } from '../engine/configDisplayDomain'
import {
  DEFAULT_LOG_CARD_MODULES,
  CAPSULE_SHORT_LABELS,
  EXCLUDED_LEGACY_CARD_NAMES,
  WORLD_SECTION_DEFINITIONS,
  applyEvtStateUpdate,
  createEmptyRuntimeProjectionState,
  createVisibilityAwarePoller,
  normalizeModuleCategory,
} from '../engine/logDrawerDomain'
import {
  LOG_POLL_FAST_INTERVAL_MS,
  LOG_POLL_SLOW_INTERVAL_MS,
  applySchedulerControlResult,
  deriveSchedulerSummaryFromSnapshot,
  findDegradedTasksForModuleCard,
  formatDemandItemText,
  formatDemandSourceLabel,
  formatHomeSchedulerBrief,
  formatNextWakeDisplay,
  formatQueueStateBadge,
  formatTaskStateBadge,
  formatTaskWaitDisplay,
  mapTaskIdToModuleCard,
  normalizeSchedulerSnapshot,
  resolveAdaptiveLogPollIntervalMs,
  resolveTaskClearDegradedControl,
  resolveTaskPauseControl,
  resolveTaskTriggerControl,
  shouldShowPreserveSleepHint,
} from '../engine/schedulerOverviewDomain'
import type { EvtStatePayload } from '../types/logDrawer'

describe('扁平任务调度总览、单任务控制与自适应轮询纯域引擎 (schedulerOverviewDomain)', () => {
  it('历史无 scheduler 字段快照安全回退为 null；合法载荷过滤 disabled 玩法并强制前置建账 canPause=false', () => {
    expect(normalizeSchedulerSnapshot(undefined)).toBeNull()
    expect(normalizeSchedulerSnapshot(null)).toBeNull()
    expect(normalizeSchedulerSnapshot('invalid' as unknown)).toBeNull()

    const parsed = normalizeSchedulerSnapshot({
      queueState: 'draining',
      runningTaskId: 'island.cargo:berth_1',
      runningDisplayName: '贸易订单 · 1号泊位',
      ledgerFreshness: 'fresh', // 历史废弃字段应被静默忽略
      nextWakeAtMs: 1_800_000_000_000,
      nextWakeKind: 'regular',
      moduleDemandTable: [
        {
          sourceId: 'guild.order:recruit',
          demandSource: 'guild',
          moduleId: 'guild.order',
          priorityRank: 2,
          demands: { 衣服: 3, 无效零数: 0 },
        },
        {
          sourceId: 'island.cargo:berth_1',
          demandSource: 'trade',
          moduleId: 'island.cargo',
          priorityRank: 0,
          demands: { 木板: 5, 面包: 2 },
        },
        {
          sourceId: 'island.resident:deliver',
          demandSource: 'resident',
          moduleId: 'island.resident',
          priorityRank: 3,
          demands: { 空项: 0 },
        },
      ],
      bootstrapTasks: [
        {
          taskId: 'island.basic:calibration',
          displayName: '基础校准',
          state: 'finished',
          reason: 'cycle',
          canPause: true,
          canClearDegraded: false,
        },
        {
          taskId: 'island.building:collector',
          displayName: '资源收集器',
          state: 'suspended',
          reason: 'degraded',
          waitSummary: '收集器入口未就绪',
          canPause: true,
          canClearDegraded: true,
        },
      ],
      tasks: [
        {
          taskId: 'island.cargo:berth_1',
          groupId: 'island.cargo',
          displayName: '贸易订单 · 1号泊位',
          state: 'running',
          configuredTier: 'P1',
          effectiveTier: 'P1',
          inheritedFrom: '贸易订单', // 历史废弃字段应被静默忽略
          unmetReasons: ['deprecated'], // 历史废弃字段应被静默忽略
          waitSummary: '',
          wakeAtMs: null,
          canPause: true,
          canClearDegraded: false,
        },
        {
          taskId: 'island.floater:scan',
          displayName: '外海漂浮物',
          state: 'disabled',
          canPause: true,
          canClearDegraded: false,
        },
      ],
    })

    expect(parsed).not.toBeNull()
    expect(parsed!.queueState).toBe('draining')
    expect('ledgerFreshness' in parsed!).toBe(false)
    expect(parsed!.runningDisplayName).toBe('贸易订单 · 1号泊位')
    expect(parsed!.bootstrapTasks).toHaveLength(2)
    expect(parsed!.bootstrapTasks.every((t) => t.canPause === false)).toBe(true)
    expect(parsed!.bootstrapTasks[1].canClearDegraded).toBe(true)
    expect(parsed!.tasks).toHaveLength(1)
    expect(parsed!.tasks[0].taskId).toBe('island.cargo:berth_1')
    expect(parsed!.tasks[0].groupId).toBe('island.cargo')
    expect('inheritedFrom' in parsed!.tasks[0]).toBe(false)
    expect('unmetReasons' in parsed!.tasks[0]).toBe(false)

    // moduleDemandTable 按 priorityRank 升序排列、过滤无正数需求的空行，并优先匹配活跃任务 displayName
    expect(parsed!.moduleDemandTable).toHaveLength(2)
    expect(parsed!.moduleDemandTable[0]).toMatchObject({
      sourceId: 'island.cargo:berth_1',
      demandSource: 'trade',
      priorityRank: 0,
      displayName: '贸易订单 · 1号泊位',
      sourceLabel: '贸易订单',
      demands: { 木板: 5, 面包: 2 },
    })
    expect(parsed!.moduleDemandTable[0].items).toEqual([
      { item: '木板', quantity: 5 },
      { item: '面包', quantity: 2 },
    ])
    expect(parsed!.moduleDemandTable[1]).toMatchObject({
      sourceId: 'guild.order:recruit',
      demandSource: 'guild',
      priorityRank: 2,
      displayName: '联盟募兵',
      sourceLabel: '联盟募兵',
      demands: { 衣服: 3 },
    })
  })

  it('五态徽标（含 waiting_fact/waiting_schedule 且退役 waiting_resource）、模块需求格式化、waitSummary/wakeAtMs 与唤醒类型格式化准确', () => {
    expect(formatQueueStateBadge('draining')).toMatchObject({ label: '排空执行中' })
    expect(formatQueueStateBadge('quiescent')).toMatchObject({ label: '队列静止' })
    expect(formatQueueStateBadge('idle')).toMatchObject({ label: '空闲待机' })

    expect(formatDemandItemText('木板', 5)).toBe('木板 ×5')
    expect(formatDemandItemText(' 番茄种子 ', 3)).toBe('番茄种子 ×3')

    expect(formatTaskStateBadge('running', '')).toMatchObject({ label: '运行中', color: 'processing' })
    expect(formatTaskStateBadge('ready', '')).toMatchObject({ label: '就绪', color: 'blue' })
    expect(formatTaskStateBadge('waiting', 'waiting_schedule')).toMatchObject({
      label: '定时等待',
      color: 'cyan',
    })
    expect(formatTaskStateBadge('waiting', 'waiting_fact')).toMatchObject({
      label: '等待前置事实',
      color: 'gold',
    })
    // 历史废弃 waiting_resource 不再渲染「等待物资」
    const legacyWaitBadge = formatTaskStateBadge('waiting', 'waiting_resource')
    expect(legacyWaitBadge.label).toBe('阻塞等待')
    expect(legacyWaitBadge.label).not.toContain('等待物资')

    expect(formatTaskStateBadge('suspended', 'manual_paused')).toMatchObject({
      label: '任务暂停',
      color: 'orange',
    })
    expect(formatTaskStateBadge('suspended', 'degraded')).toMatchObject({
      label: '任务降级',
      color: 'error',
    })
    expect(formatTaskStateBadge('finished', 'daily')).toMatchObject({
      label: '今日已完结',
      color: 'success',
    })
    expect(formatTaskStateBadge('finished', 'cycle')).toMatchObject({
      label: '本轮已完成',
      color: 'default',
    })

    const waitLive = formatTaskWaitDisplay({
      waitSummary: '缺料登记模块需求表，等待 5 分钟冷却后重检',
      wakeAtMs: 1_000_000 + 95_000,
      nowMs: 1_000_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: true,
      runStatus: 'running',
    })
    expect(waitLive.summary).toBe('缺料登记模块需求表，等待 5 分钟冷却后重检')
    expect(waitLive.countdownText).toBe('01:35')
    expect(waitLive.frozen).toBe(false)

    const waitPaused = formatTaskWaitDisplay({
      waitSummary: 'factory_shortest',
      wakeAtMs: 1_000_000 + 180_000,
      nowMs: 1_000_000 + 60_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: true,
      runStatus: 'paused',
    })
    expect(waitPaused.frozen).toBe(false)
    expect(waitPaused.countdownText).toBe('02:00')

    const waitStopped = formatTaskWaitDisplay({
      waitSummary: '货轮返航中',
      wakeAtMs: 1_000_000 + 180_000,
      nowMs: 1_000_000 + 60_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: false,
      runStatus: 'stopped',
    })
    expect(waitStopped.frozen).toBe(false)
    expect(waitStopped.countdownText).toBe('02:00')

    const wakeResting = formatNextWakeDisplay({
      nextWakeAtMs: 1_000_000 + 360_000,
      nextWakeKind: 'regular',
      nowMs: 1_000_000 + 60_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: true,
      runStatus: 'resting',
    })
    expect(wakeResting.frozen).toBe(false)
    expect(wakeResting.countdownText).toBe('05:00')

    const wakeRegular = formatNextWakeDisplay({
      nextWakeAtMs: 1_000_000 + 360_000,
      nextWakeKind: 'regular',
      nowMs: 1_000_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: true,
      runStatus: 'cooling',
    })
    expect(wakeRegular.visible).toBe(true)
    expect(wakeRegular.kindLabel).toBe('常规休眠唤醒')
    expect(wakeRegular.countdownText).toBe('06:00')

    const wakeP0 = formatNextWakeDisplay({
      nextWakeAtMs: 1_000_000 + 90_000,
      nextWakeKind: 'p0_schedule',
      nowMs: 1_000_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: true,
      runStatus: 'cooling',
    })
    expect(wakeP0.kindLabel).toBe('P0 定时唤醒')
    expect(wakeP0.countdownText).toBe('01:30')
  })

  it('单任务暂停/恢复与解除降级权限判断严格遵循贸易整组、bootstrap 禁暂停、休眠态预设不破休眠与精确子任务解除降级', () => {
    const snap = normalizeSchedulerSnapshot({
      queueState: 'quiescent',
      bootstrapTasks: [
        {
          taskId: 'island.building:collector',
          displayName: '资源收集器',
          state: 'suspended',
          reason: 'degraded',
          waitSummary: '收集器入口失败',
          canPause: false,
          canClearDegraded: true,
        },
      ],
      tasks: [
        {
          taskId: 'island.cargo:berth_2',
          groupId: 'island.cargo',
          displayName: '贸易订单 · 2号泊位',
          state: 'suspended',
          reason: 'degraded',
          configuredTier: 'P1',
          effectiveTier: 'P1',
          waitSummary: '2号泊位装船弹窗异常',
          canPause: true,
          canClearDegraded: true,
        },
        {
          taskId: 'island.floater:scan',
          groupId: 'island.floater:scan',
          displayName: '外海漂浮物',
          state: 'suspended',
          reason: 'manual_paused',
          configuredTier: 'P3',
          effectiveTier: 'P3',
          canPause: true,
          canClearDegraded: false,
        },
      ],
    })!

    // bootstrap 任务禁止暂停，但降级时可精确解除降级
    const bootPause = resolveTaskPauseControl(snap.bootstrapTasks[0], {
      isStarted: true,
      online: true,
      runStatus: 'cooling',
    })
    expect(bootPause.visible).toBe(false)
    const bootClear = resolveTaskClearDegradedControl(snap.bootstrapTasks[0])
    expect(bootClear).toEqual({
      visible: true,
      taskId: 'island.building:collector',
      buttonLabel: '解除降级',
    })

    // 贸易 2 号泊位暂停按 island.cargo 整组控制；解除降级则精确到 island.cargo:berth_2
    const cargoPause = resolveTaskPauseControl(snap.tasks[0], {
      isStarted: true,
      online: true,
      runStatus: 'cooling',
    })
    expect(cargoPause.visible).toBe(true)
    expect(cargoPause.targetId).toBe('island.cargo')
    expect(cargoPause.nextPaused).toBe(true)
    expect(cargoPause.isGroupControl).toBe(true)
    expect(cargoPause.preserveSleepHint).toBe(true)
    expect(cargoPause.hintText).toContain('不打破')

    const cargoClear = resolveTaskClearDegradedControl(snap.tasks[0])
    expect(cargoClear).toEqual({
      visible: true,
      taskId: 'island.cargo:berth_2',
      buttonLabel: '解除降级',
    })

    // 已暂停任务展示恢复按钮，且停机态也允许预设恢复并提示不改动期望配置
    const floaterResume = resolveTaskPauseControl(snap.tasks[1], {
      isStarted: false,
      online: false,
      runStatus: 'stopped',
    })
    expect(floaterResume.visible).toBe(true)
    expect(floaterResume.targetId).toBe('island.floater:scan')
    expect(floaterResume.nextPaused).toBe(false)
    expect(floaterResume.buttonLabel).toBe('恢复')
    expect(floaterResume.preserveSleepHint).toBe(true)
    expect(resolveTaskClearDegradedControl(snap.tasks[1]).visible).toBe(false)

    expect(shouldShowPreserveSleepHint({ isStarted: true, online: true, runStatus: 'cooling' })).toBe(true)
    expect(shouldShowPreserveSleepHint({ isStarted: true, online: true, runStatus: 'resting' })).toBe(true)
    expect(shouldShowPreserveSleepHint({ isStarted: false, online: false, runStatus: 'stopped' })).toBe(true)
    expect(shouldShowPreserveSleepHint({ isStarted: true, online: true, runStatus: 'running' })).toBe(false)

    // 业务卡片降级告警可匹配到该卡片下精确已降级的子任务
    expect(findDegradedTasksForModuleCard(snap, '贸易港口').map((t) => t.taskId)).toEqual([
      'island.cargo:berth_2',
    ])
    expect(findDegradedTasksForModuleCard(snap, '建筑').map((t) => t.taskId)).toEqual([
      'island.building:collector',
    ])
    expect(findDegradedTasksForModuleCard(snap, '资源')).toEqual([])
  })

  it('首页角色卡一行极简调度摘要覆盖运行中、轮间冷却倒计时、托管休息与离线/停机最后已知保留', () => {
    const nowMs = 1_700_000_000_000

    // 历史无 schedulerSummary -> 静默兜底不报错
    expect(
      formatHomeSchedulerBrief(
        { isStarted: false, isOnline: false, runStatus: 'stopped', schedulerSummary: null },
        nowMs
      )
    ).toMatchObject({ visible: false, text: '' })

    // 活跃运行中 · 贸易订单
    const runningBrief = formatHomeSchedulerBrief(
      {
        isStarted: true,
        isOnline: true,
        runStatus: 'running',
        schedulerSummary: {
          queueState: 'draining',
          runningTaskId: 'island.cargo:berth_1',
          runningDisplayName: '贸易订单 · 1号泊位',
          nextWakeAtMs: null,
          nextWakeKind: null,
          pausedCount: 0,
          degradedCount: 0,
        },
      },
      nowMs
    )
    expect(runningBrief.visible).toBe(true)
    expect(runningBrief.text).toBe('运行中 · 贸易订单 · 1号泊位')
    expect(runningBrief.isLastKnown).toBe(false)

    // 轮间冷却 · 约 6 分钟后唤醒（以及 P0 唤醒类型）
    const coolingBrief = formatHomeSchedulerBrief(
      {
        isStarted: true,
        isOnline: true,
        runStatus: 'cooling',
        schedulerSummary: {
          queueState: 'quiescent',
          runningTaskId: null,
          runningDisplayName: null,
          nextWakeAtMs: nowMs + 6 * 60_000,
          nextWakeKind: 'regular',
          pausedCount: 1,
          degradedCount: 0,
        },
      },
      nowMs
    )
    expect(coolingBrief.text).toBe('轮间冷却 · 约 6 分钟后唤醒 · 1 项暂停')
    expect(coolingBrief.isLastKnown).toBe(false)

    const p0CoolingBrief = formatHomeSchedulerBrief(
      {
        isStarted: true,
        isOnline: true,
        runStatus: 'cooling',
        schedulerSummary: {
          queueState: 'quiescent',
          runningTaskId: null,
          runningDisplayName: null,
          nextWakeAtMs: nowMs + 2 * 60_000,
          nextWakeKind: 'p0_schedule',
          pausedCount: 0,
          degradedCount: 1,
        },
      },
      nowMs
    )
    expect(p0CoolingBrief.text).toBe('轮间冷却 · 约 2 分钟后 P0 唤醒 · 1 项降级')
    expect(p0CoolingBrief.tone).toBe('degraded')

    // 离线或停机时保留最后已知调度摘要
    const offlineBrief = formatHomeSchedulerBrief(
      {
        isStarted: false,
        isOnline: false,
        runStatus: 'stopped',
        schedulerSummary: {
          queueState: 'quiescent',
          runningTaskId: null,
          runningDisplayName: '工厂排产',
          nextWakeAtMs: nowMs + 5 * 60_000,
          nextWakeKind: 'regular',
          pausedCount: 2,
          degradedCount: 0,
        },
      },
      nowMs
    )
    expect(offlineBrief.visible).toBe(true)
    expect(offlineBrief.isLastKnown).toBe(true)
    expect(offlineBrief.text).toContain('上次调度')
    expect(offlineBrief.text).toContain('工厂排产')
    expect(offlineBrief.text).toContain('2 项暂停')

    // deriveSchedulerSummaryFromSnapshot 能从完整快照精确汇总 pausedCount 与 degradedCount
    const summary = deriveSchedulerSummaryFromSnapshot({
      queueState: 'draining',
      runningTaskId: 'island.factory:produce',
      runningDisplayName: '工厂排产',
      nextWakeAtMs: null,
      nextWakeKind: null,
      bootstrapTasks: [
        {
          taskId: 'island.building:collector',
          displayName: '资源收集器',
          state: 'suspended',
          reason: 'degraded',
          canPause: false,
          canClearDegraded: true,
        },
      ],
      tasks: [
        {
          taskId: 'island.floater:scan',
          displayName: '外海漂浮物',
          state: 'suspended',
          reason: 'manual_paused',
          canPause: true,
          canClearDegraded: false,
        },
      ],
    })
    expect(summary).toEqual({
      queueState: 'draining',
      runningTaskId: 'island.factory:produce',
      runningDisplayName: '工厂排产',
      nextWakeAtMs: null,
      nextWakeKind: null,
      pausedCount: 1,
      degradedCount: 1,
    })
  })

  it('自适应 evt-state 轮询按抽屉开关与角色子态在 3~5s 与 30~60s 间动态切换，且支持 reschedule', async () => {
    expect(LOG_POLL_FAST_INTERVAL_MS).toBeGreaterThanOrEqual(3_000)
    expect(LOG_POLL_FAST_INTERVAL_MS).toBeLessThanOrEqual(5_000)
    expect(LOG_POLL_SLOW_INTERVAL_MS).toBeGreaterThanOrEqual(30_000)
    expect(LOG_POLL_SLOW_INTERVAL_MS).toBeLessThanOrEqual(60_000)

    // 抽屉打开 + 活跃排空态 -> 快档 3~5s
    expect(
      resolveAdaptiveLogPollIntervalMs({
        drawerOpen: true,
        isStarted: true,
        online: true,
        runStatus: 'running',
        queueState: 'draining',
      })
    ).toBe(LOG_POLL_FAST_INTERVAL_MS)

    // 抽屉打开 + 刚启动未收到 queueState 但运行中 -> 快档
    expect(
      resolveAdaptiveLogPollIntervalMs({
        drawerOpen: true,
        isStarted: true,
        online: true,
        runStatus: 'running',
        queueState: null,
      })
    ).toBe(LOG_POLL_FAST_INTERVAL_MS)

    // 轮间冷却 / 托管休息 / 手动暂停 / 人工退让 / 队列静止 / 离线停机 / 抽屉收起 -> 慢档 30~60s
    for (const ctx of [
      { drawerOpen: true, isStarted: true, online: true, runStatus: 'cooling', queueState: 'quiescent' },
      { drawerOpen: true, isStarted: true, online: true, runStatus: 'resting', queueState: 'quiescent' },
      { drawerOpen: true, isStarted: true, online: true, runStatus: 'paused', queueState: 'quiescent' },
      { drawerOpen: true, isStarted: true, online: true, runStatus: 'yielding', queueState: 'quiescent' },
      { drawerOpen: true, isStarted: true, online: true, runStatus: 'running', queueState: 'quiescent' },
      { drawerOpen: true, isStarted: false, online: false, runStatus: 'stopped', queueState: 'idle' },
      { drawerOpen: false, isStarted: true, online: true, runStatus: 'running', queueState: 'draining' },
    ]) {
      expect(resolveAdaptiveLogPollIntervalMs(ctx)).toBe(LOG_POLL_SLOW_INTERVAL_MS)
    }

    // 验证 createVisibilityAwarePoller 动态读取 getIntervalMs 并在 reschedule 时按最新节律重排
    let currentInterval = LOG_POLL_FAST_INTERVAL_MS
    const scheduledDelays: number[] = []
    let nextId = 1
    let activeCb: (() => void) | null = null

    const poller = createVisibilityAwarePoller({
      getIntervalMs: () => currentInterval,
      isHidden: () => false,
      isEnabled: () => true,
      onPoll: async () => {},
      setTimer: ((fn: () => void, ms?: number) => {
        scheduledDelays.push(Number(ms))
        activeCb = fn
        return nextId++ as unknown as ReturnType<typeof setTimeout>
      }) as typeof setTimeout,
      clearTimer: (() => {
        activeCb = null
      }) as typeof clearTimeout,
    })

    poller.start()
    expect(scheduledDelays).toEqual([LOG_POLL_FAST_INTERVAL_MS])
    expect(activeCb).not.toBeNull()

    currentInterval = LOG_POLL_SLOW_INTERVAL_MS
    poller.reschedule()
    expect(scheduledDelays).toEqual([LOG_POLL_FAST_INTERVAL_MS, LOG_POLL_SLOW_INTERVAL_MS])
    poller.stop()
  })

  it('applyEvtStateUpdate 在 stateVersion 未变省略 scheduler 键时保留既有调度态，跨 epoch 重置，控制响应即时刷新', () => {
    const baseEvt: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 8,
      epoch: 'ep-10',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: 100_000,
      unchanged: false,
      modules: {},
      scheduler: {
        queueState: 'draining',
        runningTaskId: 'island.factory:produce',
        runningDisplayName: '工厂排产',
        nextWakeAtMs: null,
        nextWakeKind: null,
        moduleDemandTable: [
          {
            sourceId: 'island.cargo:berth_1',
            demandSource: 'trade',
            moduleId: 'island.cargo',
            priorityRank: 0,
            demands: { 木板: 5 },
          },
        ],
        tasks: [
          {
            taskId: 'island.factory:produce',
            groupId: 'island.factory:produce',
            displayName: '工厂排产',
            state: 'running',
            configuredTier: 'P2',
            effectiveTier: 'P2',
            canPause: true,
            canClearDegraded: false,
          },
        ],
        bootstrapTasks: [],
      },
    }

    const s1 = applyEvtStateUpdate(createEmptyRuntimeProjectionState(), baseEvt)
    expect(s1.scheduler?.runningTaskId).toBe('island.factory:produce')

    // stateVersion 相同（unchanged=true 且后端省略 scheduler 键）-> 完整保留现有 scheduler
    const { scheduler: _omitted, ...unchangedPayload } = {
      ...baseEvt,
      unchanged: true,
      modules: {},
    }
    const s2 = applyEvtStateUpdate(s1, unchangedPayload)
    expect(s2.scheduler?.runningTaskId).toBe('island.factory:produce')

    // 仅聊天增量且无 scheduler 键 -> 保留现有 scheduler
    const s3 = applyEvtStateUpdate(s2, {
      ...unchangedPayload,
      unchanged: false,
      modules: {
        聊天: {
          updatedAt: 101_000,
          layout: { schemaVersion: 2, chat: { cursor: 'chat:ep-10:1', unchanged: false, upsert: [] } },
        },
      },
    })
    expect(s3.scheduler?.runningTaskId).toBe('island.factory:produce')

    // 单任务控制响应即时写回最新 scheduler 与 revision
    const s4 = applySchedulerControlResult(s3, {
      revision: 9,
      scheduler: {
        ...baseEvt.scheduler!,
        tasks: [
          {
            ...baseEvt.scheduler!.tasks![0],
            state: 'suspended',
            reason: 'manual_paused',
          },
        ],
      },
    })
    expect(s4.revision).toBe(9)
    expect(s4.scheduler?.tasks?.[0]?.reason).toBe('manual_paused')

    // 立即启动响应带 runStatus / startupReadyAtMs / serverNowMs 时，即时写入投影以 0ms 弹出 5s 缓冲横幅
    const s4b = applySchedulerControlResult(s4, {
      revision: 10,
      runStatus: 'running',
      startupReadyAtMs: 105_000,
      serverNowMs: 100_000,
      scheduler: baseEvt.scheduler,
    })
    expect(s4b.revision).toBe(10)
    expect(s4b.runStatus).toBe('running')
    expect(s4b.startupReadyAtMs).toBe(105_000)
    expect(s4b.serverNowMs).toBe(100_000)

    // 跨 epoch 且新载荷无 scheduler -> 清空旧 epoch scheduler
    const s5 = applyEvtStateUpdate(s4, {
      ...unchangedPayload,
      epoch: 'ep-11',
      revision: 1,
      unchanged: false,
      modules: {},
    })
    expect(s5.scheduler).toBeNull()
  })

  it('resolveTaskTriggerControl 严格按角色运行态与任务状态推导一键直接启动按钮显隐、可用性与提示', () => {
    const coolingCtx = { isStarted: true, online: true, runStatus: 'cooling' }
    const runningCtx = { isStarted: true, online: true, runStatus: 'running' }
    const pausedCtx = { isStarted: true, online: true, runStatus: 'paused' }
    const stoppedCtx = { isStarted: false, online: false, runStatus: 'stopped' }

    // bootstrap 任务不展示直接启动按钮
    expect(
      resolveTaskTriggerControl(
        {
          taskId: 'island.building:collector',
          state: 'finished',
          reason: 'cycle',
          canTrigger: false,
          manualTriggered: false,
        },
        coolingCtx
      ).visible
    ).toBe(false)

    // 停机/手动暂停态禁用并提示
    const stoppedCtrl = resolveTaskTriggerControl(
      {
        taskId: 'island.floater:scan',
        state: 'waiting',
        reason: 'waiting_schedule',
        canTrigger: true,
        manualTriggered: false,
      },
      stoppedCtx
    )
    expect(stoppedCtrl.visible).toBe(true)
    expect(stoppedCtrl.disabled).toBe(true)
    expect(stoppedCtrl.hintText).toContain('启动角色托管')

    const accPausedCtrl = resolveTaskTriggerControl(
      {
        taskId: 'island.floater:scan',
        state: 'waiting',
        reason: 'waiting_schedule',
        canTrigger: true,
        manualTriggered: false,
      },
      pausedCtx
    )
    expect(accPausedCtrl.disabled).toBe(true)
    expect(accPausedCtrl.hintText).toContain('继续运行')

    // 定时等待 / 今日已完结 / 任务降级 在冷却与运行态均可用
    for (const sample of [
      { state: 'waiting' as const, reason: 'waiting_schedule' },
      { state: 'finished' as const, reason: 'cycle' },
      { state: 'finished' as const, reason: 'daily' },
      { state: 'suspended' as const, reason: 'degraded' },
    ]) {
      const ctrl = resolveTaskTriggerControl(
        {
          taskId: 'island.floater:scan',
          ...sample,
          canTrigger: true,
          manualTriggered: false,
        },
        coolingCtx
      )
      expect(ctrl.visible).toBe(true)
      expect(ctrl.disabled).toBe(false)
      expect(ctrl.buttonLabel).toBe('立即启动')
    }

    // 任务暂停态禁用，需先恢复
    const taskPausedCtrl = resolveTaskTriggerControl(
      {
        taskId: 'island.floater:scan',
        state: 'suspended',
        reason: 'manual_paused',
        canTrigger: true,
        manualTriggered: false,
      },
      coolingCtx
    )
    expect(taskPausedCtrl.disabled).toBe(true)
    expect(taskPausedCtrl.hintText).toContain('恢复')

    // 运行中 / 待直启 禁用且展示清晰状态文案
    const activeRunningCtrl = resolveTaskTriggerControl(
      {
        taskId: 'island.floater:scan',
        state: 'running',
        reason: '',
        canTrigger: true,
        manualTriggered: false,
      },
      runningCtx
    )
    expect(activeRunningCtrl.disabled).toBe(true)
    expect(activeRunningCtrl.buttonLabel).toBe('运行中')

    const queuedCtrl = resolveTaskTriggerControl(
      {
        taskId: 'island.floater:scan',
        state: 'ready',
        reason: '',
        canTrigger: true,
        manualTriggered: true,
      },
      runningCtx
    )
    expect(queuedCtrl.disabled).toBe(true)
    expect(queuedCtrl.buttonLabel).toBe('待直启')

    // 冷却态存在待直启任务时自动切入快速轮询
    expect(
      resolveAdaptiveLogPollIntervalMs({
        drawerOpen: true,
        isStarted: true,
        online: true,
        runStatus: 'cooling',
        queueState: 'quiescent',
        hasManualTriggerPending: true,
      })
    ).toBe(LOG_POLL_FAST_INTERVAL_MS)
  })

  it('单一静态资产驱动：全部 42 个已注册任务降级反查零漏映，且 25 卡清单与需求源文案 100% 对齐 capabilities.json (#372)', () => {
    const taskEntries = Object.entries(rawCapabilities.taskToLogCard)
    expect(taskEntries).toHaveLength(42)

    // 1. 全部 42 个已注册任务均精确反查至对应日志卡片，且在降级快照中准确挂到目标卡片
    const degradedSnapshot = normalizeSchedulerSnapshot({
      queueState: 'quiescent',
      bootstrapTasks: [],
      tasks: taskEntries.map(([taskId]) => ({
        taskId,
        displayName: `任务 ${taskId}`,
        state: 'suspended',
        reason: 'degraded',
        waitSummary: '测试降级',
        canPause: true,
        canClearDegraded: true,
      })),
    })!

    const mappedCountByCard = new Map<string, number>()
    for (const [taskId, expectedCard] of taskEntries) {
      expect(mapTaskIdToModuleCard(taskId), `任务 ${taskId} 反查卡片失败`).toBe(expectedCard)
      mappedCountByCard.set(expectedCard, (mappedCountByCard.get(expectedCard) ?? 0) + 1)
    }

    for (const [cardName, expectedCount] of mappedCountByCard.entries()) {
      const degradedRefs = findDegradedTasksForModuleCard(degradedSnapshot, cardName)
      expect(degradedRefs, `卡片「${cardName}」降级任务数量漏映`).toHaveLength(expectedCount)
    }

    // 特化前缀优先于泛化前缀（激励广告任务回落至「福利」而非「试炼副本」）
    expect(mapTaskIdToModuleCard('battle.trial.adSweep:extra_slot')).toBe('福利')
    expect(mapTaskIdToModuleCard('world.radar')).toBe('世界')
    expect(mapTaskIdToModuleCard('cityWar.core:battle')).toBe('世界')
    expect(mapTaskIdToModuleCard('island.homeland:workshop')).toBe('建筑')
    expect(mapTaskIdToModuleCard('unknown.module:task')).toBeNull()

    // 2. 需求源文案在调度总览与配置展示双入口 100% 与 capabilities.json 和 GLOSSARY 规范术语一致
    expect(formatDemandSourceLabel('factory')).toBe('生产建筑')
    expect(formatDemandSourceLabel('trade')).toBe('贸易订单')
    expect(formatDisplayDemandSourceLabel('factory')).toBe('生产建筑')
    expect(formatDisplayDemandSourceLabel('trade')).toBe('贸易订单')
    expect(formatDisplayDemandSourceLabel('farm')).toBe('农田补种')
    for (const [srcKey, expectedLabel] of Object.entries(rawCapabilities.demandSourceLabels)) {
      expect(formatDemandSourceLabel(srcKey)).toBe(expectedLabel)
      expect(formatDisplayDemandSourceLabel(srcKey)).toBe(expectedLabel)
    }

    // 3. 25 卡清单、短标签、世界 9 子面板、淘汰旧卡与中文别称与 capabilities.json 完全同源
    expect(DEFAULT_LOG_CARD_MODULES).toEqual(rawCapabilities.defaultLogCardOrder)
    expect(CAPSULE_SHORT_LABELS).toEqual(rawCapabilities.cardShortLabels)
    expect(WORLD_SECTION_DEFINITIONS).toEqual(rawCapabilities.worldSections)
    expect(Array.from(EXCLUDED_LEGACY_CARD_NAMES).sort()).toEqual(
      [...rawCapabilities.excludedLegacyCardNames].sort()
    )
    for (const [alias, canonical] of Object.entries(rawCapabilities.logCardDisplayAliases)) {
      expect(normalizeModuleCategory(alias)).toBe(canonical)
    }
  })
})
