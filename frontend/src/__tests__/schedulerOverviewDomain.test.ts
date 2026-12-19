import { describe, expect, it } from 'vitest'
import {
  applyEvtStateUpdate,
  createEmptyRuntimeProjectionState,
  createVisibilityAwarePoller,
} from '../engine/logDrawerDomain'
import {
  LOG_POLL_FAST_INTERVAL_MS,
  LOG_POLL_SLOW_INTERVAL_MS,
  applySchedulerControlResult,
  deriveSchedulerSummaryFromSnapshot,
  findDegradedTasksForModuleCard,
  formatHomeSchedulerBrief,
  formatLedgerFreshnessBadge,
  formatNextWakeDisplay,
  formatPriorityInheritanceTag,
  formatQueueStateBadge,
  formatTaskStateBadge,
  formatTaskWaitDisplay,
  normalizeSchedulerSnapshot,
  resolveAdaptiveLogPollIntervalMs,
  resolveTaskClearDegradedControl,
  resolveTaskPauseControl,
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
      ledgerFreshness: 'fresh',
      nextWakeAtMs: 1_800_000_000_000,
      nextWakeKind: 'regular',
      bootstrapTasks: [
        {
          taskId: 'island.farm:harvest',
          displayName: '农田收割',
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
          inheritedFrom: null,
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
    expect(parsed!.ledgerFreshness).toBe('fresh')
    expect(parsed!.runningDisplayName).toBe('贸易订单 · 1号泊位')
    expect(parsed!.bootstrapTasks).toHaveLength(2)
    expect(parsed!.bootstrapTasks.every((t) => t.canPause === false)).toBe(true)
    expect(parsed!.bootstrapTasks[1].canClearDegraded).toBe(true)
    expect(parsed!.tasks).toHaveLength(1)
    expect(parsed!.tasks[0].taskId).toBe('island.cargo:berth_1')
    expect(parsed!.tasks[0].groupId).toBe('island.cargo')
  })

  it('五态徽标、队列态、账本新鲜度、优先级继承来源、waitSummary/wakeAtMs 与唤醒类型格式化准确', () => {
    expect(formatQueueStateBadge('draining')).toMatchObject({ label: '排空执行中' })
    expect(formatQueueStateBadge('quiescent')).toMatchObject({ label: '队列静止' })
    expect(formatQueueStateBadge('idle')).toMatchObject({ label: '空闲待机' })

    expect(formatLedgerFreshnessBadge('fresh')).toMatchObject({ label: '账本已同步' })
    expect(formatLedgerFreshnessBadge('stale')).toMatchObject({ label: '待建账同步' })

    expect(formatTaskStateBadge('running', '')).toMatchObject({ label: '运行中', color: 'processing' })
    expect(formatTaskStateBadge('ready', '')).toMatchObject({ label: '就绪', color: 'blue' })
    expect(formatTaskStateBadge('waiting', 'waiting_resource')).toMatchObject({
      label: '等待物资',
      color: 'gold',
    })
    expect(formatTaskStateBadge('waiting', 'waiting_schedule')).toMatchObject({
      label: '定时等待',
      color: 'cyan',
    })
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

    expect(formatPriorityInheritanceTag('贸易订单')).toBe('继承自：贸易订单')
    expect(formatPriorityInheritanceTag('继承自：联盟募兵')).toBe('继承自：联盟募兵')
    expect(formatPriorityInheritanceTag(null)).toBeNull()

    const waitLive = formatTaskWaitDisplay({
      waitSummary: '缺木板×3（生产中）',
      wakeAtMs: 1_000_000 + 95_000,
      nowMs: 1_000_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: true,
      runStatus: 'running',
    })
    expect(waitLive.summary).toBe('缺木板×3（生产中）')
    expect(waitLive.countdownText).toBe('01:35')
    expect(waitLive.frozen).toBe(false)

    const waitFrozen = formatTaskWaitDisplay({
      waitSummary: '货轮返航中',
      wakeAtMs: 1_000_000 + 180_000,
      nowMs: 1_000_000 + 60_000,
      snapshotUpdatedAtMs: 1_000_000,
      online: false,
      runStatus: 'stopped',
    })
    expect(waitFrozen.frozen).toBe(true)
    expect(waitFrozen.countdownText).toContain('03:00')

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
          taskId: 'island.farm:harvest',
          displayName: '农田收割',
          state: 'suspended',
          reason: 'degraded',
          waitSummary: '农田入口失败',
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
      taskId: 'island.farm:harvest',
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
    expect(findDegradedTasksForModuleCard(snap, '农田').map((t) => t.taskId)).toEqual([
      'island.farm:harvest',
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
          taskId: 'island.farm:harvest',
          displayName: '农田收割',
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
        ledgerFreshness: 'fresh',
        nextWakeAtMs: null,
        nextWakeKind: null,
        tasks: [
          {
            taskId: 'island.factory:produce',
            groupId: 'island.factory:produce',
            displayName: '工厂排产',
            state: 'running',
            configuredTier: 'P2',
            effectiveTier: 'P1',
            inheritedFrom: '贸易订单',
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
})
