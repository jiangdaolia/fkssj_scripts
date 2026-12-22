import { createRenderer, h, nextTick, type App } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { gameAccountsApi } from '../api/gameAccountsApi'
import { runtimeLogsApi } from '../api/runtimeLogsApi'
import TaskPrioritiesSubEditor from '../components/config/editors/TaskPrioritiesSubEditor.vue'
import LogDrawer from '../components/logs/LogDrawer.vue'
import SchedulerOverviewPanel from '../components/logs/SchedulerOverviewPanel.vue'
import HomeView from '../views/HomeView.vue'
import { reconcileRolesWithPlayerRecords } from '../engine/roleLifecycleDomain'
import { cloneDefaultDesiredConfig } from '../engine/schemaEngine'
import { consoleStore } from '../stores/consoleStore'
import type { PlayerRecordItem, RoleProfile } from '../types/console'
import type { EvtHistoryResponse, EvtStatePayload } from '../types/logDrawer'

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn(), info: vi.fn(), success: vi.fn(), warning: vi.fn() },
}))

interface RenderNode {
  tag: string
  text: string
  props: Record<string, unknown>
  children: RenderNode[]
  parent: RenderNode | null
}

function createMemoryNode(tag: string, text = ''): RenderNode {
  return { tag, text, props: {}, children: [], parent: null }
}

function removeMemoryNode(node: RenderNode): void {
  if (!node.parent) return
  const idx = node.parent.children.indexOf(node)
  if (idx >= 0) node.parent.children.splice(idx, 1)
  node.parent = null
}

const memoryRenderer = createRenderer<RenderNode, RenderNode>({
  createElement: (tag) => createMemoryNode(tag),
  createText: (text) => createMemoryNode('#text', text),
  createComment: () => createMemoryNode('#comment'),
  setText: (node, text) => {
    node.text = text
  },
  setElementText: (node, text) => {
    node.text = text
    node.children = []
  },
  patchProp: (node, key, _, value) => {
    node.props[key] = value
  },
  insert: (node, parent, anchor) => {
    removeMemoryNode(node)
    const index = anchor ? parent.children.indexOf(anchor) : parent.children.length
    parent.children.splice(index, 0, node)
    node.parent = parent
  },
  remove: removeMemoryNode,
  parentNode: (node) => node.parent,
  nextSibling: (node) => node.parent?.children[node.parent.children.indexOf(node) + 1] ?? null,
})

function collectNodes(node: RenderNode): RenderNode[] {
  return [node, ...node.children.flatMap(collectNodes)]
}

function collectText(node: RenderNode): string {
  return collectNodes(node)
    .map((item) => item.text)
    .join('')
    .trim()
}

function registerAntStubs(app: App<RenderNode>): void {
  app.component('a-tag', (props: Record<string, unknown>, { slots }) =>
    h('span', { class: 'a-tag-stub', color: props.color }, slots.default?.())
  )
  app.component('a-alert', (props: Record<string, unknown>) =>
    h('div', {
      class: 'a-alert-stub',
      message: props.message,
      description: props.description,
    })
  )
  for (const name of ['drawer', 'spin', 'button', 'checkbox', 'dropdown', 'menu', 'menu-item']) {
    app.component(`a-${name}`, (_, { slots }) => h('div', slots.default?.()))
  }
  for (const name of [
    'select',
    'modal',
    'input',
    'switch',
    'menu-divider',
    'progress',
    'checkbox-group',
    'textarea',
    'tab-pane',
    'radio-button',
    'radio-group',
    'tabs',
  ]) {
    app.component(`a-${name}`, () => null)
  }
}

function makeRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 1,
    nickname: '深海远航者',
    accountCode: 'local_01',
    channel: '微信小游戏',
    serverName: '110服',
    serverNo: '110',
    sortOrder: 0,
    isStarted: true,
    runStatus: 'running',
    isOnline: true,
    serverNowMs: 1_700_000_000_000,
    engineBinding: { engineType: 'wechat_vision' },
    configRevision: 3,
    roleCard: {
      level: 45,
      powerText: '120万',
      diamondText: '3000',
      goldText: '88万',
      guildName: '海盐舰队',
      arenaRank: 12,
      leagueRankText: '3',
      leagueScoreText: '980',
      leagueDanText: '钻石',
      cargoRemainingText: '2艘',
      worldBossText: '已参与',
      guildAidTimes: 5,
      guildOrderTimes: 3,
      season: 'S2',
      seasonRemainingText: '12天',
      chipMineText: '窗口已绑定',
      updatedAtText: '刚刚',
    },
    schedulerSummary: null,
    ...overrides,
  }
}

async function flushMicrotasks(): Promise<void> {
  await Promise.resolve()
  await nextTick()
  await Promise.resolve()
  await nextTick()
}

describe('日志抽屉调度总览、单任务控制与首页简报集成验证', () => {
  let mounted: App<RenderNode> | undefined

  afterEach(() => {
    mounted?.unmount()
    mounted = undefined
    consoleStore.roles = []
    consoleStore.busyRoleIds = []
    consoleStore.selectedRoleIds = []
    consoleStore.loading = false
    vi.restoreAllMocks()
  })

  it('LogDrawer 顶部总览区展示模块需求表快照、waiting_fact/waiting_schedule 独立唤醒倒计时且彻底移除废弃徽标与继承文案', async () => {
    const nowMs = 1_700_000_000_000
    vi.spyOn(Date, 'now').mockReturnValue(nowMs)
    const initialEvtState: EvtStatePayload = {
      success: true,
      protocol: 2,
      revision: 10,
      epoch: 'vision-10',
      online: true,
      limited: false,
      stale: false,
      runStatus: 'running',
      updatedAt: nowMs,
      serverNowMs: nowMs,
      unchanged: false,
      engineType: 'wechat_vision',
      capabilities: { 贸易港口: 'connected', 工厂: 'connected', 农田: 'connected' },
      modules: {
        贸易港口: {
          updatedAt: nowMs,
          layout: {
            schemaVersion: 2,
            alert: { type: 'warning', message: '2号泊位装船弹窗识别失败，已局部降级' },
          },
        },
      },
      scheduler: {
        queueState: 'draining',
        runningTaskId: 'island.factory:produce',
        runningDisplayName: '工厂排产',
        nextWakeAtMs: nowMs + 360_000,
        nextWakeKind: 'regular',
        moduleDemandTable: [
          {
            sourceId: 'guild.order:recruit',
            demandSource: 'guild',
            moduleId: 'guild.order',
            priorityRank: 1,
            demands: { 衣服: 3 },
          },
          {
            sourceId: 'island.cargo:berth_1',
            demandSource: 'trade',
            moduleId: 'island.cargo',
            priorityRank: 0,
            demands: { 木板: 5, 面包: 2 },
          },
        ],
        bootstrapTasks: [
          {
            taskId: 'island.building:collector',
            displayName: '资源收集器',
            state: 'finished',
            reason: 'cycle',
            canPause: false,
            canClearDegraded: false,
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
            waitSummary: '按模块需求表排产木板×5',
            canPause: true,
            canClearDegraded: false,
          },
          {
            taskId: 'island.cargo:berth_1',
            groupId: 'island.cargo',
            displayName: '贸易订单 · 1号泊位',
            state: 'waiting',
            reason: 'waiting_schedule',
            configuredTier: 'P1',
            effectiveTier: 'P1',
            waitSummary: '缺料已登记模块需求表，等待冷却重检',
            wakeAtMs: nowMs + 300_000,
            canPause: true,
            canClearDegraded: false,
          },
          {
            taskId: 'guild.order:recruit',
            groupId: 'guild.order:recruit',
            displayName: '联盟募兵',
            state: 'waiting',
            reason: 'waiting_fact',
            configuredTier: 'P1',
            effectiveTier: 'P1',
            waitSummary: '等待前置事实：hud.top_bar（提供者等待中）',
            canPause: true,
            canClearDegraded: false,
          },
          {
            taskId: 'island.cargo:berth_2',
            groupId: 'island.cargo',
            displayName: '贸易订单 · 2号泊位',
            state: 'suspended',
            reason: 'degraded',
            configuredTier: 'P1',
            effectiveTier: 'P1',
            waitSummary: '2号泊位装船弹窗识别失败',
            canPause: true,
            canClearDegraded: true,
          },
        ],
      },
    }

    const emptyHistory: EvtHistoryResponse = {
      success: true,
      protocol: 2,
      epoch: 'vision-10',
      events: [],
      nextCursor: null,
      liveCursor: null,
      hasMore: false,
      availableFrom: 0,
      modules: [],
    }

    vi.spyOn(runtimeLogsApi, 'getEvtState').mockResolvedValue(initialEvtState)
    vi.spyOn(runtimeLogsApi, 'getEvtHistory').mockResolvedValue(emptyHistory)
    vi.spyOn(runtimeLogsApi, 'getCardPrefs').mockResolvedValue({
      version: 1,
      order: ['贸易港口', '工厂', '农田'],
      hidden: [],
    })

    const pauseSpy = vi.spyOn(gameAccountsApi, 'setTaskPaused').mockResolvedValue({
      accountId: 1,
      targetId: 'island.cargo',
      paused: true,
      affectedTaskIds: ['island.cargo:berth_1', 'island.cargo:berth_2', 'island.cargo:berth_3'],
      pausedTasks: ['island.cargo'],
      revision: 11,
      scheduler: {
        ...initialEvtState.scheduler!,
        tasks: [
          initialEvtState.scheduler!.tasks![0],
          {
            ...initialEvtState.scheduler!.tasks![1],
            state: 'suspended',
            reason: 'manual_paused',
          },
          initialEvtState.scheduler!.tasks![2],
          {
            ...initialEvtState.scheduler!.tasks![3],
            state: 'suspended',
            reason: 'manual_paused',
            canClearDegraded: true,
          },
        ],
      },
    })

    const clearSpy = vi.spyOn(gameAccountsApi, 'clearTaskDegradation').mockResolvedValue({
      accountId: 1,
      targetId: 'island.cargo:berth_2',
      cleared: true,
      clearedTaskIds: ['island.cargo:berth_2'],
      message: '已解除 2号泊位 任务降级',
      revision: 12,
      scheduler: {
        ...initialEvtState.scheduler!,
        tasks: [
          initialEvtState.scheduler!.tasks![0],
          initialEvtState.scheduler!.tasks![1],
          initialEvtState.scheduler!.tasks![2],
          {
            ...initialEvtState.scheduler!.tasks![3],
            state: 'ready',
            reason: '',
            waitSummary: '',
            canClearDegraded: false,
          },
        ],
      },
    })

    const role = makeRole()
    consoleStore.roles = [role]

    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () => h(LogDrawer, { open: true, roleId: role.id, roles: [role] }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app
    await flushMicrotasks()

    const fullText = collectText(root)
    expect(fullText).toContain('任务调度')
    expect(fullText).toContain('排空执行中')
    expect(fullText).toContain('模块需求表')
    expect(fullText).toContain('模块需求 2 项')
    expect(fullText).toContain('木板 ×5')
    expect(fullText).toContain('面包 ×2')
    expect(fullText).toContain('衣服 ×3')
    // 优先级顺位：贸易订单（priorityRank=0）严格排在联盟募兵（priorityRank=1）之前
    expect(fullText.indexOf('木板 ×5')).toBeLessThan(fullText.indexOf('衣服 ×3'))
    expect(fullText).toContain('定时等待')
    expect(fullText).toContain('独立唤醒：05:00')
    expect(fullText).toContain('等待前置事实')
    expect(fullText).toContain('工厂排产')
    expect(fullText).toContain('前置建账')
    expect(fullText).toContain('资源收集器')
    expect(fullText).toContain('自适应刷新 · 4秒（活跃排空，后台暂停）')

    // 彻底不含废弃徽标与旧联动文案
    expect(fullText).not.toContain('账本已同步')
    expect(fullText).not.toContain('待建账同步')
    expect(fullText).not.toContain('继承自：')
    expect(fullText).not.toContain('等待物资')
    expect(fullText).not.toContain('P2 → P1')

    // 前置建账区不应包含暂停按钮；点击贸易订单「暂停整组」应传递 targetId='island.cargo'
    const buttons = collectNodes(root).filter((n) => n.tag === 'button')
    const pauseGroupBtn = buttons.find((b) => collectText(b) === '暂停整组')
    expect(pauseGroupBtn).toBeDefined()
    ;(pauseGroupBtn!.props.onClick as () => void)()
    await flushMicrotasks()
    expect(pauseSpy).toHaveBeenCalledWith(1, 'island.cargo', true)
    expect(collectText(root)).toContain('恢复整组')

    // 业务卡片的 layout.alert 旁应有精确到 island.cargo:berth_2 的「解除降级 · 贸易订单 · 2号泊位」按钮
    const cardClearBtn = collectNodes(root)
      .filter((n) => n.tag === 'button')
      .find((b) => collectText(b) === '解除降级 · 贸易订单 · 2号泊位')
    expect(cardClearBtn).toBeDefined()
    ;(cardClearBtn!.props.onClick as () => void)()
    await flushMicrotasks()
    expect(clearSpy).toHaveBeenCalledWith(1, 'island.cargo:berth_2')

    // 总览支持收起/展开
    const collapseBtn = collectNodes(root)
      .filter((n) => n.tag === 'button')
      .find((b) => collectText(b).includes('收起总览'))
    expect(collapseBtn).toBeDefined()
    ;(collapseBtn!.props.onClick as () => void)()
    await flushMicrotasks()
    expect(collectText(root)).toContain('展开总览')
    expect(collectText(root)).not.toContain('活跃调度队列')
  })

  it('HomeView 首页角色卡呈现极简一行调度摘要，并在停机离线与 player_records 对账时优雅保留最后已知摘要', async () => {
    const nowMs = Date.now()
    const activeRole = makeRole({
      id: 1,
      nickname: '先锋一号',
      isStarted: true,
      isOnline: true,
      runStatus: 'cooling',
      serverNowMs: nowMs,
      schedulerSummary: {
        queueState: 'quiescent',
        runningTaskId: null,
        runningDisplayName: null,
        nextWakeAtMs: nowMs + 6 * 60_000,
        nextWakeKind: 'regular',
        pausedCount: 0,
        degradedCount: 0,
      },
    })
    const stoppedRole = makeRole({
      id: 2,
      nickname: '备用二号',
      isStarted: false,
      isOnline: false,
      runStatus: 'stopped',
      serverNowMs: nowMs,
      schedulerSummary: {
        queueState: 'draining',
        runningTaskId: 'island.cargo:berth_1',
        runningDisplayName: '贸易订单 · 1号泊位',
        nextWakeAtMs: null,
        nextWakeKind: null,
        pausedCount: 1,
        degradedCount: 0,
      },
    })

    // 对账 player_records 时更新新摘要，若服务端未返回则保留旧摘要
    const records: PlayerRecordItem[] = [
      {
        id: 2,
        isStarted: false,
        isOnline: false,
        status: 'offline',
        runtime: { status: 'stopped', schedulerSummary: null },
        record: { isOnline: false, roleCard: stoppedRole.roleCard, roleEntities: null },
      },
    ]
    const reconciled = reconcileRolesWithPlayerRecords([activeRole, stoppedRole], records)
    expect(reconciled[1].schedulerSummary?.runningDisplayName).toBe('贸易订单 · 1号泊位')

    consoleStore.roles = reconciled
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () => h(HomeView),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app
    await flushMicrotasks()

    const text = collectText(root)
    expect(text).toContain('轮间冷却 · 约 6 分钟后唤醒')
    expect(text).toContain('上次调度 · 贸易订单 · 1号泊位 · 1 项暂停')
  })

  it('SchedulerOverviewPanel 在 moduleDemandTable 为空表时优雅展示「当前无挂起模块需求」提示', async () => {
    const nowMs = 1_700_000_000_000
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () =>
        h(SchedulerOverviewPanel, {
          scheduler: {
            queueState: 'quiescent',
            runningTaskId: null,
            runningDisplayName: null,
            nextWakeAtMs: nowMs + 180_000,
            nextWakeKind: 'regular',
            moduleDemandTable: [],
            bootstrapTasks: [],
            tasks: [
              {
                taskId: 'island.factory:produce',
                groupId: 'island.factory:produce',
                displayName: '工厂排产',
                state: 'waiting',
                reason: 'waiting_schedule',
                configuredTier: 'P2',
                effectiveTier: 'P2',
                wakeAtMs: nowMs + 180_000,
                canPause: true,
                canClearDegraded: false,
              },
            ],
          },
          nowMs,
          snapshotUpdatedAtMs: nowMs,
          isStarted: true,
          online: true,
          runStatus: 'cooling',
        }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app
    await flushMicrotasks()

    const text = collectText(root)
    expect(text).toContain('模块需求表')
    expect(text).toContain('当前无挂起模块需求')
    expect(text).toContain('独立唤醒：03:00')
    expect(text).not.toContain('模块需求 0 项')
    expect(text).not.toContain('账本已同步')
    expect(text).not.toContain('待建账同步')
    expect(text).not.toContain('等待物资')
    expect(text).not.toContain('继承自：')
  })

  it('TaskPrioritiesSubEditor 渲染对齐 GLOSSARY 的模块独立循环与模块需求表按表礼让文案且无旧联动措辞残留', async () => {
    const draft = cloneDefaultDesiredConfig()
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () =>
        h(TaskPrioritiesSubEditor, {
          config: draft,
          catalog: {} as any,
        }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app
    await flushMicrotasks()

    const text = collectText(root)
    expect(text).toContain('模块独立循环')
    expect(text).toContain('模块需求表')
    expect(text).toContain('按表礼让')
    expect(text).toContain('闲时补库')
    expect(text).toContain('低水位补采')

    // 严禁出现旧联动文案
    for (const legacyPhrase of [
      '刚性库存预留',
      '库存预留',
      '优先级继承',
      '最高继承至此档',
      '资源请求',
      '需求缺口',
      '空闲囤货',
    ]) {
      expect(text).not.toContain(legacyPhrase)
    }
  })

  it('SchedulerOverviewPanel 在手动暂停/停机状态下独立唤醒倒计时不冻结且随当前时钟实时递减', async () => {
    const snapAtMs = 1_700_000_000_000
    const nowMs = snapAtMs + 60_000
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () =>
        h(SchedulerOverviewPanel, {
          scheduler: {
            queueState: 'quiescent',
            runningTaskId: null,
            runningDisplayName: null,
            nextWakeAtMs: snapAtMs + 300_000,
            nextWakeKind: 'regular',
            moduleDemandTable: [],
            bootstrapTasks: [],
            tasks: [
              {
                taskId: 'island.factory:produce',
                groupId: 'island.factory:produce',
                displayName: '工厂排产',
                state: 'waiting',
                reason: 'waiting_schedule',
                configuredTier: 'P2',
                effectiveTier: 'P2',
                waitSummary: 'factory_shortest',
                wakeAtMs: snapAtMs + 300_000,
                canPause: true,
                canClearDegraded: false,
              },
            ],
          },
          nowMs,
          snapshotUpdatedAtMs: snapAtMs,
          isStarted: true,
          online: true,
          runStatus: 'paused',
        }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app
    await flushMicrotasks()

    const text = collectText(root)
    expect(text).toContain('工厂排产')
    expect(text).toContain('factory_shortest')
    expect(text).toContain('独立唤醒：04:00')
    expect(text).toContain('常规休眠唤醒：04:00')
    expect(text).not.toContain('已冻结')
  })

  it('SchedulerOverviewPanel 为活跃队列每项渲染「立即启动」按钮，冷却态可点并触发 trigger-task，暂停/停机态正确禁用', async () => {
    const snapAtMs = 1_700_000_000_000
    const triggered: Array<{ taskId: string; displayName: string }> = []
    const root = createMemoryNode('root')
    const app = memoryRenderer.createApp({
      render: () =>
        h(SchedulerOverviewPanel, {
          scheduler: {
            queueState: 'quiescent',
            runningTaskId: null,
            runningDisplayName: null,
            nextWakeAtMs: snapAtMs + 600_000,
            nextWakeKind: 'regular',
            moduleDemandTable: [],
            bootstrapTasks: [
              {
                taskId: 'island.building:collector',
                displayName: '海湾资源收集器',
                state: 'finished',
                reason: 'cycle',
                canPause: false,
                canClearDegraded: false,
                canTrigger: false,
              },
            ],
            tasks: [
              {
                taskId: 'island.floater:scan',
                groupId: 'island.floater:scan',
                displayName: '外海漂浮物打捞',
                state: 'waiting',
                reason: 'waiting_schedule',
                configuredTier: 'P3',
                effectiveTier: 'P3',
                waitSummary: '下次 15:20:00',
                wakeAtMs: snapAtMs + 600_000,
                canPause: true,
                canClearDegraded: false,
                canTrigger: true,
                manualTriggered: false,
              },
              {
                taskId: 'island.museum:explore',
                groupId: 'island.museum:explore',
                displayName: '博物馆探宝派遣',
                state: 'suspended',
                reason: 'manual_paused',
                configuredTier: 'P3',
                effectiveTier: 'P3',
                canPause: true,
                canClearDegraded: false,
                canTrigger: true,
                manualTriggered: false,
              },
              {
                taskId: 'battle.trial:sweep',
                groupId: 'battle.trial:sweep',
                displayName: '试炼副本免费扫荡',
                state: 'suspended',
                reason: 'degraded',
                configuredTier: 'P3',
                effectiveTier: 'P3',
                canPause: true,
                canClearDegraded: true,
                canTrigger: true,
                manualTriggered: false,
              },
            ],
          },
          nowMs: snapAtMs,
          snapshotUpdatedAtMs: snapAtMs,
          isStarted: true,
          online: true,
          runStatus: 'cooling',
          onTriggerTask: (payload: { taskId: string; displayName: string }) => {
            triggered.push(payload)
          },
        }),
    })
    registerAntStubs(app)
    app.mount(root)
    mounted = app
    await flushMicrotasks()

    const buttons = collectNodes(root).filter(
      (n) => n.tag === 'button' && collectText(n).trim() === '立即启动'
    )
    expect(buttons).toHaveLength(3)

    // 1. 定时等待中的漂浮物可点并触发 trigger-task
    expect(Boolean(buttons[0].props.disabled)).toBe(false)
    ;(buttons[0].props.onClick as (() => void) | undefined)?.()
    expect(triggered).toEqual([{ taskId: 'island.floater:scan', displayName: '外海漂浮物打捞' }])

    // 2. 任务暂停中的博物馆按钮禁用
    expect(Boolean(buttons[1].props.disabled)).toBe(true)

    // 3. 任务降级中的试炼副本仍可直接启动（顺带解除降级）
    expect(Boolean(buttons[2].props.disabled)).toBe(false)
    ;(buttons[2].props.onClick as (() => void) | undefined)?.()
    expect(triggered).toEqual([
      { taskId: 'island.floater:scan', displayName: '外海漂浮物打捞' },
      { taskId: 'battle.trial:sweep', displayName: '试炼副本免费扫荡' },
    ])
  })
})
