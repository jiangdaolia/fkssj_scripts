import { createRenderer, h, nextTick, type App } from 'vue'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { gameAccountsApi } from '../api/gameAccountsApi'
import { runtimeLogsApi } from '../api/runtimeLogsApi'
import LogDrawer from '../components/logs/LogDrawer.vue'
import HomeView from '../views/HomeView.vue'
import { reconcileRolesWithPlayerRecords } from '../engine/roleLifecycleDomain'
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

  it('LogDrawer 顶部总览区展示运行任务、前置建账、继承来源与唤醒倒计时，触发单任务暂停/解除降级即时刷新且保持卡片降级横幅联动', async () => {
    const nowMs = 1_700_000_000_000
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
        ledgerFreshness: 'fresh',
        nextWakeAtMs: nowMs + 360_000,
        nextWakeKind: 'regular',
        bootstrapTasks: [
          {
            taskId: 'island.farm:harvest',
            displayName: '农田收割',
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
            effectiveTier: 'P1',
            inheritedFrom: '贸易订单',
            waitSummary: '正在补产木板×4',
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
          {
            ...initialEvtState.scheduler!.tasks![1],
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
    expect(fullText).toContain('账本已同步')
    expect(fullText).toContain('工厂排产')
    expect(fullText).toContain('继承自：贸易订单')
    expect(fullText).toContain('前置建账')
    expect(fullText).toContain('农田收割')
    expect(fullText).toContain('自适应刷新 · 4秒（活跃排空，后台暂停）')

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
})
