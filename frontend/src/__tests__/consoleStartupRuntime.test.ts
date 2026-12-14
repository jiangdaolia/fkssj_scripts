import { createRenderer, h, nextTick, type App } from 'vue'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { gameAccountsApi } from '../api/gameAccountsApi'
import {
  consoleStore,
  loadRoles,
  pauseSingleRole,
  pollPlayerRecordsOnce,
  resumeSingleRole,
  startHomePollingLoop,
  startSingleRole,
  stopHomePollingLoop,
  stopSingleRole,
} from '../stores/consoleStore'
import { resolveNextHomePollDelayMs } from '../engine/roleLifecycleDomain'
import HomeView from '../views/HomeView.vue'
import type { PlayerRecordItem, RoleProfile, RoleRuntimeFields } from '../types/console'

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn(), info: vi.fn(), success: vi.fn() },
}))

function makeRole(overrides: Partial<RoleProfile> = {}): RoleProfile {
  return {
    id: 1,
    nickname: '深海开拓者',
    accountCode: 'local_01',
    channel: '微信小游戏',
    serverName: '110服',
    serverNo: '110',
    sortOrder: 0,
    isStarted: false,
    runStatus: 'stopped',
    isOnline: false,
    engineBinding: { engineType: 'mock' },
    configRevision: 1,
    roleCard: {
      level: 1,
      powerText: '--',
      diamondText: '--',
      goldText: '--',
      guildName: '未同步',
      arenaRank: '--',
      leagueRankText: '--',
      leagueScoreText: '--',
      leagueDanText: '--',
      cargoRemainingText: '--',
      worldBossText: '--',
      guildAidTimes: 0,
      guildOrderTimes: 0,
      season: '110服',
      seasonRemainingText: '待启动同步',
      chipMineText: '暂无运行快照',
      updatedAtText: '尚未启动',
    },
    ...overrides,
  }
}
function makeRecord(
  role: RoleProfile,
  runtime: RoleRuntimeFields = {}
): PlayerRecordItem {
  return {
    id: role.id,
    isStarted: role.isStarted,
    isOnline: role.isOnline,
    status: role.runStatus,
    runtime: { status: role.runStatus, ...runtime },
    record: { isOnline: role.isOnline, roleCard: role.roleCard, roleEntities: null },
  }
}

const clearedRuntime = {
  startupReadyAtMs: null,
  yieldReason: null,
  yieldSource: null,
  yieldForegroundApp: null,
}

function defer<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => { resolve = done })
  return { promise, resolve }
}

interface RenderNode {
  tag: string
  text: string
  props: Record<string, unknown>
  children: RenderNode[]
  parent: RenderNode | null
}

function renderNode(tag: string, text = ''): RenderNode {
  return { tag, text, props: {}, children: [], parent: null }
}

function removeNode(node: RenderNode) {
  if (!node.parent) return
  const siblings = node.parent.children
  siblings.splice(siblings.indexOf(node), 1)
  node.parent = null
}

// 真实 Vue 渲染与生命周期，使用内存宿主代替浏览器和 Ant Design 外壳。
const renderer = createRenderer<RenderNode, RenderNode>({
  createElement: (tag) => renderNode(tag),
  createText: (text) => renderNode('#text', text),
  createComment: () => renderNode('#comment'),
  setText: (node, text) => { node.text = text },
  setElementText: (node, text) => {
    node.text = text
    node.children = []
  },
  patchProp: (node, key, _, value) => { node.props[key] = value },
  insert: (node, parent, anchor) => {
    removeNode(node)
    const index = anchor ? parent.children.indexOf(anchor) : parent.children.length
    parent.children.splice(index, 0, node)
    node.parent = parent
  },
  remove: removeNode,
  parentNode: (node) => node.parent,
  nextSibling: (node) => node.parent?.children[node.parent.children.indexOf(node) + 1] ?? null,
})

function allNodes(node: RenderNode): RenderNode[] {
  return [node, ...node.children.flatMap(allNodes)]
}

let mountedHome: App<RenderNode> | undefined

function mountHome() {
  const root = renderNode('root')
  const app = renderer.createApp(HomeView)
  for (const name of ['button', 'checkbox', 'dropdown', 'menu', 'menu-item', 'menu-divider', 'progress', 'spin']) {
    app.component(`a-${name}`, (_, { slots }) => h('div', slots.default?.()))
  }
  for (const name of ['modal', 'tag', 'alert', 'checkbox-group', 'textarea', 'tab-pane', 'radio-button', 'radio-group', 'select', 'tabs']) {
    app.component(`a-${name}`, () => null)
  }
  app.mount(root)
  mountedHome = app
  return root
}

function findAction(root: RenderNode, action: string) {
  return allNodes(root).find((node) =>
    node.tag === 'button' && String(node.props.class).split(' ').includes(`ss-btn-${action}`)
  )
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.setSystemTime(100_000)
})

afterEach(() => {
  mountedHome?.unmount()
  mountedHome = undefined
  stopHomePollingLoop()
  consoleStore.serverClockOffsetMs = 0
  consoleStore.roles = []
  consoleStore.fastPollUntilMs = 0
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe('控制台启动缓冲运行态同步', () => {
  it('加载与启停操作采纳服务端时钟，对账透传退让详情并兼容无时钟的响应', async () => {
    const stopped = makeRole()
    vi.spyOn(gameAccountsApi, 'listAccounts').mockResolvedValue([{ ...stopped, serverNowMs: 103_000 }])
    const records = vi.spyOn(gameAccountsApi, 'getPlayerRecords').mockResolvedValue([])
    await loadRoles()
    expect(consoleStore.serverClockOffsetMs).toBe(3000)

    const running = makeRole({ isStarted: true, isOnline: true, runStatus: 'running' })
    vi.spyOn(gameAccountsApi, 'startAccount').mockResolvedValue({
      ...running, startupReadyAtMs: 114_000, serverNowMs: 104_000,
    })
    await startSingleRole(stopped.id)
    expect(consoleStore.roles[0].startupReadyAtMs).toBe(114_000)
    expect(consoleStore.serverClockOffsetMs).toBe(4000)

    const yielding = {
      startupReadyAtMs: null,
      serverNowMs: 105_000,
      yieldReason: '窗口失焦（Chrome）',
      yieldSource: 'foreground_lost',
      yieldForegroundApp: 'Chrome',
    }
    records.mockResolvedValue([makeRecord({ ...running, runStatus: 'yielding' }, yielding)])
    await pollPlayerRecordsOnce()
    expect(consoleStore.roles[0]).toMatchObject({ runStatus: 'yielding', ...yielding })
    expect(consoleStore.serverClockOffsetMs).toBe(5000)

    vi.spyOn(gameAccountsApi, 'pauseAccount').mockResolvedValue({
      ...running, runStatus: 'paused', ...clearedRuntime, serverNowMs: 106_000,
    })
    await pauseSingleRole(stopped.id)
    expect(consoleStore.roles[0]).toMatchObject({ runStatus: 'paused', ...clearedRuntime })
    expect(consoleStore.serverClockOffsetMs).toBe(6000)

    vi.spyOn(gameAccountsApi, 'resumeAccount').mockResolvedValue({
      ...running, ...clearedRuntime, startupReadyAtMs: 110_000, serverNowMs: 107_000,
    })
    await resumeSingleRole(stopped.id)
    expect(consoleStore.roles[0].startupReadyAtMs).toBe(110_000)
    expect(consoleStore.serverClockOffsetMs).toBe(7000)

    records.mockResolvedValue([makeRecord(running)])
    await pollPlayerRecordsOnce()
    expect(consoleStore.serverClockOffsetMs).toBe(0)

    vi.spyOn(gameAccountsApi, 'stopAccount').mockResolvedValue({
      ...stopped, ...clearedRuntime, serverNowMs: 108_000,
    })
    await stopSingleRole(stopped.id)
    expect(consoleStore.roles[0]).toMatchObject({ runStatus: 'stopped', ...clearedRuntime })
    expect(consoleStore.serverClockOffsetMs).toBe(8000)
  })

  it.each(['pause', 'stop'] as const)('%s 立即清空缓冲和退让字段，旧轮询无法还原缓冲', async (action) => {
    const role = makeRole({
      isStarted: true, isOnline: true, runStatus: 'running', startupReadyAtMs: 109_000,
      yieldReason: '检测到键鼠活动', yieldSource: 'human_input', yieldForegroundApp: 'Chrome',
    })
    consoleStore.roles = [role]
    const oldPoll = defer<PlayerRecordItem[]>()
    vi.spyOn(gameAccountsApi, 'getPlayerRecords').mockReturnValue(oldPoll.promise)
    const pendingPoll = pollPlayerRecordsOnce()
    const response = defer<RoleProfile>()
    vi.spyOn(gameAccountsApi, action === 'pause' ? 'pauseAccount' : 'stopAccount')
      .mockReturnValue(response.promise)
    const operation = action === 'pause' ? pauseSingleRole(role.id) : stopSingleRole(role.id)
    const optimisticStatus = action === 'pause' ? 'paused' : 'stopping'

    expect(consoleStore.roles[0]).toMatchObject({ runStatus: optimisticStatus, ...clearedRuntime })
    oldPoll.resolve([makeRecord(role, { startupReadyAtMs: 109_000 })])
    await pendingPoll
    expect(consoleStore.roles[0]).toMatchObject({ runStatus: optimisticStatus, ...clearedRuntime })
    response.resolve({ ...consoleStore.roles[0] })
    await operation
  })

  it('操作快轮询窗口结束后，仍按对齐后的启动缓冲时间与撤手顺延态维持快速对账', () => {
    const role = makeRole({ isStarted: true, runStatus: 'running', startupReadyAtMs: 114_000 })
    expect(resolveNextHomePollDelayMs([role], 109_000, 108_000, 4000)).toBe(1000)
    expect(resolveNextHomePollDelayMs([role], 110_000, 108_000, 4000)).toBe(10_000)

    const graceRole = makeRole({
      isStarted: true,
      runStatus: 'running',
      startupReadyAtMs: null,
      startupGraceWaiting: true,
    })
    expect(resolveNextHomePollDelayMs([graceRole], 110_000, 108_000, 4000)).toBe(1000)
    expect(
      resolveNextHomePollDelayMs([{ ...graceRole, startupGraceWaiting: false }], 110_000, 108_000, 4000)
    ).toBe(10_000)
  })
})

describe('HomeView 启动倒计时', () => {
  it('按服务端时间逐秒更新，保留停止与暂停，到期只主动对账一次', async () => {
    const stopped = makeRole({ engineBinding: { engineType: 'wechat_vision' } })
    const running = {
      ...stopped, isStarted: true, isOnline: true, runStatus: 'running' as const,
      startupReadyAtMs: 114_000, serverNowMs: 104_000,
    }
    consoleStore.roles = [stopped]
    vi.spyOn(gameAccountsApi, 'startAccount').mockResolvedValue(running)
    const records = vi.spyOn(gameAccountsApi, 'getPlayerRecords').mockResolvedValue([])
    const root = mountHome()
    await (findAction(root, 'start')?.props.onClick as () => Promise<void>)()
    await nextTick()

    for (let seconds = 10; seconds > 0; seconds--) {
      expect(findAction(root, 'start')).toMatchObject({
        text: `启动中 (${seconds}s)`, props: { disabled: true },
      })
      expect(allNodes(root).some((node) => node.text === `启动缓冲中 (${seconds}s)`)).toBe(true)
      expect(findAction(root, 'pause')?.props.disabled).toBe(false)
      expect(findAction(root, 'danger')?.props.disabled).toBe(false)
      expect(records).not.toHaveBeenCalled()
      await vi.advanceTimersByTimeAsync(1000)
    }

    expect(findAction(root, 'start')?.text).toBe('启 动')
    expect(records).toHaveBeenCalledTimes(1)
    expect(vi.getTimerCount()).toBe(0)

    // 时钟重估使相同截止时间再次跨零，不能重复请求。
    consoleStore.serverClockOffsetMs = 3500
    await nextTick()
    await vi.advanceTimersByTimeAsync(500)
    expect(records).toHaveBeenCalledTimes(1)

    const nextBuffer = { ...running, startupReadyAtMs: 117_000, serverNowMs: 114_000 }
    vi.spyOn(gameAccountsApi, 'resumeAccount').mockResolvedValue(nextBuffer)
    consoleStore.roles = [{ ...running, runStatus: 'paused', ...clearedRuntime }]
    await nextTick()
    await (findAction(root, 'resume')?.props.onClick as () => Promise<void>)()
    await nextTick()
    expect(findAction(root, 'start')?.text).toBe('启动中 (3s)')
    mountedHome?.unmount()
    mountedHome = undefined
    expect(vi.getTimerCount()).toBe(0)
  })

  it('刷新后从接口截止时间接续倒计时，模拟引擎和托管休息角色显示普通按钮', async () => {
    const startup = makeRole({
      engineBinding: { engineType: 'wechat_vision' },
      isStarted: true, isOnline: true, runStatus: 'running',
      startupReadyAtMs: 105_501, serverNowMs: 103_000,
    })
    const mock = makeRole({ id: 2, isStarted: true, runStatus: 'running' })
    const resting = {
      ...startup, id: 3, runStatus: 'resting' as const, startupReadyAtMs: null,
    }
    const loadedRoles = [startup, mock, resting]
    vi.spyOn(gameAccountsApi, 'listAccounts').mockResolvedValue(loadedRoles)
    vi.spyOn(gameAccountsApi, 'getPlayerRecords')
      .mockResolvedValue(loadedRoles.map((role) => makeRecord(role, {
        startupReadyAtMs: role.startupReadyAtMs, serverNowMs: 103_000,
      })))
    const root = mountHome()
    await loadRoles()
    await nextTick()

    const startLabels = allNodes(root)
      .filter((node) => node.tag === 'button' && String(node.props.class).includes('ss-btn-start'))
      .map((node) => node.text.trim())
    expect(startLabels).toEqual(['启动中 (3s)', '启 动', '启 动'])
  })

  it('到期时已有在途轮询，随后发起一次新对账并直接渲染退让原因', async () => {
    const running = makeRole({
      isStarted: true, isOnline: true, runStatus: 'running', startupReadyAtMs: 100_500,
    })
    consoleStore.roles = [running]
    const oldPoll = defer<PlayerRecordItem[]>()
    const records = vi.spyOn(gameAccountsApi, 'getPlayerRecords')
      .mockReturnValueOnce(oldPoll.promise)
      .mockResolvedValueOnce([makeRecord({ ...running, runStatus: 'yielding' }, {
        ...clearedRuntime,
        yieldReason: '检测到键鼠活动',
      })])
    const root = mountHome()
    const pendingPoll = pollPlayerRecordsOnce()
    await vi.advanceTimersByTimeAsync(500)
    expect(findAction(root, 'start')?.text).toBe('启 动')
    expect(records).toHaveBeenCalledTimes(1)
    oldPoll.resolve([makeRecord(running, { startupReadyAtMs: 100_500 })])
    await pendingPoll
    await vi.advanceTimersByTimeAsync(0)
    expect(records).toHaveBeenCalledTimes(2)
    expect(allNodes(root).some((node) => node.text === '人工退让中 · 检测到键鼠活动')).toBe(true)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('启动缓冲期展示防误操作引导，到期进入撤手顺延态时不卡 0s 并正确切换回运行态', async () => {
    const running = makeRole({
      engineBinding: { engineType: 'wechat_vision' },
      isStarted: true,
      isOnline: true,
      runStatus: 'running',
      startupReadyAtMs: 101_000,
      serverNowMs: 100_000,
    })
    consoleStore.roles = [running]
    const records = vi
      .spyOn(gameAccountsApi, 'getPlayerRecords')
      .mockResolvedValueOnce([
        makeRecord(running, {
          startupReadyAtMs: null,
          startupGraceWaiting: true,
          serverNowMs: 101_000,
        }),
      ])
      .mockResolvedValueOnce([
        makeRecord(running, {
          startupReadyAtMs: null,
          startupGraceWaiting: false,
          serverNowMs: 103_000,
        }),
      ])

    const root = mountHome()
    await nextTick()

    expect(allNodes(root).some((node) => node.text === '启动缓冲中 (1s)')).toBe(true)
    expect(
      allNodes(root).some((node) => node.text.includes('请松开键鼠，无需手动切窗或移入鼠标'))
    ).toBe(true)

    await vi.advanceTimersByTimeAsync(1000)
    await nextTick()

    expect(records).toHaveBeenCalledTimes(1)
    expect(allNodes(root).some((node) => node.text === '启动缓冲 · 等待撤手（请松开键鼠）')).toBe(true)
    expect(findAction(root, 'start')).toMatchObject({
      text: '等待撤手',
      props: { disabled: true },
    })
    expect(allNodes(root).some((node) => node.text.includes('0s'))).toBe(false)
    expect(findAction(root, 'pause')?.props.disabled).toBe(false)

    await pollPlayerRecordsOnce()
    await nextTick()

    expect(allNodes(root).some((node) => node.text === '托管运行中')).toBe(true)
    expect(findAction(root, 'start')?.text).toBe('启 动')
  })

  it('缓冲到期首次对账命中过渡空窗时自动续期快轮询，1s 后拉取到撤手顺延态绝不跌回 10s 轮询', async () => {
    const running = makeRole({
      engineBinding: { engineType: 'wechat_vision' },
      isStarted: true,
      isOnline: true,
      runStatus: 'running',
      startupReadyAtMs: 101_500,
      startupGraceWaiting: false,
      serverNowMs: 100_000,
    })
    consoleStore.roles = [running]
    // 模拟 10s 启动缓冲场景下，初始 8s 快轮询窗口在缓冲结束前已耗尽
    consoleStore.fastPollUntilMs = 99_000

    const records = vi
      .spyOn(gameAccountsApi, 'getPlayerRecords')
      // t=101_000 常规快轮询：仍在缓冲倒计时中
      .mockResolvedValueOnce([
        makeRecord(running, {
          startupReadyAtMs: 101_500,
          startupGraceWaiting: false,
          serverNowMs: 101_000,
        }),
      ])
      // t=101_500 缓冲到期首次主动对账：恰好命中后端过渡空窗（缓冲已清零，顺延态尚未置 true）
      .mockResolvedValueOnce([
        makeRecord(running, {
          startupReadyAtMs: null,
          startupGraceWaiting: false,
          serverNowMs: 101_500,
        }),
      ])
      // t=102_500 续期后的 1s 快轮询：拉取到撤手顺延态
      .mockResolvedValueOnce([
        makeRecord(running, {
          startupReadyAtMs: null,
          startupGraceWaiting: true,
          serverNowMs: 102_500,
        }),
      ])

    const root = mountHome()
    startHomePollingLoop()
    await nextTick()

    // 推进 1000ms：仍处于缓冲倒计时，触发第 1 次轮询
    await vi.advanceTimersByTimeAsync(1000)
    expect(records).toHaveBeenCalledTimes(1)

    // 再推进 500ms（到达 101_500）：缓冲到期，触发第 2 次对账并拿到过渡态
    await vi.advanceTimersByTimeAsync(500)
    await nextTick()
    expect(records).toHaveBeenCalledTimes(2)
    expect(consoleStore.fastPollUntilMs).toBeGreaterThanOrEqual(101_500 + 3500)

    // 再推进 1000ms（到达 102_500）：必须按 1000ms 快轮询拉取到撤手顺延态，绝不跌回 10s 轮询
    await vi.advanceTimersByTimeAsync(1000)
    await nextTick()
    expect(records).toHaveBeenCalledTimes(3)
    expect(allNodes(root).some((node) => node.text === '启动缓冲 · 等待撤手（请松开键鼠）')).toBe(true)
    expect(findAction(root, 'start')).toMatchObject({
      text: '等待撤手',
      props: { disabled: true },
    })
  })
})
